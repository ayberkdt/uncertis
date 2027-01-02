/* Loops of Markov chains with the bits of uncertis.stats.inference.mcmc.
 *
 * A chain asks for a density at one point after the other. If the density has a record, the
 * loop runs the record itself. If it has none, or if no record holds at a point, the loop
 * calls the Python function, which may then write down another path. So a loop ends what it
 * has begun, and a function of the user is never called twice for one step. What a loop
 * cannot calculate with certainty, such as a sum of very large numbers, it asks of the
 * Python functions that it was given. */

#include "replay.h"
#include "exact.h"
#include "twister.h"

/* -- A density --------------------------------------------------------------------------- */

typedef struct {
    PyObject *call; /* point -> value, or point -> (value, gradient or None) */
    PyObject *owner; /* the object whose method record() returns the records, or None */
    PyObject *record; /* what it returned */
    Paths *paths;     /* the same, or NULL */
    Py_ssize_t size, outputs;
    double *found; /* room for the results of a record */
    double cost, work;
    /* evaluations by the record, those of them without a slope, and by the function */
    long long answered, outside, asked;
    double *lanes;             /* room for several points at the same time */
    Py_ssize_t wide;
} Density;

#define NO_SLOPE 2

/* Ask for the records of the density; 0 with an exception */
static int find_record(Density *density)
{
    PyObject *record = call_method(density->owner, "record", NULL);
    if (record == NULL)
        return 0;
    Py_XSETREF(density->record, record);
    density->paths = paths_of(record, density->size, density->outputs);
    density->cost = 50.0 + (double)density->size;
    if (density->paths != NULL)
        density->cost += operations_of(density->paths);
    return 1;
}

/* An object that is not what a kernel expects is left to Python. */
static int as_expected(int fine)
{
    if (!fine)
        taken_back();
    return fine;
}

/* ``outputs``: 1 for a value, 1 + size with a gradient. 0 if Python has to do the work */
static int open_density(Density *density, PyObject *owner, PyObject *call, Py_ssize_t size,
                        Py_ssize_t outputs)
{
    *density = (Density){.call = call, .owner = owner, .size = size, .outputs = outputs};
    density->found = doubles(outputs);
    return density->found != NULL && PyCallable_Check(call) &&
           as_expected(find_record(density));
}

static void close_density(Density *density)
{
    Py_CLEAR(density->record);
    PyMem_Free(density->found);
    PyMem_Free(density->lanes);
}

/* The results of the record: 1 if they are numbers, NO_SLOPE for a value of minus infinity where a
 * slope is asked, 0 if Python has to look at the point, -1 with an exception. */
static int recorded_at(Density *density, const double *x)
{
    if (density->paths == NULL)
        return 0;
    const int status = replay_at(density->paths, x, density->found);
    if (status != 1)
        return status;
    int fine = density->found[0] < Py_HUGE_VAL;
    const int outside = density->outputs > 1 && density->found[0] == -Py_HUGE_VAL;
    for (Py_ssize_t k = 1; !outside && k < density->outputs; k++)
        fine = fine && isfinite(density->found[k]);
    if (!fine)
        return 0;
    count_replay(density->paths);
    density->answered++;
    density->outside += outside;
    if (!go_on(&density->work, density->cost))
        return -1;
    return outside ? NO_SLOPE : 1;
}

/* The floats that a function of Python has returned, also infinite and missing ones; 0 with an
 * exception for everything else */
static int read_floats(PyObject *object, Py_ssize_t size, double *into)
{
    int fine = length_of(object) == size;
    for (Py_ssize_t k = 0; fine && k < size; k++) {
        PyObject *item = items_of(object)[k];
        fine = PyFloat_CheckExact(item);
        into[k] = fine ? PyFloat_AS_DOUBLE(item) : 0.0;
    }
    if (!fine)
        PyErr_SetString(PyExc_TypeError, "a vector of floats is needed");
    return fine;
}

static PyObject *asked(Density *density, const double *x)
{
    PyObject *point = vector_to_tuple(x, density->size);
    PyObject *result = point == NULL ? NULL : PyObject_CallOneArg(density->call, point);
    Py_XDECREF(point);
    /* The function may have a record from now on. Look for it less and less often. */
    const long long asked = ++density->asked;
    if (result != NULL && density->paths == NULL && (asked < 16 || (asked & (asked - 1)) == 0) &&
        !find_record(density))
        Py_CLEAR(result);
    return result;
}

/* The value of the density; 0 with an exception */
static int value_at(Density *density, const double *x, double *value)
{
    const int status = recorded_at(density, x);
    if (status != 0) {
        *value = density->found[0];
        return status > 0;
    }
    PyObject *result = asked(density, x);
    if (result == NULL)
        return 0;
    *value = PyFloat_AsDouble(result);
    Py_DECREF(result);
    return !(*value == -1.0 && PyErr_Occurred());
}

/* The values at the first points of up to ``many``, which are the rows of ``x``, all at the same
 * time. The number of points with a value, or -1 with an exception */
static Py_ssize_t values_together(Density *density, const double *x, Py_ssize_t many,
                                  double *values)
{
    Paths *paths = density->paths;
    const Py_ssize_t size = density->size, count = many < ABREAST ? many : ABREAST;
    if (count < 2 || !may_replay(paths, count))
        return 0;
    PyObject *records = records_of(paths);
    Py_ssize_t done = 0;
    int alone = PyTuple_GET_SIZE(records) > 0;
    for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(records); k++)
        alone &= ((const Record *)PyTuple_GET_ITEM(records, k))->alone;
    if (alone) {
        const Py_ssize_t wide = room_for(records) + (size + 1) * ABREAST;
        if (wide > density->wide) {
            PyMem_Free(density->lanes);
            density->lanes = doubles(wide);
            density->wide = density->lanes == NULL ? 0 : wide;
        }
        double *column = density->lanes;
        if (column != NULL) {
            for (Py_ssize_t k = 0; k < count; k++)
                for (Py_ssize_t i = 0; i < size; i++)
                    column[i * ABREAST + k] = x[k * size + i];
            const Py_ssize_t held = run_columns(records, column, count, ABREAST,
                                                column + size * ABREAST,
                                                column + (size + 1) * ABREAST);
            for (; done < held && column[size * ABREAST + done] < Py_HUGE_VAL; done++) {
                values[done] = column[size * ABREAST + done];
                count_replay(paths);
                density->answered++;
            }
        } else
            done = -1;
    }
    Py_DECREF(records);
    return go_on(&density->work, density->cost * (double)count) ? done : -1;
}

/* The values at all points; 0 with an exception */
static int values_at(Density *density, const double *x, Py_ssize_t many, double *values)
{
    for (Py_ssize_t k = 0; k < many;) {
        Py_ssize_t done = 0;
        if (density->paths != NULL)
            done = values_together(density, x + k * density->size, many - k, values + k);
        if (done < 0)
            return 0;
        k += done;
        if (k == many)
            break;
        if (!value_at(density, x + k * density->size, values + k))
            return 0;
        k++;
    }
    return 1;
}

/* Value and gradient: 1, or 0 for a point outside of the support, or -1 with an exception */
static int slopes_at(Density *density, const double *x, double *value, double *slope)
{
    const Py_ssize_t size = density->size;
    int status = recorded_at(density, x);
    if (status != 0) {
        *value = density->found[0];
        if (status == 1)
            memcpy(slope, density->found + 1, sizeof(*slope) * (size_t)size);
        return status == NO_SLOPE ? 0 : status;
    }
    PyObject *result = asked(density, x);
    if (result == NULL)
        return -1;
    if (!PyTuple_CheckExact(result) || PyTuple_GET_SIZE(result) != 2) {
        PyErr_SetString(PyExc_TypeError, "a value and a gradient are needed");
        Py_DECREF(result);
        return -1;
    }
    *value = PyFloat_AsDouble(PyTuple_GET_ITEM(result, 0));
    PyObject *gradient = PyTuple_GET_ITEM(result, 1);
    status = PyErr_Occurred() ? -1 : gradient != Py_None;
    if (status == 1 && !read_floats(gradient, size, slope))
        status = -1;
    Py_DECREF(result);
    return status;
}

/* The object of Python with a density and its gradient, which counts what it does */
typedef struct {
    PyObject *object, *evaluate;
    long long calls, slopes;
    int counts; /* whether an evaluation by the record counts as one of the density */
    int once;   /* whether a second run would find other counts */
} Target;

static int read_count(PyObject *object, const char *name, long long *into)
{
    PyObject *number = attribute(object, name);
    if (number == NULL)
        return 0;
    *into = PyLong_AsLongLong(number);
    Py_DECREF(number);
    return !PyErr_Occurred();
}

static int read_answer(PyObject *object, const char *name, int *into)
{
    PyObject *answer = attribute(object, name);
    *into = answer == NULL ? -1 : PyObject_IsTrue(answer);
    Py_XDECREF(answer);
    return *into >= 0;
}

/* ``evaluate``: the name of the method that returns the value and the gradient. 0 without an
 * exception in the checked mode if only the calls of a recorded function are counted. That
 * mode runs a loop twice, and the second run finds other counts, because a record is compared
 * with its function less and less often. */
static int open_target(Target *target, PyObject *object, const char *evaluate)
{
    target->object = object;
    target->evaluate = attribute(object, evaluate);
    return as_expected(target->evaluate != NULL &&
                       read_count(object, "density_calls", &target->calls) &&
                       read_count(object, "gradient_calls", &target->slopes) &&
                       read_answer(object, "counts_records", &target->counts) &&
                       read_answer(object, "counts_calls", &target->once)) &&
           !(target->once && kernel_mode() == CHECK);
}

/* From now on the counts are those of this loop: what the object has counted meanwhile, and
 * the evaluations by the record, each of which has a value, and a gradient if it is finite */
static int count_calls(Target *target, const Density *density)
{
    const long long calls = target->calls, slopes = target->slopes;
    if (!read_count(target->object, "density_calls", &target->calls) ||
        !read_count(target->object, "gradient_calls", &target->slopes))
        return 0;
    target->calls += (target->counts ? density->answered : 0) - calls;
    target->slopes += density->answered - density->outside - slopes;
    return 1;
}

/* -- Sums and random moves --------------------------------------------------------------- */

/* math.fsum of the products x[i] * y[i]; 0 with the exception that it raises */
static int inner(const double *x, const double *y, Py_ssize_t size, double *value)
{
    int fine = 1;
    for (Py_ssize_t i = 0; fine && i < size; i++)
        fine = moderate(x[i]) && moderate(y[i]);
    if (fine && dot_rounded_once(x, y, size, value))
        return 1;
    PyObject *terms = PyList_New(size), *module = PyImport_ImportModule("math");
    for (Py_ssize_t i = 0; terms != NULL && i < size; i++) {
        PyObject *term = PyFloat_FromDouble(x[i] * y[i]);
        if (term == NULL)
            Py_CLEAR(terms);
        else
            PyList_SET_ITEM(terms, i, term);
    }
    PyObject *sum = NULL;
    if (terms != NULL && module != NULL)
        sum = call_method(module, "fsum", terms);
    Py_XDECREF(terms);
    Py_XDECREF(module);
    if (sum == NULL)
        return 0;
    *value = PyFloat_AsDouble(sum);
    Py_DECREF(sum);
    return 1;
}

/* log(1.0 - random()) */
static inline double threshold(Twister *twister)
{
    return library_log(1.0 - uniform(twister));
}

/* The states that are kept. A state that stays the same is one object, however often. */
typedef struct {
    PyObject *points, *values, *point;
} Kept;

static int open_kept(Kept *kept, PyObject *point)
{
    if (!PyTuple_CheckExact(point))
        return 0;
    kept->points = PyList_New(0);
    kept->values = PyList_New(0);
    kept->point = Py_NewRef(point);
    return kept->points != NULL && kept->values != NULL;
}

static void close_kept(Kept *kept)
{
    Py_CLEAR(kept->points);
    Py_CLEAR(kept->values);
    Py_CLEAR(kept->point);
}

/* ``moved``: the state is another one than at the last call. */
static int keep_state(Kept *kept, const double *x, Py_ssize_t size, double value, int *moved)
{
    if (*moved)
        Py_XSETREF(kept->point, vector_to_tuple(x, size));
    *moved = 0;
    PyObject *number = kept->point == NULL ? NULL : PyFloat_FromDouble(value);
    const int fine = number != NULL && PyList_Append(kept->points, kept->point) == 0 &&
                     PyList_Append(kept->values, number) == 0;
    Py_XDECREF(number);
    return fine;
}

/* (draws, warmup, thin) */
typedef struct {
    Py_ssize_t draws, warmup, thin;
} Plan;

static int load_plan(PyObject *object, Plan *plan)
{
    return PyTuple_CheckExact(object) && PyTuple_GET_SIZE(object) == 3 &&
           load_count(PyTuple_GET_ITEM(object, 0), &plan->draws) &&
           load_count(PyTuple_GET_ITEM(object, 1), &plan->warmup) &&
           load_count(PyTuple_GET_ITEM(object, 2), &plan->thin) && plan->thin > 0 &&
           plan->draws <= (PY_SSIZE_T_MAX - plan->warmup) / plan->thin;
}

static inline int is_kept(const Plan *plan, Py_ssize_t turn)
{
    return turn >= plan->warmup && (turn - plan->warmup + 1) % plan->thin == 0;
}

/* -- Metropolis --------------------------------------------------------------------------- */

/* The covariance of the proposals during the warm-up */
typedef struct {
    double scale, more; /* the number that is added to the diagonal */
    Py_ssize_t first, interval, size, history;
    double *mean, *scatter, *before, *candidate;
    PyObject *factorize; /* the function of Python */
} Learned;

static int load_learned(PyObject *object, Learned *learned)
{
    return PyTuple_CheckExact(object) && PyTuple_GET_SIZE(object) == 4 &&
           load_number(PyTuple_GET_ITEM(object, 0), &learned->scale) &&
           load_number(PyTuple_GET_ITEM(object, 1), &learned->more) &&
           load_count(PyTuple_GET_ITEM(object, 2), &learned->first) &&
           load_count(PyTuple_GET_ITEM(object, 3), &learned->interval) &&
           learned->interval > 0 && learned->first > 1;
}

/* The factor of the candidate: 1, or 0 if there is none, or -1 with an exception */
static int factor_of(const Learned *learned, double *lower)
{
    const Py_ssize_t size = learned->size;
    int fine = 1;
    for (Py_ssize_t k = 0; fine && k < size * size; k++)
        fine = moderate(learned->candidate[k]);
    enum factored status = fine ? factor(learned->candidate, size, lower) : STOPPED;
    if (status != STOPPED || PyErr_Occurred())
        return status == STOPPED ? -1 : status == FACTORED;
    PyObject *matrix = table_to_tuple(learned->candidate, size, size), *found = NULL;
    if (matrix != NULL)
        found = PyObject_CallOneArg(learned->factorize, matrix);
    Py_XDECREF(matrix);
    if (found == NULL) {
        if (!PyErr_ExceptionMatches(PyExc_ValueError))
            return -1;
        PyErr_Clear();
        return 0;
    }
    fine = load_triangle(found, size, WHOLE, 1, lower);
    Py_DECREF(found);
    if (!fine)
        PyErr_SetString(PyExc_OverflowError, "the covariance leaves the range of floats");
    return fine ? 1 : -1;
}

/* Take the state after a move into account. ``lower`` and ``*covariance`` change if a new
 * covariance is due and has a factor. 0 with an exception */
static int learn(Learned *learned, const double *x, Py_ssize_t turn, double *lower,
                 PyObject **covariance)
{
    const Py_ssize_t size = learned->size;
    double *mean = learned->mean, *scatter = learned->scatter, *before = learned->before;
    learned->history++;
    for (Py_ssize_t i = 0; i < size; i++)
        before[i] = x[i] - mean[i];
    for (Py_ssize_t i = 0; i < size; i++)
        mean[i] += before[i] / (double)learned->history;
    for (Py_ssize_t i = 0; i < size; i++)
        for (Py_ssize_t j = 0; j < size; j++)
            scatter[i * size + j] += before[i] * (x[j] - mean[j]);
    if (learned->history < learned->first || (turn + 1) % learned->interval != 0)
        return 1;
    const double freedom = (double)(learned->history - 1);
    for (Py_ssize_t i = 0; i < size; i++)
        for (Py_ssize_t j = 0; j < size; j++)
            learned->candidate[i * size + j] =
                learned->scale *
                (0.5 * (scatter[i * size + j] + scatter[j * size + i]) / freedom +
                 (i == j ? learned->more : 0.0));
    double *next = doubles(size * size);
    const int status = next == NULL ? -1 : factor_of(learned, next);
    if (status == 1) {
        memcpy(lower, next, sizeof(*lower) * (size_t)size * (size_t)size);
        Py_XSETREF(*covariance, table_to_tuple(learned->candidate, size, size));
    }
    PyMem_Free(next);
    return status >= 0 && *covariance != NULL;
}

/* (state of the generator, density, x, value, covariance, lower, adaptation or None, factorize,
 * plan) */
static PyObject *run_walk(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Twister twister;
    Plan plan;
    Learned learned = {.history = 1};
    if (names != NULL || count != 9 || !load_state(&twister, args[0]) ||
        !load_plan(args[8], &plan) || !PyCallable_Check(args[7]) ||
        (args[6] != Py_None && !load_learned(args[6], &learned)))
        return NULL;
    const Py_ssize_t n = length_of(args[2]);
    double *room = n < 1 ? NULL : doubles(6 * n + 3 * n * n), value;
    if (room == NULL)
        return NULL;
    double *x = room, *next = room + n, *z = room + 2 * n, *lower = room + 6 * n;
    learned.size = n;
    learned.mean = room + 3 * n;
    learned.before = room + 4 * n;
    learned.scatter = lower + n * n;
    learned.candidate = learned.scatter + n * n;
    learned.factorize = args[7];
    Density density = {NULL};
    Kept kept = {NULL};
    PyObject *covariance = NULL, *found = NULL;
    if (load_vector(args[2], n, x, 0) && load_number(args[3], &value) &&
        load_triangle(args[5], n, WHOLE, 1, lower) &&
        open_density(&density, args[1], args[1], n, 1) && open_kept(&kept, args[2])) {
        covariance = Py_NewRef(args[4]);
        memcpy(learned.mean, x, sizeof(*x) * (size_t)n);
        memset(learned.scatter, 0, sizeof(*x) * (size_t)n * (size_t)n);
        Py_ssize_t warm = 0, late = 0;
        int fine = 1, moved = 0;
        const Py_ssize_t turns = plan.warmup + plan.draws * plan.thin;
        for (Py_ssize_t turn = 0; fine && turn < turns; turn++) {
            double proposed;
            for (Py_ssize_t i = 0; i < n; i++)
                z[i] = gauss(&twister, 0.0, 1.0);
            for (Py_ssize_t i = 0; fine && i < n; i++) {
                fine = inner(lower + i * n, z, n, next + i);
                next[i] = x[i] + next[i];
            }
            fine = fine && value_at(&density, next, &proposed);
            if (!fine)
                break;
            const int accepted = threshold(&twister) < proposed - value;
            if (accepted) {
                double *other = x;
                x = next;
                next = other;
                value = proposed;
                moved = 1;
            }
            *(turn < plan.warmup ? &warm : &late) += accepted;
            if (turn < plan.warmup && args[6] != Py_None)
                fine = learn(&learned, x, turn, lower, &covariance);
            if (is_kept(&plan, turn))
                fine = fine && keep_state(&kept, x, n, value, &moved);
        }
        if (fine)
            found = Py_BuildValue("(OOnnO)", kept.points, kept.values, warm, late, covariance);
    }
    Py_XDECREF(covariance);
    close_kept(&kept);
    close_density(&density);
    PyMem_Free(room);
    return with_state(found, &twister);
}

/* -- Langevin ------------------------------------------------------------------------------ */

/* The logarithm of the ratio of Metropolis and Hastings; 0 with an exception. ``ratio`` is the
 * function of Python. */
static int log_ratio(PyObject *ratio, double value, double proposed, const double *x,
                     const double *y, const double *gx, const double *gy, double step,
                     Py_ssize_t size, double *terms, double *result)
{
    const double drift = 0.5 * step * step;
    double *ahead = terms, *back = terms + size, *ones = terms + 2 * size, forward, backward;
    int fine = 1;
    for (Py_ssize_t i = 0; fine && i < size; i++) {
        const double there = y[i] - x[i] - drift * gx[i], here = x[i] - y[i] - drift * gy[i];
        fine = fabs(there) < 0x1p240 && fabs(here) < 0x1p240;
        ahead[i] = square(there);
        back[i] = square(here);
        ones[i] = 1.0;
    }
    if (fine && dot_rounded_once(ahead, ones, size, &forward) &&
        dot_rounded_once(back, ones, size, &backward)) {
        *result = proposed - value + (forward - backward) / (2.0 * step * step);
        return 1;
    }
    PyObject *vectors[4] = {vector_to_tuple(x, size), vector_to_tuple(y, size),
                            vector_to_tuple(gx, size), vector_to_tuple(gy, size)};
    PyObject *found = NULL;
    if (vectors[0] != NULL && vectors[1] != NULL && vectors[2] != NULL && vectors[3] != NULL)
        found = PyObject_CallFunction(ratio, "ddOOOOd", value, proposed, vectors[0],
                                      vectors[1], vectors[2], vectors[3], step);
    for (int k = 0; k < 4; k++)
        Py_XDECREF(vectors[k]);
    if (found == NULL)
        return 0;
    *result = PyFloat_AsDouble(found);
    Py_DECREF(found);
    return !PyErr_Occurred();
}

/* (state of the generator, target, x, value, gradient, step, ratio, plan) */
static PyObject *run_langevin(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Twister twister;
    Plan plan;
    Target target = {NULL};
    double step;
    if (names != NULL || count != 8 || !load_state(&twister, args[0]) ||
        !load_number(args[5], &step) || !(step > 0x1p-240 && step < 0x1p240) ||
        !load_plan(args[7], &plan) || !PyCallable_Check(args[6]))
        return NULL;
    const Py_ssize_t n = length_of(args[2]);
    double *room = n < 1 ? NULL : doubles(7 * n), value;
    if (room == NULL)
        return NULL;
    double *x = room, *next = room + n, *slope = room + 2 * n, *other = room + 3 * n;
    double *terms = room + 4 * n;
    Density density = {NULL};
    Kept kept = {NULL};
    PyObject *found = NULL;
    if (load_vector(args[2], n, x, 0) && load_number(args[3], &value) &&
        load_vector(args[4], n, slope, 0) && open_target(&target, args[1], "proposed") &&
        open_density(&density, args[1], target.evaluate, n, n + 1) &&
        open_kept(&kept, args[2])) {
        const double drift = 0.5 * step * step;
        const Py_ssize_t turns = plan.warmup + plan.draws * plan.thin;
        Py_ssize_t warm = 0, late = 0;
        int fine = 1, moved = 0;
        for (Py_ssize_t turn = 0; fine && turn < turns; turn++) {
            double proposed, ratio;
            for (Py_ssize_t i = 0; i < n; i++)
                next[i] = x[i] + drift * slope[i] + step * gauss(&twister, 0.0, 1.0);
            const int status = slopes_at(&density, next, &proposed, other);
            fine = status >= 0;
            if (!fine)
                break;
            const double level = threshold(&twister);
            int accepted = 0;
            if (status == 1) {
                fine = log_ratio(args[6], value, proposed, x, next, slope, other, step, n,
                                 terms, &ratio);
                accepted = fine && level < ratio;
            }
            if (accepted) {
                double *a = x, *b = slope;
                x = next;
                next = a;
                slope = other;
                other = b;
                value = proposed;
                moved = 1;
            }
            *(turn < plan.warmup ? &warm : &late) += accepted;
            if (is_kept(&plan, turn))
                fine = fine && keep_state(&kept, x, n, value, &moved);
        }
        if (fine && count_calls(&target, &density))
            found = Py_BuildValue("(OOnnL)", kept.points, kept.values, warm, late,
                                  target.calls);
    }
    Py_XDECREF(target.evaluate);
    close_kept(&kept);
    close_density(&density);
    PyMem_Free(room);
    return with_state(found, &twister);
}

/* -- Slices --------------------------------------------------------------------------------- */

/* Another number for one coordinate, by stepping out and shrinking. 1, 0 with an exception, or
 * -1 if stepping out does not end */
static int slice_coordinate(Density *density, Twister *twister, double *x, Py_ssize_t k,
                            double width, Py_ssize_t steps, const Py_ssize_t *guards,
                            double *current, int *moved, Py_ssize_t *calls)
{
    const double level = *current + threshold(twister), origin = x[k];
    double left = origin - width * uniform(twister), right = left + width, value;
    Py_ssize_t to_left = guards[0], to_right = guards[0];
    if (steps >= 0) {
        to_left = (Py_ssize_t)floor((double)steps * uniform(twister));
        to_right = steps - 1 - to_left;
    }
    for (int side = 0; side < 2; side++) {
        double *end = side ? &right : &left;
        Py_ssize_t *budget = side ? &to_right : &to_left;
        while (*budget > 0) {
            x[k] = *end;
            ++*calls;
            if (!value_at(density, x, &value))
                return 0;
            if (!(value > level))
                break;
            *end = side ? *end + width : *end - width;
            --*budget;
        }
    }
    x[k] = origin;
    if (steps < 0 && (to_left == 0 || to_right == 0))
        return -1;
    for (Py_ssize_t turn = 0; turn < guards[1]; turn++) {
        x[k] = left + (right - left) * uniform(twister);
        ++*calls;
        if (!value_at(density, x, &value))
            return 0;
        if (value > level) {
            *current = value;
            *moved = 1;
            return 1;
        }
        *(x[k] < origin ? &left : &right) = x[k];
        if (!(left < right))
            break;
    }
    x[k] = origin;
    return 1;
}

/* (state of the generator, density, x, value, widths, most steps or None, guards, plan) */
static PyObject *run_slices(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Twister twister;
    Plan plan;
    Py_ssize_t steps = -1, guards[2];
    if (names != NULL || count != 8 || !load_state(&twister, args[0]) ||
        !load_plan(args[7], &plan) || length_of(args[6]) != 2 ||
        !load_count(items_of(args[6])[0], guards) ||
        !load_count(items_of(args[6])[1], guards + 1) ||
        (args[5] != Py_None && !(load_count(args[5], &steps) && steps < ((Py_ssize_t)1 << 30))))
        return NULL;
    const Py_ssize_t n = length_of(args[2]);
    double *room = n < 1 ? NULL : doubles(2 * n), value;
    if (room == NULL)
        return NULL;
    double *x = room, *width = room + n;
    Density density = {NULL};
    Kept kept = {NULL};
    PyObject *found = NULL;
    int fine = 1;
    if (load_vector(args[2], n, x, 0) && load_number(args[3], &value) &&
        load_vector(args[4], n, width, 0) &&
        open_density(&density, args[1], args[1], n, 1) && open_kept(&kept, args[2])) {
        const Py_ssize_t turns = plan.warmup + plan.draws * plan.thin;
        Py_ssize_t calls = 0;
        int moved = 0;
        for (Py_ssize_t turn = 0; fine == 1 && turn < turns; turn++) {
            for (Py_ssize_t k = 0; fine == 1 && k < n; k++)
                fine = slice_coordinate(&density, &twister, x, k, width[k], steps, guards,
                                        &value, &moved, &calls);
            if (fine == 1 && is_kept(&plan, turn))
                fine = keep_state(&kept, x, n, value, &moved);
        }
        if (fine == 1)
            found = Py_BuildValue("(OOn)", kept.points, kept.values, calls);
    }
    close_kept(&kept);
    close_density(&density);
    PyMem_Free(room);
    return fine < 0 ? REFUSED : with_state(found, &twister);
}

/* (state of the generator, density, x, value, mean, factor, product, guard, plan):
 * slices along an ellipse. ``product`` is the product of a matrix and a vector in Python. */
static PyObject *run_ellipses(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Twister twister;
    Plan plan;
    Py_ssize_t guard;
    if (names != NULL || count != 9 || !load_state(&twister, args[0]) ||
        !load_plan(args[8], &plan) || !load_count(args[7], &guard) ||
        !PyCallable_Check(args[6]))
        return NULL;
    const Py_ssize_t n = length_of(args[2]);
    double *room = n < 1 ? NULL : doubles(6 * n + n * n), current;
    if (room == NULL)
        return NULL;
    double *x = room, *next = room + n, *mean = room + 2 * n, *centred = room + 3 * n;
    double *normal = room + 4 * n, *other = room + 5 * n, *lower = room + 6 * n;
    const double turn_around = 2.0 * 3.14159265358979311600;
    Density density = {NULL};
    Kept kept = {NULL};
    PyObject *found = NULL;
    if (load_vector(args[2], n, x, 0) && load_number(args[3], &current) &&
        load_vector(args[4], n, mean, 0) && load_triangle(args[5], n, WHOLE, 1, lower) &&
        open_density(&density, args[1], args[1], n, 1) && open_kept(&kept, args[2])) {
        const Py_ssize_t turns = plan.warmup + plan.draws * plan.thin;
        Py_ssize_t calls = 0;
        int fine = 1, moved = 0;
        for (Py_ssize_t turn = 0; fine && turn < turns; turn++) {
            for (Py_ssize_t i = 0; i < n; i++)
                normal[i] = gauss(&twister, 0.0, 1.0);
            for (Py_ssize_t i = 0; fine && i < n; i++)
                fine = dot_rounded_once(lower + i * n, normal, n, other + i) &&
                       moderate(other[i]);
            if (!fine) {
                PyObject *vector = vector_to_tuple(normal, n), *product = NULL;
                if (vector != NULL)
                    product = PyObject_CallFunctionObjArgs(args[6], args[5], vector, NULL);
                fine = product != NULL && read_floats(product, n, other);
                Py_XDECREF(vector);
                Py_XDECREF(product);
                if (!fine)
                    break;
            }
            const double level = current + threshold(&twister);
            double angle = turn_around * uniform(&twister), value;
            double below_it = angle - turn_around, above_it = angle;
            for (Py_ssize_t i = 0; i < n; i++)
                centred[i] = x[i] - mean[i];
            for (Py_ssize_t k = 0; k < guard; k++) {
                const double cosine = library_cos(angle), sine = library_sin(angle);
                for (Py_ssize_t i = 0; i < n; i++)
                    next[i] = mean[i] + centred[i] * cosine + other[i] * sine;
                calls++;
                fine = value_at(&density, next, &value);
                if (!fine)
                    break;
                if (value > level) {
                    double *old = x;
                    x = next;
                    next = old;
                    current = value;
                    moved = 1;
                    break;
                }
                *(angle < 0.0 ? &below_it : &above_it) = angle;
                angle = below_it + (above_it - below_it) * uniform(&twister);
            }
            if (is_kept(&plan, turn))
                fine = fine && keep_state(&kept, x, n, current, &moved);
        }
        if (fine)
            found = Py_BuildValue("(OOn)", kept.points, kept.values, calls);
    }
    close_kept(&kept);
    close_density(&density);
    PyMem_Free(room);
    return with_state(found, &twister);
}

/* -- Hamiltonian chains --------------------------------------------------------------------- */

/* A point of the phase space. ``fine``: it has a gradient. */
typedef struct {
    double *x, *p, *slope, value;
    int fine;
} Place;

/* What is known about a part of a trajectory: its ends, the state that it proposes, the
 * logarithm of the sum of its weights or the number of its states in the slice */
typedef struct {
    Place minus, plus, chosen;
    double weight, alpha;
    long long inside, alphas, steps;
    int going, divergent;
    double *room;
} Tree;

enum algorithm { STATIC, SLICED, WEIGHTED };
#define DEEPEST 40

typedef struct {
    Density density;
    Twister twister;
    PyObject *metric; /* the object of Python, for numbers out of the ordinary */
    enum algorithm algorithm;
    Py_ssize_t size, steps, deepest;
    double jitter, largest, step; /* of the energy error; of the time */
    double joint, level;          /* at the start of a trajectory */
    const double *diagonal, *dense, *upper;
    double *velocity, *other, *span;
    Place minus, plus, current, chosen;
    Tree whole, half[DEEPEST];
} Chain;

static Place place_in(double *room, Py_ssize_t size)
{
    return (Place){.x = room, .p = room + size, .slope = room + 2 * size};
}

static void copy_place(Place *into, const Place *from, Py_ssize_t size)
{
    memcpy(into->x, from->x, 3 * sizeof(double) * (size_t)size);
    into->value = from->value;
    into->fine = from->fine;
}

static int open_tree(Tree *tree, Py_ssize_t size)
{
    if (tree->room == NULL && (tree->room = doubles(9 * size)) == NULL) {
        PyErr_NoMemory();
        return 0;
    }
    tree->minus = place_in(tree->room, size);
    tree->plus = place_in(tree->room + 3 * size, size);
    tree->chosen = place_in(tree->room + 6 * size, size);
    return 1;
}

/* A method of the metric for a vector, which returns another vector; 0 with an exception */
static int by_the_metric(const Chain *chain, const char *method, const double *from,
                         double *into)
{
    PyObject *vector = vector_to_tuple(from, chain->size), *found = NULL;
    if (vector != NULL)
        found = call_method(chain->metric, method, vector);
    const int fine = found != NULL && read_floats(found, chain->size, into);
    Py_XDECREF(vector);
    Py_XDECREF(found);
    return fine;
}

static int velocity_of(const Chain *chain, const double *momentum, double *velocity)
{
    const Py_ssize_t n = chain->size;
    int fine = 1;
    if (chain->dense == NULL) {
        for (Py_ssize_t i = 0; i < n; i++)
            velocity[i] = chain->diagonal[i] * momentum[i];
        return 1;
    }
    for (Py_ssize_t i = 0; fine && i < n; i++)
        fine = inner(chain->dense + i * n, momentum, n, velocity + i);
    return fine;
}

/* A momentum from the normal law of the metric */
static int draw_momentum(Chain *chain, double *momentum)
{
    const Py_ssize_t n = chain->size;
    double *normal = chain->velocity;
    for (Py_ssize_t i = 0; i < n; i++)
        normal[i] = gauss(&chain->twister, 0.0, 1.0);
    if (chain->upper == NULL) {
        for (Py_ssize_t i = 0; i < n; i++)
            momentum[i] = normal[i] / sqrt(chain->diagonal[i]);
        return 1;
    }
    for (Py_ssize_t i = n - 1; i >= 0; i--) {
        const double *row = chain->upper + i * n;
        double total;
        if (!dot_rounded_once(row + i + 1, momentum + i + 1, n - i - 1, &total))
            return by_the_metric(chain, "momentum", normal, momentum);
        momentum[i] = (normal[i] - total) / row[i];
        if (!moderate(momentum[i]))
            return by_the_metric(chain, "momentum", normal, momentum);
    }
    return 1;
}

/* The logarithm of the joint density, less a constant; 0 with an exception */
static int joint_of(const Chain *chain, const Place *place, double *joint)
{
    double kinetic;
    *joint = -Py_HUGE_VAL;
    if (!place->fine || !isfinite(place->value))
        return 1;
    if (!velocity_of(chain, place->p, chain->velocity) ||
        !inner(chain->velocity, place->p, chain->size, &kinetic))
        return 0;
    const double value = place->value - 0.5 * kinetic;
    if (isfinite(value))
        *joint = value;
    return 1;
}

/* One step of leapfrog; 0 with an exception */
static int leapfrog(Chain *chain, const Place *from, double step, Place *to)
{
    const Py_ssize_t n = chain->size;
    const double half = 0.5 * step;
    for (Py_ssize_t i = 0; i < n; i++)
        to->p[i] = from->p[i] + half * from->slope[i];
    if (!velocity_of(chain, to->p, chain->velocity))
        return 0;
    for (Py_ssize_t i = 0; i < n; i++)
        to->x[i] = from->x[i] + step * chain->velocity[i];
    const int status = slopes_at(&chain->density, to->x, &to->value, to->slope);
    if (status < 0)
        return 0;
    to->fine = status;
    if (!to->fine)
        to->value = -Py_HUGE_VAL;
    for (Py_ssize_t i = 0; to->fine && i < n; i++)
        to->p[i] = to->p[i] + half * to->slope[i];
    return 1;
}

/* Whether the ends of a trajectory still move apart: 1 or 0, or -1 with an exception */
static int apart(Chain *chain, const Place *minus, const Place *plus)
{
    double back, front;
    for (Py_ssize_t i = 0; i < chain->size; i++)
        chain->span[i] = plus->x[i] - minus->x[i];
    if (!velocity_of(chain, minus->p, chain->velocity) ||
        !velocity_of(chain, plus->p, chain->other) ||
        !inner(chain->span, chain->velocity, chain->size, &back))
        return -1;
    if (!(back >= 0.0))
        return 0;
    if (!inner(chain->span, chain->other, chain->size, &front))
        return -1;
    return front >= 0.0;
}

static double log_add_exp(double a, double b)
{
    if (a == -Py_HUGE_VAL)
        return b;
    if (b == -Py_HUGE_VAL)
        return a;
    const double high = a >= b ? a : b, low = a >= b ? b : a;
    return high + library_log1p(library_exp(low - high));
}

/* The tree of one step; 0 with an exception */
static int leaf(Chain *chain, const Place *from, int direction, Tree *tree)
{
    double joint;
    if (!leapfrog(chain, from, (double)direction * chain->step, &tree->minus) ||
        !joint_of(chain, &tree->minus, &joint))
        return 0;
    copy_place(&tree->plus, &tree->minus, chain->size);
    copy_place(&tree->chosen, &tree->minus, chain->size);
    const double difference = joint - chain->joint;
    const int lost = joint == -Py_HUGE_VAL;
    tree->alpha = lost ? 0.0 : difference >= 0.0 ? 1.0 : library_exp(difference);
    tree->alphas = tree->steps = 1;
    if (chain->algorithm == SLICED) {
        tree->inside = chain->level <= joint;
        tree->going = joint > chain->level - chain->largest;
        tree->divergent = !tree->going;
    } else {
        tree->weight = lost ? -Py_HUGE_VAL : difference;
        tree->divergent = lost || -difference > chain->largest;
        tree->going = !tree->divergent;
    }
    return 1;
}

/* A balanced part of a trajectory with 2^depth steps; 0 with an exception */
static int build(Chain *chain, const Place *from, int direction, Py_ssize_t depth, Tree *tree)
{
    if (depth == 0)
        return leaf(chain, from, direction, tree);
    if (!build(chain, from, direction, depth - 1, tree))
        return 0;
    if (!tree->going)
        return 1;
    Tree *half = &chain->half[depth - 1];
    if (!open_tree(half, chain->size) ||
        !build(chain, direction < 0 ? &tree->minus : &tree->plus, direction, depth - 1, half))
        return 0;
    if (direction < 0)
        copy_place(&tree->minus, &half->minus, chain->size);
    else
        copy_place(&tree->plus, &half->plus, chain->size);
    int taken;
    if (chain->algorithm == SLICED) {
        tree->inside += half->inside;
        taken = tree->inside > 0 &&
                uniform(&chain->twister) < (double)half->inside / (double)tree->inside;
    } else {
        tree->weight = log_add_exp(tree->weight, half->weight);
        taken = half->weight > -Py_HUGE_VAL &&
                uniform(&chain->twister) < library_exp(half->weight - tree->weight);
    }
    if (taken)
        copy_place(&tree->chosen, &half->chosen, chain->size);
    const int going = half->going ? apart(chain, &tree->minus, &tree->plus) : 0;
    tree->going = going == 1;
    tree->alpha += half->alpha;
    tree->alphas += half->alphas;
    tree->steps += half->steps;
    tree->divergent = tree->divergent || half->divergent;
    return going >= 0;
}

/* What one iteration has found, except for the next state */
typedef struct {
    double acceptance, energy;
    long long steps, depth;
    int divergent;
} Outcome;

/* An iteration without U-turns. ``*moved``: ``current`` is another state now. */
static int turnless(Chain *chain, Outcome *outcome, int *moved)
{
    Tree *tree = &chain->whole;
    long long inside = 1, alphas = 0;
    double weight = 0.0, alpha = 0.0;
    int going = 1, changed = 0;
    if (chain->algorithm == SLICED)
        chain->level = chain->joint + threshold(&chain->twister);
    copy_place(&chain->plus, &chain->minus, chain->size);
    *outcome = (Outcome){.energy = -chain->joint};
    while (going && outcome->depth < chain->deepest) {
        const int direction = uniform(&chain->twister) < 0.5 ? -1 : 1;
        Place *end = direction < 0 ? &chain->minus : &chain->plus;
        if (outcome->depth >= DEEPEST) {
            PyErr_NoMemory(); /* a trajectory of 2^40 steps */
            return 0;
        }
        if (!build(chain, end, direction, outcome->depth, tree))
            return 0;
        copy_place(end, direction < 0 ? &tree->minus : &tree->plus, chain->size);
        alpha += tree->alpha;
        alphas += tree->alphas;
        outcome->steps += tree->steps;
        outcome->divergent = outcome->divergent || tree->divergent;
        if (tree->going) {
            const double u = uniform(&chain->twister), change = tree->weight - weight;
            if (chain->algorithm == SLICED ? u < (double)tree->inside / (double)inside
                                           : u < library_exp(change < 0.0 ? change : 0.0)) {
                copy_place(&chain->chosen, &tree->chosen, chain->size);
                changed = 1;
            }
        }
        if (chain->algorithm == SLICED)
            inside += tree->inside;
        else
            weight = log_add_exp(weight, tree->weight);
        const int status = tree->going ? apart(chain, &chain->minus, &chain->plus) : 0;
        if (status < 0)
            return 0;
        going = status;
        outcome->depth++;
    }
    outcome->acceptance = alphas ? alpha / (double)alphas : 0.0;
    if (changed)
        copy_place(&chain->current, &chain->chosen, chain->size);
    *moved = *moved || changed;
    return 1;
}

/* An iteration with a fixed number of steps */
static int fixed(Chain *chain, double step, Outcome *outcome, int *moved)
{
    Place *point = &chain->minus, *next = &chain->plus;
    double joint = chain->joint;
    *outcome = (Outcome){.energy = -chain->joint};
    while (outcome->steps < chain->steps) {
        if (!leapfrog(chain, point, step, next) || !joint_of(chain, next, &joint))
            return 0;
        Place *old = point;
        point = next;
        next = old;
        outcome->steps++;
        if (joint == -Py_HUGE_VAL || chain->joint - joint > chain->largest) {
            outcome->divergent = 1;
            return 1;
        }
    }
    const double change = joint - chain->joint;
    outcome->acceptance = change >= 0.0 ? 1.0 : library_exp(change);
    if (threshold(&chain->twister) < change) {
        copy_place(&chain->current, point, chain->size);
        *moved = 1;
    }
    return 1;
}

static int iterate(Chain *chain, Outcome *outcome, int *moved)
{
    double step = chain->step;
    if (chain->algorithm == STATIC && chain->jitter > 0.0)
        step *= 1.0 + chain->jitter * (2.0 * uniform(&chain->twister) - 1.0);
    copy_place(&chain->minus, &chain->current, chain->size);
    if (!draw_momentum(chain, chain->minus.p) ||
        !joint_of(chain, &chain->minus, &chain->joint))
        return 0;
    return chain->algorithm == STATIC ? fixed(chain, step, outcome, moved)
                                      : turnless(chain, outcome, moved);
}

/* The numbers of _DualAveraging, in its order */
enum averaged { MU, WANTED, GAMMA, LATE, KAPPA, TURN, H_BAR, LOG_STEP, LOG_STEP_BAR, AVERAGED };

/* base ** exponent; 0 with the exception that Python raises */
static int power_of(double base, double exponent, double *value)
{
    if (python_power(base, exponent, value))
        return 1;
    PyObject *one = PyFloat_FromDouble(base), *other = PyFloat_FromDouble(exponent);
    PyObject *found = one == NULL || other == NULL ? NULL : PyNumber_Power(one, other, Py_None);
    Py_XDECREF(one);
    Py_XDECREF(other);
    if (found != NULL)
        *value = PyFloat_AsDouble(found);
    Py_XDECREF(found);
    return !PyErr_Occurred();
}

/* The step after an iteration with this rate of acceptance; 0 with an exception */
static int next_step(double *a, double acceptance, double *step)
{
    double eta;
    a[TURN] += 1.0;
    const double m = a[TURN], weight = 1.0 / (m + a[LATE]);
    a[H_BAR] = (1.0 - weight) * a[H_BAR] + weight * (a[WANTED] - acceptance);
    a[LOG_STEP] = a[MU] - sqrt(m) / a[GAMMA] * a[H_BAR];
    if (!power_of(m, -a[KAPPA], &eta))
        return 0;
    a[LOG_STEP_BAR] = eta * a[LOG_STEP] + (1.0 - eta) * a[LOG_STEP_BAR];
    if (700.0 < a[LOG_STEP])
        a[LOG_STEP] = 700.0;
    *step = library_exp(a[LOG_STEP]);
    return 1;
}

static PyObject *averaged_to_tuple(const double *a)
{
    PyObject *made = vector_to_tuple(a, AVERAGED);
    PyObject *turn = made == NULL ? NULL : PyLong_FromDouble(a[TURN]);
    if (turn == NULL)
        Py_CLEAR(made);
    else {
        Py_DECREF(PyTuple_GET_ITEM(made, TURN));
        PyTuple_SET_ITEM(made, TURN, turn);
    }
    return made;
}

static int load_averaged(PyObject *object, double *a)
{
    Py_ssize_t turn;
    if (length_of(object) != AVERAGED)
        return 0;
    for (int k = 0; k < AVERAGED; k++)
        if (k != TURN && !load_number(items_of(object)[k], a + k))
            return 0;
    if (!load_count(items_of(object)[TURN], &turn) || turn > (Py_ssize_t)1 << 50)
        return 0;
    a[TURN] = (double)turn;
    return a[GAMMA] > 0.0 && a[LATE] >= 0.0;
}

/* A new vector or matrix from an attribute of the metric, or NULL if the attribute is None or
 * something unusual */
static double *read_metric(PyObject *metric, const char *name, Py_ssize_t size, int rows,
                           int turned)
{
    PyObject *object = attribute(metric, name);
    as_expected(object != NULL);
    double *found = object == NULL || object == Py_None ? NULL
                                                        : doubles(rows ? size * size : size);
    if (found != NULL && !(rows ? load_triangle(object, size, WHOLE, 1, found)
                                : load_vector(object, size, found, 1))) {
        PyMem_Free(found);
        found = NULL;
    }
    for (Py_ssize_t i = 0; found != NULL && turned && i < size; i++)
        for (Py_ssize_t j = 0; j < i; j++) {
            found[j * size + i] = found[i * size + j];
            found[i * size + j] = 0.0;
        }
    Py_XDECREF(object);
    return found;
}

/* Whether the attributes that were not read are None, and not something unusual */
static int is_as_read(PyObject *metric, int dense)
{
    PyObject *object = attribute(metric, "dense");
    const int fine = as_expected(object != NULL) && (dense || object == Py_None);
    Py_XDECREF(object);
    return fine;
}

/* The lists that a chain leaves behind */
enum trace { RATES, ENERGIES, TAKEN, DEPTHS, LOST, TRACES };

static int keep_outcome(PyObject **trace, const Outcome *outcome)
{
    PyObject *item[TRACES] = {
        PyFloat_FromDouble(outcome->acceptance), PyFloat_FromDouble(outcome->energy),
        PyLong_FromLongLong(outcome->steps), PyLong_FromLongLong(outcome->depth),
        PyBool_FromLong(outcome->divergent)};
    int fine = 1;
    for (int k = 0; k < TRACES; k++) {
        fine = fine && item[k] != NULL && PyList_Append(trace[k], item[k]) == 0;
        Py_XDECREF(item[k]);
    }
    return fine;
}

/* (name of the algorithm, number of steps, most doublings, jitter, largest energy error) */
static int load_manner(PyObject *object, Chain *chain)
{
    static const char *const known[] = {"hmc", "slice", "multinomial"};
    if (!PyTuple_CheckExact(object) || PyTuple_GET_SIZE(object) != 5 ||
        !PyUnicode_Check(PyTuple_GET_ITEM(object, 0)))
        return 0;
    int k = 0;
    while (k < 3 &&
           PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(object, 0), known[k]) != 0)
        k++;
    chain->algorithm = (enum algorithm)k;
    return k < 3 && load_count(PyTuple_GET_ITEM(object, 1), &chain->steps) &&
           load_count(PyTuple_GET_ITEM(object, 2), &chain->deepest) && chain->steps > 0 &&
           load_number(PyTuple_GET_ITEM(object, 3), &chain->jitter) &&
           load_number(PyTuple_GET_ITEM(object, 4), &chain->largest);
}

/* What a stretch of a chain leaves behind: see _stretch in Python */
static PyObject *run_iterations(Chain *chain, Target *target, PyObject *start, Py_ssize_t count,
                                Py_ssize_t thin, double *averaged)
{
    const Py_ssize_t n = chain->size;
    PyObject *trace[TRACES] = {NULL}, *found = NULL;
    Kept kept = {NULL};
    int fine = open_kept(&kept, start), moved = 0;
    for (int k = 0; k < TRACES; k++)
        fine = (trace[k] = PyList_New(0)) != NULL && fine;
    for (Py_ssize_t turn = 0; fine && turn < count; turn++) {
        Outcome outcome;
        fine = iterate(chain, &outcome, &moved) && keep_outcome(trace, &outcome);
        if (fine && averaged != NULL)
            fine = next_step(averaged, outcome.acceptance, &chain->step);
        if (fine && (turn + 1) % thin == 0)
            fine = keep_state(&kept, chain->current.x, n, chain->current.value, &moved);
    }
    fine = fine && count_calls(target, &chain->density);
    if (fine) {
        PyObject *point = moved ? vector_to_tuple(chain->current.x, n) : Py_NewRef(kept.point);
        PyObject *slope = vector_to_tuple(chain->current.slope, n);
        PyObject *numbers = averaged == NULL ? Py_NewRef(Py_None) : averaged_to_tuple(averaged);
        if (point != NULL && slope != NULL && numbers != NULL)
            found = Py_BuildValue("(OOOOOOO(OdO)dOLL)", kept.points, kept.values,
                                  trace[RATES], trace[ENERGIES], trace[TAKEN], trace[DEPTHS],
                                  trace[LOST], point, chain->current.value, slope,
                                  chain->step, numbers, target->calls, target->slopes);
        Py_XDECREF(point);
        Py_XDECREF(slope);
        Py_XDECREF(numbers);
    }
    for (int k = 0; k < TRACES; k++)
        Py_XDECREF(trace[k]);
    close_kept(&kept);
    return found;
}

/* (state of the generator, target, metric, (x, value, gradient), step, numbers of the averaging
 * or None, manner, (count, thin)) */
static PyObject *run_hamiltonian(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Py_ssize_t turns, thin;
    double averaged[AVERAGED];
    const int adapts = count == 8 && args[5] != Py_None;
    if (names != NULL || count != 8 || length_of(args[3]) != 3 || length_of(args[7]) != 2 ||
        !load_count(items_of(args[7])[0], &turns) || !load_count(items_of(args[7])[1], &thin) ||
        thin < 1 || (adapts && !load_averaged(args[5], averaged)))
        return NULL;
    PyObject *const *start = items_of(args[3]);
    const Py_ssize_t n = length_of(start[0]);
    Chain *chain = n < 1 ? NULL : PyMem_Calloc(1, sizeof(*chain));
    if (chain == NULL)
        return NULL;
    Target target = {NULL};
    PyObject *found = NULL;
    double *room = doubles(15 * n), *diagonal = NULL, *dense = NULL, *upper = NULL;
    chain->size = n;
    chain->metric = args[2];
    if (room != NULL && load_state(&chain->twister, args[0]) && load_manner(args[6], chain) &&
        load_number(args[4], &chain->step)) {
        Place *places[4] = {&chain->minus, &chain->plus, &chain->current, &chain->chosen};
        for (int k = 0; k < 4; k++)
            *places[k] = place_in(room + 3 * k * n, n);
        memset(chain->current.p, 0, sizeof(double) * (size_t)n);
        chain->velocity = room + 12 * n;
        chain->other = room + 13 * n;
        chain->span = room + 14 * n;
        chain->current.fine = 1;
        diagonal = read_metric(args[2], "diagonal", n, 0, 0);
        dense = read_metric(args[2], "dense", n, 1, 0);
        upper = read_metric(args[2], "lower", n, 1, 1);
        chain->diagonal = diagonal;
        chain->dense = dense;
        chain->upper = upper;
        if (diagonal != NULL && (dense == NULL) == (upper == NULL) &&
            is_as_read(args[2], dense != NULL) && load_vector(start[0], n, chain->current.x, 0) &&
            load_number(start[1], &chain->current.value) &&
            PyTuple_CheckExact(start[2]) && load_vector(start[2], n, chain->current.slope, 0) &&
            open_tree(&chain->whole, n) && open_target(&target, args[1], "evaluate") &&
            open_density(&chain->density, args[1], target.evaluate, n, n + 1))
            found = run_iterations(chain, &target, start[0], turns, thin,
                                   adapts ? averaged : NULL);
    }
    const Twister twister = chain->twister;
    Py_XDECREF(target.evaluate);
    close_density(&chain->density);
    PyMem_Free(chain->whole.room);
    for (int k = 0; k < DEEPEST; k++)
        PyMem_Free(chain->half[k].room);
    PyMem_Free(diagonal);
    PyMem_Free(dense);
    PyMem_Free(upper);
    PyMem_Free(room);
    PyMem_Free(chain);
    return with_state(found, &twister);
}

/* -- Walkers --------------------------------------------------------------------------------- */

/* (state of the generator, density, states, values, scale, plan) */
static PyObject *run_walkers(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Twister twister;
    Plan plan;
    Table states;
    double scale;
    if (names != NULL || count != 6 || !load_state(&twister, args[0]) ||
        !load_number(args[4], &scale) || !(scale > 1.0) || !load_plan(args[5], &plan) ||
        !load_table(args[2], &states, 0))
        return NULL;
    const Py_ssize_t many = states.rows, n = states.columns, middle = many / 2;
    const Py_ssize_t most = many - middle;
    double *room = doubles(most * (n + 3) + many);
    Py_ssize_t *taken = PyMem_Calloc((size_t)many, sizeof(*taken));
    int *moved = PyMem_Calloc((size_t)many, sizeof(*moved));
    Kept *kept = PyMem_Calloc((size_t)many, sizeof(*kept));
    Density density = {NULL};
    PyObject *found = NULL;
    double *next = room, *z = next + most * n, *level = z + most, *value = level + most;
    double *values = value + most;
    int fine = room != NULL && taken != NULL && moved != NULL && kept != NULL && middle > 0 &&
               many < ((Py_ssize_t)1 << 30) && load_vector(args[3], many, values, 0) &&
               open_density(&density, args[1], args[1], n, 1);
    for (Py_ssize_t k = 0; fine && k < many; k++)
        fine = open_kept(kept + k, items_of(args[2])[k]);
    const Py_ssize_t turns = plan.warmup + plan.draws * plan.thin;
    for (Py_ssize_t turn = 0; fine && turn < turns; turn++) {
        for (int late = 0; fine && late < 2; late++) {
            /* One half of the walkers moves, and the partners come from the other. So all of the
             * points are known before the first density. */
            const Py_ssize_t first = late ? middle : 0, count = late ? most : middle;
            const Py_ssize_t others = many - count, other = late ? 0 : middle;
            double *moving = states.at + first * n;
            for (Py_ssize_t k = 0; k < count; k++) {
                const Py_ssize_t partner = (Py_ssize_t)below(&twister, (uint32_t)others);
                const double *there = states.at + (other + partner) * n, *here = moving + k * n;
                z[k] = square((scale - 1.0) * uniform(&twister) + 1.0) / scale;
                level[k] = threshold(&twister);
                for (Py_ssize_t i = 0; i < n; i++)
                    next[k * n + i] = there[i] + z[k] * (here[i] - there[i]);
            }
            fine = values_at(&density, next, count, value);
            for (Py_ssize_t k = 0; fine && k < count; k++) {
                const double ratio =
                    (double)(n - 1) * library_log(z[k]) + value[k] - values[first + k];
                if (level[k] < ratio) {
                    memcpy(moving + k * n, next + k * n, sizeof(*next) * (size_t)n);
                    values[first + k] = value[k];
                    moved[first + k] = 1;
                    taken[first + k] += turn >= plan.warmup;
                }
            }
        }
        for (Py_ssize_t k = 0; fine && is_kept(&plan, turn) && k < many; k++)
            fine = keep_state(kept + k, states.at + k * n, n, values[k], moved + k);
    }
    PyObject *lists[3] = {PyList_New(0), PyList_New(0), PyList_New(0)};
    fine = fine && lists[0] != NULL && lists[1] != NULL && lists[2] != NULL;
    for (Py_ssize_t k = 0; fine && k < many; k++) {
        PyObject *number = PyLong_FromSsize_t(taken[k]);
        fine = number != NULL && PyList_Append(lists[0], kept[k].points) == 0 &&
               PyList_Append(lists[1], kept[k].values) == 0 &&
               PyList_Append(lists[2], number) == 0;
        Py_XDECREF(number);
    }
    if (fine)
        found = PyTuple_Pack(3, lists[0], lists[1], lists[2]);
    for (int k = 0; k < 3; k++)
        Py_XDECREF(lists[k]);
    for (Py_ssize_t k = 0; kept != NULL && k < many; k++)
        close_kept(kept + k);
    close_density(&density);
    PyMem_Free(states.at);
    PyMem_Free(room);
    PyMem_Free(taken);
    PyMem_Free(moved);
    PyMem_Free(kept);
    return with_state(found, &twister);
}

const KernelEntry chain_kernels[] = {
    {"metropolis_walk", run_walk},   {"langevin_walk", run_langevin},
    {"slice_sweeps", run_slices},    {"ellipse_sweeps", run_ellipses},
    {"hamiltonian_stretch", run_hamiltonian}, {"stretch_moves", run_walkers},
    {NULL},
};
