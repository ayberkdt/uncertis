/* Taylor integration of differential equations: the loop over the steps.
 *
 * The step size, the sums and their order are those of ``TaylorFlow.steps`` in
 * uncertis.numerics.ode.taylor_series, so a solution has the bits of the loop in Python.
 * Solutions from several starts run side by side in the lanes of the vector registers. Each
 * lane has its own time and its own steps; when a solution is finished, the next start takes
 * its place. Where Python has to look at something (a singular solution, a number that is
 * not finite, a function that fails), it gets None and integrates this start itself. */
#include "programs.h"
#include "exact.h"

#include <stdint.h>

#define LANES_AT_ONCE 4

#define Real double
#define Truth int
#define CHOOSE(t, a, b) ((t) ? (a) : (b))
#define NAME(name) name##_alone
#include "recurrence.h"
#undef Real
#undef Truth
#undef CHOOSE
#undef NAME

#if defined(__GNUC__)
/* The type may lie at any multiple of eight bytes. */
typedef double Several __attribute__((vector_size(8 * LANES_AT_ONCE), aligned(8)));
typedef long long Marks __attribute__((vector_size(8 * LANES_AT_ONCE), aligned(8)));
#define Real Several
#define Truth Marks
#define CHOOSE(t, a, b) ((Several)(((Marks)(a) & (t)) | ((Marks)(b) & ~(t))))
#define NAME(name) name##_together
#include "recurrence.h"
#undef Real
#undef Truth
#undef CHOOSE
#undef NAME

FOR_THIS_PROCESSOR static void grow_in_lanes(const Series *series, double *s,
                                             Py_ssize_t order, long long *lost)
{
    Marks marks = {0};
    grow_together(series, (Several *)s, order, &marks);
    memcpy(lost, &marks, sizeof marks);
}
#endif

/* What all solutions have in common */
typedef struct {
    const Series *series;
    Py_ssize_t order, wide, states, group, inputs, most;
    double start, span, sign, tolerance;
    /* The parameters and their tangents: ``extra`` numbers for all solutions, or for each. */
    double *others;
    Py_ssize_t parameters, extra;
    int each_its_own;
} Problem;

/* One solution under way */
typedef struct {
    Py_ssize_t index; /* number of the start, or -1 for nothing to do */
    Py_ssize_t steps;
    double elapsed, late, left, time, length;
    double *values, *carry, *peaks;
} Lane;

/* The step at which the last two terms of ``count`` series are small enough: the function
 * ``proposed_step``. The coefficient k of quantity j is c[(place[j] * wide + k) * lanes].
 * -1 if Python has to look. */
static double proposed(const Problem *p, const double *c, Py_ssize_t lanes, const int *place,
                       Py_ssize_t count, const double *peaks)
{
    const Py_ssize_t order = p->order;
    const Py_ssize_t powers[2] = {order - 1, order};
    double size = 0.0, step = HUGE_VAL, power[2] = {0.0, 0.0}, of = -1.0;
#define COEFFICIENT(j, k) c[(place[j] * p->wide + (k)) * lanes]
    for (Py_ssize_t j = 0; j < count; j++) {
        const double first = fabs(COEFFICIENT(j, 0));
        if (!(first <= DBL_MAX))
            return -1.0;
        size = first > size ? first : size;
    }
    if (size == 0.0)
        for (Py_ssize_t j = 0; j < count; j++)
            for (Py_ssize_t k = 0; k <= order; k++) {
                const double one = fabs(COEFFICIENT(j, k));
                if (!(one <= DBL_MAX))
                    return -1.0;
                size = one > size ? one : size;
            }
    for (int m = 0; m < 2; m++) {
        double top = 0.0, root;
        for (Py_ssize_t j = 0; j < count; j++) {
            const double last = fabs(COEFFICIENT(j, powers[m]));
            if (!(last <= DBL_MAX))
                return -1.0;
            top = last > top ? last : top;
        }
        if (top > 0.0) {
            const double ratio = size / top * p->tolerance;
            if (ratio == 0.0 || !python_power(ratio, 1.0 / (double)powers[m], &root))
                return -1.0;
            step = root < step ? root : step;
        }
    }
    if (step == HUGE_VAL)
        return step;
    for (Py_ssize_t j = 0; j < count; j++)
        for (int m = 0; m < 2; m++) {
            const double last = fabs(COEFFICIENT(j, powers[m]));
            if (of != step) {
                if (!python_power(step, (double)powers[0], power) ||
                    !python_power(step, (double)powers[1], power + 1))
                    return -1.0;
                of = step;
            }
            if (last * power[m] <= p->tolerance * peaks[j])
                continue;
            /* A quantity that begins at zero is measured by its first terms. */
            double allowed = 0.0;
            for (Py_ssize_t i = 0; i < 3 && i < powers[m]; i++) {
                const double v = i == 0 ? peaks[j] : COEFFICIENT(j, i);
                double root;
                if (!python_power(fabs(v) / last * p->tolerance, 1.0 / (double)(powers[m] - i),
                                  &root))
                    return -1.0;
                allowed = root > allowed ? root : allowed;
            }
            if (allowed > 0.0)
                step = allowed < step ? allowed : step;
        }
#undef COEFFICIENT
    return step;
}

/* The polynomial with the coefficients from ``from`` on, by the scheme of Horner */
static double horner(const Problem *p, const double *c, Py_ssize_t lanes, Py_ssize_t from,
                     double at)
{
    double total = 0.0;
    for (Py_ssize_t k = p->order; k >= from; k--)
        total = total * at + c[k * lanes];
    return total;
}

static void begin(const Problem *p, Lane *lane, Py_ssize_t index)
{
    lane->index = index;
    lane->steps = 0;
    lane->elapsed = lane->late = 0.0;
    for (Py_ssize_t j = 0; j < p->states; j++) {
        lane->carry[j] = 0.0;
        lane->peaks[j] = fabs(lane->values[j]);
    }
}

/* The coefficients of order zero at the present point of a lane; 0 if Python has to look */
static int prepare_lane(const Problem *p, Lane *lane, double *c, Py_ssize_t lanes)
{
    const Series *series = p->series;
    const Py_ssize_t stride = p->wide * lanes, n = p->group, m = p->parameters;
    const double *others = p->others + (p->each_its_own ? lane->index * p->extra : 0);
    lane->left = p->span - lane->elapsed + lane->late;
    if (lane->steps >= p->most || !(lane->left > 0.0))
        return 0;
    lane->time = p->start + p->sign * (lane->elapsed - lane->late);
    for (Py_ssize_t j = 0; j < series->places; j++)
        c[j * stride] = series->numbers[j];
    for (Py_ssize_t k = 0; k < series->inputs; k++) {
        if (series->input[k] < 0)
            continue;
        /* time, states, parameters, tangents of the states, tangents of the parameters */
        const double value = k == 0           ? lane->time
                             : k <= n         ? lane->values[k - 1]
                             : k <= n + m     ? others[k - n - 1]
                             : k <= p->states + m ? lane->values[k - m - 1]
                                                  : others[k - p->states - 1];
        c[series->input[k] * stride] = value;
    }
    return begin_series(series, c, stride);
}

/* Take the step whose coefficients are known. 1 if it was the last one: ``values`` are the
 * final values then. 0 if there are more steps, -1 if Python has to look. */
static int finish_step(const Problem *p, Lane *lane, const double *c, Py_ssize_t lanes)
{
    const int *place = p->series->state;
    const Py_ssize_t n = p->group, stride = p->wide * lanes;
    double length = proposed(p, c, lanes, place, n, lane->peaks);
    if (length >= 0.0 && p->states > n) {
        const double other = proposed(p, c, lanes, place + n, p->states - n, lane->peaks + n);
        length = other < length ? other : length;
    }
    if (!(length > 0.0))
        return -1;
    const double left = lane->left;
    if (length >= left)
        length = left;
    else if (length > 0.5 * left)
        length = 0.5 * left;
    else if (lane->elapsed + length == lane->elapsed)
        return -1;
    const double h = p->sign * length;
    int fine = 1;
    lane->length = length;
    lane->steps++;
    if (length == left) {
        for (Py_ssize_t j = 0; j < p->states; j++) {
            lane->values[j] = horner(p, c + place[j] * stride, lanes, 0, h);
            fine = fine && fabs(lane->values[j]) <= DBL_MAX;
        }
        return fine ? 1 : -1;
    }
    for (Py_ssize_t j = 0; j < p->states; j++) {
        const double value = lane->values[j];
        const double gain = horner(p, c + place[j] * stride, lanes, 1, h) * h - lane->carry[j];
        const double total = value + gain;
        lane->carry[j] = (total - value) - gain;
        lane->values[j] = total;
        lane->peaks[j] = fabs(total) > lane->peaks[j] ? fabs(total) : lane->peaks[j];
        fine = fine && fabs(total) <= DBL_MAX;
    }
    const double gain = length - lane->late, total = lane->elapsed + gain;
    lane->late = (total - lane->elapsed) - gain;
    lane->elapsed = total;
    return fine ? 0 : -1;
}

/* The number of operations of one step */
static double work_of(const Problem *p)
{
    const double order = (double)p->order;
    return (double)(p->series->steps + 2 * p->states) * 2.0 * order * order + 100.0;
}

/* Keep what describes the problem. ``others`` holds a row of numbers for all solutions, or
 * ``count`` rows. 0 if this problem is not for the kernel, -1 with an exception. The numbers
 * have to be freed. */
static int read_problem(Problem *p, const Series *series, PyObject *others, Py_ssize_t count,
                        double start, double duration, Py_ssize_t group,
                        Py_ssize_t parameters, Py_ssize_t order, double tolerance,
                        Py_ssize_t most)
{
    const Py_ssize_t rows = length_of(others), extra = series->inputs - 1 - series->states;
    p->series = series;
    p->order = order;
    p->wide = order + 1;
    p->states = series->states;
    p->group = group;
    p->parameters = parameters;
    p->most = most;
    p->start = start;
    p->span = fabs(duration);
    p->sign = duration < 0.0 ? -1.0 : 1.0;
    p->tolerance = tolerance;
    p->extra = extra;
    p->each_its_own = rows > 1;
    p->others = NULL;
    if (order < 2 || order > 1000 || extra < 0 || (rows != 1 && rows != count) || group < 1 ||
        group > series->states || parameters < 0 || parameters > extra || !(p->span > 0.0) ||
        !(p->span <= DBL_MAX))
        return 0;
    if ((p->others = doubles(rows * extra)) == NULL)
        return -1;
    int fine = 1;
    for (Py_ssize_t k = 0; fine && k < rows; k++)
        fine = load_vector(items_of(others)[k], extra, p->others + k * extra, 0);
    return fine;
}

/* Room for the coefficients and the state of some lanes, which start on a line of the cache */
static double *room_for(const Problem *p, Lane *lane, Py_ssize_t lanes, double **coefficients)
{
    const Py_ssize_t n = p->states, own = p->series->places * p->wide * lanes;
    double *room = doubles(own + 3 * n * lanes + 8);
    if (room == NULL)
        return NULL;
    double *line = room;
    while ((uintptr_t)line % 64)
        line++;
    *coefficients = line;
    line += own;
    for (Py_ssize_t l = 0; l < lanes; l++) {
        lane[l].index = -1;
        lane[l].values = line + 3 * n * l;
        lane[l].carry = lane[l].values + n;
        lane[l].peaks = lane[l].carry + n;
    }
    return room;
}

/* flow(values, others, start, duration, group, parameters, order, tolerance, most, dense):
 * the times of the steps, the coefficients of the states in every step if they are wanted,
 * and the final values; None if Python has to integrate. */
static PyObject *solution(PyObject *given, PyObject *args)
{
    const Series *self = (const Series *)given;
    PyObject *values, *others, *result = NULL, *times = NULL, *pieces = NULL;
    double start, duration, tolerance, work = 0.0, *c;
    Py_ssize_t group, parameters, order, most;
    int dense, status;
    Problem p;
    Lane lane;
    if (!PyArg_ParseTuple(args, "OOddnnndnp", &values, &others, &start, &duration, &group,
                          &parameters, &order, &tolerance, &most, &dense))
        return NULL;
    if (kernel_mode() == OFF || length_of(values) != self->states)
        Py_RETURN_NONE;
    status = read_problem(&p, self, others, 1, start, duration, group, parameters, order,
                          tolerance, most);
    if (status <= 0) {
        PyMem_Free(p.others);
        return status ? NULL : Py_NewRef(Py_None);
    }
    double *room = room_for(&p, &lane, 1, &c);
    times = PyList_New(0);
    pieces = PyList_New(0);
    if (room == NULL || times == NULL || pieces == NULL)
        status = -1;
    else {
        PyObject *first = PyFloat_FromDouble(start);
        status = first == NULL || PyList_Append(times, first) < 0 ? -1 : 1;
        Py_XDECREF(first);
    }
    if (status == 1)
        status = load_vector(values, p.states, lane.values, 0);
    if (status == 1)
        begin(&p, &lane, 0);
    const double each = work_of(&p);
    int last = 0;
    while (status == 1 && !last) {
        int lost = 0;
        if (!go_on(&work, each)) {
            status = -1;
            break;
        }
        if (!prepare_lane(&p, &lane, c, 1)) {
            status = PyErr_Occurred() ? -1 : 0;
            break;
        }
        grow_alone(self, c, order, &lost);
        const int found = lost ? -1 : finish_step(&p, &lane, c, 1);
        if (found < 0) {
            status = 0;
            break;
        }
        last = found;
        PyObject *time = PyFloat_FromDouble(last ? start + duration
                                                 : lane.time + p.sign * lane.length);
        status = time == NULL || PyList_Append(times, time) < 0 ? -1 : 1;
        Py_XDECREF(time);
        if (status == 1 && dense) {
            PyObject *piece = PyTuple_New(group);
            for (Py_ssize_t j = 0; piece != NULL && j < group; j++) {
                PyObject *line = vector_to_tuple(c + self->state[j] * p.wide, p.wide);
                if (line == NULL)
                    Py_CLEAR(piece);
                else
                    PyTuple_SET_ITEM(piece, j, line);
            }
            status = piece == NULL || PyList_Append(pieces, piece) < 0 ? -1 : 1;
            Py_XDECREF(piece);
        }
    }
    if (status == 1) {
        PyObject *final = vector_to_tuple(lane.values, p.states);
        if (final != NULL)
            result = PyTuple_Pack(3, times, pieces, final);
        Py_XDECREF(final);
        COUNT_UP(answered[FLOW], 1);
    } else if (status == 0) {
        result = Py_NewRef(Py_None);
        COUNT_UP(passed_on[FLOW], 1);
    }
    Py_XDECREF(times);
    Py_XDECREF(pieces);
    PyMem_Free(room);
    PyMem_Free(p.others);
    return result;
}

/* All solutions. ``values`` holds the starts, one after the other, and then the final
 * values; done[k] is 1 if there are some. It neither uses nor changes Python objects unless
 * the program calls Python functions. */
static void run_lanes(const Problem *p, double *values, Py_ssize_t count, char *done,
                      Lane *lane, Py_ssize_t lanes, double *c, double *work, double limit,
                      Py_ssize_t *next)
{
    const double each = work_of(p) * (double)lanes;
    const Py_ssize_t n = p->states;
    const int calls = PyTuple_GET_SIZE(p->series->called) > 0;
    for (;;) {
        int busy = 0;
        for (Py_ssize_t l = 0; l < lanes; l++) {
            for (;;) {
                if (lane[l].index < 0) {
                    if (*next >= count)
                        break;
                    memcpy(lane[l].values, values + *next * n, sizeof(double) * (size_t)n);
                    begin(p, lane + l, (*next)++);
                }
                if (prepare_lane(p, lane + l, c + l, lanes))
                    break;
                lane[l].index = -1; /* Python has to integrate this one. */
                if (calls && PyErr_Occurred())
                    return;
            }
            busy += lane[l].index >= 0;
        }
        if (busy == 0)
            return;
        /* A lane without work repeats the numbers of another one. */
        if (busy < lanes) {
            Py_ssize_t model = 0;
            while (lane[model].index < 0)
                model++;
            for (Py_ssize_t l = 0; l < lanes; l++)
                if (lane[l].index < 0)
                    for (Py_ssize_t j = 0; j < p->series->places; j++)
                        c[j * p->wide * lanes + l] = c[j * p->wide * lanes + model];
        }
        long long lost[LANES_AT_ONCE] = {0};
#if defined(__GNUC__)
        if (lanes == LANES_AT_ONCE)
            grow_in_lanes(p->series, c, p->order, lost);
        else
#endif
        {
            int alone = 0;
            grow_alone(p->series, c, p->order, &alone);
            lost[0] = alone;
        }
        for (Py_ssize_t l = 0; l < lanes; l++) {
            if (lane[l].index < 0)
                continue;
            const int found = lost[l] ? -1 : finish_step(p, lane + l, c + l, lanes);
            if (found == 1) {
                memcpy(values + lane[l].index * n, lane[l].values, sizeof(double) * (size_t)n);
                done[lane[l].index] = 1;
            }
            if (found)
                lane[l].index = -1;
        }
        *work += each;
        if (*work >= limit)
            return;
    }
}

/* flows(starts, others, start, duration, group, parameters, order, tolerance, most): the
 * final values from every start, or None in its place if Python has to integrate it */
static PyObject *solutions(PyObject *given, PyObject *args)
{
    const Series *self = (const Series *)given;
    PyObject *starts, *others, *result = NULL;
    double start, duration, tolerance, work = 0.0, *c = NULL;
    Py_ssize_t group, parameters, order, most, next = 0;
    Problem p;
    Lane lane[LANES_AT_ONCE];
    if (!PyArg_ParseTuple(args, "OOddnnndn", &starts, &others, &start, &duration, &group,
                          &parameters, &order, &tolerance, &most))
        return NULL;
    const Py_ssize_t count = length_of(starts), n = self->states;
    if (kernel_mode() == OFF || count < 0)
        Py_RETURN_NONE;
    int status = read_problem(&p, self, others, count, start, duration, group, parameters,
                              order, tolerance, most);
    if (status <= 0) {
        PyMem_Free(p.others);
        return status ? NULL : Py_NewRef(Py_None);
    }
#if defined(__GNUC__)
    const Py_ssize_t lanes = count > 1 ? LANES_AT_ONCE : 1;
#else
    const Py_ssize_t lanes = 1;
#endif
    double *room = room_for(&p, lane, lanes, &c), *values = doubles(count * n);
    char *done = PyMem_Calloc((size_t)count + 1, 1);
    if (room == NULL || values == NULL || done == NULL) {
        if (!PyErr_Occurred())
            PyErr_NoMemory();
        status = -1;
    }
    for (Py_ssize_t k = 0; status == 1 && k < count; k++)
        status = load_vector(items_of(starts)[k], n, values + k * n, 0);
    const int calls = PyTuple_GET_SIZE(self->called) > 0;
    while (status == 1) {
        const double limit = between_looks;
        if (calls)
            run_lanes(&p, values, count, done, lane, lanes, c, &work, limit, &next);
        else {
            Py_BEGIN_ALLOW_THREADS;
            run_lanes(&p, values, count, done, lane, lanes, c, &work, limit, &next);
            Py_END_ALLOW_THREADS;
        }
        if (PyErr_Occurred())
            status = -1;
        else if (work < limit)
            break;
        else if (!look(&work))
            status = -1;
    }
    if (status == 0)
        result = Py_NewRef(Py_None);
    else if (status == 1 && (result = PyTuple_New(count)) != NULL)
        for (Py_ssize_t k = 0; result != NULL && k < count; k++) {
            if (done[k])
                COUNT_UP(answered[FLOW], 1);
            else
                COUNT_UP(passed_on[FLOW], 1);
            PyObject *final =
                done[k] ? vector_to_tuple(values + k * n, n) : Py_NewRef(Py_None);
            if (final == NULL)
                Py_CLEAR(result);
            else
                PyTuple_SET_ITEM(result, k, final);
        }
    PyMem_Free(room);
    PyMem_Free(values);
    PyMem_Free(done);
    PyMem_Free(p.others);
    return result;
}

PyObject *flow_of(PyObject *self, PyObject *args)
{
    PyObject *own = own_copy(args, 3), *result = own == NULL ? NULL : solution(self, own);
    Py_XDECREF(own);
    return result;
}

PyObject *flows_of(PyObject *self, PyObject *args)
{
    PyObject *own = own_copy(args, 3), *result = own == NULL ? NULL : solutions(self, own);
    Py_XDECREF(own);
    return result;
}
