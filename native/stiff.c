/* Steps of the method of Radau for stiff equations and equations with constraints, if the
 * right-hand side and its derivative are recorded: the loop around ``_Walker.tried`` of
 * uncertis.numerics.ode.stiff.
 *
 * A step is tried from a place, which has the time, the state, the slope, the derivative and the
 * length of the next step. If something happens that a record or a kernel cannot do, the numbers
 * of the place are those before this try, and Python does it. */
#include "elimination.h"
#include "replay.h"
#include "sparse.h"
#include "sums.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))

/* The largest number of rounds for the stages of a step, ``_LIMIT`` of ._radau */
#define MOST_ROUNDS 7

typedef struct {
    Py_ssize_t size;
    Paths *rates, *slopes;
    /* The entries of the derivative by rows, and those of the mass; ``mass`` is NULL if it is
     * the identity. */
    int *pointer, *column, *mass_pointer, *mass_column;
    double *mass, *thresholds;
    Py_ssize_t *order, *place; /* the unknowns in the elimination, and where they are there */
    double relative, tolerance;
    /* The coefficients of the method */
    double nodes[3], bases[3], weights[3], back[9], turn[9], real;
    Complex pair;
} Problem;

/* What a try changes, except for vectors */
typedef struct {
    double time, length, near_step, old_length, old_size;
    double factored_length, trust, rate; /* of the iteration for the stages */
    int current, refused, has_near, has_old, rounds, factored;
    long long tries, rejected, evaluations, jacobians, factorizations;
} Progress;

typedef struct {
    const Problem *of;
    Progress now;
    /* The place; the vectors behind it belong to one try. */
    double *state, *value, *entries, *near_state, *near_stages;
    double *stages, *turned, *slopes, *loads, *widths, *after, *next, *others, *error, *mixed;
    double *input, *ones, *room, *block;
    Lines lines;
    Factor real, pair;
    int ready; /* whether the factors are those of ``now.factored_length`` */
    double work;
} Walker;

/* An error with an exception; Python has to do it; it was refused, so there is another try; it was
 * made */
enum outcome { BROKEN = -1, LEFT = 0, AGAIN, MADE };

static double larger(double a, double b)
{
    return b > a ? b : a;
}

static double smaller(double a, double b)
{
    return b < a ? b : a;
}

static int all_moderate(const double *x, Py_ssize_t n)
{
    int fine = 1;
    for (Py_ssize_t i = 0; i < n; i++)
        fine &= moderate(x[i]);
    return fine;
}

/* -- The system --------------------------------------------------------------------------------- */

static enum outcome evaluated(Walker *w, Paths *paths, double time, const double *state,
                              double *into)
{
    w->input[0] = time;
    memcpy(w->input + 1, state, sizeof(double) * (size_t)w->of->size);
    const int status = replay_in_loop(paths, w->input, into);
    if (status < 0)
        return BROKEN;
    return status == 1 && all_moderate(into, paths->outputs) ? MADE : LEFT;
}

static enum outcome value_at(Walker *w, double time, const double *state, double *into)
{
    w->now.evaluations++;
    return evaluated(w, w->of->rates, time, state, into);
}

static enum outcome derivative_at(Walker *w, double time, const double *state)
{
    w->now.jacobians++;
    const enum outcome found = evaluated(w, w->of->slopes, time, state, w->others);
    if (found == MADE) {
        /* The rows of Python have no zeros, so -0.0 is none either. */
        for (Py_ssize_t k = 0; k < w->of->slopes->outputs; k++)
            w->others[k] += 0.0;
        double *swap = w->entries;
        w->entries = w->others;
        w->others = swap;
    }
    return found;
}

/* The mass times a vector, with sums as the built-in function forms them */
static void times_mass(const Problem *p, const double *x, double *into)
{
    for (Py_ssize_t i = 0; i < p->size; i++) {
        double total = 0.0, rest = 0.0;
        for (int k = p->mass_pointer[i]; k < p->mass_pointer[i + 1]; k++) {
            const double term = p->mass[k] * x[p->mass_column[k]];
            if (k == p->mass_pointer[i])
                total = 0.0 + term;
            else
                PLUS_TERM(total, rest, term);
        }
        into[i] = WITH_REST(total, rest);
    }
}

/* The allowed error of every unknown for the larger one of two states */
static void set_widths(Walker *w, const double *one, const double *two)
{
    const Problem *p = w->of;
    for (Py_ssize_t i = 0; i < p->size; i++)
        w->widths[i] = p->thresholds[i] + p->relative * larger(fabs(one[i]), fabs(two[i]));
}

/* The root of the mean square of errors in units of the allowed ones; -1 if Python has to look */
static double size_of_error(Walker *w)
{
    const Py_ssize_t n = w->of->size;
    double total;
    for (Py_ssize_t i = 0; i < n; i++) {
        w->mixed[i] = square(w->error[i] / w->widths[i]);
        if (!moderate(w->mixed[i]))
            return -1.0;
    }
    return dot_rounded_once(w->mixed, w->ones, n, &total) ? sqrt(total / (double)n) : -1.0;
}

/* -- The matrices --------------------------------------------------------------------------------- */

/* The rows of share M - J in the order of the elimination, and their factors */
static enum factored combined(Walker *w, Number share, Factor *into)
{
    const Problem *p = w->of;
    for (Py_ssize_t k = 0; k < p->size; k++) {
        const Py_ssize_t old = p->order[k];
        const int first = p->mass == NULL ? 0 : p->mass_pointer[old];
        const int end = p->mass == NULL ? 1 : p->mass_pointer[old + 1];
        Py_ssize_t low = p->size, high = -1;
        for (int m = first; m < end; m++) {
            const Py_ssize_t at = p->mass == NULL ? k : p->place[p->mass_column[m]];
            low = at < low ? at : low;
            high = at > high ? at : high;
        }
        for (int m = p->pointer[old]; m < p->pointer[old + 1]; m++)
            if (w->entries[m] != 0.0) {
                const Py_ssize_t at = p->place[p->column[m]];
                low = at < low ? at : low;
                high = at > high ? at : high;
            }
        if (high < 0)
            return NO_FACTOR;
        if (!begin_line(&w->lines, k, low, high))
            return STOPPED;
        Number *line = w->lines.row[k].at;
        for (int m = first; m < end; m++) {
            const double mass = p->mass == NULL ? 1.0 : p->mass[m];
            const Py_ssize_t at = p->mass == NULL ? k : p->place[p->mass_column[m]];
            line[at - low] = product(share, a_float(mass));
        }
        for (int m = p->pointer[old]; m < p->pointer[old + 1]; m++)
            if (w->entries[m] != 0.0) {
                Number *entry = line + p->place[p->column[m]] - low;
                *entry = difference(*entry, a_float(w->entries[m]));
            }
        for (Py_ssize_t j = 0; j <= high - low; j++)
            if (!moderate(line[j].value.re) || !moderate(line[j].value.im))
                return STOPPED;
    }
    return factor_lines(&w->lines, into, &w->work);
}

/* The factors of both matrices for ``now.factored_length``; NO_FACTOR if one is singular */
static enum factored prepare(Walker *w)
{
    const double step = w->now.factored_length;
    const enum factored found = combined(w, a_float(w->of->real / step), &w->real);
    w->ready = 1;
    return found == FACTORED ? combined(w, a_complex(divided(w->of->pair, step)), &w->pair)
                             : found;
}

/* -- One step --------------------------------------------------------------------------------- */

/* The iteration for the stages from the guess in ``w->stages``: MADE, AGAIN if it does not
 * converge */
static enum outcome iterate(Walker *w)
{
    const Problem *p = w->of;
    Progress *now = &w->now;
    const Py_ssize_t n = p->size;
    const double step = now->factored_length;
    double before = 0.0, before_rate = 0.0, total, left;
    const Round round = {.size = n, .real = &w->real, .pair = &w->pair, .share = p->real / step,
                         .pair_share = divided(p->pair, step), .back = p->back, .turn = p->turn,
                         .scale = w->widths, .order = p->order, .room = w->room};
    int calm = 0;
    if (!now->factored)
        return AGAIN;
    combine_rows(w->stages, n, p->back, 3, NULL, NULL, w->turned);
    now->rate = 1e-3;
    if (!python_power(larger(now->trust, 1e-16), 0.8, &now->trust))
        return LEFT;
    for (int k = 0; k < MOST_ROUNDS; k++) {
        now->rounds = k + 1;
        for (int j = 0; j < 3; j++) {
            for (Py_ssize_t i = 0; i < n; i++)
                w->next[i] = w->state[i] + w->stages[j * n + i];
            const enum outcome found =
                value_at(w, now->time + p->nodes[j] * step, w->next, w->slopes + j * n);
            if (found != MADE)
                return found;
        }
        for (int j = 0; p->mass != NULL && j < 3; j++)
            times_mass(p, w->turned + j * n, w->loads + j * n);
        if (!improve_stages(&round, w->slopes, p->mass == NULL ? w->turned : w->loads, w->turned,
                            w->stages, &total))
            return PyErr_Occurred() ? BROKEN : LEFT;
        const double norm = sqrt(total / (double)(3 * n));
        calm = norm <= 0.03;
        if (k > 0 && before > 0.0) {
            const double quotient = norm / before;
            now->rate = k == 1 ? quotient : sqrt(quotient * before_rate);
            before_rate = quotient;
            if (now->rate >= 0.99)
                return calm ? MADE : AGAIN;
            now->trust = now->rate / (1.0 - now->rate);
            if (!python_power(now->rate, (double)(MOST_ROUNDS - 1 - k), &left))
                return LEFT;
            if (now->trust * norm * left > p->tolerance && !calm)
                return AGAIN;
        }
        if (now->trust * norm <= p->tolerance)
            return MADE;
        before = larger(norm, 1e-300);
    }
    return calm ? MADE : AGAIN;
}

/* The difference to the formula of the order three; 0 if Python has to look */
static int estimate(Walker *w, const double *slope)
{
    const Problem *p = w->of;
    const Py_ssize_t n = p->size;
    double weights[3], *right = w->room, *solution = right + n;
    for (int j = 0; j < 3; j++)
        weights[j] = p->weights[j] / w->now.factored_length;
    combine_rows(w->stages, n, weights, 1, NULL, NULL, w->mixed);
    if (p->mass != NULL) {
        times_mass(p, w->mixed, right);
        memcpy(w->mixed, right, sizeof(double) * (size_t)n);
    }
    for (Py_ssize_t k = 0; k < n; k++) {
        right[k] = slope[p->order[k]] + w->mixed[p->order[k]];
        if (!moderate(right[k]))
            return 0;
    }
    if (!solve_floats(&w->real, right, solution))
        return 0;
    for (Py_ssize_t k = 0; k < n; k++)
        w->error[p->order[k]] = solution[k];
    return 1;
}

/* The polynomial of the last step at the nodes of the next one, counted from its state */
static void look_ahead(Walker *w, double step)
{
    const Problem *p = w->of;
    double shares[9];
    const double a = p->nodes[0], b = p->nodes[1], c = p->nodes[2];
    for (int j = 0; j < 3; j++) {
        const double x = 1.0 + step * p->nodes[j] / w->now.near_step;
        shares[3 * j] = x * (x - b) * (x - c) / p->bases[0];
        shares[3 * j + 1] = x * (x - a) * (x - c) / p->bases[1];
        shares[3 * j + 2] = x * (x - a) * (x - b) / p->bases[2];
    }
    combine_rows(w->near_stages, p->size, shares, 3, w->near_state, w->state, w->stages);
}

static enum outcome try_step(Walker *w, double target, double sign, double longest)
{
    const Problem *p = w->of;
    Progress *now = &w->now;
    const Py_ssize_t n = p->size;
    const double left = fabs(target - now->time), wanted = smaller(now->length, longest);
    double length = wanted >= left ? left : wanted > 0.5 * left ? 0.5 * left : wanted, power;
    enum outcome found;
    if (length <= larger(4e-16 * fabs(now->time), 1e-28 * left))
        return LEFT; /* The function raises an error. */
    const double step = sign * length;
    const int fresh = !now->factored || now->factored_length != step;
    if (fresh) {
        now->factored_length = step;
        now->trust = 1.0;
        now->factorizations++;
    }
    if (fresh || !w->ready) {
        const enum factored factors = prepare(w);
        if (factors == STOPPED)
            return PyErr_Occurred() ? BROKEN : LEFT;
        now->factored = factors == FACTORED;
    }
    if (now->has_near)
        look_ahead(w, step);
    else
        memset(w->stages, 0, sizeof(double) * (size_t)(3 * n));
    if (!all_moderate(w->stages, 3 * n))
        return LEFT;
    set_widths(w, w->state, w->state);
    found = iterate(w);
    if (found == AGAIN) {
        now->factored = 0;
        if (now->current) {
            now->length = 0.5 * length;
            now->refused = 1;
            now->rejected++;
        } else {
            found = derivative_at(w, now->time, w->state);
            if (found != MADE)
                return found;
            now->current = 1;
        }
        return AGAIN;
    }
    if (found != MADE)
        return found;
    for (Py_ssize_t i = 0; i < n; i++)
        w->after[i] = w->state[i] + w->stages[2 * n + i];
    set_widths(w, w->state, w->after);
    if (!estimate(w, w->value))
        return LEFT;
    double size = size_of_error(w);
    if (size >= 1.0 && (now->refused || !now->has_near)) {
        /* A second look removes the part of the error that is damped anyway. */
        for (Py_ssize_t i = 0; i < n; i++)
            w->next[i] = w->state[i] + w->error[i];
        found = value_at(w, now->time, w->next, w->slopes);
        if (found != MADE)
            return found;
        size = estimate(w, w->slopes) ? size_of_error(w) : -1.0;
    }
    if (size < 0.0 || !python_power(larger(size, 1e-10), -0.25, &power))
        return LEFT;
    double share = 0.9 * 15.0 / (14.0 + (double)now->rounds) * power;
    if (size >= 1.0) {
        now->length = length * larger(0.2, smaller(share, 0.9));
        now->refused = 1;
        now->factored = 0;
        now->rejected++;
        return AGAIN;
    }
    if (now->has_old) {
        if (!python_power(now->old_size / larger(size, 1e-10), 0.25, &power))
            return LEFT;
        share *= smaller(1.0, length / now->old_length * power);
    }
    share = larger(0.2, smaller(10.0, share));
    if (now->refused)
        share = smaller(share, 1.0);
    const double time = length == left ? target : now->time + step;
    found = value_at(w, time, w->after, w->next);
    if (found != MADE)
        return found;
    const int renewed = now->rounds > 2 && now->rate > 1e-3;
    if (renewed) {
        found = derivative_at(w, time, w->after);
        if (found != MADE)
            return found;
    } else if (0.95 <= share && share < 1.2)
        share = 1.0;
    double next_length = length * share;
    if (renewed || next_length != length)
        now->factored = 0;
    if (length < wanted)
        next_length = larger(next_length, wanted);
    now->old_length = length;
    now->old_size = larger(size, 1e-2);
    now->has_old = now->has_near = 1;
    now->near_step = step;
    now->time = time;
    now->length = next_length;
    now->current = renewed;
    now->refused = 0;
    return MADE;
}

/* -- From Python and back ------------------------------------------------------------------------ */

static int load_numbers_of(PyObject *object, int count, double *into)
{
    return length_of(object) == count && load_vector(object, count, into, 1);
}

/* (nodes, bases, weights, back, turn, real, pair) */
static int load_coefficients(PyObject *object, Problem *p)
{
    if (length_of(object) != 7)
        return 0;
    PyObject *const *items = items_of(object);
    int fine = load_numbers_of(items[0], 3, p->nodes) && load_numbers_of(items[1], 3, p->bases) &&
               load_numbers_of(items[2], 3, p->weights) && length_of(items[3]) == 3 &&
               length_of(items[4]) == 3 && load_number(items[5], &p->real) &&
               PyComplex_CheckExact(items[6]);
    for (int j = 0; fine && j < 3; j++)
        fine = load_numbers_of(items_of(items[3])[j], 3, p->back + 3 * j) &&
               load_numbers_of(items_of(items[4])[j], 3, p->turn + 3 * j);
    if (fine)
        p->pair = (Complex){PyComplex_RealAsDouble(items[6]), PyComplex_ImagAsDouble(items[6])};
    return fine;
}

/* (rates, slopes, pointers, columns, mass, order, thresholds, relative, tolerance,
 * coefficients); ``p->thresholds`` and ``p->pointer`` are the memory. 0 if it is something else */
static int load_problem(PyObject *object, Problem *p)
{
    memset(p, 0, sizeof *p);
    if (length_of(object) != 10)
        return 0;
    PyObject *const *items = items_of(object), *mass = items[4];
    const Py_ssize_t n = p->size = length_of(items[6]), entries = length_of(items[3]);
    const Py_ssize_t masses = mass == Py_None ? 0 : length_of(mass) == 3
                                                  ? length_of(items_of(mass)[1]) : -1;
    if (n < 1 || n > MOST_TERMS || entries < 1 || entries > MOST_ENTRIES || masses < 0 ||
        masses > MOST_ENTRIES || length_of(items[5]) != n)
        return 0;
    p->rates = paths_of(items[0], n + 1, n);
    p->slopes = paths_of(items[1], n + 1, entries);
    p->order = PyMem_Malloc(sizeof(Py_ssize_t) * (size_t)(2 * n));
    p->thresholds = space(n + masses, 3 * n + 2 + entries + masses, &p->pointer);
    if (p->order == NULL || p->thresholds == NULL) {
        PyErr_NoMemory();
        return 0;
    }
    int *const order = p->pointer + n + 1;
    p->place = p->order + n;
    p->column = order + n;
    p->mass_pointer = p->column + entries;
    p->mass_column = p->mass_pointer + n + 1;
    int fine = p->rates != NULL && p->slopes != NULL &&
               load_pointers(items[2], n, entries, p->pointer) &&
               load_places(items[3], entries, 0, n, p->column) &&
               load_places(items[5], n, 0, n, order) &&
               load_vector(items[6], n, p->thresholds, 1) &&
               load_number(items[7], &p->relative) && load_number(items[8], &p->tolerance) &&
               load_coefficients(items[9], p);
    if (fine && mass != Py_None) {
        PyObject *const *parts = items_of(mass);
        p->mass = p->thresholds + n;
        fine = load_pointers(parts[0], n, masses, p->mass_pointer) &&
               load_places(parts[1], masses, 0, n, p->mass_column) &&
               load_vector(parts[2], masses, p->mass, 1);
    }
    for (Py_ssize_t k = 0; k < n; k++)
        p->place[k] = -1;
    for (Py_ssize_t k = 0; fine && k < n; k++) {
        p->order[k] = order[k];
        fine = p->place[order[k]] < 0;
        p->place[order[k]] = k;
    }
    return fine;
}

static int load_rows(PyObject *object, Py_ssize_t n, double *into)
{
    int fine = length_of(object) == 3;
    for (int j = 0; fine && j < 3; j++)
        fine = load_vector(items_of(object)[j], n, into + j * n, 1);
    return fine;
}

/* The place (time, state, value, entries, length, current, refused, near, old) and the state of the
 * iteration (length, trust, rate, rounds, factored) */
static int load_place(Walker *w, PyObject *place, PyObject *iteration)
{
    const Py_ssize_t n = w->of->size, entries = w->of->slopes->outputs;
    Progress *now = &w->now;
    PyObject *state, *value, *given, *near, *old;
    if (!PyArg_ParseTuple(place, "dOOOdppOO", &now->time, &state, &value, &given, &now->length,
                          &now->current, &now->refused, &near, &old) ||
        !PyArg_ParseTuple(iteration, "dddip", &now->factored_length, &now->trust, &now->rate,
                          &now->rounds, &now->factored))
        return 0;
    now->has_near = near != Py_None;
    now->has_old = old != Py_None;
    if (length_of(state) != n || length_of(value) != n || length_of(given) != entries ||
        !load_vector(state, n, w->state, 1) || !load_vector(value, n, w->value, 1) ||
        !load_vector(given, entries, w->entries, 1))
        return 0;
    if (now->has_old &&
        !(length_of(old) == 2 && load_number(items_of(old)[0], &now->old_length) &&
          load_number(items_of(old)[1], &now->old_size)))
        return 0;
    return !now->has_near ||
           (length_of(near) == 3 && load_number(items_of(near)[0], &now->near_step) &&
            length_of(items_of(near)[1]) == n &&
            load_vector(items_of(near)[1], n, w->near_state, 1) &&
            load_rows(items_of(near)[2], n, w->near_stages));
}

static int open_walker(Walker *w, const Problem *p)
{
    const Py_ssize_t n = p->size, entries = p->slopes->outputs;
    memset(w, 0, sizeof *w);
    w->of = p;
    w->block = doubles(33 * n + 2 * entries + 1);
    if (w->block == NULL ||
        !(open_lines(&w->lines, n) & open_factor(&w->real, n, 2 * n, 2 * n) &
          open_factor(&w->pair, n, 2 * n, 2 * n)))
        return 0;
    double **const one[] = {&w->state, &w->value, &w->near_state, &w->widths, &w->after,
                            &w->next, &w->error, &w->mixed, &w->ones};
    double **const three[] = {&w->near_stages, &w->stages, &w->turned, &w->slopes, &w->loads};
    double *at = w->block;
    for (int k = 0; k < 9; k++, at += n)
        *one[k] = at;
    for (int k = 0; k < 5; k++, at += 3 * n)
        *three[k] = at;
    w->room = at; /* for improve_stages */
    w->entries = at + 6 * n;
    w->others = w->entries + entries;
    w->input = w->others + entries;
    for (Py_ssize_t i = 0; i < n; i++)
        w->ones[i] = 1.0;
    return 1;
}

static void close_walker(Walker *w)
{
    close_lines(&w->lines);
    close_factor(&w->real);
    close_factor(&w->pair);
    PyMem_Free(w->block);
}

/* Add the step that was made to the list, and go to its end. ``*state`` is the state at its begin
 * as a tuple and becomes that at its end. 0 with an exception */
static int keep(Walker *w, double time, PyObject *pieces, PyObject **state)
{
    const Py_ssize_t n = w->of->size;
    PyObject *stages = table_to_tuple(w->stages, 3, n), *after = vector_to_tuple(w->after, n);
    PyObject *piece = stages == NULL || after == NULL
                          ? NULL
                          : Py_BuildValue("(ddOO)", time, w->now.near_step, *state, stages);
    const int fine = piece != NULL && PyList_Append(pieces, piece) == 0;
    Py_XDECREF(piece);
    Py_XDECREF(stages);
    if (!fine) {
        Py_XDECREF(after);
        return 0;
    }
    Py_SETREF(*state, after);
    double **const pairs[][2] = {{&w->near_state, &w->state}, {&w->state, &w->after},
                                 {&w->value, &w->next}, {&w->near_stages, &w->stages}};
    for (int k = 0; k < 4; k++) {
        double *swap = *pairs[k][0];
        *pairs[k][0] = *pairs[k][1];
        *pairs[k][1] = swap;
    }
    return 1;
}

/* What the function returns: the steps, the place, the state of the iteration and the counts;
 * ``look`` says that the constraints need a look */
static PyObject *told(const Walker *w, PyObject *pieces, PyObject *state, int look)
{
    const Progress *now = &w->now;
    PyObject *value = vector_to_list(w->value, w->of->size);
    PyObject *entries = vector_to_tuple(w->entries, w->of->slopes->outputs);
    PyObject *old = now->has_old ? Py_BuildValue("(dd)", now->old_length, now->old_size)
                                 : Py_NewRef(Py_None);
    PyObject *made = NULL;
    if (value != NULL && entries != NULL && old != NULL)
        made = Py_BuildValue("(O(dOOOdOOO)(dddiO)(LLLLLi))", pieces, now->time, state, value,
                             entries, now->length, now->current ? Py_True : Py_False,
                             now->refused ? Py_True : Py_False, old, now->factored_length,
                             now->trust, now->rate, now->rounds,
                             now->factored ? Py_True : Py_False, now->tries, now->rejected,
                             now->evaluations, now->jacobians, now->factorizations, look);
    Py_XDECREF(value);
    Py_XDECREF(entries);
    Py_XDECREF(old);
    return made;
}

/* The tries from a place until ``target``, until ``tries`` were made or ``most`` steps, or until
 * something that Python has to do; with ``pause`` also until the derivative is a new one. None if
 * there is no try. */
static PyObject *stiff_steps(PyObject *module, PyObject *args)
{
    PyObject *problem, *place, *iteration;
    double target, sign, longest;
    long long tries, most;
    int pause;
    Problem p;
    Walker w;
    (void)module;
    if (!PyArg_ParseTuple(args, "OO!O!dddLLp", &problem, &PyTuple_Type, &place, &PyTuple_Type,
                          &iteration, &target, &sign, &longest, &tries, &most, &pause))
        return NULL;
    if (kernel_mode() == OFF)
        Py_RETURN_NONE;
    PyObject *result = NULL, *pieces = PyList_New(0), *state = NULL;
    int fine = load_problem(problem, &p), broken = pieces == NULL, look = 0;
    memset(&w, 0, sizeof w);
    fine = fine && !broken && open_walker(&w, &p) && load_place(&w, place, iteration);
    if (fine) {
        const double each = 12.0 * operations_of(p.rates) + 60.0 * (double)p.size;
        state = Py_NewRef(PyTuple_GET_ITEM(place, 1));
        while (!look && w.now.tries < tries && PyList_GET_SIZE(pieces) < most &&
               w.now.time != target) {
            const Progress saved = w.now;
            const long long derivatives = w.now.jacobians;
            const enum outcome found =
                go_on(&w.work, each) ? try_step(&w, target, sign, longest) : BROKEN;
            if (found == BROKEN || found == LEFT) {
                broken = found == BROKEN;
                w.now = saved;
                break;
            }
            w.now.tries++;
            if (found == MADE && !keep(&w, saved.time, pieces, &state)) {
                broken = 1;
                break;
            }
            look = found == MADE && pause && w.now.jacobians != derivatives;
        }
        COUNT_UP(answered[STIFF], w.now.tries > 0);
        COUNT_UP(passed_on[STIFF], w.now.tries == 0);
        if (!broken && w.now.tries > 0)
            result = told(&w, pieces, state, look);
    }
    close_walker(&w);
    PyMem_Free(p.order);
    PyMem_Free(p.thresholds);
    Py_XDECREF(pieces);
    Py_XDECREF(state);
    if (result == NULL && !PyErr_Occurred())
        Py_RETURN_NONE;
    return result;
}

static PyMethodDef stiff_functions[] = {
    {"stiff_steps", stiff_steps, METH_VARARGS,
     "stiff_steps(problem, place, iteration, target, sign, longest, tries, most, pause)\n--\n\n"
     "Return the steps of a stiff system that records can make, or None."},
    {NULL},
};

int add_stiff(PyObject *module)
{
    return PyModule_AddFunctions(module, stiff_functions);
}
