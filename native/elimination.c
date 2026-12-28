/* The linear systems of implicit integrators: elimination with row exchanges for matrices with
 * a narrow profile, as uncertis.numerics.ode._elimination does it, and one round of the
 * iteration for the stages of a step (uncertis.numerics.ode._radau).
 *
 * The matrices have floats and complex numbers side by side. Python treats them in different
 * ways, so every entry remembers which of both it is. */
#include "complexes.h"
#include "sums.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))

typedef struct {
    Complex value;
    int is_float;
} Number;

static inline Number a_float(double x)
{
    return (Number){{x, 0.0}, 1};
}

static inline Number a_complex(Complex z)
{
    return (Number){z, 0};
}

static inline Number product(Number a, Number b)
{
    if (a.is_float && b.is_float)
        return a_float(a.value.re * b.value.re);
    if (a.is_float)
        return a_complex(scaled(a.value.re, b.value));
    return a_complex(b.is_float ? times_float(a.value, b.value.re) : times(a.value, b.value));
}

static inline Number difference(Number a, Number b)
{
    if (a.is_float && b.is_float)
        return a_float(a.value.re - b.value.re);
    if (a.is_float)
        return a_complex(float_minus(a.value.re, b.value));
    /* A float has no imaginary part, or 0.0; both change nothing. */
    return a_complex(b.is_float ? (Complex){a.value.re - b.value.re, a.value.im}
                                : minus(a.value, b.value));
}

/* a / b for a number b that is not zero */
static inline Number quotient(Number a, Number b)
{
    if (b.is_float)
        return a.is_float ? a_float(a.value.re / b.value.re)
                          : a_complex(divided(a.value, b.value.re));
    if (a.is_float)
        return a_complex(float_over(a.value.re, b.value));
    const Py_complex z = _Py_c_quot((Py_complex){a.value.re, a.value.im},
                                    (Py_complex){b.value.re, b.value.im});
    return a_complex((Complex){z.real, z.imag});
}

static int load(PyObject *object, Number *into)
{
    if (PyFloat_CheckExact(object))
        *into = a_float(PyFloat_AS_DOUBLE(object));
    else if (PyComplex_CheckExact(object))
        *into = a_complex((Complex){PyComplex_RealAsDouble(object),
                                    PyComplex_ImagAsDouble(object)});
    else
        return 0;
    return moderate(into->value.re) && moderate(into->value.im);
}

static PyObject *number_object(Number a)
{
    return a.is_float ? PyFloat_FromDouble(a.value.re)
                      : PyComplex_FromDoubles(a.value.re, a.value.im);
}

static double size_of(Number a)
{
    return a.is_float ? fabs(a.value.re) : _Py_c_abs((Py_complex){a.value.re, a.value.im});
}

/* An index below n, or -1 */
static inline Py_ssize_t index_of(PyObject *object, Py_ssize_t n)
{
    const Py_ssize_t index = PyLong_CheckExact(object) ? PyLong_AsSsize_t(object) : -1;
    if (index == -1)
        PyErr_Clear();
    return index >= 0 && index < n ? index : -1;
}

/* -- Factors ---------------------------------------------------------------------------- */

typedef struct {
    Number *room, *at; /* the entries from the first column that is left */
    Py_ssize_t count, space;
    double scale;
} Row;

/* Let a row have ``count`` entries; the new ones are 0.0. */
static int widen(Row *row, Py_ssize_t count)
{
    const Py_ssize_t start = row->at - row->room;
    if (start + count > row->space) {
        const Py_ssize_t space = 2 * (start + count);
        Number *more = PyMem_Realloc(row->room, sizeof(Number) * (size_t)space);
        if (more == NULL) {
            PyErr_NoMemory();
            return 0;
        }
        row->room = more;
        row->at = more + start;
        row->space = space;
    }
    for (; row->count < count; row->count++)
        row->at[row->count] = a_float(0.0);
    return 1;
}

/* The entries of a row from a dictionary; the column of the first one, or -1 */
static Py_ssize_t read_row(PyObject *given, Py_ssize_t n, Row *row)
{
    Py_ssize_t position = 0, low = n, high = -1;
    PyObject *key, *item;
    if (!PyDict_CheckExact(given))
        return -1;
    while (PyDict_Next(given, &position, &key, &item)) {
        const Py_ssize_t column = index_of(key, n);
        if (column < 0)
            return -1;
        low = column < low ? column : low;
        high = column > high ? column : high;
    }
    if (high < 0 || !widen(row, high - low + 1))
        return -1;
    position = 0;
    while (PyDict_Next(given, &position, &key, &item)) {
        Number *entry = row->at + index_of(key, n) - low;
        if (!load(item, entry))
            return -1;
        const double size = size_of(*entry);
        row->scale = size > row->scale ? size : row->scale;
    }
    return row->scale > 0.0 ? low : -1;
}

/* A tuple of numbers */
static PyObject *numbers_to_tuple(const Number *from, Py_ssize_t count)
{
    PyObject *made = PyTuple_New(count);
    for (Py_ssize_t k = 0; made != NULL && k < count; k++) {
        PyObject *number = number_object(from[k]);
        if (number == NULL)
            Py_CLEAR(made);
        else
            PyTuple_SET_ITEM(made, k, number);
    }
    return made;
}

/* The pivot of a column and the elimination below it. ``waiting`` has the rows that begin in
 * this column and gets those of them that go on in the next one. The results are put into
 * the four tuples at the position k. */
static int eliminate(Row *rows, Py_ssize_t *waiting, Py_ssize_t *count, Py_ssize_t k,
                     PyObject *const *into, double *weakest, double *work)
{
    Py_ssize_t best = -1, left = 0, moved = 0;
    double top = 0.0;
    for (Py_ssize_t w = 0; w < *count; w++) {
        const Row *row = rows + waiting[w];
        const double share = size_of(row->at[0]) / row->scale;
        if (share > top) {
            best = waiting[w];
            top = share;
        }
    }
    if (best < 0)
        return 0;
    *weakest = top < *weakest ? top : *weakest;
    const Number pivot = rows[best].at[0];
    const Number *tail = rows[best].at + 1;
    const Py_ssize_t length = rows[best].count - 1;
    for (Py_ssize_t w = 0; w < *count; w++) {
        const Number first = rows[waiting[w]].at[0];
        moved += waiting[w] != best && (first.value.re != 0.0 || first.value.im != 0.0);
    }
    PyObject *moves = PyTuple_New(moved), *order = PyLong_FromSsize_t(best);
    PyObject *behind = numbers_to_tuple(tail, length);
    PyObject *inverse = number_object(quotient(a_float(1.0), pivot));
    /* The tuples own what they get, also if something is missing. */
    PyTuple_SET_ITEM(into[0], k, order);
    PyTuple_SET_ITEM(into[1], k, moves);
    PyTuple_SET_ITEM(into[2], k, behind);
    PyTuple_SET_ITEM(into[3], k, inverse);
    int fine = order != NULL && moves != NULL && behind != NULL && inverse != NULL;
    moved = 0;
    for (Py_ssize_t w = 0; fine && w < *count; w++) {
        const Py_ssize_t i = waiting[w];
        Row *row = rows + i;
        if (i == best)
            continue;
        const Number first = row->at[0];
        row->at++;
        row->count--;
        if (first.value.re != 0.0 || first.value.im != 0.0) {
            const Number factor = quotient(first, pivot);
            if (!moderate(factor.value.re) || !moderate(factor.value.im) ||
                (row->count < length && !widen(row, length)) ||
                !go_on(work, 4.0 * (double)length))
                return 0;
            PyObject *number = number_object(factor);
            PyObject *pair = number == NULL ? NULL : Py_BuildValue("(nN)", i, number);
            if (pair == NULL)
                return 0;
            PyTuple_SET_ITEM(moves, moved++, pair);
            for (Py_ssize_t j = 0; j < length; j++) {
                row->at[j] = difference(row->at[j], product(factor, tail[j]));
                fine &= moderate(row->at[j].value.re) && moderate(row->at[j].value.im);
            }
        }
        if (row->count == 0 && !widen(row, 1))
            return 0;
        waiting[left++] = i;
    }
    *count = left;
    return fine;
}

/* (rows): the order of the pivots, the moves, the tails and the inverses of the pivots in one
 * tuple, and the smallest share of a pivot in its row */
static PyObject *run_eliminated(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t n = names == NULL && count == 1 ? length_of(args[0]) : -1;
    if (n < 1 || n > INT_MAX)
        return NULL;
    Row *rows = PyMem_Calloc((size_t)n, sizeof(Row));
    Py_ssize_t *waiting = PyMem_Calloc((size_t)(4 * n + 1), sizeof(Py_ssize_t)), left = 0;
    PyObject *into[4] = {PyTuple_New(n), PyTuple_New(n), PyTuple_New(n), PyTuple_New(n)};
    PyObject *result = NULL;
    double weakest = 1.0, work = 0.0;
    int fine = rows != NULL && waiting != NULL;
    if (!fine)
        PyErr_NoMemory();
    for (int k = 0; k < 4; k++)
        fine = fine && into[k] != NULL;
    /* The rows sorted by the column in which they begin; those of the column k end in front
     * of ``stop[k]``. */
    Py_ssize_t *first = waiting + n, *sorted = first + n, *stop = sorted + n;
    for (Py_ssize_t i = 0; fine && i < n; i++) {
        first[i] = read_row(items_of(args[0])[i], n, rows + i);
        fine = first[i] >= 0;
        if (fine)
            stop[first[i] + 1]++;
    }
    for (Py_ssize_t k = 0; fine && k < n; k++)
        stop[k + 1] += stop[k];
    for (Py_ssize_t i = 0; fine && i < n; i++)
        sorted[stop[first[i]]++] = i;
    for (Py_ssize_t k = 0; fine && k < n; k++) {
        /* The rows that begin here come before those that were here already. */
        const Py_ssize_t start = k == 0 ? 0 : stop[k - 1], fresh = stop[k] - start;
        memmove(waiting + fresh, waiting, sizeof(Py_ssize_t) * (size_t)left);
        memcpy(waiting, sorted + start, sizeof(Py_ssize_t) * (size_t)fresh);
        left += fresh;
        fine = eliminate(rows, waiting, &left, k, into, &weakest, &work);
    }
    if (fine)
        result = Py_BuildValue("((OOOO)d)", into[0], into[1], into[2], into[3], weakest);
    for (int k = 0; k < 4; k++)
        Py_XDECREF(into[k]);
    for (Py_ssize_t i = 0; rows != NULL && i < n; i++)
        PyMem_Free(rows[i].room);
    PyMem_Free(waiting);
    PyMem_Free(rows);
    return result;
}

/* -- Solutions -------------------------------------------------------------------------- */

/* The parts of a factor, or 0 if they are not what the elimination returns */
static int parts_of(PyObject *factor, Py_ssize_t n, PyObject *const **into)
{
    if (!PyTuple_CheckExact(factor) || PyTuple_GET_SIZE(factor) != 4)
        return 0;
    for (int k = 0; k < 4; k++) {
        PyObject *part = PyTuple_GET_ITEM(factor, k);
        if (!PyTuple_CheckExact(part) || PyTuple_GET_SIZE(part) != n)
            return 0;
        into[k] = items_of(part);
    }
    return 1;
}

/* The row and the factor of a move; -1 if it is something else */
static inline Py_ssize_t move_of(PyObject *pair, Py_ssize_t n, Number *factor)
{
    if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2 ||
        !load(PyTuple_GET_ITEM(pair, 1), factor))
        return -1;
    return index_of(PyTuple_GET_ITEM(pair, 0), n);
}

/* found = the solution for ``values``, which is overwritten. All numbers are floats. */
static int solve_floats(PyObject *factor, Py_ssize_t n, double *values, double *found)
{
    PyObject *const *part[4];
    if (!parts_of(factor, n, part))
        return 0;
    for (Py_ssize_t k = 0; k < n; k++) {
        const Py_ssize_t best = index_of(part[0][k], n), moves = length_of(part[1][k]);
        if (best < 0 || moves < 0)
            return 0;
        const double value = values[best];
        for (Py_ssize_t m = 0; m < moves; m++) {
            Number by;
            const Py_ssize_t i = move_of(items_of(part[1][k])[m], n, &by);
            if (i < 0 || !by.is_float)
                return 0;
            values[i] -= by.value.re * value;
        }
    }
    for (Py_ssize_t k = n - 1; k >= 0; k--) {
        const Py_ssize_t count = length_of(part[2][k]);
        if (count < 0 || count > n - 1 - k || !PyFloat_CheckExact(part[3][k]))
            return 0;
        double value = values[index_of(part[0][k], n)], total = 0.0, rest = 0.0;
        PyObject *const *tail = items_of(part[2][k]);
        for (Py_ssize_t j = 0; j < count; j++) {
            if (!PyFloat_CheckExact(tail[j]))
                return 0;
            const double term = PyFloat_AS_DOUBLE(tail[j]) * found[k + 1 + j];
            if (j == 0)
                total = 0.0 + term;
            else
                PLUS_TERM(total, rest, term);
        }
        if (count > 0)
            value -= WITH_REST(total, rest);
        found[k] = value * PyFloat_AS_DOUBLE(part[3][k]);
        if (!moderate(found[k]))
            return 0;
    }
    return 1;
}

/* The same for a right-hand side of complex numbers */
static int solve_complexes(PyObject *factor, Py_ssize_t n, Complex *values, Complex *found)
{
    PyObject *const *part[4];
    Number by;
    if (!parts_of(factor, n, part))
        return 0;
    for (Py_ssize_t k = 0; k < n; k++) {
        const Py_ssize_t best = index_of(part[0][k], n), moves = length_of(part[1][k]);
        if (best < 0 || moves < 0)
            return 0;
        const Number value = a_complex(values[best]);
        for (Py_ssize_t m = 0; m < moves; m++) {
            const Py_ssize_t i = move_of(items_of(part[1][k])[m], n, &by);
            if (i < 0)
                return 0;
            values[i] = minus(values[i], product(by, value).value);
        }
    }
    for (Py_ssize_t k = n - 1; k >= 0; k--) {
        const Py_ssize_t count = length_of(part[2][k]);
        if (count < 0 || count > n - 1 - k)
            return 0;
        Complex value = values[index_of(part[0][k], n)];
        Sum sum = {{0.0, 0.0}, {0.0, 0.0}};
        for (Py_ssize_t j = 0; j < count; j++) {
            if (!load(items_of(part[2][k])[j], &by))
                return 0;
            const Complex term = product(by, a_complex(found[k + 1 + j])).value;
            if (j == 0)
                sum = first_term(term);
            else
                next_term(&sum, term);
        }
        if (count > 0)
            value = minus(value, end_of(&sum));
        if (!load(part[3][k], &by))
            return 0;
        found[k] = product(a_complex(value), by).value;
        if (!moderate(found[k].re) || !moderate(found[k].im))
            return 0;
    }
    return 1;
}

/* (factor, right): the solution. All numbers of the right-hand side are of one kind. */
static PyObject *run_eliminated_solution(PyObject *const *args, Py_ssize_t count,
                                         PyObject *names)
{
    const Py_ssize_t n = names == NULL && count == 2 ? length_of(args[1]) : -1;
    if (n < 1)
        return NULL;
    PyObject *const *right = items_of(args[1]), *result = NULL;
    double *room = doubles(4 * n);
    if (room == NULL)
        return NULL;
    Complex *values = (Complex *)(void *)room, *found = values + n;
    const int floats = PyFloat_CheckExact(right[0]);
    int fine = floats ? load_vector(args[1], n, room, 1) : 1;
    for (Py_ssize_t k = 0; fine && !floats && k < n; k++) {
        Number given;
        fine = load(right[k], &given) && !given.is_float;
        values[k] = given.value;
    }
    if (fine && floats && solve_floats(args[0], n, room, room + n))
        result = vector_to_tuple(room + n, n);
    if (fine && !floats && solve_complexes(args[0], n, values, found)) {
        result = PyTuple_New(n);
        for (Py_ssize_t k = 0; result != NULL && k < n; k++) {
            PyObject *number = PyComplex_FromDoubles(found[k].re, found[k].im);
            if (number == NULL)
                Py_CLEAR(result);
            else
                PyTuple_SET_ITEM(result, k, number);
        }
    }
    PyMem_Free(room);
    return result;
}

/* -- One round of the iteration for the stages ------------------------------------------- */

/* (slopes, loads, turned, factors, shares, weights, scale, order): the new values of the
 * turned stages, the stages, and the sum of the squares of the changes in units of the
 * allowed errors. ``shares`` are the float and the complex number in front of the mass,
 * ``weights`` the two matrices that turn slopes and stages. */
static PyObject *run_stage_round(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table slopes = {0}, loads = {0}, turned = {0}, back = {0}, turn = {0};
    double *room = NULL, share, total = 0.0;
    Number pair;
    PyObject *result = NULL;
    if (names != NULL || count != 8 || length_of(args[3]) != 2 || length_of(args[4]) != 2 ||
        length_of(args[5]) != 2 || !load_number(items_of(args[4])[0], &share) ||
        !load(items_of(args[4])[1], &pair) || pair.is_float)
        return NULL;
    const Py_ssize_t n = length_of(args[6]);
    int fine = n > 0 && length_of(args[7]) == n && load_table(args[0], &slopes, 1) &&
               load_table(args[1], &loads, 1) && load_table(args[2], &turned, 1) &&
               load_table(items_of(args[5])[0], &back, 1) &&
               load_table(items_of(args[5])[1], &turn, 1);
    const Table *const three[] = {&slopes, &loads, &turned, &back, &turn};
    for (int k = 0; fine && k < 5; k++)
        fine = three[k]->rows == 3 && three[k]->columns == (k < 3 ? n : 3);
    if (fine)
        room = doubles(10 * n);
    const Py_ssize_t apart = room != NULL ? n : 0; /* no step from a null pointer */
    fine = room != NULL && load_vector(args[6], n, room, 1);
    double *const scale = room, *const right = scale + apart, *const one = right + apart;
    Complex *both = (Complex *)(void *)(one + apart), *two = both + apart;
    double *const stages = one + 5 * apart;
    for (Py_ssize_t k = 0; fine && k < n; k++) {
        /* The right-hand sides in the order of the elimination */
        const Py_ssize_t i = index_of(items_of(args[7])[k], n);
        fine = i >= 0;
        if (!fine)
            break;
        const double p = slopes.at[i], q = slopes.at[n + i], r = slopes.at[2 * n + i];
        const double *b = back.at;
        right[k] = b[0] * p + b[1] * q + b[2] * r - share * loads.at[i];
        both[k] = minus((Complex){b[3] * p + b[4] * q + b[5] * r, b[6] * p + b[7] * q + b[8] * r},
                        times(pair.value, (Complex){loads.at[n + i], loads.at[2 * n + i]}));
        fine = moderate(right[k]) && moderate(both[k].re) && moderate(both[k].im);
    }
    fine = fine && solve_floats(items_of(args[3])[0], n, right, one) &&
           solve_complexes(items_of(args[3])[1], n, both, two);
    /* The changes in the order of the unknowns; the sums run over them. */
    if (fine) {
        memset(right, 0, sizeof(double) * (size_t)n);
        memset(both, 0, sizeof(Complex) * (size_t)n);
    }
    for (Py_ssize_t k = 0; fine && k < n; k++) {
        const Py_ssize_t i = index_of(items_of(args[7])[k], n);
        right[i] = one[k];
        both[i] = two[k];
    }
    for (Py_ssize_t i = 0; fine && i < n; i++) {
        const double x = right[i], width = scale[i];
        const Complex z = both[i];
        turned.at[i] += x;
        turned.at[n + i] += z.re;
        turned.at[2 * n + i] += z.im;
        fine = width * width != 0.0;
        if (fine)
            total += (x * x + z.re * z.re + z.im * z.im) / (width * width);
    }
    for (Py_ssize_t i = 0; fine && i < n; i++) {
        const double p = turned.at[i], q = turned.at[n + i], r = turned.at[2 * n + i];
        for (int k = 0; k < 3; k++) {
            const double *t = turn.at + 3 * k, value = t[0] * p + t[1] * q + t[2] * r;
            stages[k * n + i] = value;
            fine = fine && moderate(value);
        }
    }
    if (fine && moderate(total)) {
        PyObject *kept = table_to_tuple(turned.at, 3, n);
        PyObject *found = kept == NULL ? NULL : table_to_tuple(stages, 3, n);
        if (found != NULL)
            result = Py_BuildValue("(NNd)", kept, found, total);
        else
            Py_XDECREF(kept);
    }
    PyMem_Free(room);
    PyMem_Free(slopes.at);
    PyMem_Free(loads.at);
    PyMem_Free(turned.at);
    PyMem_Free(back.at);
    PyMem_Free(turn.at);
    return result;
}

/* The rows a p + b q + c r for the three rows p, q, r and every row a, b, c of the weights;
 * with a state and a start the rows y + a p + b q + c r - s */
static PyObject *combined_rows(PyObject *rows, PyObject *weights, PyObject *state,
                               PyObject *start)
{
    Table given = {0}, share = {0};
    double *room = NULL;
    PyObject *result = NULL;
    int fine = load_table(rows, &given, 1) && load_table(weights, &share, 1) &&
               given.rows == 3 && share.columns == 3;
    const Py_ssize_t n = fine ? given.columns : 0, m = fine ? share.rows : 0;
    if (fine)
        room = doubles((m + 2) * n);
    const Py_ssize_t apart = room != NULL ? n : 0;
    double *const y = room, *const s = y + apart, *const found = s + apart;
    if (state != NULL)
        fine = room != NULL && load_vector(state, n, y, 1) && load_vector(start, n, s, 1);
    if (room != NULL && fine) {
        for (Py_ssize_t k = 0; k < m; k++) {
            const double a = share.at[3 * k], b = share.at[3 * k + 1], c = share.at[3 * k + 2];
            const double *p = given.at, *q = p + n, *r = q + n;
            for (Py_ssize_t i = 0; i < n; i++)
                found[k * n + i] = state == NULL
                                       ? a * p[i] + b * q[i] + c * r[i]
                                       : y[i] + a * p[i] + b * q[i] + c * r[i] - s[i];
        }
        result = table_to_tuple(found, m, n);
    }
    PyMem_Free(room);
    PyMem_Free(given.at);
    PyMem_Free(share.at);
    return result;
}

/* (rows, weights) */
static PyObject *run_mixed_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return names != NULL || count != 2 ? NULL : combined_rows(args[0], args[1], NULL, NULL);
}

/* (state, rows, weights, start) */
static PyObject *run_rows_ahead(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return names != NULL || count != 4 ? NULL
                                       : combined_rows(args[1], args[2], args[0], args[3]);
}

const KernelEntry elimination_kernels[] = {
    {"eliminated", run_eliminated},
    {"eliminated_solution", run_eliminated_solution, 3},
    {"stage_round", run_stage_round, 4},
    {"mixed_rows", run_mixed_rows},
    {"rows_ahead", run_rows_ahead},
    {NULL, NULL},
};
