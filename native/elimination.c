/* The linear systems of implicit integrators: elimination with row exchanges for matrices with
 * a narrow profile, as uncertis.numerics.ode._elimination does it, and one round of the
 * iteration for the stages of a step (uncertis.numerics.ode._radau). */
#include "elimination.h"
#include "sums.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))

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

static inline int is_moderate(Number a)
{
    return moderate(a.value.re) && moderate(a.value.im);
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
    return is_moderate(*into);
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

/* -- Rows ------------------------------------------------------------------------------- */

int open_lines(Lines *lines, Py_ssize_t size)
{
    lines->size = size;
    lines->row = PyMem_Calloc((size_t)size, sizeof(Row));
    lines->first = PyMem_Calloc((size_t)(4 * size + 1), sizeof(Py_ssize_t));
    lines->work = lines->first + size;
    if (lines->row != NULL && lines->first != NULL)
        return 1;
    PyErr_NoMemory();
    return 0;
}

void close_lines(Lines *lines)
{
    for (Py_ssize_t i = 0; lines->row != NULL && i < lines->size; i++)
        PyMem_Free(lines->row[i].room);
    PyMem_Free(lines->row);
    PyMem_Free(lines->first);
}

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

int begin_line(Lines *lines, Py_ssize_t i, Py_ssize_t low, Py_ssize_t high)
{
    Row *row = lines->row + i;
    lines->first[i] = low;
    row->at = row->room;
    row->count = 0;
    row->scale = 0.0;
    return widen(row, high - low + 1);
}

/* The entries of a row from a dictionary; 0 if Python has to look */
static int read_row(PyObject *given, Lines *lines, Py_ssize_t i)
{
    Py_ssize_t position = 0, low = lines->size, high = -1;
    PyObject *key, *item;
    if (!PyDict_CheckExact(given))
        return 0;
    while (PyDict_Next(given, &position, &key, &item)) {
        const Py_ssize_t column = index_of(key, lines->size);
        if (column < 0)
            return 0;
        low = column < low ? column : low;
        high = column > high ? column : high;
    }
    if (high < 0 || !begin_line(lines, i, low, high))
        return 0;
    position = 0;
    while (PyDict_Next(given, &position, &key, &item))
        if (!load(item, lines->row[i].at + index_of(key, lines->size) - low))
            return 0;
    return 1;
}

/* -- Factors ---------------------------------------------------------------------------- */

int open_factor(Factor *factor, Py_ssize_t size, Py_ssize_t moves, Py_ssize_t tails)
{
    memset(factor, 0, sizeof *factor);
    factor->size = size;
    factor->many_moves = moves;
    factor->many_tails = tails;
    factor->inverse = PyMem_Malloc(sizeof(Number) * (size_t)(size + moves + tails));
    factor->pivot = PyMem_Malloc(sizeof(Py_ssize_t) * (size_t)(3 * size + moves));
    if (factor->inverse == NULL || factor->pivot == NULL) {
        PyErr_NoMemory();
        return 0;
    }
    factor->by = factor->inverse + size;
    factor->tail = factor->by + moves;
    factor->moves = factor->pivot + size;
    factor->tails = factor->moves + size;
    factor->row = factor->tails + size;
    return 1;
}

void close_factor(Factor *factor)
{
    PyMem_Free(factor->inverse);
    PyMem_Free(factor->pivot);
}

/* Make room for so many moves and entries behind pivots */
static int more_places(Factor *factor, Py_ssize_t moves, Py_ssize_t tails)
{
    const Py_ssize_t old_moves = factor->many_moves, old_tails = factor->many_tails;
    if (moves <= old_moves && tails <= old_tails)
        return 1;
    Factor more;
    if (!open_factor(&more, factor->size, moves > old_moves ? 2 * moves + 8 : old_moves,
                     tails > old_tails ? 2 * tails + 8 : old_tails)) {
        close_factor(&more);
        return 0;
    }
    memcpy(more.inverse, factor->inverse, sizeof(Number) * (size_t)(factor->size + old_moves));
    memcpy(more.tail, factor->tail, sizeof(Number) * (size_t)old_tails);
    memcpy(more.pivot, factor->pivot, sizeof(Py_ssize_t) * (size_t)(3 * factor->size + old_moves));
    more.weakest = factor->weakest;
    close_factor(factor);
    *factor = more;
    return 1;
}

static inline Py_ssize_t start_of(const Py_ssize_t *ends, Py_ssize_t k)
{
    return k == 0 ? 0 : ends[k - 1];
}

/* The pivot of a column and the elimination below it. ``waiting`` has the rows that begin in
 * this column and gets those of them that go on in the next one. */
static enum factored eliminate(Lines *lines, Py_ssize_t *waiting, Py_ssize_t *count,
                               Py_ssize_t k, Factor *into, double *work)
{
    Row *const rows = lines->row;
    Py_ssize_t best = -1, left = 0, moved = start_of(into->moves, k);
    const Py_ssize_t behind = start_of(into->tails, k);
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
        return NO_FACTOR;
    into->weakest = top < into->weakest ? top : into->weakest;
    const Py_ssize_t length = rows[best].count - 1;
    if (!more_places(into, moved + *count, behind + length))
        return STOPPED;
    const Number pivot = rows[best].at[0];
    Number *const tail = into->tail + behind;
    memcpy(tail, rows[best].at + 1, sizeof(Number) * (size_t)length);
    into->pivot[k] = best;
    into->inverse[k] = quotient(a_float(1.0), pivot);
    int fine = 1;
    for (Py_ssize_t w = 0; w < *count; w++) {
        const Py_ssize_t i = waiting[w];
        Row *row = rows + i;
        if (i == best)
            continue;
        const Number first = row->at[0];
        row->at++;
        row->count--;
        if (first.value.re != 0.0 || first.value.im != 0.0) {
            const Number factor = quotient(first, pivot);
            if (!is_moderate(factor) || (row->count < length && !widen(row, length)) ||
                !go_on(work, 4.0 * (double)length))
                return STOPPED;
            into->row[moved] = i;
            into->by[moved++] = factor;
            for (Py_ssize_t j = 0; j < length; j++) {
                row->at[j] = difference(row->at[j], product(factor, tail[j]));
                fine &= is_moderate(row->at[j]);
            }
        }
        if (row->count == 0 && !widen(row, 1))
            return STOPPED;
        waiting[left++] = i;
    }
    into->moves[k] = moved;
    into->tails[k] = behind + length;
    *count = left;
    return fine ? FACTORED : STOPPED;
}

enum factored factor_lines(Lines *lines, Factor *into, double *work)
{
    const Py_ssize_t n = lines->size;
    /* The rows sorted by the column in which they begin; those of the column k end in front
     * of ``stop[k]``. */
    Py_ssize_t *waiting = lines->work, *sorted = waiting + n, *stop = sorted + n, left = 0;
    enum factored found = FACTORED;
    memset(stop, 0, sizeof(Py_ssize_t) * (size_t)(n + 1));
    for (Py_ssize_t i = 0; i < n; i++) {
        Row *row = lines->row + i;
        for (Py_ssize_t j = 0; j < row->count; j++) {
            const double size = size_of(row->at[j]);
            row->scale = size > row->scale ? size : row->scale;
        }
        if (row->scale == 0.0)
            return NO_FACTOR;
        stop[lines->first[i] + 1]++;
    }
    for (Py_ssize_t k = 0; k < n; k++)
        stop[k + 1] += stop[k];
    for (Py_ssize_t i = 0; i < n; i++)
        sorted[stop[lines->first[i]]++] = i;
    into->weakest = 1.0;
    for (Py_ssize_t k = 0; found == FACTORED && k < n; k++) {
        /* The rows that begin here come before those that were here already. */
        const Py_ssize_t start = k == 0 ? 0 : stop[k - 1], fresh = stop[k] - start;
        memmove(waiting + fresh, waiting, sizeof(Py_ssize_t) * (size_t)left);
        memcpy(waiting, sorted + start, sizeof(Py_ssize_t) * (size_t)fresh);
        left += fresh;
        found = eliminate(lines, waiting, &left, k, into, work);
    }
    return found;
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

/* The four tuples of uncertis.numerics.ode._elimination.Parts */
static PyObject *factor_to_tuple(const Factor *from)
{
    const Py_ssize_t n = from->size;
    PyObject *order = PyTuple_New(n), *moves = PyTuple_New(n), *tails = PyTuple_New(n);
    PyObject *inverses = numbers_to_tuple(from->inverse, n), *result = NULL;
    int fine = order != NULL && moves != NULL && tails != NULL && inverses != NULL;
    for (Py_ssize_t k = 0; fine && k < n; k++) {
        const Py_ssize_t start = start_of(from->moves, k), begin = start_of(from->tails, k);
        PyObject *best = PyLong_FromSsize_t(from->pivot[k]);
        PyObject *moved = PyTuple_New(from->moves[k] - start);
        PyObject *tail = numbers_to_tuple(from->tail + begin, from->tails[k] - begin);
        fine = best != NULL && moved != NULL && tail != NULL;
        for (Py_ssize_t m = start; fine && m < from->moves[k]; m++) {
            PyObject *by = number_object(from->by[m]);
            PyObject *pair = by == NULL ? NULL : Py_BuildValue("(nN)", from->row[m], by);
            fine = pair != NULL;
            if (fine)
                PyTuple_SET_ITEM(moved, m - start, pair);
        }
        /* The tuples own what they get, also if something is missing. */
        PyTuple_SET_ITEM(order, k, best);
        PyTuple_SET_ITEM(moves, k, moved);
        PyTuple_SET_ITEM(tails, k, tail);
    }
    if (fine)
        result = PyTuple_Pack(4, order, moves, tails, inverses);
    Py_XDECREF(order);
    Py_XDECREF(moves);
    Py_XDECREF(tails);
    Py_XDECREF(inverses);
    return result;
}

/* (rows): the order of the pivots, the moves, the tails and the inverses of the pivots in one
 * tuple, and the smallest share of a pivot in its row */
static PyObject *run_eliminated(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t n = names == NULL && count == 1 ? length_of(args[0]) : -1;
    if (n < 1 || n > INT_MAX)
        return NULL;
    Lines lines;
    Factor factor;
    double work = 0.0;
    PyObject *result = NULL;
    int fine = open_lines(&lines, n) & open_factor(&factor, n, 2 * n, 2 * n);
    for (Py_ssize_t i = 0; fine && i < n; i++)
        fine = read_row(items_of(args[0])[i], &lines, i);
    if (fine && factor_lines(&lines, &factor, &work) == FACTORED) {
        PyObject *parts = factor_to_tuple(&factor);
        result = parts == NULL ? NULL : Py_BuildValue("(Nd)", parts, factor.weakest);
    }
    close_lines(&lines);
    close_factor(&factor);
    return result;
}

/* -- Solutions -------------------------------------------------------------------------- */

/* Read the four tuples of a factor for a matrix with n rows; 0 if they are not what the
 * elimination returns. ``factor`` is new. */
static int read_factor(PyObject *object, Py_ssize_t n, Factor *factor)
{
    PyObject *const *part[4];
    Py_ssize_t moved = 0, behind = 0;
    if (!PyTuple_CheckExact(object) || PyTuple_GET_SIZE(object) != 4)
        return 0;
    for (int k = 0; k < 4; k++) {
        PyObject *given = PyTuple_GET_ITEM(object, k);
        if (!PyTuple_CheckExact(given) || PyTuple_GET_SIZE(given) != n)
            return 0;
        part[k] = items_of(given);
    }
    for (Py_ssize_t k = 0; k < n; k++) {
        const Py_ssize_t moves = length_of(part[1][k]), tails = length_of(part[2][k]);
        if (moves < 0 || moves > n || tails < 0 || tails > n - 1 - k)
            return 0;
        moved += moves;
        behind += tails;
    }
    if (!open_factor(factor, n, moved, behind))
        return 0;
    moved = behind = 0;
    for (Py_ssize_t k = 0; k < n; k++) {
        PyObject *const *moves = items_of(part[1][k]), *const *tails = items_of(part[2][k]);
        factor->pivot[k] = index_of(part[0][k], n);
        if (factor->pivot[k] < 0 || !load(part[3][k], factor->inverse + k))
            return 0;
        for (Py_ssize_t m = length_of(part[1][k]); m > 0; m--, moves++, moved++) {
            if (!PyTuple_CheckExact(*moves) || PyTuple_GET_SIZE(*moves) != 2 ||
                !load(PyTuple_GET_ITEM(*moves, 1), factor->by + moved))
                return 0;
            factor->row[moved] = index_of(PyTuple_GET_ITEM(*moves, 0), n);
            if (factor->row[moved] < 0)
                return 0;
        }
        for (Py_ssize_t m = length_of(part[2][k]); m > 0; m--, tails++, behind++)
            if (!load(*tails, factor->tail + behind))
                return 0;
        factor->moves[k] = moved;
        factor->tails[k] = behind;
    }
    return 1;
}

int solve_floats(const Factor *factor, double *values, double *found)
{
    const Py_ssize_t n = factor->size;
    for (Py_ssize_t k = 0; k < n; k++) {
        const double value = values[factor->pivot[k]];
        for (Py_ssize_t m = start_of(factor->moves, k); m < factor->moves[k]; m++) {
            if (!factor->by[m].is_float)
                return 0;
            values[factor->row[m]] -= factor->by[m].value.re * value;
        }
    }
    for (Py_ssize_t k = n - 1; k >= 0; k--) {
        const Py_ssize_t begin = start_of(factor->tails, k), count = factor->tails[k] - begin;
        double value = values[factor->pivot[k]], total = 0.0, rest = 0.0;
        if (!factor->inverse[k].is_float)
            return 0;
        for (Py_ssize_t j = 0; j < count; j++) {
            if (!factor->tail[begin + j].is_float)
                return 0;
            const double term = factor->tail[begin + j].value.re * found[k + 1 + j];
            if (j == 0)
                total = 0.0 + term;
            else
                PLUS_TERM(total, rest, term);
        }
        if (count > 0)
            value -= WITH_REST(total, rest);
        found[k] = value * factor->inverse[k].value.re;
        if (!moderate(found[k]))
            return 0;
    }
    return 1;
}

int solve_complexes(const Factor *factor, Complex *values, Complex *found)
{
    const Py_ssize_t n = factor->size;
    for (Py_ssize_t k = 0; k < n; k++) {
        const Number value = a_complex(values[factor->pivot[k]]);
        for (Py_ssize_t m = start_of(factor->moves, k); m < factor->moves[k]; m++) {
            Complex *const to = values + factor->row[m];
            *to = minus(*to, product(factor->by[m], value).value);
        }
    }
    for (Py_ssize_t k = n - 1; k >= 0; k--) {
        const Py_ssize_t begin = start_of(factor->tails, k), count = factor->tails[k] - begin;
        Complex value = values[factor->pivot[k]];
        Sum sum = {{0.0, 0.0}, {0.0, 0.0}};
        for (Py_ssize_t j = 0; j < count; j++) {
            const Number next = a_complex(found[k + 1 + j]);
            const Complex term = product(factor->tail[begin + j], next).value;
            if (j == 0)
                sum = first_term(term);
            else
                next_term(&sum, term);
        }
        if (count > 0)
            value = minus(value, end_of(&sum));
        found[k] = product(a_complex(value), factor->inverse[k]).value;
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
    Factor factor = {0};
    Complex *values = (Complex *)(void *)room, *found = values + n;
    const int floats = PyFloat_CheckExact(right[0]);
    int fine = read_factor(args[0], n, &factor);
    fine = fine && (!floats || load_vector(args[1], n, room, 1));
    for (Py_ssize_t k = 0; fine && !floats && k < n; k++) {
        Number given;
        fine = load(right[k], &given) && !given.is_float;
        values[k] = given.value;
    }
    if (fine && floats && solve_floats(&factor, room, room + n))
        result = vector_to_tuple(room + n, n);
    if (fine && !floats && solve_complexes(&factor, values, found)) {
        result = PyTuple_New(n);
        for (Py_ssize_t k = 0; result != NULL && k < n; k++) {
            PyObject *number = PyComplex_FromDoubles(found[k].re, found[k].im);
            if (number == NULL)
                Py_CLEAR(result);
            else
                PyTuple_SET_ITEM(result, k, number);
        }
    }
    close_factor(&factor);
    PyMem_Free(room);
    return result;
}

/* -- One round of the iteration for the stages ------------------------------------------- */

int improve_stages(const Round *round, const double *slopes, const double *loads,
                   double *turned, double *stages, double *total)
{
    const Py_ssize_t n = round->size;
    const double *const b = round->back;
    double *const right = round->room, *const one = right + n;
    Complex *const both = (Complex *)(void *)(one + n), *const two = both + n;
    int fine = 1;
    for (Py_ssize_t k = 0; k < n; k++) {
        /* The right-hand sides in the order of the elimination */
        const Py_ssize_t i = round->order[k];
        const double p = slopes[i], q = slopes[n + i], r = slopes[2 * n + i];
        right[k] = b[0] * p + b[1] * q + b[2] * r - round->share * loads[i];
        both[k] = minus((Complex){b[3] * p + b[4] * q + b[5] * r, b[6] * p + b[7] * q + b[8] * r},
                        times(round->pair_share, (Complex){loads[n + i], loads[2 * n + i]}));
        fine = fine && moderate(right[k]) && moderate(both[k].re) && moderate(both[k].im);
    }
    if (!fine || !solve_floats(round->real, right, one) ||
        !solve_complexes(round->pair, both, two))
        return 0;
    /* The changes in the order of the unknowns; the sums run over them. */
    memset(right, 0, sizeof(double) * (size_t)n);
    memset(both, 0, sizeof(Complex) * (size_t)n);
    for (Py_ssize_t k = 0; k < n; k++) {
        right[round->order[k]] = one[k];
        both[round->order[k]] = two[k];
    }
    *total = 0.0;
    for (Py_ssize_t i = 0; fine && i < n; i++) {
        const double x = right[i], width = round->scale[i];
        const Complex z = both[i];
        turned[i] += x;
        turned[n + i] += z.re;
        turned[2 * n + i] += z.im;
        fine = width * width != 0.0;
        if (fine)
            *total += (x * x + z.re * z.re + z.im * z.im) / (width * width);
    }
    combine_rows(turned, n, round->turn, 3, NULL, NULL, stages);
    for (Py_ssize_t i = 0; i < 3 * n; i++)
        fine = fine && moderate(stages[i]);
    return fine && moderate(*total);
}

/* (slopes, loads, turned, factors, shares, weights, scale, order): the new values of the
 * turned stages, the stages, and the sum of the squares of the changes in units of the
 * allowed errors. ``shares`` are the float and the complex number in front of the mass,
 * ``weights`` the two matrices that turn slopes and stages. */
static PyObject *run_stage_round(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table slopes = {0}, loads = {0}, turned = {0}, back = {0}, turn = {0};
    Factor real = {0}, pair = {0};
    double *room = NULL, total = 0.0;
    Number share;
    Round round;
    PyObject *result = NULL;
    if (names != NULL || count != 8 || length_of(args[3]) != 2 || length_of(args[4]) != 2 ||
        length_of(args[5]) != 2 || !load_number(items_of(args[4])[0], &round.share) ||
        !load(items_of(args[4])[1], &share) || share.is_float)
        return NULL;
    const Py_ssize_t n = length_of(args[6]);
    int fine = n > 0 && length_of(args[7]) == n && load_table(args[0], &slopes, 1) &&
               load_table(args[1], &loads, 1) && load_table(args[2], &turned, 1) &&
               load_table(items_of(args[5])[0], &back, 1) &&
               load_table(items_of(args[5])[1], &turn, 1);
    const Table *const three[] = {&slopes, &loads, &turned, &back, &turn};
    for (int k = 0; fine && k < 5; k++)
        fine = three[k]->rows == 3 && three[k]->columns == (k < 3 ? n : 3);
    Py_ssize_t *order = fine ? PyMem_Malloc(sizeof(Py_ssize_t) * (size_t)n) : NULL;
    if (fine)
        room = doubles(10 * n);
    const Py_ssize_t apart = room != NULL ? n : 0; /* no step from a null pointer */
    double *const stages = room + apart;
    if (order != NULL && room != NULL) {
        fine = load_vector(args[6], n, room, 1) &&
               read_factor(items_of(args[3])[0], n, &real) &&
               read_factor(items_of(args[3])[1], n, &pair);
        for (Py_ssize_t k = 0; fine && k < n; k++) {
            order[k] = index_of(items_of(args[7])[k], n);
            fine = order[k] >= 0;
        }
        if (fine) {
            round = (Round){.size = n, .real = &real, .pair = &pair, .share = round.share,
                            .pair_share = share.value, .back = back.at, .turn = turn.at,
                            .scale = room, .order = order, .room = stages + 3 * n};
            fine = improve_stages(&round, slopes.at, loads.at, turned.at, stages, &total);
        }
        if (fine) {
            PyObject *kept = table_to_tuple(turned.at, 3, n);
            PyObject *found = kept == NULL ? NULL : table_to_tuple(stages, 3, n);
            if (found != NULL)
                result = Py_BuildValue("(NNd)", kept, found, total);
            else
                Py_XDECREF(kept);
        }
        close_factor(&real);
        close_factor(&pair);
    }
    PyMem_Free(order);
    PyMem_Free(room);
    PyMem_Free(slopes.at);
    PyMem_Free(loads.at);
    PyMem_Free(turned.at);
    PyMem_Free(back.at);
    PyMem_Free(turn.at);
    return result;
}

void combine_rows(const double *rows, Py_ssize_t size, const double *weights, Py_ssize_t count,
                  const double *state, const double *start, double *found)
{
    const double *p = rows, *q = p + size, *r = q + size;
    for (Py_ssize_t k = 0; k < count; k++, weights += 3, found += size) {
        const double a = weights[0], b = weights[1], c = weights[2];
        for (Py_ssize_t i = 0; i < size; i++)
            found[i] = state == NULL ? a * p[i] + b * q[i] + c * r[i]
                                     : state[i] + a * p[i] + b * q[i] + c * r[i] - start[i];
    }
}

/* The rows of ``combine_rows`` for tuples and lists */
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
        combine_rows(given.at, n, share.at, m, state == NULL ? NULL : y, s, found);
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
