/* Loops of statistics: ranks, products of a chain with itself, sums of Gaussian terms, the
 * tails of the normal distribution, and clouds of particles */
#include "kernels.h"
#include "exact.h"
#include "sums.h"
#include <stdint.h>

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))

/* The sum of numbers, rounded once, as math.fsum forms it. ``ones`` holds as many ones. The
 * caller sees to it that the numbers are moderate and not more than the method allows. */
static int sum_once(const double *x, const double *ones, Py_ssize_t n, double *value)
{
    *value = 0.0;
    return n == 0 || dot_rounded_once(x, ones, n, value);
}

/* -- Ranks ----------------------------------------------------------------------------- */

typedef struct {
    double value;
    Py_ssize_t place;
} Placed;

/* Sort by the values, equal ones in their order; ``other`` is room for as many entries. The
 * sorted entries are where the result says; NULL if the user wants to stop. */
static Placed *sorted(Placed *given, Placed *other, Py_ssize_t size)
{
    double work = 0.0;
    for (Py_ssize_t start = 0; start < size; start += 16) {
        const Py_ssize_t stop = start + 16 < size ? start + 16 : size;
        for (Py_ssize_t k = start + 1; k < stop; k++) {
            const Placed one = given[k];
            Py_ssize_t j = k;
            for (; j > start && one.value < given[j - 1].value; j--)
                given[j] = given[j - 1];
            given[j] = one;
        }
    }
    for (Py_ssize_t wide = 16; wide < size; wide *= 2) {
        if (!go_on(&work, 3.0 * (double)size))
            return NULL;
        for (Py_ssize_t start = 0; start < size; start += 2 * wide) {
            const Py_ssize_t middle = start + wide < size ? start + wide : size;
            const Py_ssize_t stop = middle + wide < size ? middle + wide : size;
            Py_ssize_t a = start, b = middle, k = start;
            while (a < middle && b < stop) {
                const int second = given[b].value < given[a].value;
                other[k++] = given[second ? b : a];
                a += !second;
                b += second;
            }
            memcpy(other + k, given + a, sizeof(Placed) * (size_t)(middle - a));
            memcpy(other + k + (middle - a), given + b, sizeof(Placed) * (size_t)(stop - b));
        }
        Placed *swap = given;
        given = other;
        other = swap;
    }
    return given;
}

/* (sample,): the ranks from 1 on, with their mean for equal values */
static PyObject *run_average_ranks(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = names == NULL && count == 1 ? length_of(args[0]) : -1;
    double *ranks = size < 0 ? NULL : doubles(size);
    const size_t entries = (size_t)(2 * size + 1);
    Placed *room = ranks == NULL ? NULL : PyMem_Malloc(sizeof(Placed) * entries);
    PyObject *result = NULL;
    if (ranks != NULL && room == NULL)
        PyErr_NoMemory();
    int fine = room != NULL && load_vector(args[0], size, ranks, 0);
    for (Py_ssize_t k = 0; fine && k < size; k++) {
        fine = ranks[k] == ranks[k];
        room[k].value = ranks[k];
        room[k].place = k;
    }
    if (fine) {
        const Placed *order = sorted(room, room + size, size);
        for (Py_ssize_t start = 0, stop; order != NULL && start < size; start = stop + 1) {
            stop = start;
            while (stop + 1 < size && order[stop + 1].value == order[start].value)
                stop++;
            const double mean = 0.5 * (double)(start + stop) + 1.0;
            for (Py_ssize_t k = start; k <= stop; k++)
                ranks[order[k].place] = mean;
        }
        result = order == NULL ? NULL : vector_to_tuple(ranks, size);
    }
    PyMem_Free(room);
    PyMem_Free(ranks);
    return result;
}

/* -- Products of a chain with itself ------------------------------------------------------ */

#define TOGETHER 8

/* The sums over i of x[i] * x[i + lag + l] for eight lags at once, each as the built-in sum
 * of Python forms it. Behind the ``size`` numbers there are as many zeros as lags: they make
 * the sums equally long and change none of them. */
FOR_THIS_PROCESSOR
static void lagged(const double *restrict x, Py_ssize_t size, Py_ssize_t lag,
                   double *restrict found)
{
    double total[TOGETHER], rest[TOGETHER];
    for (int l = 0; l < TOGETHER; l++) {
        total[l] = 0.0;
        rest[l] = 0.0;
    }
    for (Py_ssize_t i = 0; i < size - lag; i++) {
        const double first = x[i], *others = x + i + lag;
        for (int l = 0; l < TOGETHER; l++)
            PLUS_TERM(total[l], rest[l], first * others[l]);
    }
    for (int l = 0; l < TOGETHER; l++)
        found[l] = WITH_REST(total[l], rest[l]);
}

/* (centered, between): the autocorrelations up to the lag where Geyer's sequence stops */
static PyObject *run_positive_sequence(PyObject *const *args, Py_ssize_t count,
                                       PyObject *names)
{
    double between, work = 0.0;
    const Py_ssize_t m = names == NULL && count == 2 ? length_of(args[0]) : -1;
    if (m < 1 || m > MOST_TERMS || !load_number(args[1], &between))
        return NULL;
    PyObject *const *chains = items_of(args[0]);
    const Py_ssize_t n = length_of(chains[0]), wide = n + TOGETHER;
    if (n < 8 || n > PY_SSIZE_T_MAX / 64 / m)
        return NULL;
    double *x = doubles(m * wide + (TOGETHER + 1) * m + n);
    if (x == NULL)
        return NULL;
    double *sums = x + m * wide, *ones = sums + TOGETHER * m, *found = ones + m;
    double lags[TOGETHER], within = 0.0, pooled = 0.0;
    const double all = (double)(n * m), size = (double)n;
    Py_ssize_t known = 0, kept = 0;
    int fine = 1, more = 1;
    for (Py_ssize_t c = 0; fine && c < m; c++) {
        fine = load_vector(chains[c], n, x + c * wide, 1);
        ones[c] = 1.0;
        for (Py_ssize_t k = n; k < wide; k++)
            x[c * wide + k] = 0.0;
    }
    while (fine && more) {
        /* The pair behind the last one, from the group of lags that has it */
        if (kept == known) {
            fine = go_on(&work, 10.0 * all);
            for (Py_ssize_t c = 0; fine && c < m; c++) {
                double group[TOGETHER];
                lagged(x + c * wide, n, kept, group);
                for (int l = 0; l < TOGETHER; l++) {
                    sums[l * m + c] = group[l];
                    fine = fine && moderate(group[l]);
                }
            }
            for (int l = 0; fine && l < TOGETHER; l++)
                fine = sum_once(sums + l * m, ones, m, lags + l);
            known += TOGETHER;
        }
        if (!fine)
            break;
        const double *pair = lags + kept % TOGETHER;
        if (kept == 0) {
            within = pair[0] / all * size / (size - 1.0);
            pooled = within * (size - 1.0) / size + between;
            if (pooled <= 0.0)
                break;
        }
        const double even = kept == 0 ? 1.0 : 1.0 - (within - pair[0] / all) / pooled;
        const double odd = 1.0 - (within - pair[1] / all) / pooled;
        const int stored = kept == 0 || even + odd >= 0.0;
        found[kept] = stored || even > 0.0 ? even : 0.0;
        found[kept + 1] = stored ? odd : 0.0;
        more = kept < n - 5 && even + odd > 0.0;
        kept += 2;
    }
    PyObject *result = NULL;
    for (Py_ssize_t k = 0; fine && k < kept; k++)
        fine = moderate(found[k]);
    if (fine)
        result = vector_to_tuple(found, kept);
    PyMem_Free(x);
    return result;
}

/* -- Sums of Gaussian terms ------------------------------------------------------------- */

/* (rows, inverse, own): for every row q of squared distances, with a zero behind it if
 * ``own``, the logarithm of the mean of w = exp(-q / 2 h^2) and the mean of q / h^2 under w */
static PyObject *run_gaussian_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double inverse, work = 0.0;
    const Py_ssize_t rows = names == NULL && count == 3 ? length_of(args[0]) : -1;
    if (rows < 0 || !load_number(args[1], &inverse) || !PyBool_Check(args[2]))
        return NULL;
    const Py_ssize_t own = args[2] == Py_True;
    Py_ssize_t widest = 0;
    for (Py_ssize_t k = 0; k < rows; k++) {
        const Py_ssize_t size = length_of(items_of(args[0])[k]);
        if (size < 0 || size + own < 1 || size >= MOST_TERMS)
            return NULL;
        widest = size > widest ? size : widest;
    }
    double *room = doubles(4 * (widest + 1) + 2 * rows);
    if (room == NULL)
        return NULL;
    double *q = room, *w = q + widest + 1, *u = w + widest + 1, *ones = u + widest + 1;
    double *logs = ones + widest + 1, *slopes = logs + rows;
    for (Py_ssize_t k = 0; k <= widest; k++)
        ones[k] = 1.0;
    int fine = inverse - inverse == 0.0;
    for (Py_ssize_t k = 0; fine && k < rows; k++) {
        PyObject *row = items_of(args[0])[k];
        const Py_ssize_t given = length_of(row), size = given + own;
        double mass, moment;
        q[size - 1] = 0.0;
        if (!load_vector(row, given, q, 1) || !go_on(&work, 20.0 * (double)size)) {
            fine = 0;
            break;
        }
        double nearest = q[0];
        for (Py_ssize_t j = 1; j < size; j++)
            nearest = q[j] < nearest ? q[j] : nearest;
        for (Py_ssize_t j = 0; j < size; j++) {
            const double exponent = -0.5 * (q[j] - nearest) * inverse;
            fine = fine && exponent <= 0.0;
            w[j] = library_exp(exponent);
            u[j] = q[j] * inverse;
        }
        fine = fine && sum_once(w, ones, size, &mass) && dot_rounded_once(u, w, size, &moment);
        if (fine) {
            logs[k] = library_log(mass / (double)size) - 0.5 * nearest * inverse;
            slopes[k] = moment / mass;
            fine = moderate(logs[k]) && moderate(slopes[k]);
        }
    }
    PyObject *result = NULL;
    if (fine) {
        PyObject *a = vector_to_tuple(logs, rows), *b = vector_to_tuple(slopes, rows);
        result = a == NULL || b == NULL ? NULL : PyTuple_Pack(2, a, b);
        Py_XDECREF(a);
        Py_XDECREF(b);
    }
    PyMem_Free(room);
    return result;
}

/* The two sums of cross-validation over s = square * inverse, without the terms for
 * s >= farthest. (squares, inverse, farthest, root) for the unbiased criterion, where
 * ``root`` is the square root of 8; (squares, inverse, farthest) for the biased one. */
static PyObject *validation_sums(PyObject *const *args, int unbiased)
{
    double inverse, farthest, root = 0.0, work = 0.0, sums[2];
    const Py_ssize_t size = length_of(args[0]);
    if (size < 0 || size > MOST_SMALL_TERMS || !load_number(args[1], &inverse) ||
        !load_number(args[2], &farthest) || (unbiased && !load_number(args[3], &root)))
        return NULL;
    double *room = doubles(3 * size + 1);
    if (room == NULL)
        return NULL;
    double *values = room, *slopes = values + size, *ones = slopes + size;
    int fine = load_vector(args[0], size, ones, 1) && go_on(&work, 40.0 * (double)size);
    Py_ssize_t used = 0;
    for (Py_ssize_t k = 0; fine && k < size; k++) {
        const double s = ones[k] * inverse;
        if (s >= farthest)
            continue;
        fine = s >= 0.0;
        const double quarter = library_exp(-0.25 * s);
        if (unbiased) {
            const double half = library_exp(-0.5 * s);
            values[used] = quarter - root * half;
            slopes[used] = quarter * (0.5 * s - 1.0) + root * half * (1.0 - s);
        } else {
            double cube;
            fine = fine && python_power(s, 3.0, &cube);
            if (!fine)
                break;
            values[used] = quarter * (s * s - 12.0 * s + 12.0);
            slopes[used] = quarter * (-0.5 * cube + 11.0 * s * s - 42.0 * s + 12.0);
        }
        fine = fine && moderate(values[used]) && moderate(slopes[used]);
        used++;
    }
    for (Py_ssize_t k = 0; k < used; k++)
        ones[k] = 1.0;
    fine = fine && sum_once(values, ones, used, sums) &&
           sum_once(slopes, ones, used, sums + 1);
    PyMem_Free(room);
    return fine ? vector_to_tuple(sums, 2) : NULL;
}

static PyObject *run_unbiased_sums(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return names == NULL && count == 4 ? validation_sums(args, 1) : NULL;
}

static PyObject *run_biased_sums(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return names == NULL && count == 3 ? validation_sums(args, 0) : NULL;
}

/* (values, scale): the rows of exp(scale (a - b)^2) as bytes, and their sums */
static PyObject *run_gaussian_gram(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double scale, work = 0.0;
    const Py_ssize_t n = names == NULL && count == 2 ? length_of(args[0]) : -1;
    if (n < 0 || n > MOST_TERMS || !load_number(args[1], &scale) || !(scale <= 0.0))
        return NULL;
    double *x = doubles(3 * n), *ones = x + n, *sums = ones + n;
    double **line = x == NULL ? NULL : PyMem_Malloc(sizeof(*line) * (size_t)(n + 1));
    if (line == NULL) {
        if (x != NULL)
            PyErr_NoMemory();
        PyMem_Free(x);
        return NULL;
    }
    /* The rows are written into the bytes objects that are returned. */
    PyObject *result = NULL, *rows = PyTuple_New(n);
    for (Py_ssize_t a = 0; rows != NULL && a < n; a++) {
        PyObject *row = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double));
        if (row == NULL) {
            Py_CLEAR(rows);
            break;
        }
        PyTuple_SET_ITEM(rows, a, row);
        line[a] = (double *)(void *)PyBytes_AS_STRING(row);
        ones[a] = 1.0;
    }
    int fine = rows != NULL && load_vector(args[0], n, x, 1);
    for (Py_ssize_t a = 0; fine && a < n; a++) {
        for (Py_ssize_t b = 0; b <= a; b++) {
            /* The same product for (a, b) and for (b, a): both signs cancel. */
            const double d = x[a] - x[b], exponent = scale * d * d;
            const double value = library_exp(exponent);
            fine = fine && exponent <= 0.0;
            memcpy(line[a] + b, &value, sizeof value);
            memcpy(line[b] + a, &value, sizeof value);
        }
        fine = fine && go_on(&work, 10.0 * (double)a);
    }
    for (Py_ssize_t a = 0; fine && a < n; a++)
        fine = sum_once(line[a], ones, n, sums + a);
    if (fine) {
        PyObject *totals = vector_to_tuple(sums, n);
        result = totals == NULL ? NULL : PyTuple_Pack(2, rows, totals);
        Py_XDECREF(totals);
    }
    Py_XDECREF(rows);
    PyMem_Free(line);
    PyMem_Free(x);
    return result;
}

/* Doubles of an array.array("d"); 0 if it is something else */
int view_row(PyObject *object, Py_ssize_t size, Py_buffer *view)
{
    if (PyObject_GetBuffer(object, view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) {
        PyErr_Clear();
        return 0;
    }
    if (view->format != NULL && strcmp(view->format, "d") == 0 && view->ndim == 1 &&
        view->len == size * (Py_ssize_t)sizeof(double))
        return 1;
    PyBuffer_Release(view);
    return 0;
}

/* (left, right, p, q, g, h): the sum over a < b of the squares of
 * (left[a][b] - p[a] - p[b] + g) (right[a][b] - q[a] - q[b] + h). The rows are arrays with
 * the entries behind the diagonal. */
static PyObject *run_centred_products(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double g, h, total = 0.0, work = 0.0;
    const Py_ssize_t n = names == NULL && count == 6 ? length_of(args[2]) : -1;
    if (n < 1 || n > MOST_TERMS || length_of(args[0]) != n - 1 ||
        length_of(args[1]) != n - 1 ||
        !load_number(args[4], &g) || !load_number(args[5], &h))
        return NULL;
    double *p = doubles(4 * n);
    if (p == NULL)
        return NULL;
    double *q = p + n, *terms = q + n, *ones = terms + n;
    int fine = load_vector(args[2], n, p, 1) && load_vector(args[3], n, q, 1);
    for (Py_ssize_t a = 0; a < n; a++)
        ones[a] = 1.0;
    for (Py_ssize_t a = 0; fine && a < n - 1; a++) {
        const Py_ssize_t size = n - 1 - a;
        Py_buffer left, right;
        double part = 0.0;
        fine = view_row(items_of(args[0])[a], size, &left);
        if (!fine)
            break;
        fine = view_row(items_of(args[1])[a], size, &right);
        if (fine) {
            const double *u = left.buf, *v = right.buf;
            for (Py_ssize_t j = 0; fine && j < size; j++)
                fine = python_power((u[j] - p[a] - p[a + 1 + j] + g) *
                                        (v[j] - q[a] - q[a + 1 + j] + h),
                                    2.0, terms + j) &&
                       moderate(terms[j]);
            PyBuffer_Release(&right);
            fine = fine && sum_once(terms, ones, size, &part) &&
                   go_on(&work, 30.0 * (double)size);
        }
        PyBuffer_Release(&left);
        total += part;
    }
    PyMem_Free(p);
    return fine && moderate(total) ? PyFloat_FromDouble(total) : NULL;
}

/* -- The tails of the normal distribution ------------------------------------------------ */

#define INV_SQRT_TWO 0.7071067811865476
#define INV_SQRT_TWO_REST (-4.833646656726457e-17)
#define TWO_OVER_SQRT_PI 1.1283791670955126
#define FROM_HERE_ON 0.7 /* the size of z from which its second part counts */

/* a * b without a rounding is product + the result, as in _double_double.py */
static double error_of_product(double product, double a, double b)
{
    const double splitter = 134217729.0;
    const double s = splitter * a, a1 = s - (s - a), a2 = a - a1;
    const double t = splitter * b, b1 = t - (t - b), b2 = b - b1;
    return ((a1 * b1 - product) + a1 * b2 + a2 * b1) + a2 * b2;
}

/* (x, mu, sigma, upper): the probability of a value above x, or of one below it */
static PyObject *run_normal_tail(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double x, mu, sigma;
    if (names != NULL || count != 4 || !load_number(args[0], &x) ||
        !load_number(args[1], &mu) || !load_number(args[2], &sigma) || sigma == 0.0 ||
        !PyBool_Check(args[3]))
        return NULL;
    /* z = (x - mu) / sigma in two parts */
    const double difference = x + -mu, moved = difference - x;
    const double left_out = (x - (difference - moved)) + (-mu - moved);
    double high = difference / sigma, low = 0.0;
    if (!(fabs(high) <= 1e300))
        return NULL;
    if (fabs(high) >= FROM_HERE_ON) {
        const double product = high * sigma;
        const double error = error_of_product(product, high, sigma);
        const double rest = (((difference - product) - error) + left_out) / sigma;
        const double total = high + rest;
        low = rest - (total - high);
        high = total;
    }
    if (args[3] == Py_False) {
        high = -high;
        low = -low;
    }
    /* erfc(z / sqrt(2)) / 2; the second part enters through the derivative */
    const double argument = high * INV_SQRT_TWO;
    double value = library_erfc(argument);
    if (!(fabs(argument) < FROM_HERE_ON * INV_SQRT_TWO)) {
        const double error = error_of_product(argument, high, INV_SQRT_TWO);
        const double second = error + high * INV_SQRT_TWO_REST + low * INV_SQRT_TWO;
        if (second != 0.0 && fabs(argument) <= 27.5)
            value -= TWO_OVER_SQRT_PI * library_exp(-argument * argument) * second;
    }
    return PyFloat_FromDouble(0.5 * value);
}

/* -- Clouds of particles ---------------------------------------------------------------- */

/* (matrix, cloud, shifts): A x + b for every x, with sums as the built-in sum forms them;
 * ``shifts`` has one b for every x, or is None */
static PyObject *run_affine_cloud(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a = {0}, cloud = {0}, shifts = {0};
    double work = 0.0, *found = NULL;
    int fine = names == NULL && count == 3 && load_table(args[0], &a, 1) &&
               load_table(args[1], &cloud, 1) && cloud.columns == a.columns;
    if (fine && args[2] != Py_None)
        fine = load_table(args[2], &shifts, 1) && shifts.rows == cloud.rows &&
               shifts.columns == a.rows;
    if (fine)
        found = doubles(cloud.rows * a.rows);
    fine = found != NULL;
    for (Py_ssize_t k = 0; fine && k < cloud.rows; k++) {
        const double *x = cloud.at + k * cloud.columns, *row = a.at;
        for (Py_ssize_t i = 0; i < a.rows; i++, row += a.columns) {
            double total = 0.0 + row[0] * x[0], rest = 0.0;
            for (Py_ssize_t j = 1; j < a.columns; j++)
                PLUS_TERM(total, rest, row[j] * x[j]);
            const double image = WITH_REST(total, rest);
            found[k * a.rows + i] =
                shifts.at == NULL ? image : image + shifts.at[k * a.rows + i];
        }
        fine = go_on(&work, 2.0 * (double)(a.rows * a.columns));
    }
    PyObject *result = fine ? table_to_tuple(found, cloud.rows, a.rows) : NULL;
    PyMem_Free(found);
    PyMem_Free(shifts.at);
    PyMem_Free(cloud.at);
    PyMem_Free(a.at);
    return result;
}

/* -- Indices of sensitivity ----------------------------------------------------------------- */

/* The entries of a vector at some places */
static void picked(double *into, const double *from, const Py_ssize_t *place, Py_ssize_t n)
{
    for (Py_ssize_t k = 0; k < n; k++)
        into[k] = from[place[k]];
}

/* Read whole numbers below ``limit``; 0 if one of them is something else. */
static int load_places(PyObject *object, Py_ssize_t size, Py_ssize_t limit, Py_ssize_t *into)
{
    if (length_of(object) != size)
        return 0;
    for (Py_ssize_t k = 0; k < size; k++) {
        PyObject *item = items_of(object)[k];
        if (!PyLong_CheckExact(item))
            return 0;
        into[k] = PyLong_AsSsize_t(item);
        if (into[k] == -1 && PyErr_Occurred())
            PyErr_Clear();
        if (into[k] < 0 || into[k] >= limit)
            return 0;
    }
    return 1;
}

/* (ya, yb, columns, rows): the first-order and the total indices of Saltelli et al. (2010)
 * from some rows of a design, and the variance. If the variance is zero, the Python function
 * raises the error. */
static PyObject *run_pick_freeze(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 4)
        return NULL;
    const Py_ssize_t size = length_of(args[0]), inputs = length_of(args[2]);
    const Py_ssize_t n = length_of(args[3]);
    if (size < 1 || inputs < 1 || n < 1 || n > MOST_TERMS / 2 || size > PY_SSIZE_T_MAX / 64)
        return NULL;
    double *ya = doubles(7 * n + size + 2 * inputs), work = 0.0;
    Py_ssize_t *place = PyMem_Malloc(sizeof(*place) * (size_t)n);
    PyObject *found = NULL;
    if (ya == NULL || place == NULL)
        goto end;
    double *yb = ya + n, *left = yb + n, *right = left + 2 * n, *ones = right + n;
    double *given = ones + 2 * n, *first = given + size, *total = first + inputs;
    double mean, variance;
    const double all = (double)n;
    if (!load_places(args[3], n, size, place) || !load_vector(args[0], size, given, 1))
        goto end;
    picked(ya, given, place, n);
    if (!load_vector(args[1], size, given, 1))
        goto end;
    picked(yb, given, place, n);
    for (Py_ssize_t k = 0; k < 2 * n; k++)
        ones[k] = 1.0;
    if (!sum_once(ya, ones, 2 * n, &mean))
        goto end;
    mean /= 2.0 * all;
    for (Py_ssize_t k = 0; k < 2 * n; k++)
        left[k] = square(ya[k] - mean);
    if (!sum_once(left, ones, 2 * n, &variance))
        goto end;
    variance /= 2.0 * all;
    if (!(variance > 0.0))
        goto end;
    for (Py_ssize_t i = 0; i < inputs; i++) {
        double value;
        if (!go_on(&work, 20.0 * all) ||
            !load_vector(items_of(args[2])[i], size, given, 1))
            goto end;
        for (Py_ssize_t k = 0; k < n; k++) {
            left[k] = yb[k] - mean;
            right[k] = given[place[k]] - ya[k];
        }
        if (!dot_rounded_once(left, right, n, &value))
            goto end;
        first[i] = value / all / variance;
        for (Py_ssize_t k = 0; k < n; k++)
            left[k] = square(ya[k] - given[place[k]]);
        if (!sum_once(left, ones, n, &value))
            goto end;
        total[i] = 0.5 * value / all / variance;
    }
    found = Py_BuildValue("(NNd)", vector_to_tuple(first, inputs),
                          vector_to_tuple(total, inputs), variance);
end:
    PyMem_Free(place);
    PyMem_Free(ya);
    return found;
}

/* -- Spread and order of a sample ----------------------------------------------------------- */

/* The steps of _scaled_moments in uncertis.stats.descriptive: subtract a refined mean, divide
 * by a power of two so that the largest number lies in [0.5, 1), and add the squares. ``x``
 * becomes the scaled deviations. */
static int scaled_moments(double *x, double *other, Py_ssize_t n, double *total, int *exponent)
{
    double sum, rest, largest = 0.0, squares;
    double *ones = other + n;
    for (Py_ssize_t k = 0; k < n; k++)
        ones[k] = 1.0;
    if (!sum_once(x, ones, n, &sum))
        return 0;
    const double first = sum / (double)n;
    for (Py_ssize_t k = 0; k < n; k++)
        other[k] = x[k] - first;
    if (!sum_once(other, ones, n, &rest))
        return 0;
    const double centre = first + rest / (double)n;
    for (Py_ssize_t k = 0; k < n; k++) {
        x[k] = x[k] - centre;
        largest = fabs(x[k]) > largest ? fabs(x[k]) : largest;
    }
    *exponent = 0;
    if (largest > 0.0)
        frexp(largest, exponent);
    /* The product with a power of two is rounded as ldexp rounds it. */
    const double scale = ldexp(1.0, -*exponent);
    for (Py_ssize_t k = 0; k < n; k++)
        x[k] = x[k] * scale;
    if (!sum_once(x, ones, n, &sum) || !dot_rounded_once(x, x, n, &squares))
        return 0;
    const double found = squares - sum * sum / (double)n;
    *total = found > 0.0 ? found : 0.0;
    return 1;
}

static PyObject *moments_of(PyObject *const *args, Py_ssize_t count, PyObject *names, int all)
{
    const Py_ssize_t n = names == NULL && count == 1 ? length_of(args[0]) : -1;
    double *x = n < 1 || n > MOST_TERMS ? NULL : doubles(3 * n), total;
    int exponent;
    PyObject *found = NULL;
    if (x != NULL && load_vector(args[0], n, x, 1) &&
        scaled_moments(x, x + n, n, &total, &exponent))
        found = all ? Py_BuildValue("(Ndi)", vector_to_tuple(x, n), total, exponent)
                    : Py_BuildValue("(di)", total, exponent);
    PyMem_Free(x);
    return found;
}

/* (sample,): the scaled deviations, the sum of their squares and the exponent */
static PyObject *run_scaled_moments(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return moments_of(args, count, names, 1);
}

/* (sample,): the same without the deviations */
static PyObject *run_squared_spread(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return moments_of(args, count, names, 0);
}

/* A double as an integer without a sign in the same order. The two zeros are equal. */
static inline uint64_t rank_of(double value)
{
    uint64_t bits;
    const double plain = value + 0.0; /* -0.0 becomes 0.0 */
    memcpy(&bits, &plain, sizeof bits);
    return bits ^ (bits >> 63 ? ~(uint64_t)0 : (uint64_t)1 << 63);
}

static inline double of_rank(uint64_t rank)
{
    const uint64_t bits = rank ^ (rank >> 63 ? (uint64_t)1 << 63 : ~(uint64_t)0);
    double value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

/* Sort by eleven binary places after the other, from the last ones on. Places that all numbers
 * share are left out. The sorted ranks are where the result says. */
enum { PLACES = 11, TURNS = 6, HEAPS = 1 << PLACES };
static uint64_t *by_places(uint64_t *given, uint64_t *other, Py_ssize_t n, Py_ssize_t *heaps)
{
    memset(heaps, 0, sizeof(*heaps) * TURNS * HEAPS);
    for (Py_ssize_t k = 0; k < n; k++)
        for (int turn = 0; turn < TURNS; turn++)
            heaps[turn * HEAPS + (given[k] >> (turn * PLACES) & (HEAPS - 1))]++;
    for (int turn = 0; turn < TURNS; turn++) {
        Py_ssize_t *heap = heaps + turn * HEAPS, start = 0;
        const int shift = turn * PLACES;
        if (heap[given[0] >> shift & (HEAPS - 1)] == n)
            continue;
        for (int h = 0; h < HEAPS; h++) {
            const Py_ssize_t many = heap[h];
            heap[h] = start;
            start += many;
        }
        for (Py_ssize_t k = 0; k < n; k++)
            other[heap[given[k] >> shift & (HEAPS - 1)]++] = given[k];
        uint64_t *swap = given;
        given = other;
        other = swap;
    }
    return given;
}

/* (sample,): the numbers in increasing order, as a list. This is sorted() for floats. */
static PyObject *run_sorted_floats(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t n = names == NULL && count == 1 ? length_of(args[0]) : -1;
    if (n < 256 || n > PY_SSIZE_T_MAX / 64)
        return NULL; /* sorted() is as fast */
    PyObject *made = NULL;
    double *x = doubles(3 * n);
    Py_ssize_t *heaps = PyMem_Malloc(sizeof(*heaps) * TURNS * HEAPS);
    if (x != NULL && heaps == NULL)
        PyErr_NoMemory();
    if (x != NULL && heaps != NULL && load_vector(args[0], n, x, 0)) {
        uint64_t *ranks = (uint64_t *)(void *)(x + n);
        for (Py_ssize_t k = 0; k < n; k++)
            ranks[k] = rank_of(x[k]);
        ranks = by_places(ranks, ranks + n, n, heaps);
        made = PyList_New(n);
        Py_ssize_t zero = 0; /* zeros of both signs keep their order */
        for (Py_ssize_t k = 0; made != NULL && k < n; k++) {
            double value = of_rank(ranks[k]);
            if (value == 0.0) {
                while (x[zero] != 0.0)
                    zero++;
                value = x[zero++];
            }
            PyObject *number = PyFloat_FromDouble(value);
            if (number == NULL)
                Py_CLEAR(made);
            else
                PyList_SET_ITEM(made, k, number);
        }
    }
    PyMem_Free(heaps);
    PyMem_Free(x);
    return made;
}

const KernelEntry statistics_kernels[] = {
    {"scaled_moments", run_scaled_moments},
    {"squared_spread", run_squared_spread},
    {"sorted_floats", run_sorted_floats},
    {"average_ranks", run_average_ranks},
    {"positive_sequence", run_positive_sequence},
    {"gaussian_rows", run_gaussian_rows},
    {"unbiased_sums", run_unbiased_sums},
    {"biased_sums", run_biased_sums},
    {"gaussian_gram", run_gaussian_gram},
    {"centred_products", run_centred_products},
    {"normal_tail", run_normal_tail},
    {"affine_cloud", run_affine_cloud},
    {"pick_freeze", run_pick_freeze},
    {NULL, NULL},
};
