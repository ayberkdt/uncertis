/* Gaussian processes with the bits of uncertis.uq.surrogates.gaussian_process. */
#include "kernels.h"
#include "exact.h"

#define ROOT3 0x1.bb67ae8584caap+0 /* math.sqrt(3.0) */
#define ROOT5 0x1.1e3779b97f4a8p+1 /* math.sqrt(5.0) */
#define LOG_TWO_PI 0x1.d67f1c864beb4p+0 /* math.log(2.0 * math.pi) */

/* -- Sums of products as _sumprod forms them ----------------------------------------------
 *
 * Since Python 3.12 this is math.sumprod: a sum of three doubles that takes the exact error
 * of every product along (Ogita, Rump and Oishi 2005, Algorithm 5.10 with K = 3). Its last
 * digit may depend on the order of the terms. So the terms are added in the order of
 * Python, but many sums advance at the same time. Before 3.12 it is math.fsum of the
 * rounded products, for which exact.h has the rule.
 *
 * In both cases a sum has three numbers: high, low and tiny part, or the sum, the sum of
 * the errors and the sum of their sizes. */
typedef struct {
    double *first, *second, *third;
} Sums;

#if PY_VERSION_HEX >= 0x030C0000
#define ADD_PRODUCT(first, second, third, v, w)                                        \
    do {                                                                               \
        const double p_ = (v) * (w), rest_ = fma((v), (w), -p_);                       \
        double high_ = (first), low_ = (second), e1_, e2_, e3_;                        \
        TWO_SUM(high_, p_, e1_);                                                       \
        TWO_SUM(low_, rest_, e2_);                                                     \
        TWO_SUM(low_, e1_, e3_);                                                       \
        (first) = high_;                                                               \
        (second) = low_;                                                               \
        (third) = (third) + e2_ + e3_;                                                 \
    } while (0)
#define END_SUM(first, second, third, terms, value) (*(value) = three(first, second, third), 1)

static inline double three(double high, double low, double tiny)
{
    double rest;
    TWO_SUM(low, high, rest);
    return tiny + rest + low;
}
#else
#define ADD_PRODUCT(first, second, third, v, w)                                        \
    do {                                                                               \
        const double p_ = (v) * (w);                                                   \
        double sum_ = (first), error_;                                                 \
        TWO_SUM(sum_, p_, error_);                                                     \
        (first) = sum_;                                                                \
        (second) += error_;                                                            \
        (third) += fabs(error_);                                                       \
    } while (0)
#define END_SUM(first, second, third, terms, value)                                    \
    settled(first, second, third, (double)(terms) + 8.0, value)
#endif

WITH_FMA
static int add_all(const double *x, const double *y, Py_ssize_t n, double *value)
{
#if PY_VERSION_HEX >= 0x030C0000
    double first = 0.0, second = 0.0, third = 0.0;
    for (Py_ssize_t k = 0; k < n; k++)
        ADD_PRODUCT(first, second, third, x[k], y[k]);
    return END_SUM(first, second, third, n, value);
#else
    return dot_rounded_once(x, y, n, value);
#endif
}

int product_sum(const double *x, const double *y, Py_ssize_t n, double *value)
{
    return add_all(x, y, n, value);
}

/* The values rounded once after their exact sum, like math.fsum(values) */
static int plain_sum(const double *values, const double *ones, Py_ssize_t n, double *value)
{
    return dot_rounded_once(values, ones, n, value);
}

/* Advance the sums j < m by row[j] * factor, or by the squares of row[j]. */
WITH_FMA
static void advance(double *restrict first, double *restrict second, double *restrict third,
                    const double *restrict row, const double *factor, Py_ssize_t m)
{
    if (factor == NULL)
        for (Py_ssize_t j = 0; j < m; j++)
            ADD_PRODUCT(first[j], second[j], third[j], row[j], row[j]);
    else {
        const double w = *factor;
        for (Py_ssize_t j = 0; j < m; j++)
            ADD_PRODUCT(first[j], second[j], third[j], row[j], w);
    }
}

/* out[j] = sum over k from ``start`` to below ``stop`` of rows[k][j] * factors[k * step]
 * for all j < m. ``rows`` is lower triangular, and a sum begins at its diagonal. Without
 * factors the squares of the entries are added. ``room`` has space for 5 n numbers. */
static int column_sums(const double *rows, Py_ssize_t n, Py_ssize_t start, Py_ssize_t stop,
                       Py_ssize_t m, const double *factors, Py_ssize_t step, double *room,
                       double *out)
{
    double *first = room, *second = room + n, *third = room + 2 * n;
    memset(room, 0, sizeof(double) * 3 * (size_t)n);
    for (Py_ssize_t k = start; k < stop; k++)
        advance(first, second, third, rows + k * n, factors == NULL ? NULL : factors + k * step,
                k + 1 < m ? k + 1 : m);
    for (Py_ssize_t j = 0; j < m; j++) {
        if (END_SUM(first[j], second[j], third[j], stop - start, out + j))
            continue;
        double *x = room + 3 * n, *y = room + 4 * n;
        const Py_ssize_t from = j > start ? j : start;
        for (Py_ssize_t k = from; k < stop; k++) {
            x[k] = rows[k * n + j];
            y[k] = factors == NULL ? x[k] : factors[k * step];
        }
        if (!exact_sum(x + from, 1, y + from, stop - from, out + j))
            return 0;
    }
    return 1;
}

/* -- Kernel functions --------------------------------------------------------------------- */

enum family { SQUARED_EXPONENTIAL, MATERN52, MATERN32, UNKNOWN };

static enum family family_of(PyObject *name)
{
    static const char *const known[] = {"squared_exponential", "matern52", "matern32"};
    if (PyUnicode_CheckExact(name))
        for (int k = 0; k < UNKNOWN; k++)
            if (PyUnicode_CompareWithASCIIString(name, known[k]) == 0)
                return (enum family)k;
    return UNKNOWN;
}

/* The correlation at a squared scaled distance, and the factor of its derivative */
static inline double correlation(enum family family, double squared, double *slope)
{
    if (family == SQUARED_EXPONENTIAL)
        return *slope = library_exp(-0.5 * squared);
    const double r = sqrt(squared);
    if (family == MATERN32) {
        const double decay = library_exp(-ROOT3 * r);
        *slope = 3.0 * decay;
        return (1.0 + ROOT3 * r) * decay;
    }
    const double decay = library_exp(-ROOT5 * r);
    *slope = 5.0 / 3.0 * (1.0 + ROOT5 * r) * decay;
    return (1.0 + ROOT5 * r + 5.0 * squared / 3.0) * decay;
}

/* The squares of the scaled differences and their sum; 0 if a number leaves the range */
static int squared_distance(const double *a, const double *b, const double *scales,
                            const double *ones, Py_ssize_t dimension, double *squares,
                            double *total)
{
    int fine = 1;
    for (Py_ssize_t k = 0; k < dimension; k++) {
        squares[k] = square((a[k] - b[k]) / scales[k]);
        fine &= moderate(squares[k]);
    }
    return fine && plain_sum(squares, ones, dimension, total);
}

/* Training points and parameters of the kernel function */
typedef struct {
    Table points;
    enum family family;
    double signal, noise;
    double *scales, *ones; /* ones: as many as points or dimensions, whichever is more */
} Model;

static int load_model(PyObject *points, PyObject *scales, PyObject *signal, PyObject *noise,
                      PyObject *family, Model *model)
{
    memset(model, 0, sizeof *model);
    model->family = family_of(family);
    if (model->family == UNKNOWN || !load_number(signal, &model->signal) ||
        (noise != NULL && !load_number(noise, &model->noise)) ||
        !load_table(points, &model->points, 1))
        return 0;
    const Py_ssize_t n = model->points.rows, d = model->points.columns, more = n > d ? n : d;
    model->scales = n < MOST_TERMS && d < MOST_TERMS ? doubles(d + more) : NULL;
    if (model->scales == NULL || !load_vector(scales, d, model->scales, 1))
        return 0;
    model->ones = model->scales + d;
    for (Py_ssize_t k = 0; k < more; k++)
        model->ones[k] = 1.0;
    for (Py_ssize_t k = 0; k < d; k++)
        if (model->scales[k] == 0.0)
            return 0;
    return 1;
}

static void free_model(Model *model)
{
    PyMem_Free(model->points.at);
    PyMem_Free(model->scales);
}

/* The lower triangle of the kernel matrix. ``squares``, ``values`` and ``slopes`` get the
 * squares of all pairs, the correlations and the factors of their derivatives; the last
 * two may be NULL, and then ``squares`` needs room for one pair. */
static int assemble(const Model *model, double *matrix, double *squares, double *values,
                    double *slopes)
{
    const Py_ssize_t n = model->points.rows, d = model->points.columns;
    double done = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        /* An exponential function takes the time of some twenty products. */
        if (!go_on(&done, (double)i * (double)(d + 20)))
            return 0;
        for (Py_ssize_t j = 0; j < i; j++) {
            double total, slope;
            if (!squared_distance(model->points.at + i * d, model->points.at + j * d,
                                  model->scales, model->ones, d, squares, &total))
                return 0;
            const double value = correlation(model->family, total, &slope);
            matrix[i * n + j] = model->signal * value;
            if (!moderate(matrix[i * n + j]))
                return 0;
            if (values != NULL) {
                values[i * n + j] = value;
                slopes[i * n + j] = slope;
                squares += d;
            }
        }
        matrix[i * n + i] = model->signal + model->noise;
    }
    return 1;
}

/* The inverse of a lower triangular factor. ``room`` as for column_sums */
static int invert_factor(const double *lower, Py_ssize_t n, double *room, double *inverse)
{
    double done = 0.0;
    memset(inverse, 0, sizeof(double) * (size_t)n * (size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) {
        if (!go_on(&done, (double)i * (double)i))
            return 0;
        double *row = inverse + i * n;
        const double inverted = 1.0 / lower[i * n + i];
        if (!column_sums(inverse, n, 0, i, i, lower + i * n, 1, room, row))
            return 0;
        for (Py_ssize_t j = 0; j < i; j++) {
            row[j] = -row[j] * inverted;
            if (!moderate(row[j]))
                return 0;
        }
        row[i] = inverted;
        if (!moderate(inverted))
            return 0;
    }
    return 1;
}

/* Solve lower lower' x = y as _triangular_solve does it. */
static int solve_factored(const double *lower, Py_ssize_t n, const double *y, double *half,
                          double *x)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        double total;
        if (!product_sum(lower + i * n, half, i, &total))
            return 0;
        half[i] = (y[i] - total) / lower[i * n + i];
        if (!moderate(half[i]))
            return 0;
    }
    for (Py_ssize_t i = n - 1; i >= 0; i--) {
        double total = half[i];
        for (Py_ssize_t k = i + 1; k < n; k++)
            total -= lower[k * n + i] * x[k];
        x[i] = total / lower[i * n + i];
        if (!moderate(x[i]))
            return 0;
    }
    return 1;
}

/* The likelihood and the sums of its gradient. ``work`` has room for 6 n^2 + 9 n numbers
 * and for the squares of all pairs. */
static int likelihood(const Model *model, const double *y, double *work, double *value,
                      double *trace, double *signal_sum, double *axis_sums)
{
    const Py_ssize_t n = model->points.rows, d = model->points.columns, cells = n * n;
    double *matrix = work, *lower = work + cells, *inverse = work + 2 * cells;
    double *values = work + 3 * cells, *slopes = work + 4 * cells;
    double *room = work + 5 * cells, *alpha = room + 5 * n, *half = alpha + n;
    double *line = half + n, *spare = line + n, *squares = spare + n;
    double total, done = 0.0;
    if (!assemble(model, matrix, squares, values, slopes) || !factor(matrix, n, lower) ||
        !solve_factored(lower, n, y, half, alpha))
        return 0;
    for (Py_ssize_t i = 0; i < n; i++)
        line[i] = library_log(lower[i * n + i]);
    if (!plain_sum(line, model->ones, n, &total))
        return 0;
    const double log_determinant = 2.0 * total;
    if (!product_sum(y, alpha, n, &total))
        return 0;
    *value = -0.5 * total;
    *value += -0.5 * log_determinant - 0.5 * (double)n * LOG_TWO_PI;
    if (!invert_factor(lower, n, room, inverse) ||
        !column_sums(inverse, n, 0, n, n, NULL, 0, room, line))
        return 0;
    for (Py_ssize_t a = 0; a < n; a++) {
        line[a] = alpha[a] * alpha[a] - line[a];
        if (!moderate(line[a]))
            return 0;
    }
    if (!plain_sum(line, model->ones, n, trace))
        return 0;
    *signal_sum = 0.0;
    for (Py_ssize_t axis = 0; axis < d; axis++)
        axis_sums[axis] = 0.0;
    for (Py_ssize_t b = 1; b < n; b++) {
        if (!go_on(&done, (double)(n - b + d) * (double)b) ||
            !column_sums(inverse, n, b, n, b, inverse + b, n, room, line))
            return 0;
        for (Py_ssize_t a = 0; a < b; a++) {
            const double weight = alpha[a] * alpha[b] - line[a];
            *signal_sum = *signal_sum + weight * values[b * n + a];
            spare[a] = weight * slopes[b * n + a];
        }
        for (Py_ssize_t axis = 0; axis < d; axis++) {
            double sum = axis_sums[axis];
            for (Py_ssize_t a = 0; a < b; a++)
                sum = sum + spare[a] * squares[a * d + axis];
            axis_sums[axis] = sum;
        }
        squares += b * d;
    }
    int fine = *value - *value == 0.0 && *signal_sum - *signal_sum == 0.0;
    for (Py_ssize_t axis = 0; axis < d; axis++)
        fine = fine && axis_sums[axis] - axis_sums[axis] == 0.0;
    return fine;
}

/* -- Kernels ------------------------------------------------------------------------------ */

/* (points, targets, scales, signal, noise, family): value, trace, signal sum, axis sums */
static PyObject *run_likelihood(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Model model;
    if (count != 6 || names != NULL)
        return NULL;
    PyObject *result = NULL;
    double *work = NULL;
    if (load_model(args[0], args[2], args[3], args[4], args[5], &model)) {
        const Py_ssize_t n = model.points.rows, d = model.points.columns;
        const double cells = (double)n * (double)n;
        if (cells * (5.0 + (double)d) < 1e9)
            work = doubles(5 * n * n + 10 * n + d + n * (n - 1) / 2 * d);
        if (work != NULL) {
            double value, trace, signal_sum, *y = work, *axis_sums = work + n;
            int fine = load_vector(args[1], n, y, 1);
            if (fine)
                UNLOCKED_IF(cells * (double)n > LONG_WORK,
                            fine = likelihood(&model, y, axis_sums + d, &value, &trace,
                                              &signal_sum, axis_sums));
            PyObject *sums = fine ? PyList_New(d) : NULL;
            for (Py_ssize_t k = 0; sums != NULL && k < d; k++) {
                PyObject *number = PyFloat_FromDouble(axis_sums[k]);
                if (number == NULL)
                    Py_CLEAR(sums);
                else
                    PyList_SET_ITEM(sums, k, number);
            }
            if (sums != NULL)
                result = Py_BuildValue("(dddN)", value, trace, signal_sum, sums);
        }
    }
    PyMem_Free(work);
    free_model(&model);
    return result;
}

/* (family, point, points, scales, signal): the covariances of one point with the others */
static PyObject *run_covariances(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Model model;
    if (count != 5 || names != NULL)
        return NULL;
    PyObject *result = NULL;
    double *point = NULL;
    if (load_model(args[2], args[3], args[4], NULL, args[0], &model)) {
        const Py_ssize_t n = model.points.rows, d = model.points.columns;
        point = doubles(2 * d + n);
        int fine = point != NULL && load_vector(args[1], d, point, 1);
        double *squares = point + d, *found = squares + d;
        for (Py_ssize_t k = 0; fine && k < n; k++) {
            double total, slope;
            fine = squared_distance(point, model.points.at + k * d, model.scales, model.ones, d,
                                    squares, &total);
            if (fine) {
                found[k] = model.signal * correlation(model.family, total, &slope);
                fine = moderate(found[k]);
            }
        }
        if (fine)
            result = vector_to_tuple(found, n);
    }
    PyMem_Free(point);
    free_model(&model);
    return result;
}

/* The rows of a lower triangle as a list of lists */
static PyObject *triangle_to_lists(const double *from, Py_ssize_t n)
{
    PyObject *made = PyList_New(n);
    for (Py_ssize_t i = 0; made != NULL && i < n; i++) {
        PyObject *line = PyList_New(i + 1);
        if (line != NULL)
            PyList_SET_ITEM(made, i, line);
        for (Py_ssize_t j = 0; line != NULL && j <= i; j++) {
            PyObject *value = PyFloat_FromDouble(from[i * n + j]);
            if (value == NULL)
                line = NULL;
            else
                PyList_SET_ITEM(line, j, value);
        }
        if (line == NULL)
            Py_CLEAR(made);
    }
    return made;
}

/* (points, scales, signal, noise, family): the lower triangle of the kernel matrix */
static PyObject *run_matrix(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Model model;
    if (count != 5 || names != NULL)
        return NULL;
    PyObject *result = NULL;
    double *matrix = NULL;
    if (load_model(args[0], args[1], args[2], args[3], args[4], &model)) {
        const Py_ssize_t n = model.points.rows;
        matrix = doubles(n * n + model.points.columns);
        if (matrix != NULL && assemble(&model, matrix, matrix + n * n, NULL, NULL))
            result = triangle_to_lists(matrix, n);
    }
    PyMem_Free(matrix);
    free_model(&model);
    return result;
}

/* A lower triangle given by rows that may be longer; NULL if it is something else */
static double *load_lower(PyObject *object, Py_ssize_t *size)
{
    const Py_ssize_t n = *size = length_of(object);
    double *found = n < 1 || n > 30000 ? NULL : doubles(n * n);
    if (found != NULL && !load_triangle(object, n, LOWER, 0, found)) {
        PyMem_Free(found);
        return NULL;
    }
    return found;
}

static int regular(const double *lower, Py_ssize_t n)
{
    for (Py_ssize_t i = 0; i < n; i++)
        if (lower[i * n + i] == 0.0)
            return 0;
    return 1;
}

/* (rows): the factor of Cholesky as a list of rows of growing length */
static PyObject *run_factor_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Py_ssize_t n;
    double *matrix = count == 1 && names == NULL ? load_lower(args[0], &n) : NULL;
    if (matrix == NULL)
        return NULL;
    PyObject *result = NULL;
    double *lower = doubles(n * n);
    if (lower != NULL) {
        int fine;
        UNLOCKED_IF((double)n * (double)n * (double)n > 6 * LONG_WORK,
                    fine = factor(matrix, n, lower));
        if (fine)
            result = triangle_to_lists(lower, n);
    }
    PyMem_Free(lower);
    PyMem_Free(matrix);
    return result;
}

/* The largest sum of sizes in a row of a symmetric matrix given by its lower triangle */
static int row_norm(const double *lower, Py_ssize_t n, const double *ones, double *line,
                    double *largest)
{
    *largest = -INFINITY;
    for (Py_ssize_t a = 0; a < n; a++) {
        double total;
        for (Py_ssize_t b = 0; b < n; b++)
            line[b] = fabs(a > b ? lower[a * n + b] : lower[b * n + a]);
        if (!plain_sum(line, ones, n, &total))
            return 0;
        if (total > *largest)
            *largest = total;
    }
    return 1;
}

static int condition_number(const double *matrix, const double *lower, Py_ssize_t n,
                            double *work, double *value)
{
    double *inverse = work, *precision = work + n * n, *room = precision + n * n;
    double *ones = room + 5 * n, *line = ones + n, first, second, done = 0.0;
    for (Py_ssize_t k = 0; k < n; k++)
        ones[k] = 1.0;
    if (!row_norm(matrix, n, ones, line, &first) || !invert_factor(lower, n, room, inverse))
        return 0;
    for (Py_ssize_t b = 0; b < n; b++) {
        if (!go_on(&done, (double)(n - b) * (double)(b + 1)) ||
            !column_sums(inverse, n, b, n, b + 1, inverse + b, n, room, precision + b * n))
            return 0;
        for (Py_ssize_t a = 0; a <= b; a++)
            if (!moderate(precision[b * n + a]))
                return 0;
    }
    if (!row_norm(precision, n, ones, line, &second))
        return 0;
    *value = first * second;
    return *value - *value == 0.0;
}

/* (rows, lower): the condition number of the matrix in the maximum norm of its rows */
static PyObject *run_condition(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Py_ssize_t n, size;
    double *matrix = count == 2 && names == NULL ? load_lower(args[0], &n) : NULL;
    if (matrix == NULL)
        return NULL;
    double *lower = load_lower(args[1], &size), *work = NULL, value;
    if (lower != NULL && size == n)
        work = doubles(2 * n * n + 7 * n);
    int fine = work != NULL && regular(lower, n);
    if (fine)
        UNLOCKED_IF((double)n * (double)n * (double)n > LONG_WORK,
                    fine = condition_number(matrix, lower, n, work, &value));
    PyMem_Free(work);
    PyMem_Free(lower);
    PyMem_Free(matrix);
    return fine ? PyFloat_FromDouble(value) : NULL;
}

/* (lower): the columns of the inverse of a factor, from the diagonal down, as lists */
static PyObject *run_inverse_columns(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Py_ssize_t n;
    double *lower = count == 1 && names == NULL ? load_lower(args[0], &n) : NULL;
    if (lower == NULL)
        return NULL;
    PyObject *result = NULL;
    double *inverse = regular(lower, n) ? doubles(n * n + 5 * n) : NULL;
    int fine = inverse != NULL;
    if (fine)
        UNLOCKED_IF((double)n * (double)n * (double)n > LONG_WORK,
                    fine = invert_factor(lower, n, inverse + n * n, inverse));
    if (fine)
        result = PyList_New(n);
    for (Py_ssize_t j = 0; result != NULL && j < n; j++) {
        PyObject *column = PyList_New(n - j);
        if (column != NULL)
            PyList_SET_ITEM(result, j, column);
        for (Py_ssize_t k = j; column != NULL && k < n; k++) {
            PyObject *value = PyFloat_FromDouble(inverse[k * n + j]);
            if (value == NULL)
                column = NULL;
            else
                PyList_SET_ITEM(column, k - j, value);
        }
        if (column == NULL)
            Py_CLEAR(result);
    }
    PyMem_Free(inverse);
    PyMem_Free(lower);
    return result;
}

/* -- Polynomial chaos -------------------------------------------------------------------- */

/* The orthonormal polynomials of the degrees 0 to ``degree`` at x */
static void hermite(double x, Py_ssize_t degree, double *value)
{
    value[0] = 1.0;
    if (degree >= 1)
        value[1] = x;
    for (Py_ssize_t n = 1; n < degree; n++)
        value[n + 1] = (x * value[n] - sqrt((double)n) * value[n - 1]) / sqrt((double)(n + 1));
}

static void legendre(double x, Py_ssize_t degree, double *value)
{
    value[0] = 1.0;
    if (degree >= 1)
        value[1] = x;
    for (Py_ssize_t n = 1; n < degree; n++)
        value[n + 1] = ((double)(2 * n + 1) * x * value[n] - (double)n * value[n - 1]) /
                       (double)(n + 1);
    for (Py_ssize_t n = 0; n <= degree; n++)
        value[n] = sqrt((double)(2 * n + 1)) * value[n];
}

/* (point, basis, indices, degree): for every multi-index the product of the polynomials of
 * the single variables */
static PyObject *run_basis_row(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t d = names == NULL && count == 4 ? length_of(args[0]) : -1;
    const Py_ssize_t terms = d < 1 ? -1 : length_of(args[2]);
    if (terms < 0 || !PyUnicode_CheckExact(args[1]) || !PyLong_CheckExact(args[3]))
        return NULL;
    const long degree = PyLong_AsLong(args[3]);
    if (degree < 0 || degree > 1000 || d > 100000) {
        PyErr_Clear();
        return NULL;
    }
    const int is_hermite = PyUnicode_CompareWithASCIIString(args[1], "hermite") == 0;
    const Py_ssize_t wide = degree + 1;
    double *point = doubles(d + d * wide + terms);
    if (point == NULL)
        return NULL;
    double *table = point + d, *row = table + d * wide;
    int fine = load_vector(args[0], d, point, 1);
    for (Py_ssize_t i = 0; fine && i < d; i++)
        (is_hermite ? hermite : legendre)(point[i], degree, table + i * wide);
    for (Py_ssize_t k = 0; fine && k < d * wide; k++)
        fine = moderate(table[k]);
    for (Py_ssize_t t = 0; fine && t < terms; t++) {
        PyObject *index = items_of(args[2])[t];
        double product = 1.0;
        fine = length_of(index) == d;
        for (Py_ssize_t i = 0; fine && i < d; i++) {
            PyObject *part = items_of(index)[i];
            const long a = PyLong_CheckExact(part) ? PyLong_AsLong(part) : -1;
            fine = a >= 0 && a <= degree;
            if (fine && a > 0)
                product *= table[i * wide + a];
        }
        row[t] = product;
        fine = fine && moderate(product);
    }
    PyErr_Clear(); /* an integer that is too long */
    PyObject *result = fine ? vector_to_tuple(row, terms) : NULL;
    PyMem_Free(point);
    return result;
}

const KernelEntry surrogate_kernels[] = {
    {"gp_likelihood", run_likelihood},
    {"gp_covariances", run_covariances},
    {"gp_matrix", run_matrix},
    {"gp_factor", run_factor_rows},
    {"gp_inverse_columns", run_inverse_columns},
    {"gp_condition", run_condition},
    {"basis_row", run_basis_row},
    {NULL, NULL},
};
