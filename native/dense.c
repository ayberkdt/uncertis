/* Dense linear algebra with the bits of uncertis.numerics.linalg.
 *
 * Every routine follows its Python counterpart operation by operation. Two things differ:
 * inner products are added in another order, which cannot be seen because they are rounded
 * once (exact.h), and triangular systems with a unit vector skip the terms that are zero.
 * Wherever Python would raise an error, or a number leaves the range in which exact.h is
 * valid, the routine returns 0 and the Python function decides what happens. */
#include "kernels.h"
#include "exact.h"

/* -- Products ------------------------------------------------------------------- */

/* Columns that are treated together. */
#define WIDE 8
/* Triangular systems with this number of right-hand sides or less are solved one after the
 * other, which takes less time. */
#ifndef FEW
#define FEW 4
#endif

/* out = a b for a (rows x inner) and b (inner x columns); 0 if there is no memory or if the
 * user wants to stop.
 *
 * The sizes of the errors are not added up here. Every partial sum of row i and column j
 * is at most R C with R = sum of |a_ik| over k and C = max of |b_kj| over k, up to
 * rounding, so the errors together are at most n u R C. ``settled`` gets twice that.
 *
 * R C has to be formed first: n u R is zero for numbers near the lower end of the range. If
 * n u R C is below 2^-1021, then so are the errors and their sums, which are exact there. */
FOR_THIS_PROCESSOR
static int multiply(const double *restrict a, Py_ssize_t rows, Py_ssize_t inner,
                    const double *restrict b, Py_ssize_t columns, double *restrict out)
{
    double *packed = malloc(sizeof(double) * (WIDE * (size_t)inner + (size_t)rows));
    if (packed == NULL)
        return 0;
    const double units = (double)inner * DBL_EPSILON;
    double *weight = packed + WIDE * inner, work = 0.0;
    int fine = 1;
    for (Py_ssize_t i = 0; i < rows; i++) {
        double total = 0.0;
        for (Py_ssize_t k = 0; k < inner; k++)
            total += fabs(a[i * inner + k]);
        weight[i] = total;
    }
    for (Py_ssize_t first = 0; fine && first < columns; first += WIDE) {
        const Py_ssize_t width = columns - first < WIDE ? columns - first : WIDE;
        double largest[WIDE] = {0.0};
        fine = go_on(&work, WIDE * (double)rows * (double)inner);
        /* The columns first, first + 1, ... side by side; missing ones are zero. */
        for (Py_ssize_t k = 0; k < inner; k++) {
            double *line = packed + k * WIDE;
            for (Py_ssize_t j = 0; j < WIDE; j++) {
                line[j] = j < width ? b[k * columns + first + j] : 0.0;
                if (fabs(line[j]) > largest[j])
                    largest[j] = fabs(line[j]);
            }
        }
        for (Py_ssize_t i = 0; fine && i < rows; i++) {
            const double *row = a + i * inner;
            double s[WIDE], c[WIDE];
            for (int j = 0; j < WIDE; j++)
                s[j] = c[j] = 0.0;
            for (Py_ssize_t k = 0; k < inner; k++)
                for (int j = 0; j < WIDE; j++) {
                    const double p = row[k] * packed[k * WIDE + j];
                    double error;
                    TWO_SUM(s[j], p, error);
                    c[j] += error;
                }
            double *target = out + i * columns + first;
            for (Py_ssize_t j = 0; j < width; j++)
                if (!settled(s[j], c[j], weight[i] * largest[j] * units, (double)inner,
                             target + j) &&
                    !exact_sum(packed + j, WIDE, row, inner, target + j))
                    fine = 0;
        }
    }
    free(packed);
    return fine;
}

static void transpose_into(const double *restrict a, Py_ssize_t rows, Py_ssize_t columns,
                           double *restrict out)
{
    for (Py_ssize_t i = 0; i < rows; i++)
        for (Py_ssize_t j = 0; j < columns; j++)
            out[j * rows + i] = a[i * columns + j];
}

/* -- Triangular systems ----------------------------------------------------------- */

/* L x = b, with L and x from the row ``first`` on, where b has its first entry. */
FOR_THIS_PROCESSOR
static int forward(const double *lower, Py_ssize_t size, Py_ssize_t first, const double *b,
                   double *x)
{
    for (Py_ssize_t i = first; i < size; i++) {
        const double *row = lower + i * size;
        double total;
        if (row[i] == 0.0 || !dot_rounded_once(row + first, x + first, i - first, &total))
            return 0;
        x[i] = (b[i] - total) / row[i];
        if (!moderate(x[i]))
            return 0;
    }
    return 1;
}

FOR_THIS_PROCESSOR
static int backward(const double *upper, Py_ssize_t size, const double *b, double *x)
{
    for (Py_ssize_t i = size - 1; i >= 0; i--) {
        const double *row = upper + i * size;
        double total;
        if (row[i] == 0.0 ||
            !dot_rounded_once(row + i + 1, x + i + 1, size - i - 1, &total))
            return 0;
        x[i] = (b[i] - total) / row[i];
        if (!moderate(x[i]))
            return 0;
    }
    return 1;
}

/* One step for WIDE vectors side by side: x[j] = (x[j] - sum of row[k] known[k, j]) / pivot.
 * ``largest`` has the largest known number of each vector. The bound for the errors is the
 * one of ``multiply``. */
static ALWAYS_INLINE int step_wide(const double *restrict row, const double *restrict known,
                                   Py_ssize_t terms, double pivot, double *restrict x,
                                   double *restrict largest)
{
    double s[WIDE], c[WIDE], weight = 0.0;
    for (int j = 0; j < WIDE; j++)
        s[j] = c[j] = 0.0;
    for (Py_ssize_t k = 0; k < terms; k++) {
        weight += fabs(row[k]);
        for (int j = 0; j < WIDE; j++) {
            const double p = row[k] * known[k * WIDE + j];
            double error;
            TWO_SUM(s[j], p, error);
            c[j] += error;
        }
    }
    const double units = (double)terms * DBL_EPSILON;
    for (int j = 0; j < WIDE; j++) {
        double total;
        if (!settled(s[j], c[j], weight * largest[j] * units, (double)terms, &total) &&
            !exact_sum(known + j, WIDE, row, terms, &total))
            return 0;
        x[j] = (x[j] - total) / pivot;
        if (!moderate(x[j]))
            return 0;
        if (fabs(x[j]) > largest[j])
            largest[j] = fabs(x[j]);
    }
    return 1;
}

/* ``forward`` and ``backward`` for WIDE vectors, whose components i are x[i * WIDE] and the
 * following numbers. All components before the row ``first`` are zero. */
FOR_THIS_PROCESSOR
static int forward_wide(const double *lower, Py_ssize_t size, Py_ssize_t first, double *x)
{
    double largest[WIDE] = {0.0};
    for (Py_ssize_t i = first; i < size; i++) {
        const double *row = lower + i * size;
        if (row[i] == 0.0 || !step_wide(row + first, x + first * WIDE, i - first, row[i],
                                        x + i * WIDE, largest))
            return 0;
    }
    return 1;
}

FOR_THIS_PROCESSOR
static int backward_wide(const double *upper, Py_ssize_t size, double *x)
{
    double largest[WIDE] = {0.0};
    for (Py_ssize_t i = size - 1; i >= 0; i--) {
        const double *row = upper + i * size;
        if (row[i] == 0.0 || !step_wide(row + i + 1, x + (i + 1) * WIDE, size - i - 1, row[i],
                                        x + i * WIDE, largest))
            return 0;
    }
    return 1;
}

/* The factor of Cholesky of a, of which only the lower triangle is read. */
FOR_THIS_PROCESSOR
enum factored factor(const double *a, Py_ssize_t size, double *lower)
{
    double work = 0.0;
    memset(lower, 0, sizeof(double) * (size_t)size * (size_t)size);
    for (Py_ssize_t i = 0; i < size; i++) {
        double *row = lower + i * size;
        double total;
        if (!go_on(&work, 0.5 * (double)i * (double)i))
            return STOPPED;
        for (Py_ssize_t j = 0; j < i; j++) {
            const double *other = lower + j * size;
            if (!dot_rounded_once(row, other, j, &total))
                return STOPPED;
            row[j] = (a[i * size + j] - total) / other[j];
            if (!moderate(row[j]))
                return STOPPED;
        }
        if (!dot_rounded_once(row, row, i, &total))
            return STOPPED;
        const double rest = a[i * size + i] - total;
        if (!(rest > 0.0))
            return rest <= 0.0 ? NO_FACTOR : STOPPED;
        row[i] = sqrt(rest);
    }
    return FACTORED;
}

/* The mean of X and X', where L L' X = I. ``work`` has room for 2 size^2 + WIDE size
 * numbers. */
FOR_THIS_PROCESSOR
static int invert(const double *lower, Py_ssize_t size, double *work, double *inverse)
{
    double *upper = work, *columns = work + size * size, *x = columns + size * size;
    double done = 0.0;
    for (Py_ssize_t i = 0; i < size; i++)
        if (!(lower[i * size + i] > 0.0))
            return 0;
    transpose_into(lower, size, size, upper);
    Py_ssize_t first = 0;
    for (; size - first > FEW; first += WIDE) {
        const Py_ssize_t width = size - first < WIDE ? size - first : WIDE;
        memset(x, 0, sizeof(double) * WIDE * (size_t)size);
        for (Py_ssize_t j = 0; j < width; j++)
            x[(first + j) * WIDE + j] = 1.0;
        if (!go_on(&done, WIDE * (double)size * (double)size) ||
            !forward_wide(lower, size, first, x) || !backward_wide(upper, size, x))
            return 0;
        for (Py_ssize_t j = 0; j < width; j++)
            for (Py_ssize_t i = 0; i < size; i++)
                columns[(first + j) * size + i] = x[i * WIDE + j];
    }
    for (; first < size; first++) {
        double *column = columns + first * size;
        memset(column, 0, sizeof(double) * (size_t)size);
        column[first] = 1.0;
        /* ``forward`` and ``backward`` read b[i] before they write x[i]. */
        if (!forward(lower, size, first, column, column) ||
            !backward(upper, size, column, column))
            return 0;
    }
    for (Py_ssize_t i = 0; i < size; i++)
        for (Py_ssize_t j = 0; j < size; j++)
            inverse[i * size + j] = 0.5 * (columns[j * size + i] + columns[i * size + j]);
    return 1;
}

/* -- Elimination ------------------------------------------------------------------- */

/* Eliminate below the diagonal with the largest pivot of every column. ``threshold``
 * is the size at which a pivot counts as zero. Return the number of exchanged rows, or
 * SINGULAR for a pivot that counts as zero, or INTERRUPTED if the user wants to stop and if
 * a number is missing. */
enum { INTERRUPTED = -1, SINGULAR = -2 };
FOR_THIS_PROCESSOR
static Py_ssize_t eliminate(double *work, Py_ssize_t rows, Py_ssize_t columns,
                            double threshold, double **line)
{
    Py_ssize_t swaps = 0;
    double done = 0.0;
    for (Py_ssize_t i = 0; i < rows; i++)
        line[i] = work + i * columns;
    for (Py_ssize_t k = 0; k < rows; k++) {
        if (!go_on(&done, (double)(rows - k) * (double)(columns - k)))
            return INTERRUPTED;
        Py_ssize_t best = k;
        double largest = fabs(line[k][k]);
        for (Py_ssize_t i = k + 1; i < rows; i++)
            if (fabs(line[i][k]) > largest) {
                largest = fabs(line[i][k]);
                best = i;
            }
        if (!(largest > threshold))
            return largest <= threshold ? SINGULAR : INTERRUPTED;
        if (best != k) {
            double *swap = line[k];
            line[k] = line[best];
            line[best] = swap;
            swaps++;
        }
        const double *restrict pivot = line[k];
        for (Py_ssize_t i = k + 1; i < rows; i++) {
            double *restrict target = line[i];
            const double ratio = target[k] / pivot[k];
            /* target[k] is not read again. */
            if (ratio != 0.0)
                for (Py_ssize_t j = k + 1; j < columns; j++)
                    target[j] = target[j] - ratio * pivot[j];
        }
    }
    return swaps;
}

/* -- Norms as Python forms them ----------------------------------------------------- */

/* math.hypot(x[0], x[step], ...) of the interpreter this file is compiled for; the module compares
 * it with math.hypot when it is loaded. -1 if Python has to form it */
static double norm(const double *x, Py_ssize_t step, Py_ssize_t size)
{
    return length_as_python(x, step, size, PY_VERSION_HEX < 0x030C0000);
}

/* -- Eigenvalues -------------------------------------------------------------------- */

/* Cyclic Jacobi rotations of the scaled matrix a; v gets the vectors as rows.
 * ``list`` and ``ones`` have room for size^2 numbers. 1: converged, 0: not. */
FOR_THIS_PROCESSOR
static int rotate_symmetric(double *a, double *v, Py_ssize_t size, double tolerance,
                            Py_ssize_t sweeps, double *list, double *ones)
{
    const Py_ssize_t cells = size * size;
    double total, done = 0.0;
    memset(v, 0, sizeof(double) * (size_t)cells);
    for (Py_ssize_t i = 0; i < size; i++)
        v[i * size + i] = 1.0;
    for (Py_ssize_t k = 0; k < cells; k++)
        ones[k] = 1.0;
    if (!dot_rounded_once(a, a, cells, &total))
        return 0;
    double scale = sqrt(total);
    if (!(scale > 1e-300))
        scale = 1e-300;
    for (Py_ssize_t sweep = 0; sweep < sweeps; sweep++) {
        Py_ssize_t count = 0;
        for (Py_ssize_t i = 0; i < size; i++)
            for (Py_ssize_t j = 0; j < size; j++)
                if (i != j)
                    list[count++] = square(a[i * size + j]);
        if (!dot_rounded_once(list, ones, count, &total))
            return 0;
        if (sqrt(total) <= tolerance * scale)
            return 1;
        for (Py_ssize_t p = 0; p < size - 1; p++) {
            if (!go_on(&done, 3.0 * (double)size * (double)(size - p)))
                return 0;
            for (Py_ssize_t q = p + 1; q < size; q++) {
                double *restrict ap = a + p * size, *restrict aq = a + q * size;
                if (ap[q] == 0.0)
                    continue;
                const double theta = (aq[q] - ap[p]) / (2.0 * ap[q]);
                const double t =
                    copysign(1.0, theta) / (fabs(theta) + sqrt(theta * theta + 1.0));
                const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (Py_ssize_t k = 0; k < size; k++) {
                    double *row = a + k * size;
                    const double x = row[p], y = row[q];
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                for (Py_ssize_t k = 0; k < size; k++) {
                    const double x = ap[k], y = aq[k];
                    ap[k] = c * x - s * y;
                    aq[k] = s * x + c * y;
                }
                double *restrict vp = v + p * size, *restrict vq = v + q * size;
                for (Py_ssize_t k = 0; k < size; k++) {
                    const double x = vp[k], y = vq[k];
                    vp[k] = c * x - s * y;
                    vq[k] = s * x + c * y;
                }
            }
        }
    }
    return 0;
}

/* -- Singular values ---------------------------------------------------------------- */

/* One-sided Jacobi rotations of columns stored as rows of length ``rows``. Return the
 * number of sweeps, or 0. ``norms`` has room for 2 columns numbers. */
FOR_THIS_PROCESSOR
static Py_ssize_t rotate_columns(double *a, Py_ssize_t rows, Py_ssize_t columns, double *v,
                                 double tolerance, Py_ssize_t sweeps, Py_ssize_t late,
                                 double *norms)
{
    double *doubts = norms + columns, done = 0.0;
    int doubtful = 0;
    memset(v, 0, sizeof(double) * (size_t)columns * (size_t)columns);
    for (Py_ssize_t j = 0; j < columns; j++) {
        v[j * columns + j] = 1.0;
        if (!dot_rounded_once(a + j * rows, a + j * rows, rows, norms + j))
            return 0;
    }
    for (Py_ssize_t sweep = 1; sweep <= sweeps; sweep++) {
        int rotated = 0;
        if (sweep == late) {
            doubtful = columns > 0;
            for (Py_ssize_t j = 0; j < columns; j++)
                doubts[j] = DBL_EPSILON * sqrt(norms[j]);
        }
        for (Py_ssize_t p = 0; p < columns - 1; p++) {
            if (!go_on(&done, (double)(3 * rows + columns) * (double)(columns - p)))
                return 0;
            for (Py_ssize_t q = p + 1; q < columns; q++) {
                const double alpha = norms[p], beta = norms[q];
                if (alpha == 0.0 || beta == 0.0)
                    continue;
                double *restrict ap = a + p * rows, *restrict aq = a + q * rows;
                const double limit = tolerance * sqrt(alpha) * sqrt(beta);
                double gamma;
                const int found = dot_unless_small(ap, aq, rows, limit, &gamma);
                if (found == 0)
                    return 0;
                if (found == 2 || fabs(gamma) <= limit)
                    continue;
                rotated = 1;
                double pair[2] = {1.0, (beta - alpha) / (2.0 * gamma)};
                const double zeta = pair[1];
                const double t = copysign(1.0, zeta) / (fabs(zeta) + norm(pair, 1, 2));
                pair[1] = t;
                const double c = 1.0 / norm(pair, 1, 2), s = c * t;
                for (Py_ssize_t k = 0; k < rows; k++) {
                    const double x = ap[k], y = aq[k];
                    ap[k] = c * x - s * y;
                    aq[k] = s * x + c * y;
                }
                double *restrict vp = v + p * columns, *restrict vq = v + q * columns;
                for (Py_ssize_t k = 0; k < columns; k++) {
                    const double x = vp[k], y = vq[k];
                    vp[k] = c * x - s * y;
                    vq[k] = s * x + c * y;
                }
                if (!dot_rounded_once(ap, ap, rows, norms + p) ||
                    !dot_rounded_once(aq, aq, rows, norms + q))
                    return 0;
                if (doubtful) {
                    const double first = doubts[p] + DBL_EPSILON * sqrt(alpha);
                    const double second = doubts[q] + DBL_EPSILON * sqrt(beta);
                    doubts[p] = c * first + fabs(s) * second;
                    doubts[q] = fabs(s) * first + c * second;
                    if (norms[p] <= square(doubts[p])) {
                        memset(ap, 0, sizeof(double) * (size_t)rows);
                        norms[p] = 0.0;
                    }
                    if (norms[q] <= square(doubts[q])) {
                        memset(aq, 0, sizeof(double) * (size_t)rows);
                        norms[q] = 0.0;
                    }
                }
            }
        }
        if (!rotated)
            return sweep;
    }
    return 0;
}

/* -- Reflections -------------------------------------------------------------------- */

/* column -= 2 (vector' column) vector */
static int reflect(const double *restrict vector, double *restrict column, Py_ssize_t size)
{
    double total;
    if (!dot_rounded_once(vector, column, size, &total))
        return 0;
    const double projection = 2.0 * total;
    if (projection != 0.0)
        for (Py_ssize_t k = 0; k < size; k++)
            column[k] = column[k] - projection * vector[k];
    return 1;
}

/* Reflections of Householder that turn the first ``columns`` columns of a, stored as rows,
 * into a triangle. They are applied to all columns, and ``vectors`` gets them. */
FOR_THIS_PROCESSOR
static int reduce_columns(double *a, Py_ssize_t rows, Py_ssize_t columns, Py_ssize_t all,
                          double *vectors)
{
    double done = 0.0;
    memset(vectors, 0, sizeof(double) * (size_t)rows * (size_t)columns);
    for (Py_ssize_t k = 0; k < columns; k++) {
        const Py_ssize_t size = rows - k;
        double *vector = vectors + k * rows + k;
        const double length = norm(a + k * rows + k, 1, size);
        if (length < 0.0 || !go_on(&done, 2.0 * (double)size * (double)(all - k)))
            return 0;
        if (length == 0.0)
            continue;
        memcpy(vector, a + k * rows + k, sizeof(double) * (size_t)size);
        vector[0] -= vector[0] >= 0.0 ? -length : length;
        const double own = norm(vector, 1, size);
        if (!(own > 0.0))
            return 0;
        for (Py_ssize_t i = 0; i < size; i++)
            vector[i] = vector[i] / own;
        for (Py_ssize_t j = k; j < all; j++)
            if (!reflect(vector, a + j * rows + k, size))
                return 0;
    }
    return 1;
}

/* Householder QR of the columns of a, stored as rows. ``basis`` gets the first columns of
 * Q, also as rows, ``vectors`` the reflections and ``norms`` the lengths of the columns. */
FOR_THIS_PROCESSOR
static int factor_columns(double *a, Py_ssize_t rows, Py_ssize_t columns, double *vectors,
                          double *basis, double *norms)
{
    double done = 0.0;
    memset(basis, 0, sizeof(double) * (size_t)rows * (size_t)columns);
    for (Py_ssize_t j = 0; j < columns; j++) {
        norms[j] = norm(a + j * rows, 1, rows);
        if (norms[j] < 0.0)
            return 0;
    }
    if (!reduce_columns(a, rows, columns, columns, vectors))
        return 0;
    for (Py_ssize_t j = 0; j < columns; j++) {
        if (!go_on(&done, 2.0 * (double)rows * (double)j))
            return 0;
        basis[j * rows + j] = 1.0;
        for (Py_ssize_t k = j; k >= 0; k--)
            if (!reflect(vectors + k * rows + k, basis + j * rows + k, rows - k))
                return 0;
    }
    return 1;
}

/* -- Kernels: arguments, one call, result --------------------------------------------- */

/* inner products; both vectors have the same length, or the shorter one counts */
static PyObject *inner_product(PyObject *x, PyObject *y, int same_length)
{
    double few[64], value;
    Py_ssize_t size = length_of(x);
    const Py_ssize_t other = length_of(y);
    if (size < 0 || other < 0 || (same_length && size != other))
        return NULL;
    if (other < size)
        size = other;
    if (size > MOST_TERMS)
        return NULL;
    double *room = size <= 32 ? few : doubles(2 * size);
    if (room == NULL)
        return NULL;
    int fine = 1;
    PyObject *const *a = items_of(x), *const *b = items_of(y);
    for (Py_ssize_t k = 0; k < size; k++) {
        if (!PyFloat_CheckExact(a[k]) || !PyFloat_CheckExact(b[k])) {
            fine = 0;
            break;
        }
        room[k] = PyFloat_AS_DOUBLE(a[k]);
        room[size + k] = PyFloat_AS_DOUBLE(b[k]);
        fine &= moderate(room[k]) & moderate(room[size + k]);
    }
    fine = fine && dot_rounded_once(room, room + size, size, &value);
    if (room != few)
        PyMem_Free(room);
    return fine ? PyFloat_FromDouble(value) : NULL;
}

static PyObject *run_dot(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return count == 2 && names == NULL ? inner_product(args[0], args[1], 1) : NULL;
}

static PyObject *run_dot_unchecked(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return count == 2 && names == NULL ? inner_product(args[0], args[1], 0) : NULL;
}

/* (values,): the sum of floats, rounded once, as math.fsum forms it */
static PyObject *run_rounded_sum(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double few[512], value = 0.0;
    const Py_ssize_t size = names == NULL && count == 1 ? length_of(args[0]) : -1;
    if (size < 0 || size > MOST_TERMS)
        return NULL;
    double *x = size <= 256 ? few : doubles(2 * size);
    if (x == NULL)
        return NULL;
    const int fine = load_vector(args[0], size, x, 1);
    for (Py_ssize_t k = 0; fine && k < size; k++)
        x[size + k] = 1.0;
    const int found = fine && dot_rounded_once(x, x + size, size, &value);
    if (x != few)
        PyMem_Free(x);
    return found ? PyFloat_FromDouble(value) : NULL;
}

static PyObject *run_matvec(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a;
    if (count != 2 || names != NULL || !load_table(args[0], &a, 1))
        return NULL;
    PyObject *result = NULL;
    double *x = doubles(a.columns + a.rows);
    if (x != NULL && a.columns <= MOST_TERMS && load_vector(args[1], a.columns, x, 1)) {
        double *y = x + a.columns;
        int fine = 1;
        for (Py_ssize_t i = 0; fine && i < a.rows; i++)
            fine = dot_rounded_once(a.at + i * a.columns, x, a.columns, y + i);
        if (fine)
            result = vector_to_tuple(y, a.rows);
    }
    PyMem_Free(x);
    PyMem_Free(a.at);
    return result;
}

static PyObject *run_matmul(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a, b;
    if (count != 2 || names != NULL || !load_table(args[0], &a, 1))
        return NULL;
    PyObject *result = NULL;
    if (length_of(args[1]) == a.columns && a.columns <= MOST_TERMS &&
        load_table(args[1], &b, 1)) {
        double *out = doubles(a.rows * b.columns);
        int fine = out != NULL;
        if (fine)
            UNLOCKED_IF((double)a.rows * (double)a.columns * (double)b.columns > LONG_WORK,
                        fine = multiply(a.at, a.rows, a.columns, b.at, b.columns, out));
        if (fine)
            result = table_to_tuple(out, a.rows, b.columns);
        PyMem_Free(out);
        PyMem_Free(b.at);
    }
    PyMem_Free(a.at);
    return result;
}

enum { MOST_FACTORIALS = 22 }; /* The factorials up to this one are floats. */

/* C = A B for square matrices; 0 if an entry is too large for the next product. */
static int square_product(const double *a, const double *b, Py_ssize_t n, double *out)
{
    int fine;
    UNLOCKED_IF((double)n * (double)n * (double)n > LONG_WORK,
                fine = multiply(a, n, n, b, n, out));
    for (Py_ssize_t k = 0; fine && k < n * n; k++)
        fine = moderate(out[k]);
    return fine;
}

/* The sum of all squares is the returned number times 4^exponent. */
static double square_sum(const double *x, Py_ssize_t cells, int *exponent)
{
    double largest = 0.0, total = 0.0;
    for (Py_ssize_t k = 0; k < cells; k++)
        largest = fabs(x[k]) > largest ? fabs(x[k]) : largest;
    frexp(largest, exponent);
    *exponent = *exponent < -1000 ? -1000 : *exponent;
    const double scale = ldexp(1.0, -*exponent);
    for (Py_ssize_t k = 0; k < cells; k++)
        total += (scale * x[k]) * (scale * x[k]);
    return total;
}

/* An exponent of a power of two; 0 if it is not a whole number or far too large. */
static int load_exponent(PyObject *object, int *value)
{
    int beyond = 0;
    const long number = PyLong_CheckExact(object) ? PyLong_AsLongAndOverflow(object, &beyond) : 0;
    *value = (int)number;
    return PyLong_CheckExact(object) && beyond == 0 && number >= -3000 && number <= 3000;
}

/* x[i][j] 2^(units[i] + sign units[j] + common) for all entries; 0 if one leaves the range */
static int with_units(double *x, const int *units, Py_ssize_t n, int sign, int common)
{
    int fine = 1;
    for (Py_ssize_t i = 0; i < n; i++)
        for (Py_ssize_t j = 0; j < n; j++) {
            double *entry = x + i * n + j;
            const int power = units[i] + sign * units[j] + common;
            fine = fine && (power == 0 || shifted(*entry, power, entry)) && isfinite(*entry);
        }
    return fine;
}

/* The matrices of an exponential: powers of the small matrix, the sum or the last square with the
 * distances of its diagonal from one, and the integral, which is NULL without a load */
typedef struct {
    Py_ssize_t n;
    double *power[5]; /* the first, second, third and fourth one */
    double *total, *next, *distance, *noise, *term;
} Squares;

static void exchange(double **a, double **b)
{
    double *old = *a;
    *a = *b;
    *b = old;
}

/* The Taylor polynomial of the small matrix in powers of the fourth one, first without the
 * identity */
static int polynomial(Squares *s, Py_ssize_t terms)
{
    const Py_ssize_t n = s->n, top = terms / 4;
    double **x = s->power, weight[MOST_FACTORIALS + 4] = {1.0}, factorial = 1.0;
    for (Py_ssize_t k = 1; k <= terms; k++) {
        factorial *= (double)k;
        weight[k] = 1.0 / factorial;
    }
    for (Py_ssize_t k = 0; k < n * n; k++)
        s->total[k] = 0.0;
    int fine = square_product(x[1], x[1], n, x[2]) && square_product(x[2], x[1], n, x[3]) &&
               square_product(x[2], x[2], n, x[4]);
    for (Py_ssize_t block = top; fine && block >= 0; block--) {
        const double *w = weight + 4 * block, unit = block > 0 ? w[0] : 0.0;
        if (block < top) {
            fine = square_product(s->total, x[4], n, s->next);
            exchange(&s->total, &s->next);
        }
        for (Py_ssize_t k = 0; fine && k < n * n; k++) {
            const double one = k % (n + 1) == 0 ? 1.0 : 0.0;
            s->total[k] = s->total[k] + w[3] * x[3][k] + w[2] * x[2][k] + w[1] * x[1][k] +
                          unit * one;
            fine = moderate(s->total[k]);
        }
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        s->distance[i] = s->total[i * (n + 1)];
        s->total[i * (n + 1)] = 1.0 + s->distance[i];
    }
    return fine;
}

/* The next square; ``distance`` has room for the factors of a sum behind its n numbers. */
static int squared(Squares *s)
{
    const Py_ssize_t n = s->n;
    double *a = s->distance + n, *b = a + n + 2;
    int fine = square_product(s->total, s->total, n, s->next);
    for (Py_ssize_t i = 0; fine && i < n; i++) {
        const double old = s->distance[i];
        for (Py_ssize_t k = 0; k < n; k++) {
            a[k] = k == i ? old : s->total[i * n + k];
            b[k] = k == i ? old : s->total[k * n + i];
        }
        a[n] = a[n + 1] = old;
        b[n] = b[n + 1] = 1.0;
        fine = dot_rounded_once(a, b, n + 2, s->distance + i) && moderate(s->distance[i]);
        if (fabs(s->distance[i]) < 0.5)
            s->next[i * (n + 1)] = 1.0 + s->distance[i];
        else /* Two numbers with errors of their own would drift apart. */
            s->distance[i] = s->next[i * (n + 1)] - 1.0;
    }
    exchange(&s->total, &s->next);
    return fine;
}

/* The integral over the first small time as a power series; its load is in ``noise``. */
static int first_integral(Squares *s, Py_ssize_t terms)
{
    const Py_ssize_t n = s->n;
    memcpy(s->term, s->noise, sizeof(double) * (size_t)(n * n));
    int fine = 1;
    for (Py_ssize_t k = 2; fine && k <= terms; k++) {
        fine = square_product(s->power[1], s->term, n, s->next);
        for (Py_ssize_t i = 0; fine && i < n; i++)
            for (Py_ssize_t j = 0; j < n; j++) {
                s->term[i * n + j] = (s->next[i * n + j] + s->next[j * n + i]) / (double)k;
                s->noise[i * n + j] = s->noise[i * n + j] + s->term[i * n + j];
            }
    }
    return fine;
}

/* N + X N X' for the exponential X in ``total`` and the integral N in ``noise`` */
static int integral_for_twice_the_time(Squares *s)
{
    const Py_ssize_t n = s->n;
    double *turned = s->power[2], *moved = s->power[3];
    for (Py_ssize_t i = 0; i < n; i++)
        for (Py_ssize_t j = 0; j < n; j++)
            turned[j * n + i] = s->total[i * n + j];
    int fine = square_product(s->total, s->noise, n, s->next) &&
               square_product(s->next, turned, n, moved);
    for (Py_ssize_t i = 0; fine && i < n; i++)
        for (Py_ssize_t j = 0; fine && j < n; j++) {
            double *entry = s->noise + i * n + j;
            *entry = *entry + 0.5 * (moved[i * n + j] + moved[j * n + i]);
            fine = moderate(*entry);
        }
    return fine;
}

/* The load in the units of the states and for the first small time, with entries below one, and the
 * exponent of the common factor that is taken out; 0 if an entry gets too small */
static int load_in_units(double *load, const int *units, Py_ssize_t n, int squarings, int *common)
{
    int top = 0, found = 0, exponent, fine = 1;
    for (Py_ssize_t i = 0; i < n; i++)
        for (Py_ssize_t j = 0; j < n; j++)
            if (load[i * n + j] != 0.0) {
                frexp(load[i * n + j], &exponent);
                exponent = exponent - units[i] - units[j];
                top = !found || exponent > top ? exponent : top;
                found = 1;
            }
    for (Py_ssize_t i = 0; i < n; i++)
        for (Py_ssize_t j = 0; j < n; j++)
            fine &= shifted(load[i * n + j], -units[i] - units[j] - top - squarings,
                            load + i * n + j);
    *common = top;
    return fine;
}

/* (A, units, size, W, terms, most): exp(M) for M = 2^size D A D^(-1) from squares of a Taylor
 * polynomial, the integral of exp(s M) W exp(s M') for s from 0 to 1 or None without W, and the
 * loss of the squares. They end when it is above ``most``. */
static PyObject *run_exponential(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table m = {0, 0, NULL}, load = {0, 0, NULL};
    Py_ssize_t terms;
    int size;
    if (names != NULL || count != 6 || !load_exponent(args[2], &size) ||
        !load_count(args[4], &terms) || terms > MOST_FACTORIALS ||
        !PyFloat_CheckExact(args[5]) || !load_table(args[0], &m, 1))
        return NULL;
    const int with_load = args[3] != Py_None;
    const Py_ssize_t n = m.rows, cells = n * n;
    const double most = PyFloat_AS_DOUBLE(args[5]);
    int fine = m.columns == n && length_of(args[1]) == n &&
               (!with_load || (load_table(args[3], &load, 1) && load.rows == n && load.columns == n));
    double *room = fine && n < MOST_TERMS - 2 ? doubles(6 * cells + 3 * n + 4) : NULL, norm = 0.0;
    int *units = room != NULL ? PyMem_Calloc((size_t)n, sizeof(int)) : NULL;
    fine = units != NULL;
    for (Py_ssize_t i = 0; fine && i < n; i++) {
        double total = 0.0;
        for (Py_ssize_t j = 0; j < n; j++)
            total += fabs(m.at[i * n + j]);
        norm = total > norm ? total : norm;
        fine = load_exponent(items_of(args[1])[i], units + i);
    }
    int squarings = 0;
    frexp(norm, &squarings);
    squarings = squarings + size + 1 > 0 ? squarings + size + 1 : 0;
    PyObject *result = NULL;
    if (fine && squarings <= 1000) {
        Squares s = {n, {NULL, m.at, room, room + cells, room + 2 * cells}, room + 3 * cells,
                     room + 4 * cells, room + 6 * cells, load.at, room + 5 * cells};
        const double factor = ldexp(1.0, size - squarings);
        for (Py_ssize_t k = 0; k < cells; k++)
            m.at[k] = factor * m.at[k];
        int top = 0;
        fine = !with_load || load_in_units(load.at, units, n, squarings, &top);
        fine = fine && polynomial(&s, terms) && (!with_load || first_integral(&s, terms));
        int exponent = 0, later = 0, going = 1, has_sign = 0;
        double lost = 1.0, before = fine ? square_sum(s.total, cells, &exponent) : 0.0;
        for (Py_ssize_t k = 0; k < cells; k++)
            has_sign |= s.total[k] < 0.0;
        for (int turn = 0; fine && going && turn < squarings; turn++) {
            fine = (!with_load || integral_for_twice_the_time(&s)) && squared(&s);
            const double after = fine ? square_sum(s.total, cells, &later) : 0.0;
            if (has_sign && after > 0.0) {
                const int moved = 2 * exponent - later < 900 ? 2 * exponent - later : 900;
                const double share = ldexp(before / sqrt((double)n * after), moved);
                lost = share > 1.0 ? lost * share : lost;
            }
            going = lost <= most;
            before = after;
            exponent = later;
        }
        fine = fine && with_units(s.total, units, n, -1, 0) &&
               (!with_load || with_units(s.noise, units, n, 1, top));
        if (fine)
            result = Py_BuildValue("(NNd)", table_to_tuple(s.total, n, n),
                                   with_load ? table_to_tuple(s.noise, n, n) : Py_NewRef(Py_None),
                                   lost);
    }
    PyMem_Free(units);
    PyMem_Free(room);
    PyMem_Free(load.at);
    PyMem_Free(m.at);
    return result;
}

/* The products x[k] y[k step] and their errors behind the ``*count`` numbers in ``terms``. 0 if
 * one of them is so small that its error may not be a double. */
WITH_FMA
static int split_products(const double *x, const double *y, Py_ssize_t step, Py_ssize_t size,
                          double *terms, Py_ssize_t *count)
{
    int fine = 1;
    for (Py_ssize_t k = 0; k < size; k++) {
        const double a = x[k], b = y[k * step], p = a * b;
        fine &= fabs(p) > 0x1p-900 || a == 0.0 || b == 0.0;
        terms[(*count)++] = p;
        terms[(*count)++] = fma(a, b, -p);
    }
    return fine;
}

/* (S, ((A, B), ...)): S + A B + ..., every entry rounded once */
static PyObject *run_rounded_products(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    enum { MOST_PAIRS = 8 };
    Table s, a[MOST_PAIRS], b[MOST_PAIRS];
    const Py_ssize_t pairs = names == NULL && count == 2 ? length_of(args[1]) : -1;
    if (pairs < 0 || pairs > MOST_PAIRS || !load_table(args[0], &s, 1))
        return NULL;
    Py_ssize_t loaded = 0, longest = 1;
    int fine = 1;
    for (; fine && loaded < pairs; loaded++) {
        PyObject *pair = items_of(args[1])[loaded];
        a[loaded].at = b[loaded].at = NULL;
        fine = length_of(pair) == 2 && load_table(items_of(pair)[0], a + loaded, 1) &&
               load_table(items_of(pair)[1], b + loaded, 1) && a[loaded].rows == s.rows &&
               b[loaded].columns == s.columns && a[loaded].columns == b[loaded].rows;
        longest += fine ? 2 * a[loaded].columns : 0;
    }
    fine = fine && longest <= MOST_TERMS;
    double *terms = fine ? doubles(2 * longest) : NULL, work = 0.0;
    PyObject *result = NULL;
    fine = terms != NULL;
    for (Py_ssize_t k = 0; fine && k < longest; k++)
        terms[longest + k] = 1.0;
    for (Py_ssize_t i = 0; fine && i < s.rows; i++) {
        fine = go_on(&work, 4.0 * (double)longest * (double)s.columns);
        for (Py_ssize_t j = 0; fine && j < s.columns; j++) {
            double *entry = s.at + i * s.columns + j;
            Py_ssize_t many = 1;
            terms[0] = *entry;
            for (Py_ssize_t k = 0; fine && k < pairs; k++)
                fine = split_products(a[k].at + i * a[k].columns, b[k].at + j, b[k].columns,
                                      a[k].columns, terms, &many);
            fine = fine && dot_rounded_once(terms, terms + longest, many, entry);
        }
    }
    if (fine)
        result = table_to_tuple(s.at, s.rows, s.columns);
    PyMem_Free(terms);
    for (Py_ssize_t k = 0; k < loaded; k++) {
        PyMem_Free(a[k].at);
        PyMem_Free(b[k].at);
    }
    PyMem_Free(s.at);
    return result;
}

/* H S H' and the mean of the result and its transpose */
static PyObject *run_sandwich(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table h, s;
    if (count != 2 || names != NULL || !load_table(args[0], &h, 1))
        return NULL;
    PyObject *result = NULL;
    const Py_ssize_t m = h.rows, n = h.columns;
    if (length_of(args[1]) == n && n <= MOST_TERMS && load_table(args[1], &s, 1)) {
        double *half = s.columns == n ? doubles(2 * m * n + 2 * m * m) : NULL;
        if (half != NULL) {
            double *turned = half + m * n, *whole = turned + m * n, *out = whole + m * m;
            transpose_into(h.at, m, n, turned);
            int fine;
            UNLOCKED_IF((double)m * (double)n * (double)(m + n) > LONG_WORK,
                        fine = multiply(h.at, m, n, s.at, n, half));
            for (Py_ssize_t k = 0; fine && k < m * n; k++)
                fine = moderate(half[k]);
            fine = fine && multiply(half, m, n, turned, m, whole);
            if (fine) {
                for (Py_ssize_t i = 0; i < m; i++)
                    for (Py_ssize_t j = 0; j < m; j++)
                        out[i * m + j] = 0.5 * (whole[i * m + j] + whole[j * m + i]);
                result = table_to_tuple(out, m, m);
            }
        }
        PyMem_Free(half);
        PyMem_Free(s.at);
    }
    PyMem_Free(h.at);
    return result;
}

/* x' A x */
static PyObject *run_quadratic_form(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a;
    if (count != 2 || names != NULL || !load_table(args[0], &a, 1))
        return NULL;
    PyObject *result = NULL;
    double *x = a.rows == a.columns && a.rows <= MOST_TERMS ? doubles(2 * a.rows) : NULL;
    if (x != NULL && load_vector(args[1], a.rows, x, 1)) {
        double *y = x + a.rows, value;
        int fine = 1;
        for (Py_ssize_t i = 0; fine && i < a.rows; i++)
            fine = dot_rounded_once(a.at + i * a.rows, x, a.rows, y + i) && moderate(y[i]);
        if (fine && dot_rounded_once(x, y, a.rows, &value))
            result = PyFloat_FromDouble(value);
    }
    PyMem_Free(x);
    PyMem_Free(a.at);
    return result;
}

/* Whether the only argument by name is ``name`` with the value None. */
static int absent_or_none(PyObject *const *args, Py_ssize_t count, PyObject *names,
                          const char *name)
{
    if (names == NULL || PyTuple_GET_SIZE(names) == 0)
        return 1;
    return PyTuple_GET_SIZE(names) == 1 &&
           PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), name) == 0 &&
           args[count] == Py_None;
}

static Py_ssize_t square_size(PyObject *matrix)
{
    const Py_ssize_t size = length_of(matrix);
    return size < 1 || size > 30000 ? -1 : size;
}

/* A lower triangular matrix as rows. The zeros above the diagonal are one object, as in the
 * Python function. */
static PyObject *triangle_to_tuple(const double *from, Py_ssize_t size)
{
    PyObject *zero = PyFloat_FromDouble(0.0);
    PyObject *made = zero == NULL ? NULL : PyTuple_New(size);
    for (Py_ssize_t i = 0; made != NULL && i < size; i++) {
        PyObject *line = PyTuple_New(size);
        if (line != NULL)
            PyTuple_SET_ITEM(made, i, line);
        for (Py_ssize_t j = 0; line != NULL && j < size; j++) {
            PyObject *value = j > i ? Py_NewRef(zero) : PyFloat_FromDouble(from[i * size + j]);
            if (value == NULL)
                line = NULL;
            else
                PyTuple_SET_ITEM(line, j, value);
        }
        if (line == NULL)
            Py_CLEAR(made);
    }
    Py_XDECREF(zero);
    return made;
}

static PyObject *run_cholesky(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (count != 1 || !absent_or_none(args, count, names, "symmetry_tolerance"))
        return NULL;
    const Py_ssize_t size = square_size(args[0]);
    double *a = size < 0 ? NULL : doubles(2 * size * size);
    if (a == NULL)
        return NULL;
    PyObject *result = NULL;
    if (load_triangle(args[0], size, LOWER, 1, a)) {
        enum factored found;
        UNLOCKED_IF((double)size * (double)size * (double)size > 6 * LONG_WORK,
                    found = factor(a, size, a + size * size));
        if (found == FACTORED)
            result = triangle_to_tuple(a + size * size, size);
        else if (found == NO_FACTOR)
            result = REFUSED;
    }
    PyMem_Free(a);
    return result;
}

/* L x = b, U x = b or L L' x = b */
enum system { FORWARD, BACKWARD, BOTH };

/* The rows of x are right-hand sides and become the solutions. For BOTH, a is L and there
 * is room for its transpose behind it. ``block`` has room for WIDE size numbers. */
static int solve_rows(double *a, Py_ssize_t size, enum system system, double *x,
                      Py_ssize_t many, double *block)
{
    double *upper = system == BOTH ? a + size * size : a, done = 0.0;
    if (system == BOTH)
        transpose_into(a, size, size, upper);
    for (; many > FEW; x += WIDE * size, many -= WIDE) {
        const Py_ssize_t width = many < WIDE ? many : WIDE;
        if (!go_on(&done, WIDE * (double)size * (double)size))
            return 0;
        for (Py_ssize_t i = 0; i < size; i++)
            for (Py_ssize_t j = 0; j < WIDE; j++)
                block[i * WIDE + j] = j < width ? x[j * size + i] : 0.0;
        if ((system != BACKWARD && !forward_wide(a, size, 0, block)) ||
            (system != FORWARD && !backward_wide(upper, size, block)))
            return 0;
        for (Py_ssize_t j = 0; j < width; j++)
            for (Py_ssize_t i = 0; i < size; i++)
                x[j * size + i] = block[i * WIDE + j];
    }
    /* ``forward`` and ``backward`` read b[i] before they write x[i]. */
    for (; many > 0; x += size, many--)
        if ((system != BACKWARD && !forward(a, size, 0, x, x)) ||
            (system != FORWARD && !backward(upper, size, x, x)))
            return 0;
    return 1;
}

/* How many right-hand sides there are: one vector, or a sequence of vectors. -1 if there
 * is none or if they are too many. */
static Py_ssize_t sides_of(PyObject *const *given, int together, Py_ssize_t size,
                           PyObject *const **sides)
{
    const Py_ssize_t many = together ? length_of(*given) : 1;
    if (size < 1 || many < 1 || many > PY_SSIZE_T_MAX / 32 / size)
        return -1;
    *sides = together ? items_of(*given) : given;
    return many;
}

static int load_sides(PyObject *const *sides, Py_ssize_t many, Py_ssize_t size, double *into)
{
    for (Py_ssize_t k = 0; k < many; k++)
        if (!load_vector(sides[k], size, into + k * size, 1))
            return 0;
    return 1;
}

/* (matrix, right-hand side) or, ``together``, (matrix, right-hand sides) */
static PyObject *solve(PyObject *const *args, Py_ssize_t count, PyObject *names,
                       enum system system, int together)
{
    if (count != 2 || names != NULL)
        return NULL;
    PyObject *const *sides;
    const Py_ssize_t size = square_size(args[0]);
    const Py_ssize_t many = sides_of(args + 1, together, size, &sides);
    const Py_ssize_t cells = (system == BOTH ? 2 : 1) * size * size;
    double *a = many < 0 ? NULL : doubles(cells + (many + WIDE) * size);
    if (a == NULL)
        return NULL;
    PyObject *result = NULL;
    double *x = a + cells;
    if (load_triangle(args[0], size, system == BACKWARD ? UPPER : LOWER, system == BOTH, a) &&
        load_sides(sides, many, size, x)) {
        int fine;
        UNLOCKED_IF((double)size * (double)size * (double)many > LONG_WORK,
                    fine = solve_rows(a, size, system, x, many, x + many * size));
        if (fine)
            result = together ? table_to_tuple(x, many, size) : vector_to_tuple(x, size);
    }
    PyMem_Free(a);
    return result;
}

#define SOLVER(name, system, together)                                                    \
    static PyObject *name(PyObject *const *args, Py_ssize_t count, PyObject *names)       \
    {                                                                                     \
        return solve(args, count, names, system, together);                               \
    }
SOLVER(run_solve_lower, FORWARD, 0)
SOLVER(run_solve_upper, BACKWARD, 0)
SOLVER(run_cholesky_solve, BOTH, 0)
SOLVER(run_solve_lower_many, FORWARD, 1)
SOLVER(run_solve_upper_many, BACKWARD, 1)
SOLVER(run_cholesky_solve_many, BOTH, 1)

/* Whether the entries above the diagonal, whose values do not matter, are floats at all */
static int floats_above(PyObject *matrix, Py_ssize_t size)
{
    for (Py_ssize_t i = 0; i < size; i++)
        for (Py_ssize_t j = i + 1; j < size; j++)
            if (!PyFloat_CheckExact(items_of(items_of(matrix)[i])[j]))
                return 0;
    return 1;
}

static PyObject *inverse(PyObject *matrix, int factored)
{
    const Py_ssize_t size = square_size(matrix), cells = size * size;
    double *a = size < 0 ? NULL : doubles(5 * cells + WIDE * size);
    if (a == NULL)
        return NULL;
    PyObject *result = NULL;
    double *lower = a + cells;
    int fine = load_triangle(matrix, size, LOWER, 1, factored ? lower : a) &&
               (!factored || floats_above(matrix, size));
    if (fine) {
        const int large = (double)size * (double)size * (double)size > LONG_WORK;
        enum factored found = FACTORED;
        if (!factored)
            UNLOCKED_IF(large, found = factor(a, size, lower));
        fine = found == FACTORED;
        if (found == NO_FACTOR)
            result = REFUSED;
        if (fine)
            UNLOCKED_IF(large, fine = invert(lower, size, lower + 2 * cells, lower + cells));
        if (fine)
            result = table_to_tuple(lower + cells, size, size);
    }
    PyMem_Free(a);
    return result;
}

static PyObject *run_inverse_spd(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return count == 1 && names == NULL ? inverse(args[0], 0) : NULL;
}

static PyObject *run_inverse_from_cholesky(PyObject *const *args, Py_ssize_t count,
                                           PyObject *names)
{
    return count == 1 && names == NULL ? inverse(args[0], 1) : NULL;
}

/* (matrix, right-hand side or sides, floor): Gaussian elimination of the matrix with all
 * right-hand sides beside it, then the upper triangle */
static PyObject *solve_general(PyObject *const *args, Py_ssize_t count, PyObject *names,
                               int together)
{
    if (count != 3 || names != NULL || !PyFloat_CheckExact(args[2]))
        return NULL;
    PyObject *const *sides;
    const Py_ssize_t size = square_size(args[0]);
    const Py_ssize_t many = sides_of(args + 1, together, size, &sides);
    const Py_ssize_t wide = size + many;
    double *work = many < 0 ? NULL : doubles(size * (wide + size + many + WIDE));
    double **line = work == NULL ? NULL : PyMem_Malloc(sizeof(double *) * (size_t)size);
    if (line == NULL) {
        if (work != NULL)
            PyErr_NoMemory();
        PyMem_Free(work);
        return NULL;
    }
    PyObject *result = NULL;
    double *upper = work + size * wide, *x = upper + size * size;
    int fine = load_sides(sides, many, size, x);
    double largest = PyFloat_AS_DOUBLE(args[2]);
    for (Py_ssize_t i = 0; fine && i < size; i++) {
        double *row = work + i * wide;
        fine = load_vector(items_of(args[0])[i], size, row, 1);
        for (Py_ssize_t j = 0; fine && j < size; j++)
            if (fabs(row[j]) > largest)
                largest = fabs(row[j]);
        for (Py_ssize_t k = 0; k < many; k++)
            row[size + k] = x[k * size + i];
    }
    fine = fine && largest < LARGEST;
    const int large = (double)size * (double)size * (double)(size + 3 * many) > 3 * LONG_WORK;
    if (fine) {
        Py_ssize_t swaps;
        UNLOCKED_IF(large, swaps = eliminate(work, size, wide, 1e-14 * largest, line));
        fine = swaps >= 0;
        if (swaps == SINGULAR)
            result = REFUSED;
    }
    for (Py_ssize_t i = 0; fine && i < size; i++) {
        memcpy(upper + i * size, line[i], sizeof(double) * (size_t)size);
        for (Py_ssize_t j = i; fine && j < wide; j++)
            fine = moderate(line[i][j]);
        for (Py_ssize_t k = 0; k < many; k++)
            x[k * size + i] = line[i][size + k];
    }
    if (fine)
        UNLOCKED_IF(large, fine = solve_rows(upper, size, BACKWARD, x, many, x + many * size));
    if (fine)
        result = together ? table_to_tuple(x, many, size) : vector_to_tuple(x, size);
    PyMem_Free(line);
    PyMem_Free(work);
    return result;
}

static PyObject *run_lu_solve(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return solve_general(args, count, names, 0);
}

static PyObject *run_lu_solve_many(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return solve_general(args, count, names, 1);
}

/* (matrix): the pivots of the elimination and the number of exchanged rows */
static PyObject *run_lu_diagonal(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a;
    if (count != 1 || names != NULL || !load_table(args[0], &a, 1))
        return NULL;
    PyObject *result = NULL;
    double **line = PyMem_Malloc(sizeof(double *) * (size_t)a.rows);
    double *pivots = doubles(a.rows);
    if (line == NULL)
        PyErr_NoMemory();
    if (line != NULL && pivots != NULL && a.rows == a.columns) {
        Py_ssize_t swaps;
        UNLOCKED_IF((double)a.rows * (double)a.rows * (double)a.rows > 3 * LONG_WORK,
                    swaps = eliminate(a.at, a.rows, a.rows, 0.0, line));
        int fine = swaps >= 0;
        for (Py_ssize_t i = 0; fine && i < a.rows; i++) {
            pivots[i] = line[i][i];
            fine = moderate(pivots[i]);
        }
        PyObject *diagonal = fine ? vector_to_tuple(pivots, a.rows) : NULL;
        if (diagonal != NULL)
            result = Py_BuildValue("(Nn)", diagonal, swaps);
        else if (swaps == SINGULAR)
            result = Py_NewRef(Py_None);
    }
    PyMem_Free(pivots);
    PyMem_Free(line);
    PyMem_Free(a.at);
    return result;
}

/* A float or an integer given by name, or the default. 0 if it is something else. */
static int number_by_name(PyObject *const *args, Py_ssize_t count, PyObject *names,
                          const char *name, double *value, Py_ssize_t *whole, int *seen)
{
    const Py_ssize_t given = names == NULL ? 0 : PyTuple_GET_SIZE(names);
    for (Py_ssize_t k = 0; k < given; k++)
        if (PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, k), name) == 0) {
            PyObject *found = args[count + k];
            *seen += 1;
            if (value != NULL && PyFloat_CheckExact(found)) {
                *value = PyFloat_AS_DOUBLE(found);
                return 1;
            }
            if (whole != NULL && PyLong_CheckExact(found)) {
                *whole = PyLong_AsSsize_t(found);
                if (*whole == -1 && PyErr_Occurred())
                    PyErr_Clear();
                return *whole > 0;
            }
            return 0;
        }
    return 1;
}

/* (matrix, *, tolerance, max_sweeps): eigenvalues in rising order and the vectors */
static PyObject *run_symmetric_eigen(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a;
    double tolerance = 1e-14;
    Py_ssize_t sweeps = 100;
    int seen = 0;
    if (count != 1 ||
        !number_by_name(args, count, names, "tolerance", &tolerance, NULL, &seen) ||
        !number_by_name(args, count, names, "max_sweeps", NULL, &sweeps, &seen) ||
        seen != (names == NULL ? 0 : PyTuple_GET_SIZE(names)) ||
        !(tolerance >= 0.0 && tolerance <= DBL_MAX) ||
        !load_table(args[0], &a, 0))
        return NULL;
    const Py_ssize_t n = a.rows, cells = n * n;
    PyObject *result = NULL;
    double *v = n == a.columns && cells <= MOST_TERMS ? doubles(3 * cells + n) : NULL;
    if (v != NULL) {
        double *list = v + cells, *ones = list + cells, *values = ones + cells;
        double largest = 0.0;
        int exponent = 0, fine = 1;
        for (Py_ssize_t k = 0; k < cells; k++)
            if (fabs(a.at[k]) > largest)
                largest = fabs(a.at[k]);
        if (largest > 0.0)
            frexp(largest, &exponent);
        for (Py_ssize_t k = 0; k < cells; k++)
            fine &= shifted(a.at[k], -exponent, a.at + k);
        if (fine)
            UNLOCKED_IF((double)cells * (double)n > LONG_WORK / 20,
                        fine = rotate_symmetric(a.at, v, n, tolerance, sweeps, list, ones));
        /* Sorting by insertion keeps equal values in their order. */
        Py_ssize_t *order = fine ? PyMem_Malloc(sizeof(Py_ssize_t) * (size_t)n) : NULL;
        if (fine && order == NULL)
            PyErr_NoMemory();
        if (order != NULL) {
            for (Py_ssize_t i = 0; i < n; i++) {
                Py_ssize_t k = i;
                const double own = a.at[i * n + i];
                while (k > 0 && own < a.at[order[k - 1] * n + order[k - 1]]) {
                    order[k] = order[k - 1];
                    k--;
                }
                order[k] = i;
            }
            for (Py_ssize_t k = 0; fine && k < n; k++) {
                const double own = a.at[order[k] * n + order[k]];
                fine = shifted(own, exponent, values + k) && fabs(values[k]) <= DBL_MAX;
                for (Py_ssize_t i = 0; i < n; i++)
                    list[i * n + k] = v[order[k] * n + i];
            }
            PyObject *first = fine ? vector_to_tuple(values, n) : NULL;
            PyObject *second = first != NULL ? table_to_tuple(list, n, n) : NULL;
            if (second != NULL)
                result = Py_BuildValue("(NN)", first, second);
            else
                Py_XDECREF(first);
        }
        PyMem_Free(order);
    }
    PyMem_Free(v);
    PyMem_Free(a.at);
    return result;
}

static PyObject *table_to_lists(const double *from, Py_ssize_t rows, Py_ssize_t columns)
{
    PyObject *made = PyList_New(rows);
    for (Py_ssize_t i = 0; made != NULL && i < rows; i++) {
        PyObject *line = PyList_New(columns);
        if (line != NULL)
            PyList_SET_ITEM(made, i, line);
        for (Py_ssize_t j = 0; line != NULL && j < columns; j++) {
            PyObject *value = PyFloat_FromDouble(from[i * columns + j]);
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

/* (columns, tolerance, max_sweeps, late): rotated columns, rotations, sweeps */
static PyObject *run_rotated_columns(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a;
    if (count != 4 || names != NULL || !PyFloat_CheckExact(args[1]) ||
        !PyLong_CheckExact(args[2]) || !PyLong_CheckExact(args[3]) ||
        !PyList_CheckExact(args[0]))
        return NULL;
    /* The function returns columns that need no rotation as they are. */
    for (Py_ssize_t k = 0; k < PyList_GET_SIZE(args[0]); k++)
        if (!PyList_CheckExact(PyList_GET_ITEM(args[0], k)))
            return NULL;
    const Py_ssize_t sweeps = PyLong_AsSsize_t(args[2]), late = PyLong_AsSsize_t(args[3]);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        return NULL;
    }
    if (!load_table(args[0], &a, 1))
        return NULL;
    const Py_ssize_t n = a.rows;
    PyObject *result = NULL;
    double *v = a.columns <= MOST_TERMS ? doubles(n * n + 2 * n) : NULL;
    if (v != NULL) {
        Py_ssize_t found;
        UNLOCKED_IF((double)n * (double)n * (double)(n + a.columns) > LONG_WORK / 20,
                    found = rotate_columns(a.at, a.columns, n, v, PyFloat_AS_DOUBLE(args[1]),
                                           sweeps, late, v + n * n));
        PyObject *first = found > 0 ? table_to_lists(a.at, n, a.columns) : NULL;
        PyObject *second = first != NULL ? table_to_lists(v, n, n) : NULL;
        if (second != NULL)
            result = Py_BuildValue("(NNn)", first, second, found);
        else
            Py_XDECREF(first);
    }
    PyMem_Free(v);
    PyMem_Free(a.at);
    return result;
}

/* (matrix): Q, R and the lengths of the columns */
static PyObject *run_reflected_columns(PyObject *const *args, Py_ssize_t count,
                                       PyObject *names)
{
    Table a;
    if (count != 1 || names != NULL || !load_table(args[0], &a, 1))
        return NULL;
    const Py_ssize_t m = a.rows, n = a.columns, cells = m * n;
    PyObject *result = NULL;
    double *work = m >= n && m <= MOST_TERMS ? doubles(3 * cells + n * n + n) : NULL;
    if (work != NULL) {
        double *vectors = work + cells, *basis = vectors + cells, *upper = basis + cells;
        double *norms = upper + n * n;
        int fine;
        transpose_into(a.at, m, n, work);
        UNLOCKED_IF((double)cells * (double)n > LONG_WORK,
                    fine = factor_columns(work, m, n, vectors, basis, norms));
        for (Py_ssize_t k = 0; fine && k < cells; k++)
            fine = moderate(work[k]) & moderate(basis[k]);
        if (fine) {
            for (Py_ssize_t i = 0; i < n; i++)
                for (Py_ssize_t j = 0; j < n; j++)
                    upper[i * n + j] = j >= i ? work[j * m + i] : 0.0;
            transpose_into(basis, n, m, vectors);
            PyObject *q = table_to_tuple(vectors, m, n);
            PyObject *r = q != NULL ? table_to_tuple(upper, n, n) : NULL;
            PyObject *lengths = r != NULL ? vector_to_tuple(norms, n) : NULL;
            if (lengths != NULL)
                result = Py_BuildValue("(NNN)", q, r, lengths);
            else {
                Py_XDECREF(q);
                Py_XDECREF(r);
            }
        }
    }
    PyMem_Free(work);
    PyMem_Free(a.at);
    return result;
}

/* (rows, right): R, and the first entries of Q' right */
static PyObject *run_reduced_system(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a = {0};
    if (names != NULL || count != 2 || !load_table(args[0], &a, 1))
        return NULL;
    const Py_ssize_t m = a.rows, n = a.columns, cells = m * n;
    PyObject *result = NULL;
    double *work = m >= n && m <= MOST_TERMS ? doubles(2 * cells + m + n * n) : NULL;
    if (work != NULL) {
        double *right = work + cells, *vectors = right + m, *upper = vectors + cells;
        int fine = load_vector(args[1], m, right, 1);
        transpose_into(a.at, m, n, work);
        if (fine)
            UNLOCKED_IF((double)cells * (double)n > LONG_WORK,
                        fine = reduce_columns(work, m, n, n + 1, vectors));
        for (Py_ssize_t k = 0; fine && k < cells + m; k++)
            fine = moderate(work[k]);
        for (Py_ssize_t i = 0; fine && i < n; i++)
            for (Py_ssize_t j = 0; j < n; j++)
                upper[i * n + j] = j >= i ? work[j * m + i] : 0.0;
        PyObject *triangle = fine ? table_to_tuple(upper, n, n) : NULL;
        PyObject *projected = triangle != NULL ? vector_to_tuple(right, n) : NULL;
        if (projected != NULL)
            result = Py_BuildValue("(NN)", triangle, projected);
        else
            Py_XDECREF(triangle);
    }
    PyMem_Free(work);
    PyMem_Free(a.at);
    return result;
}

int reduced_columns(double *a, Py_ssize_t rows, Py_ssize_t columns, Py_ssize_t all,
                    double *vectors)
{
    return reduce_columns(a, rows, columns, all, vectors);
}

double python_length(const double *x, Py_ssize_t size)
{
    return norm(x, 1, size);
}

/* (values): math.hypot(*values) */
static PyObject *run_norm(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = count == 1 && names == NULL ? length_of(args[0]) : -1;
    double *x = size < 0 ? NULL : doubles(size);
    PyObject *result = NULL;
    if (x != NULL && load_vector(args[0], size, x, 0)) {
        const double value = norm(x, 1, size);
        if (value >= 0.0)
            result = PyFloat_FromDouble(value);
    }
    PyMem_Free(x);
    return result;
}

const KernelEntry dense_kernels[] = {
    {"dot", run_dot, 0, 3 | IF_DOUBLE | WHOLE_ARRAYS},
    {"dot_unchecked", run_dot_unchecked, 0, 3 | IF_DOUBLE},
    {"rounded_sum", run_rounded_sum, 0, 1},
    {"matvec", run_matvec, 0, 3 | IF_DOUBLE | WHOLE_ARRAYS},
    {"matmul", run_matmul, 0, 3 | IF_DOUBLE | WHOLE_ARRAYS},
    {"exponential_series", run_exponential},
    {"rounded_products", run_rounded_products, 4},
    {"sandwich", run_sandwich, 0, 3 | IF_DOUBLE | WHOLE_ARRAYS},
    {"quadratic_form", run_quadratic_form, 0, 3 | IF_DOUBLE | WHOLE_ARRAYS},
    {"cholesky", run_cholesky, 0, 1 | BY_THE_FIRST},
    {"solve_lower", run_solve_lower, 0, 3 | BY_THE_FIRST},
    {"solve_upper", run_solve_upper, 0, 3 | BY_THE_FIRST},
    {"cholesky_solve", run_cholesky_solve, 0, 3 | BY_THE_FIRST},
    {"solve_lower_many", run_solve_lower_many, 0, 3 | BY_THE_FIRST},
    {"solve_upper_many", run_solve_upper_many, 0, 3 | BY_THE_FIRST},
    {"cholesky_solve_many", run_cholesky_solve_many, 0, 3 | BY_THE_FIRST},
    {"lu_solve_many", run_lu_solve_many, 0, 7 | BY_THE_FIRST},
    {"inverse_spd", run_inverse_spd, 0, 1 | BY_THE_FIRST},
    {"inverse_from_cholesky", run_inverse_from_cholesky, 0, 1 | BY_THE_FIRST},
    {"lu_solve", run_lu_solve, 0, 7 | BY_THE_FIRST},
    {"lu_diagonal", run_lu_diagonal, 0, 1},
    {"symmetric_eigen", run_symmetric_eigen, 0, 1},
    {"rotated_columns", run_rotated_columns},
    {"reflected_columns", run_reflected_columns},
    {"reduced_system", run_reduced_system},
    {"norm", run_norm, 0, 1},
    {NULL, NULL},
};
