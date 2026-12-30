/* General real matrices with the bits of uncertis.numerics.linalg.nonsymmetric and
 * uncertis.numerics.linalg._real_schur: balancing, the real Schur form, its eigenvectors and
 * the complex triangle.
 *
 * The rows of a matrix lie one after the other, and each has some zeros behind it, so that
 * columns are treated eight at a time. Inner products are rounded once (exact.h); everything
 * else is done in the order of the Python code. */

#include "complexes.h"

#define TOGETHER 8
#define EPSILON 0x1p-52
/* Entries of the matrices. Nothing overflows then, and the inner products are exact. */
#define MODERATE 0x1p300
#define LARGE 0x1p300
#define MOST_STEPS 100
#define UNUSUAL 10

/* -- Square matrices with room behind every row --------------------------------------------- */

typedef struct {
    Py_ssize_t size, wide; /* numbers in a row, and places for them */
    double *at;
} Square;

static inline double *row_of(const Square *matrix, Py_ssize_t i)
{
    return matrix->at + i * matrix->wide;
}

static Py_ssize_t places_for(Py_ssize_t size)
{
    return (size + TOGETHER - 1) / TOGETHER * TOGETHER;
}

/* Read a square matrix with ``size`` rows; 0 if Python has to look at it. */
static int load_square(PyObject *object, const Square *matrix)
{
    int fine = length_of(object) == matrix->size;
    for (Py_ssize_t i = 0; fine && i < matrix->size; i++) {
        double *row = row_of(matrix, i);
        fine = load_vector(items_of(object)[i], matrix->size, row, 0);
        for (Py_ssize_t j = 0; j < matrix->size; j++)
            fine = fine && fabs(row[j]) < MODERATE;
        for (Py_ssize_t j = matrix->size; j < matrix->wide; j++)
            row[j] = 0.0;
    }
    return fine;
}

static PyObject *square_to_tuple(const Square *matrix)
{
    PyObject *rows = PyTuple_New(matrix->size);
    for (Py_ssize_t i = 0; rows != NULL && i < matrix->size; i++) {
        PyObject *row = vector_to_tuple(row_of(matrix, i), matrix->size);
        if (row == NULL)
            Py_CLEAR(rows);
        else
            PyTuple_SET_ITEM(rows, i, row);
    }
    return rows;
}

/* The size of a matrix that a kernel may read, or 0 */
static Py_ssize_t size_of(PyObject *matrix)
{
    const Py_ssize_t size = length_of(matrix);
    return size > 0 && size <= 20000 ? size : 0;
}

/* -- Balancing ------------------------------------------------------------------------------ */

#define BALANCED 0.95
#define BALANCING_SWEEPS 100
#define BALANCING_EXPONENT 500

/* The exponent of the largest number in a matrix, or 0 if there are only zeros */
static int exponent_of(const Square *matrix)
{
    double top = 0.0;
    int exponent = 0;
    for (Py_ssize_t i = 0; i < matrix->size; i++)
        for (Py_ssize_t j = 0; j < matrix->size; j++)
            top = fabs(row_of(matrix, i)[j]) > top ? fabs(row_of(matrix, i)[j]) : top;
    if (top > 0.0)
        frexp(top, &exponent);
    return exponent;
}

/* _balancing_exponents: 1, 0 if Python has to do it, or -1 with an exception */
static int balance(const Square *matrix, int *exponents, double *column)
{
    const Py_ssize_t n = matrix->size;
    double work = 0.0;
    for (int sweep = 0; sweep < BALANCING_SWEEPS; sweep++) {
        int changed = 0;
        if (!go_on(&work, 4.0 * (double)n * (double)n))
            return -1;
        for (Py_ssize_t i = 0; i < n; i++) {
            double *row = row_of(matrix, i);
            for (Py_ssize_t j = 0; j < n; j++)
                column[j] = row_of(matrix, j)[i];
            const double down = python_length(column, n), across = python_length(row, n);
            if (down < 0.0 || across < 0.0)
                return 0;
            if (down == 0.0 || across == 0.0)
                continue;
            int first, second;
            const double one = frexp(across, &first), two = frexp(down, &second);
            const double beside = one > two ? 0.5 : one < two ? -0.5 : 0.0;
            int k = (int)nearbyint(0.5 * ((double)(first - second) + beside));
            k = k < BALANCING_EXPONENT - exponents[i] ? k : BALANCING_EXPONENT - exponents[i];
            k = k > -BALANCING_EXPONENT - exponents[i] ? k : -BALANCING_EXPONENT - exponents[i];
            const double factor = ldexp(1.0, k);
            const double smaller = down * factor + across / factor;
            if (smaller >= BALANCED * (down + across))
                continue;
            exponents[i] += k;
            changed = 1;
            for (Py_ssize_t j = 0; j < n; j++)
                if (j != i) {
                    row_of(matrix, j)[i] = row_of(matrix, j)[i] * factor;
                    row[j] = row[j] / factor;
                }
        }
        if (!changed)
            break;
    }
    return 1;
}

/* (matrix,): the balanced matrix with entries below one, the exponents of the scaling, and
 * that of the common factor */
static PyObject *run_balanced(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t n = names == NULL && count == 1 ? size_of(args[0]) : 0;
    if (n == 0)
        return NULL;
    Square matrix = {n, places_for(n), NULL};
    matrix.at = doubles(n * matrix.wide + n);
    int *exponents = PyMem_Calloc((size_t)n, sizeof(int));
    PyObject *found = NULL;
    if (matrix.at != NULL && exponents != NULL && load_square(args[0], &matrix) &&
        balance(&matrix, exponents, matrix.at + n * matrix.wide) == 1) {
        const int second = exponent_of(&matrix);
        PyObject *numbers = PyTuple_New(n);
        int fine = 1;
        for (Py_ssize_t i = 0; i < n; i++) {
            for (Py_ssize_t j = 0; j < n; j++)
                fine = fine && shifted(row_of(&matrix, i)[j], -second, row_of(&matrix, i) + j);
            PyObject *number = numbers == NULL ? NULL : PyLong_FromLong(exponents[i]);
            if (number == NULL)
                Py_CLEAR(numbers);
            else
                PyTuple_SET_ITEM(numbers, i, number);
        }
        PyObject *rows = numbers == NULL || !fine ? NULL : square_to_tuple(&matrix);
        if (rows != NULL)
            found = Py_BuildValue("(OOi)", rows, numbers, second);
        Py_XDECREF(rows);
        Py_XDECREF(numbers);
    }
    PyMem_Free(exponents);
    PyMem_Free(matrix.at);
    return found;
}

/* -- The real Schur form ---------------------------------------------------------------------- */

typedef struct {
    Square h, q;       /* the matrix, and the rows of Q'; without them q.at is NULL */
    double *v, *sums;  /* a reflection, and its product with the columns */
    double work;
} Form;

/* block_roots: the eigenvalues of [[a, b], [c, d]] are d + far and d + near, or d + far + i turn
 * and its conjugate */
typedef struct {
    double far, near, turn;
} Roots;

static Roots roots_of(double a, double b, double c, double d)
{
    const double half = 0.5 * (a - d), coupling = sqrt(fabs(b)) * sqrt(fabs(c));
    const double size = coupling > fabs(half) ? coupling : fabs(half);
    if (size == 0.0)
        return (Roots){0.0, 0.0, 0.0};
    const double sign = copysign(1.0, b) * copysign(1.0, c);
    const double one = half / size, two = coupling / size;
    const double level = one * one + sign * (two * two);
    if (level < 0.0)
        return (Roots){half, half, size * sqrt(-level)};
    const double far = half + copysign(size * sqrt(level), half);
    return (Roots){far, far != 0.0 ? -sign * (coupling / far) * coupling : 0.0, 0.0};
}

/* sums[j] = the inner product of v and the column j of the rows from ``start`` on, rounded once */
FOR_THIS_PROCESSOR
static int column_sums(const Square *matrix, Py_ssize_t start, Py_ssize_t begin, const double *v,
                       double *sums)
{
    const Py_ssize_t size = matrix->size - start, wide = matrix->wide;
    const double *rows = matrix->at + start * wide;
    for (Py_ssize_t first = begin / TOGETHER * TOGETHER; first < matrix->size;
         first += TOGETHER) {
        double s[TOGETHER], c[TOGETHER], a[TOGETHER];
        for (int l = 0; l < TOGETHER; l++)
            s[l] = c[l] = a[l] = 0.0;
        for (Py_ssize_t i = 0; i < size; i++) {
            const double *line = rows + i * wide + first;
            for (int l = 0; l < TOGETHER; l++) {
                const double p = v[i] * line[l];
                double error;
                TWO_SUM(s[l], p, error);
                c[l] += error;
                a[l] += fabs(error);
            }
        }
        for (int l = 0; l < TOGETHER; l++)
            if (!settled(s[l], c[l], a[l], (double)size, sums + first + l) &&
                !exact_sum(rows + first + l, wide, v, size, sums + first + l))
                return 0;
    }
    return 1;
}

/* rows <- (1 - share v v') rows, for the columns from ``begin`` on */
FOR_THIS_PROCESSOR
static int reflect_rows(Form *form, const Square *matrix, Py_ssize_t start, Py_ssize_t begin,
                        double share)
{
    double *restrict sums = form->sums;
    if (!column_sums(matrix, start, begin, form->v, sums))
        return 0;
    for (Py_ssize_t j = begin; j < matrix->wide; j++)
        sums[j] = share * sums[j];
    for (Py_ssize_t i = start; i < matrix->size; i++) {
        double *restrict row = row_of(matrix, i);
        const double a = form->v[i - start];
        for (Py_ssize_t j = begin; j < matrix->wide; j++)
            row[j] = row[j] - a * sums[j];
    }
    return 1;
}

/* _reflect: 1, or 0 if Python has to do it */
FOR_THIS_PROCESSOR
static int reflect_column(Form *form, Py_ssize_t k)
{
    const Square *h = &form->h;
    const Py_ssize_t n = h->size, start = k + 1, size = n - start;
    double *restrict v = form->v;
    for (Py_ssize_t i = 0; i < size; i++)
        v[i] = row_of(h, start + i)[k];
    const double rest = python_length(v + 1, size - 1);
    if (rest == 0.0)
        return 1;
    const double first = v[0], pair[2] = {first, rest}, length = python_length(pair, 2);
    if (!(rest > 0.0 && length > 0.0))
        return 0;
    const double beta = -copysign(length, first), share = (beta - first) / beta;
    v[0] = 1.0;
    for (Py_ssize_t i = 1; i < size; i++)
        v[i] = v[i] / (first - beta);
    if (!reflect_rows(form, h, start, start, share) ||
        (form->q.at != NULL && !reflect_rows(form, &form->q, start, 1, share)))
        return 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double *restrict part = row_of(h, i) + start, s;
        if (!dot_rounded_once(part, v, size, &s))
            return 0;
        s = share * s;
        for (Py_ssize_t j = 0; j < size; j++)
            part[j] = part[j] - s * v[j];
    }
    row_of(h, start)[k] = beta;
    for (Py_ssize_t i = start + 1; i < n; i++)
        row_of(h, i)[k] = 0.0;
    return 1;
}

/* The two shifts are the eigenvalues of a block with x and y on its diagonal; w is the product
 * of its other two entries. */
typedef struct {
    double x, y, w;
} Shifts;

/* _first_column: the row where a double step starts, and its first direction */
static Py_ssize_t first_column(const Square *h, Py_ssize_t low, Py_ssize_t high, Shifts shifts,
                               double *column)
{
    Py_ssize_t m = high - 2;
    for (;; m--) {
        const double *row = row_of(h, m), *next = row_of(h, m + 1);
        const double z = row[m], right = shifts.x - z, left = shifts.y - z;
        double a = (right * left - shifts.w) / next[m] + row[m + 1];
        double b = next[m + 1] - z - right - left, c = row_of(h, m + 2)[m + 1];
        double size = fabs(a) + fabs(b) + fabs(c);
        size = size != 0.0 ? size : 1.0;
        a = a / size;
        b = b / size;
        c = c / size;
        column[0] = a;
        column[1] = b;
        column[2] = c;
        if (m == low)
            break;
        const double above = fabs(row[m - 1]) * (fabs(b) + fabs(c));
        const double around = fabs(row_of(h, m - 1)[m - 1]) + fabs(z) + fabs(next[m + 1]);
        if (above <= EPSILON * fabs(a) * around)
            break;
    }
    return m;
}

/* A reflection 1 - share v v' with v = (1, b, c) */
typedef struct {
    double share, b, c;
} Mirror;

static ALWAYS_INLINE void mirror_rows(const Square *matrix, Py_ssize_t k, int three,
                                      Py_ssize_t first, Py_ssize_t stop, Mirror by)
{
    double *restrict one = row_of(matrix, k), *restrict two = row_of(matrix, k + 1);
    if (three) {
        double *restrict six = row_of(matrix, k + 2);
        for (Py_ssize_t j = first; j < stop; j++) {
            const double s = by.share * (one[j] + by.b * two[j] + by.c * six[j]);
            one[j] = one[j] - s;
            two[j] = two[j] - s * by.b;
            six[j] = six[j] - s * by.c;
        }
    } else
        for (Py_ssize_t j = first; j < stop; j++) {
            const double s = by.share * (one[j] + by.b * two[j]);
            one[j] = one[j] - s;
            two[j] = two[j] - s * by.b;
        }
}

/* _double_step: 1, or 0 if Python has to do it */
FOR_THIS_PROCESSOR
static int double_step(Form *form, Py_ssize_t low, Py_ssize_t high, Shifts shifts)
{
    const Square *h = &form->h;
    const int whole = form->q.at != NULL;
    double column[3];
    const Py_ssize_t start = first_column(h, low, high, shifts, column);
    for (Py_ssize_t k = start; k < high; k++) {
        const int three = k + 1 < high;
        if (k > start) {
            column[0] = row_of(h, k)[k - 1];
            column[1] = row_of(h, k + 1)[k - 1];
            column[2] = three ? row_of(h, k + 2)[k - 1] : 0.0;
        }
        const double rest = python_length(column + 1, 2), p = column[0];
        if (rest == 0.0)
            continue;
        const double pair[2] = {p, rest}, length = python_length(pair, 2);
        if (!(rest > 0.0 && length > 0.0))
            return 0;
        const double beta = -copysign(length, p), share = (beta - p) / beta;
        if (k > start) {
            row_of(h, k)[k - 1] = beta;
            row_of(h, k + 1)[k - 1] = 0.0;
            if (three)
                row_of(h, k + 2)[k - 1] = 0.0;
        } else if (k > low)
            row_of(h, k)[k - 1] = row_of(h, k)[k - 1] * (1.0 - share);
        const Mirror by = {share, column[1] / (p - beta), column[2] / (p - beta)};
        mirror_rows(h, k, three, k, whole ? h->size : high + 1, by);
        if (whole)
            mirror_rows(&form->q, k, three, 0, h->wide, by);
        const Py_ssize_t last = k + 3 < high ? k + 3 : high;
        for (Py_ssize_t i = whole ? 0 : low; i <= last; i++) {
            double *row = row_of(h, i) + k;
            if (three) {
                const double s = by.share * (row[0] + by.b * row[1] + by.c * row[2]);
                row[0] = row[0] - s;
                row[1] = row[1] - s * by.b;
                row[2] = row[2] - s * by.c;
            } else {
                const double s = by.share * (row[0] + by.b * row[1]);
                row[0] = row[0] - s;
                row[1] = row[1] - s * by.b;
            }
        }
    }
    return 1;
}

/* _split: 1, or 0 if Python has to do it */
FOR_THIS_PROCESSOR
static int split_block(Form *form, Py_ssize_t k)
{
    const Square *h = &form->h;
    double *restrict one = row_of(h, k), *restrict two = row_of(h, k + 1);
    const double a = one[k], b = one[k + 1], c = two[k], d = two[k + 1];
    const Roots roots = roots_of(a, b, c, d);
    if (roots.turn != 0.0)
        return 1;
    one[k] = d + roots.far;
    one[k + 1] = b - c;
    two[k] = 0.0;
    two[k + 1] = d + roots.near;
    if (form->q.at == NULL)
        return 1;
    const double side[2] = {roots.far, c}, size = python_length(side, 2);
    if (!(size > 0.0))
        return 0;
    const double cosine = roots.far / size, sine = c / size;
    for (Py_ssize_t j = k + 2; j < h->size; j++) {
        const double x = one[j], y = two[j];
        one[j] = cosine * x + sine * y;
        two[j] = cosine * y - sine * x;
    }
    double *restrict first = row_of(&form->q, k), *restrict second = row_of(&form->q, k + 1);
    for (Py_ssize_t j = 0; j < h->size; j++) {
        const double x = first[j], y = second[j];
        first[j] = cosine * x + sine * y;
        second[j] = cosine * y - sine * x;
    }
    for (Py_ssize_t i = 0; i < k; i++) {
        double *row = row_of(h, i) + k;
        const double x = row[0], y = row[1];
        row[0] = cosine * x + sine * y;
        row[1] = cosine * y - sine * x;
    }
    return 1;
}

/* The steps with two shifts: 1, or 0 if Python has to do it or with an exception */
static int triangularize(Form *form)
{
    const Square *h = &form->h;
    const Py_ssize_t n = h->size;
    double norm = 0.0;
    for (Py_ssize_t i = 0; i < n; i++)
        for (Py_ssize_t j = 0; j < n; j++)
            norm = fabs(row_of(h, i)[j]) > norm ? fabs(row_of(h, i)[j]) : norm;
    norm = norm != 0.0 ? norm : 1.0;
    int steps = 0;
    for (Py_ssize_t high = n - 1; high > 0;) {
        Py_ssize_t low = high;
        for (; low > 0; low--) {
            double *row = row_of(h, low);
            double local = fabs(row_of(h, low - 1)[low - 1]) + fabs(row[low]);
            local = local != 0.0 ? local : norm;
            if (fabs(row[low - 1]) <= EPSILON * local) {
                row[low - 1] = 0.0;
                break;
            }
        }
        if (low >= high - 1) {
            if (low < high && !split_block(form, low))
                return 0;
            high = low - 1;
            steps = 0;
            continue;
        }
        steps++;
        if (steps > MOST_STEPS || !go_on(&form->work, 30.0 * (double)n * (double)(high - low)))
            return 0;
        const double *last = row_of(h, high), *above = row_of(h, high - 1);
        Shifts shifts = {last[high], above[high - 1], last[high - 1] * above[high]};
        if (steps % UNUSUAL == 0) {
            const double size = fabs(last[high - 1]) + fabs(above[high - 2]);
            shifts.x = shifts.y = shifts.x + 0.75 * size;
            shifts.w = -0.4375 * size * size;
        }
        if (!double_step(form, low, high, shifts))
            return 0;
    }
    return 1;
}

/* (matrix, whole): T and Q', or T with the right blocks on its diagonal and an empty tuple */
static PyObject *run_real_schur(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t n = names == NULL && count == 2 ? size_of(args[0]) : 0;
    if (n == 0 || !PyBool_Check(args[1]))
        return NULL;
    const int whole = args[1] == Py_True;
    const Py_ssize_t wide = places_for(n), cells = n * wide;
    double *room = doubles((whole ? 2 : 1) * cells + 2 * wide);
    if (room == NULL)
        return NULL;
    Form form = {.h = {n, wide, room}, .v = room + cells, .sums = room + cells + wide};
    if (whole) {
        form.q = (Square){n, wide, room + cells + 2 * wide};
        memset(form.q.at, 0, sizeof(double) * (size_t)cells);
        for (Py_ssize_t i = 0; i < n; i++)
            row_of(&form.q, i)[i] = 1.0;
    }
    PyObject *found = NULL;
    int fine = load_square(args[0], &form.h);
    for (Py_ssize_t k = 0; fine && k < n - 2; k++) {
        const double size = (double)(n - k);
        fine = go_on(&form.work, 20.0 * (double)n * size) && reflect_column(&form, k);
    }
    if (fine && triangularize(&form)) {
        PyObject *t = square_to_tuple(&form.h);
        PyObject *q = t == NULL ? NULL : whole ? square_to_tuple(&form.q) : PyTuple_New(0);
        if (q != NULL)
            found = PyTuple_Pack(2, t, q);
        Py_XDECREF(t);
        Py_XDECREF(q);
    }
    PyMem_Free(room);
    return found;
}

/* -- Eigenvectors ------------------------------------------------------------------------------ */

static inline Complex quotient(Complex a, Complex b)
{
    const Py_complex found = _Py_c_quot((Py_complex){a.re, a.im}, (Py_complex){b.re, b.im});
    return (Complex){found.real, found.imag};
}

static inline Complex real_number(double value)
{
    return (Complex){value, 0.0};
}

static inline double size_of_parts(Complex z)
{
    return fabs(z.re) + fabs(z.im);
}

static inline double not_zero(double gap, double small)
{
    return fabs(gap) >= small ? gap : small;
}

static inline Complex not_zero_either(Complex gap, double small)
{
    return size_of_parts(gap) < small ? real_number(small) : gap;
}

/* Divide the components from ``start`` to ``stop`` if one of the first two is large. */
static void keep_moderate(double *y, double *other, Py_ssize_t start, Py_ssize_t stop)
{
    double top = fmax(fabs(y[start]), fabs(y[start + 1]));
    if (other != NULL)
        top = fmax(top, fmax(fabs(other[start]), fabs(other[start + 1])));
    if (top >= LARGE)
        for (Py_ssize_t i = start; i < stop; i++) {
            y[i] = y[i] / LARGE;
            if (other != NULL)
                other[i] = other[i] / LARGE;
        }
}

/* _real_solution: y[0] ... y[k]; 0 if there is no memory */
static int real_solution(const Square *t, Py_ssize_t k, double small, double *y)
{
    const double value = row_of(t, k)[k];
    y[k] = 1.0;
    for (Py_ssize_t i = k - 1; i >= 0;) {
        const double *row = row_of(t, i), *other = row_of(t, i > 0 ? i - 1 : 0);
        double rest, above;
        if (!dot_rounded_once(row + i + 1, y + i + 1, k - i, &rest))
            return 0;
        if (i == 0 || row[i - 1] == 0.0) {
            y[i] = rest / not_zero(value - row[i], small);
            keep_moderate(y, NULL, i, k + 1);
            i--;
            continue;
        }
        const double a = other[i - 1], b = other[i], c = row[i - 1], d = row[i];
        if (!dot_rounded_once(other + i + 1, y + i + 1, k - i, &above))
            return 0;
        const double p = value - a, s = value - d;
        if (fabs(p) >= fabs(c)) {
            const double ratio = c / p;
            y[i] = (rest + ratio * above) / not_zero(s - ratio * b, small);
            y[i - 1] = (above + b * y[i]) / p;
        } else {
            const double ratio = p / c;
            y[i] = (above + ratio * rest) / not_zero(ratio * s - b, small);
            y[i - 1] = (s * y[i] - rest) / c;
        }
        keep_moderate(y, NULL, i - 1, k + 1);
        i -= 2;
    }
    return 1;
}

static int complex_inner(const double *row, const double *re, const double *im,
                         Py_ssize_t size, Complex *value)
{
    return dot_rounded_once(row, re, size, &value->re) &&
           dot_rounded_once(row, im, size, &value->im);
}

/* _complex_solution: the parts of y[0] ... y[k + 1]; 0 if there is no memory */
static int complex_solution(const Square *t, Py_ssize_t k, double small, double *re, double *im)
{
    const double *first = row_of(t, k) + k, *second = row_of(t, k + 1) + k;
    const Roots roots = roots_of(first[0], first[1], second[0], second[1]);
    const Complex value = {second[1] + roots.far, roots.turn};
    re[k] = roots.far;
    im[k] = roots.turn;
    re[k + 1] = second[0];
    im[k + 1] = 0.0;
    for (Py_ssize_t i = k - 1; i >= 0;) {
        const double *row = row_of(t, i), *other = row_of(t, i > 0 ? i - 1 : 0);
        const Py_ssize_t next = i + 1, size = k + 1 - i;
        Complex rest, above;
        if (!complex_inner(row + next, re + next, im + next, size, &rest))
            return 0;
        if (i == 0 || row[i - 1] == 0.0) {
            const Complex gap = minus(value, real_number(row[i]));
            const Complex y = quotient(rest, not_zero_either(gap, small));
            re[i] = y.re;
            im[i] = y.im;
            keep_moderate(re, im, i, k + 2);
            i--;
            continue;
        }
        if (!complex_inner(other + next, re + next, im + next, size, &above))
            return 0;
        const Complex a = real_number(other[i - 1]), b = real_number(other[i]);
        const Complex c = real_number(row[i - 1]), d = real_number(row[i]);
        const Complex p = minus(value, a), s = minus(value, d);
        Complex u, v;
        if (size_of_parts(p) >= fabs(c.re)) {
            const Complex ratio = quotient(c, p), gap = minus(s, times(ratio, b));
            v = quotient(plus(rest, times(ratio, above)), not_zero_either(gap, small));
            u = quotient(plus(above, times(b, v)), p);
        } else {
            const Complex ratio = quotient(p, c), gap = minus(times(ratio, s), b);
            v = quotient(plus(above, times(ratio, rest)), not_zero_either(gap, small));
            u = quotient(minus(times(s, v), rest), c);
        }
        re[i - 1] = u.re;
        im[i - 1] = u.im;
        re[i] = v.re;
        im[i] = v.im;
        keep_moderate(re, im, i - 1, k + 2);
        i -= 2;
    }
    return 1;
}

/* top * sqrt(sum of (v / top)^2) for the sizes of the components; 0 if Python has to do it.
 * ``*at``: the first of the largest */
static int length_of_sizes(double *sizes, Py_ssize_t n, Py_ssize_t *at, double *top,
                           double *length)
{
    double total;
    *at = 0;
    for (Py_ssize_t i = 1; i < n; i++)
        if (sizes[i] > sizes[*at])
            *at = i;
    *top = sizes[*at];
    if (!(*top > 0.0 && *top < LARGEST))
        return 0;
    for (Py_ssize_t i = 0; i < n; i++)
        sizes[i] = sizes[i] / *top;
    if (!dot_rounded_once(sizes, sizes, n, &total))
        return 0;
    *length = *top * sqrt(total);
    return 1;
}

/* A tuple of complex numbers; ``sign`` belongs to the imaginary parts. */
static PyObject *complex_vector(const double *re, const double *im, double sign, Py_ssize_t n)
{
    PyObject *vector = PyTuple_New(n);
    for (Py_ssize_t i = 0; vector != NULL && i < n; i++) {
        PyObject *z = PyComplex_FromDoubles(re[i], im == NULL ? 0.0 : sign < 0.0 ? -im[i] : im[i]);
        if (z == NULL)
            Py_CLEAR(vector);
        else
            PyTuple_SET_ITEM(vector, i, z);
    }
    return vector;
}

/* x = D Q y for the first ``many`` columns of Q, whose rows are ``lines`` */
static int moved_back(const Square *lines, const double *weights, const double *y,
                      Py_ssize_t many, double *x)
{
    for (Py_ssize_t i = 0; i < lines->size; i++) {
        if (!dot_rounded_once(row_of(lines, i), y, many, x + i))
            return 0;
        x[i] = weights[i] * x[i];
    }
    return 1;
}

/* The vector of the real eigenvalue k, or NULL */
static PyObject *real_vector(const Square *t, const Square *lines, const double *weights,
                             Py_ssize_t k, double small, double *room)
{
    const Py_ssize_t n = t->size;
    double *y = room, *x = room + n, *sizes = room + 2 * n, top, length;
    Py_ssize_t at;
    if (!real_solution(t, k, small, y) || !moved_back(lines, weights, y, k + 1, x))
        return NULL;
    for (Py_ssize_t i = 0; i < n; i++)
        sizes[i] = fabs(x[i]);
    if (!length_of_sizes(sizes, n, &at, &top, &length))
        return NULL;
    length = copysign(length, x[at]);
    for (Py_ssize_t i = 0; i < n; i++)
        x[i] = x[i] / length;
    return complex_vector(x, NULL, 1.0, n);
}

/* The two vectors of the block with the rows k and k + 1; 0 if there are none */
static int conjugate_vectors(const Square *t, const Square *lines, const double *weights,
                             Py_ssize_t k, double small, double *room, PyObject **found)
{
    const Py_ssize_t n = t->size;
    double *re = room, *im = room + n, *x = room + 2 * n, *y = room + 3 * n;
    double *sizes = room + 4 * n, top, length;
    Py_ssize_t at;
    if (!complex_solution(t, k, small, re, im) || !moved_back(lines, weights, re, k + 2, x) ||
        !moved_back(lines, weights, im, k + 2, y))
        return 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        const double parts[2] = {x[i], y[i]};
        sizes[i] = python_length(parts, 2);
        if (sizes[i] < 0.0)
            return 0;
    }
    if (!length_of_sizes(sizes, n, &at, &top, &length))
        return 0;
    const double cosine = x[at] / top, sine = y[at] / top;
    for (Py_ssize_t i = 0; i < n; i++) {
        re[i] = (x[i] * cosine + y[i] * sine) / length;
        im[i] = (y[i] * cosine - x[i] * sine) / length;
    }
    im[at] = 0.0;
    found[0] = complex_vector(re, im, 1.0, n);
    found[1] = found[0] == NULL ? NULL : complex_vector(re, im, -1.0, n);
    if (found[1] == NULL)
        Py_CLEAR(found[0]);
    return found[1] != NULL;
}

/* (T, Q', weights): the unit vectors D Q y for T y = z y, in the order of the diagonal */
static PyObject *run_schur_vectors(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t n = names == NULL && count == 3 ? size_of(args[0]) : 0;
    if (n == 0)
        return NULL;
    const Py_ssize_t wide = places_for(n), cells = n * wide;
    double *room = doubles(3 * cells + 6 * n), work = 0.0;
    if (room == NULL)
        return NULL;
    const Square t = {n, wide, room}, turned = {n, wide, room + cells};
    const Square lines = {n, wide, room + 2 * cells};
    double *weights = room + 3 * cells, *rest = weights + n, small = 0.0;
    PyObject *found = NULL;
    if (load_square(args[0], &t) && load_square(args[1], &turned) &&
        load_vector(args[2], n, weights, 1))
        found = PyTuple_New(n);
    for (Py_ssize_t i = 0; i < n; i++)
        for (Py_ssize_t j = 0; j < n; j++) {
            small = fabs(row_of(&t, i)[j]) > small ? fabs(row_of(&t, i)[j]) : small;
            row_of(&lines, j)[i] = row_of(&turned, i)[j];
        }
    small = EPSILON * small;
    small = small != 0.0 ? small : EPSILON;
    for (Py_ssize_t k = 0; found != NULL && k < n;) {
        PyObject *vector[2] = {NULL, NULL};
        const int pair = k + 1 < n && row_of(&t, k + 1)[k] != 0.0;
        if (!go_on(&work, 8.0 * (double)n * (double)n))
            Py_CLEAR(found);
        else if (pair) {
            if (!conjugate_vectors(&t, &lines, weights, k, small, rest, vector))
                Py_CLEAR(found);
        } else if ((vector[0] = real_vector(&t, &lines, weights, k, small, rest)) == NULL)
            Py_CLEAR(found);
        for (int l = 0; found != NULL && l <= pair; l++)
            PyTuple_SET_ITEM(found, k + l, vector[l]);
        k += 1 + pair;
    }
    PyMem_Free(room);
    return found;
}

/* -- The complex triangle ------------------------------------------------------------------------ */

typedef struct {
    double real, imaginary, sine;
} Turn;

/* Two columns of complex numbers, which are at ``k`` and behind it, for ``many`` rows */
static void turn_columns(Complex *at, Py_ssize_t size, Py_ssize_t many, Py_ssize_t k, Turn by)
{
    const Complex cosine = {by.real, by.imaginary}, conjugate = {by.real, -by.imaginary};
    const Complex weight = {by.sine, 0.0};
    for (Py_ssize_t i = 0; i < many; i++) {
        Complex *row = at + i * size + k;
        const Complex x = row[0], y = row[1];
        row[0] = plus(times(x, cosine), times(y, weight));
        row[1] = minus(times(y, conjugate), times(x, weight));
    }
}

static PyObject *complex_rows(const Complex *at, Py_ssize_t n)
{
    PyObject *rows = PyTuple_New(n);
    for (Py_ssize_t i = 0; rows != NULL && i < n; i++) {
        PyObject *row = PyTuple_New(n);
        for (Py_ssize_t j = 0; row != NULL && j < n; j++) {
            PyObject *z = PyComplex_FromDoubles(at[i * n + j].re, at[i * n + j].im);
            if (z == NULL)
                Py_CLEAR(row);
            else
                PyTuple_SET_ITEM(row, j, z);
        }
        if (row == NULL)
            Py_CLEAR(rows);
        else
            PyTuple_SET_ITEM(rows, i, row);
    }
    return rows;
}

/* (T, Q'): an upper triangular T and Q with A = Q T Q* */
static PyObject *run_complex_triangle(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t n = names == NULL && count == 2 ? size_of(args[0]) : 0;
    if (n == 0)
        return NULL;
    const Py_ssize_t wide = places_for(n), cells = n * wide;
    double *room = doubles(2 * cells + 4 * n * n), work = 0.0;
    if (room == NULL)
        return NULL;
    const Square t = {n, wide, room}, turned = {n, wide, room + cells};
    Complex *rows = (Complex *)(room + 2 * cells), *q = rows + n * n;
    int fine = load_square(args[0], &t) && load_square(args[1], &turned);
    for (Py_ssize_t i = 0; fine && i < n; i++)
        for (Py_ssize_t j = 0; j < n; j++) {
            rows[i * n + j] = real_number(row_of(&t, i)[j]);
            q[i * n + j] = real_number(row_of(&turned, j)[i]);
        }
    for (Py_ssize_t k = 0; fine && k < n - 1; k++) {
        const double *up = row_of(&t, k), *low = row_of(&t, k + 1), c = low[k];
        if (c == 0.0)
            continue;
        const double a = up[k], b = up[k + 1], d = low[k + 1];
        const Roots roots = roots_of(a, b, c, d);
        const double half = roots.far, turn = roots.turn, sides[3] = {half, turn, c};
        const double size = python_length(sides, 3);
        fine = size > 0.0 && go_on(&work, 20.0 * (double)n);
        if (!fine)
            break;
        const Turn by = {half / size, turn / size, c / size};
        for (Py_ssize_t j = k + 2; j < n; j++) {
            const double x = up[j], y = low[j];
            rows[k * n + j] = (Complex){by.real * x + by.sine * y, -by.imaginary * x};
            rows[(k + 1) * n + j] = (Complex){by.real * y - by.sine * x, by.imaginary * y};
        }
        turn_columns(rows, n, k, k, by);
        turn_columns(q, n, n, k, by);
        const double gap = (d - a) * by.sine;
        const double square = by.real * by.real - by.imaginary * by.imaginary;
        rows[k * n + k] = (Complex){d + half, turn};
        rows[k * n + k + 1] =
            (Complex){b * square - c * (by.sine * by.sine) + gap * by.real,
                      -2.0 * b * by.real * by.imaginary - gap * by.imaginary};
        rows[(k + 1) * n + k] = (Complex){0.0, 0.0};
        rows[(k + 1) * n + k + 1] = (Complex){d + half, -turn};
    }
    PyObject *found = NULL;
    if (fine) {
        PyObject *one = complex_rows(rows, n), *two = one == NULL ? NULL : complex_rows(q, n);
        if (two != NULL)
            found = PyTuple_Pack(2, one, two);
        Py_XDECREF(one);
        Py_XDECREF(two);
    }
    PyMem_Free(room);
    return found;
}

const KernelEntry spectral_kernels[] = {
    {"balanced", run_balanced},
    {"real_schur", run_real_schur},
    {"schur_vectors", run_schur_vectors},
    {"complex_triangle", run_complex_triangle},
    {NULL},
};
