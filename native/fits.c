/* Kernels for fits by least squares and for difference Jacobians (ADR-0727).
 *
 * An iteration of Levenberg and Marquardt handles vectors with a few entries: the step, the
 * diagonal scaling, the rows of a triangle. In Python the loops over them take longer than
 * the residuals of many models. The functions in uncertis.numerics.optimize define the
 * results; these kernels form the same numbers in the same order. */
#include "exact.h"
#include "kernels.h"

/* (rows, residuals, their norm): the lengths of the columns, the largest cosine between the
 * residuals and a column, R, the first entries of -Q' r, and whether R has full rank. R is left
 * out if the residuals are orthogonal to all columns. Without a norm no cosine is formed. */
static PyObject *run_fit_system(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a = {0};
    double length, cosine = 0.0;
    if (names != NULL || count != 3 || !load_number(args[2], &length) || !(length >= 0.0) ||
        !load_table(args[0], &a, 1))
        return NULL;
    const Py_ssize_t m = a.rows, n = a.columns, cells = m * n;
    double *work = m >= n && n > 0 && m <= MOST_TERMS
                       ? doubles(2 * cells + 3 * m + n * n + n)
                       : NULL;
    if (work == NULL) {
        PyMem_Free(a.at);
        return NULL;
    }
    /* The columns with the right-hand side behind them */
    double *right = work + cells, *vectors = right + m, *direction = vectors + cells;
    double *unit = direction + m, *upper = unit + m, *norms = upper + n * n;
    int fine = load_vector(args[1], m, right, 1);
    for (Py_ssize_t k = 0; k < n; k++)
        for (Py_ssize_t i = 0; i < m; i++)
            work[k * m + i] = a.at[i * n + k];
    for (Py_ssize_t i = 0; fine && length > 0.0 && i < m; i++) {
        direction[i] = right[i] / length;
        fine = moderate(direction[i]);
    }
    for (Py_ssize_t k = 0; fine && k < n; k++) {
        const double *column = work + k * m;
        double found = 0.0;
        norms[k] = python_length(column, m);
        fine = norms[k] >= 0.0;
        if (!(length > 0.0) || !(norms[k] > 0.0))
            continue;
        for (Py_ssize_t i = 0; i < m; i++)
            unit[i] = column[i] / norms[k];
        fine = dot_rounded_once(unit, direction, m, &found);
        if (fabs(found) > cosine)
            cosine = fabs(found);
    }
    const int needed = !(length > 0.0) || cosine > 0.0;
    int full = needed;
    PyObject *lengths = NULL, *triangle = NULL, *projected = NULL, *result = NULL;
    if (fine && needed) {
        for (Py_ssize_t i = 0; i < m; i++)
            right[i] = -right[i];
        fine = reduced_columns(work, m, n, n + 1, vectors);
        for (Py_ssize_t k = 0; fine && k < cells + m; k++)
            fine = moderate(work[k]);
        for (Py_ssize_t i = 0; fine && i < n; i++) {
            for (Py_ssize_t j = 0; j < n; j++)
                upper[i * n + j] = j >= i ? work[j * m + i] : 0.0;
            full &= fabs(upper[i * n + i]) > 10.0 * (double)n * DBL_EPSILON * norms[i];
        }
    }
    if (fine && (lengths = vector_to_list(norms, n)) != NULL &&
        (triangle = needed ? table_to_tuple(upper, n, n) : PyTuple_New(0)) != NULL &&
        (projected = vector_to_tuple(right, needed ? n : 0)) != NULL)
        result = Py_BuildValue("(OdOOO)", lengths, cosine, triangle, projected,
                               full ? Py_True : Py_False);
    Py_XDECREF(lengths);
    Py_XDECREF(triangle);
    Py_XDECREF(projected);
    PyMem_Free(work);
    PyMem_Free(a.at);
    return result;
}

/* (rough, better): (4 b - a)/3 for every entry */
static PyObject *run_extrapolated(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a = {0}, b = {0};
    PyObject *result = NULL;
    if (names == NULL && count == 2 && load_table(args[0], &a, 1) &&
        load_table(args[1], &b, 1) && a.rows == b.rows && a.columns == b.columns) {
        for (Py_ssize_t k = 0; k < a.rows * a.columns; k++)
            a.at[k] = (4.0 * b.at[k] - a.at[k]) / 3.0;
        result = table_to_tuple(a.at, a.rows, a.columns);
    }
    PyMem_Free(a.at);
    PyMem_Free(b.at);
    return result;
}

/* R p = b for an upper triangle, stored as rows; 0 if Python has to do it */
static int solve_triangle(const double *upper, Py_ssize_t n, const double *b, double *p)
{
    for (Py_ssize_t i = n - 1; i >= 0; i--) {
        double tail = 0.0;
        if (!dot_rounded_once(upper + i * n + i + 1, p + i + 1, n - i - 1, &tail) ||
            upper[i * n + i] == 0.0)
            return 0;
        p[i] = (b[i] - tail) / upper[i * n + i];
        if (!moderate(p[i]))
            return 0;
    }
    return 1;
}

/* (R, right): the solution of R p = right as a list */
static PyObject *run_back_substitution(PyObject *const *args, Py_ssize_t count,
                                       PyObject *names)
{
    Table a = {0};
    if (names != NULL || count != 2 || !load_table(args[0], &a, 1))
        return NULL;
    const Py_ssize_t n = a.rows;
    PyObject *result = NULL;
    double *room = n == a.columns && n <= MOST_TERMS ? doubles(2 * n + 1) : NULL;
    if (room != NULL && load_vector(args[1], n, room, 1) &&
        solve_triangle(a.at, n, room, room + n))
        result = vector_to_list(room + n, n);
    PyMem_Free(room);
    PyMem_Free(a.at);
    return result;
}

/* The constants of nonlinear_least_squares: the slack of the radius, the smallest damping
 * without a full rank, the smallest normal number and the most corrections of a damping */
static const double slack = 0.1, least = 0x1p-26, tiny = DBL_MIN;
enum { MOST_CORRECTIONS = 10 };

/* A step for a trust region: R and Q'b of the Jacobian, the scaling, and room */
typedef struct {
    Py_ssize_t size;
    const double *upper, *projected, *scale;
    double *line;     /* for one row or column */
    double *rows;     /* the columns of R and of the damping, one after the other */
    double *vectors;  /* for the reflections */
    double *triangle; /* R with the damping */
} Region;

/* ||D v||, or -1 */
static double scaled_length(const Region *r, const double *v)
{
    for (Py_ssize_t i = 0; i < r->size; i++) {
        r->line[i] = r->scale[i] * v[i];
        if (!moderate(r->line[i]))
            return -1.0;
    }
    return python_length(r->line, r->size);
}

/* R' q = D (D p) / ||D p||, and the sum of the squares of q */
static int solve_transposed(const Region *r, const double *upper, const double *p,
                            double length, double *q, double *sum)
{
    const Py_ssize_t n = r->size;
    if (!(length > 0.0))
        return 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        const double d = r->scale[i], right = d * (d * p[i] / length);
        double head = 0.0;
        for (Py_ssize_t k = 0; k < i; k++)
            r->line[k] = upper[k * n + i];
        if (!dot_rounded_once(r->line, q, i, &head) || upper[i * n + i] == 0.0)
            return 0;
        q[i] = (right - head) / upper[i * n + i];
        if (!moderate(q[i]))
            return 0;
    }
    return dot_rounded_once(q, q, n, sum) && moderate(*sum);
}

/* The step for one damping: the triangle of R with sqrt(damping) D below it */
static int damped_step(const Region *r, double damping, double *p)
{
    const Py_ssize_t n = r->size, height = 2 * n;
    const double root = sqrt(damping);
    double *right = r->rows + n * height;
    memset(r->rows, 0, sizeof(double) * (size_t)((n + 1) * height));
    for (Py_ssize_t k = 0; k < n; k++) {
        for (Py_ssize_t i = 0; i < n; i++)
            r->rows[k * height + i] = r->upper[i * n + k];
        r->rows[k * height + n + k] = root * r->scale[k];
        right[k] = r->projected[k];
        if (!moderate(r->rows[k * height + n + k]))
            return 0;
    }
    if (!reduced_columns(r->rows, height, n, n + 1, r->vectors))
        return 0;
    for (Py_ssize_t k = 0; k < (n + 1) * height; k++)
        if (!moderate(r->rows[k]))
            return 0;
    for (Py_ssize_t i = 0; i < n; i++)
        for (Py_ssize_t j = 0; j < n; j++)
            r->triangle[i * n + j] = j >= i ? r->rows[j * height + i] : 0.0;
    return solve_triangle(r->triangle, n, right, p);
}

/* _trust_region_step in uncertis.numerics.optimize.least_squares.nonlinear_least_squares: the
 * step in p, the damping and ||D p||; 0 if Python has to form it */
static int region_step(const Region *r, double radius, double *damping, int full_rank,
                       double *p, double *q, double *length)
{
    const Py_ssize_t n = r->size;
    double low = 0.0, high, excess, sum = 0.0, before = 0.0;
    if (full_rank) {
        if (!solve_triangle(r->upper, n, r->projected, p) ||
            (*length = scaled_length(r, p)) < 0.0)
            return 0;
        excess = *length - radius;
        if (excess <= slack * radius) {
            *damping = 0.0;
            return 1;
        }
        if (!solve_transposed(r, r->upper, p, *length, q, &sum) || sum == 0.0)
            return 0;
        low = excess / radius / sum;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        for (Py_ssize_t k = 0; k <= i; k++)
            r->line[k] = r->upper[k * n + i];
        if (!dot_rounded_once(r->line, r->projected, i + 1, q + i) || r->scale[i] == 0.0)
            return 0;
        q[i] = q[i] / r->scale[i];
        if (!moderate(q[i]))
            return 0;
    }
    high = python_length(q, n);
    if (high < 0.0)
        return 0;
    high = high / radius;
    if (high == 0.0)
        high = tiny / (0.1 < radius ? 0.1 : radius);
    if (!full_rank) {
        low = least > low ? least : low;
        high = low > high ? low : high;
    }
    double value = low > *damping ? low : *damping;
    value = high < value ? high : value;
    for (int turn = 0; turn < MOST_CORRECTIONS; turn++) {
        if (value == 0.0)
            value = 0.001 * high > tiny ? 0.001 * high : tiny;
        if (!moderate(value) || !damped_step(r, value, p) || (*length = scaled_length(r, p)) < 0.0)
            return 0;
        excess = *length - radius;
        if (*length == 0.0 || fabs(excess) <= slack * radius ||
            (low == 0.0 && turn > 0 && excess <= before && before < 0.0) ||
            turn == MOST_CORRECTIONS - 1)
            break;
        if (!solve_transposed(r, r->triangle, p, *length, q, &sum))
            return 0;
        if (sum == 0.0)
            break;
        const double change = excess / radius / sum;
        if (excess > 0.0)
            low = value > low ? value : low;
        else if (excess < 0.0)
            high = value < high ? value : high;
        value = value + change > low ? value + change : low;
        before = excess;
    }
    *damping = value;
    return 1;
}

/* (R, Q'b, scaling, radius, damping, full rank): the step, its damping, its scaled length and
 * ||R p|| */
static PyObject *run_trial_step(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a = {0};
    double radius, damping, length = 0.0;
    if (names != NULL || count != 6 || !load_number(args[3], &radius) || !(radius > 0.0) ||
        !load_number(args[4], &damping) || !moderate(damping) || !PyBool_Check(args[5]) ||
        !load_table(args[0], &a, 1))
        return NULL;
    const Py_ssize_t n = a.rows, height = 2 * n;
    PyObject *result = NULL;
    double *room = n == a.columns && n <= 512
                       ? doubles(6 * n + (2 * n + 1) * height + n * n + 1)
                       : NULL;
    if (room != NULL) {
        double *projected = room, *scale = room + n, *p = scale + n, *q = p + n, *turned = q + n;
        Region r = {n, a.at, projected, scale, turned + n, turned + 2 * n, NULL, NULL};
        r.vectors = r.rows + (n + 1) * height;
        r.triangle = r.vectors + n * height;
        int fine = load_vector(args[1], n, projected, 1) && load_vector(args[2], n, scale, 1) &&
                   moderate(radius) &&
                   region_step(&r, radius, &damping, args[5] == Py_True, p, q, &length);
        for (Py_ssize_t i = 0; fine && i < n; i++)
            fine = dot_rounded_once(a.at + i * n + i, p + i, n - i, turned + i) &&
                   moderate(turned[i]);
        const double stretched = fine ? python_length(turned, n) : -1.0;
        PyObject *step = stretched >= 0.0 ? vector_to_list(p, n) : NULL;
        if (step != NULL)
            result = Py_BuildValue("(Nddd)", step, damping, length, stretched);
    }
    PyMem_Free(room);
    PyMem_Free(a.at);
    return result;
}

/* The entries of a tuple or a list of ``size`` finite floats; 0 for everything else */
static PyObject *const *finite_floats(PyObject *object, Py_ssize_t size)
{
    if (length_of(object) != size)
        return NULL;
    PyObject *const *items = items_of(object);
    for (Py_ssize_t k = 0; k < size; k++)
        if (!PyFloat_CheckExact(items[k]) || !(fabs(PyFloat_AS_DOUBLE(items[k])) <= DBL_MAX))
            return NULL;
    return items;
}

/* (outcomes, steps): the rows of the Jacobian from the vectors at x + h and x - h for one
 * coordinate after the other, or None if one of them is no vector of finite floats */
static PyObject *run_quotient_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = names == NULL && count == 2 ? length_of(args[1]) : -1;
    if (size <= 0 || size > MOST_TERMS || length_of(args[0]) != 2 * size)
        return NULL;
    double *steps = doubles(size);
    if (steps == NULL || !load_vector(args[1], size, steps, 1)) {
        PyMem_Free(steps);
        return NULL;
    }
    PyObject *const *outcomes = items_of(args[0]), *result = NULL;
    const Py_ssize_t rows = length_of(outcomes[0]);
    int fine = rows > 0, vectors = rows > 0;
    for (Py_ssize_t k = 0; k < size; k++)
        fine = fine && fabs(steps[k]) > 0.0;
    for (Py_ssize_t k = 0; vectors && k < 2 * size; k++)
        vectors = finite_floats(outcomes[k], rows) != NULL;
    if (!vectors)
        result = Py_NewRef(Py_None);
    else if (fine)
        result = PyTuple_New(rows);
    for (Py_ssize_t i = 0; vectors && result != NULL && i < rows; i++) {
        PyObject *line = PyTuple_New(size);
        for (Py_ssize_t k = 0; line != NULL && k < size; k++) {
            const double upper = PyFloat_AS_DOUBLE(items_of(outcomes[2 * k])[i]);
            const double lower = PyFloat_AS_DOUBLE(items_of(outcomes[2 * k + 1])[i]);
            PyObject *value = PyFloat_FromDouble((upper - lower) / (2.0 * steps[k]));
            if (value == NULL)
                Py_CLEAR(line);
            else
                PyTuple_SET_ITEM(line, k, value);
        }
        if (line == NULL)
            Py_CLEAR(result);
        else
            PyTuple_SET_ITEM(result, i, line);
    }
    PyMem_Free(steps);
    return result;
}

const KernelEntry fit_kernels[] = {
    {"fit_system", run_fit_system},
    {"extrapolated", run_extrapolated},
    {"back_substitution", run_back_substitution},
    {"trial_step", run_trial_step},
    {"quotient_rows", run_quotient_rows},
    {NULL, NULL},
};
