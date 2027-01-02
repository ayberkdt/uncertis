/* Matrices of complex numbers with the bits of uncertis.numerics.linalg._complex_rows and
 * uncertis.numerics.spectral: products, and equations with upper triangular matrices.
 *
 * All sums start with the integer 0 and go on in the order of the Python code, with the
 * built-in sum of this version of Python (complexes.h). Numbers that are not finite are left to
 * Python. */

#include "complexes.h"

/* A matrix of complex numbers, row after row */
typedef struct {
    Py_ssize_t rows, columns;
    Complex *at;
} Grid;

static inline Complex *line_of(const Grid *grid, Py_ssize_t i)
{
    return grid->at + i * grid->columns;
}

static inline Complex quotient(Complex a, Complex b)
{
    const Py_complex found = _Py_c_quot((Py_complex){a.re, a.im}, (Py_complex){b.re, b.im});
    return (Complex){found.real, found.imag};
}

static inline int is_zero(Complex z)
{
    return z.re == 0.0 && z.im == 0.0;
}

/* The size of a matrix: 0 if Python has to look at it */
static int shape_of(PyObject *object, Grid *grid)
{
    grid->rows = length_of(object);
    grid->columns = grid->rows > 0 ? length_of(items_of(object)[0]) : -1;
    return grid->rows > 0 && grid->columns > 0 && grid->rows <= 20000 && grid->columns <= 20000;
}

/* Read the numbers of a matrix whose shape is known; 0 if one of them is no finite complex
 * number of moderate size. */
static int load_grid(PyObject *object, const Grid *grid)
{
    int fine = length_of(object) == grid->rows;
    for (Py_ssize_t i = 0; fine && i < grid->rows; i++) {
        PyObject *row = items_of(object)[i];
        Complex *line = line_of(grid, i);
        fine = length_of(row) == grid->columns;
        for (Py_ssize_t j = 0; fine && j < grid->columns; j++) {
            PyObject *item = items_of(row)[j];
            fine = PyComplex_CheckExact(item);
            if (!fine)
                break;
            const Py_complex z = ((PyComplexObject *)item)->cval;
            line[j] = (Complex){z.real, z.imag};
            fine = moderate(z.real) && moderate(z.imag);
        }
    }
    return fine;
}

/* The matrix as lists of complex numbers; NULL without an exception if one is not finite */
static PyObject *grid_to_lists(const Grid *grid)
{
    PyObject *rows = PyList_New(grid->rows);
    for (Py_ssize_t i = 0; rows != NULL && i < grid->rows; i++) {
        PyObject *row = PyList_New(grid->columns);
        for (Py_ssize_t j = 0; row != NULL && j < grid->columns; j++) {
            const Complex z = line_of(grid, i)[j];
            PyObject *item = isfinite(z.re) && isfinite(z.im) ? PyComplex_FromDoubles(z.re, z.im)
                                                              : NULL;
            if (item == NULL)
                Py_CLEAR(row);
            else
                PyList_SET_ITEM(row, j, item);
        }
        if (row == NULL)
            Py_CLEAR(rows);
        else
            PyList_SET_ITEM(rows, i, row);
    }
    return rows;
}

/* The built-in sum of x[k] * y[k * step] for at least one term */
static Complex inner(const Complex *x, const Complex *y, Py_ssize_t step, Py_ssize_t size)
{
    Sum sum = first_term(times(x[0], y[0]));
    for (Py_ssize_t k = 1; k < size; k++)
        next_term(&sum, times(x[k], y[k * step]));
    return end_of(&sum);
}

static Complex *numbers(Py_ssize_t count)
{
    return (Complex *)doubles(2 * count);
}

/* (A, B): their product */
static PyObject *run_complex_product(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Grid a, b;
    if (names != NULL || count != 2 || !shape_of(args[0], &a) || !shape_of(args[1], &b) ||
        a.columns != b.rows)
        return NULL;
    const Py_ssize_t first = a.rows * a.columns, second = b.rows * b.columns;
    Grid found = {a.rows, b.columns, NULL};
    Complex *room = numbers(first + second + a.rows * b.columns);
    if (room == NULL)
        return NULL;
    a.at = room;
    b.at = room + first;
    found.at = room + first + second;
    PyObject *result = NULL;
    double work = 0.0;
    int fine = load_grid(args[0], &a) && load_grid(args[1], &b);
    for (Py_ssize_t i = 0; fine && i < a.rows; i++) {
        fine = go_on(&work, 4.0 * (double)a.columns * (double)b.columns);
        for (Py_ssize_t j = 0; j < b.columns; j++)
            line_of(&found, i)[j] = inner(line_of(&a, i), b.at + j, b.columns, a.columns);
    }
    if (fine)
        result = grid_to_lists(&found);
    PyMem_Free(room);
    return result;
}

/* (A, B, C): X with A X - X B = C for upper triangular A and B */
static PyObject *run_triangular_sylvester(PyObject *const *args, Py_ssize_t count,
                                          PyObject *names)
{
    Grid a, b, c;
    if (names != NULL || count != 3 || !shape_of(args[0], &a) || !shape_of(args[1], &b) ||
        !shape_of(args[2], &c) || a.rows != a.columns || b.rows != b.columns ||
        c.rows != a.rows || c.columns != b.rows)
        return NULL;
    const Py_ssize_t p = a.rows, r = b.rows;
    Complex *room = numbers(p * p + r * r + 2 * p * r);
    if (room == NULL)
        return NULL;
    a.at = room;
    b.at = a.at + p * p;
    c.at = b.at + r * r;
    Grid x = {p, r, c.at + p * r};
    PyObject *result = NULL;
    double work = 0.0;
    int fine = load_grid(args[0], &a) && load_grid(args[1], &b) && load_grid(args[2], &c);
    for (Py_ssize_t j = 0; fine && j < r; j++) {
        fine = go_on(&work, 4.0 * (double)p * (double)(p + j));
        const Complex pole = line_of(&b, j)[j];
        for (Py_ssize_t i = p - 1; fine && i >= 0; i--) {
            const Complex *row = line_of(&a, i);
            Complex rest = line_of(&c, i)[j];
            if (i < p - 1)
                rest = minus(rest, inner(row + i + 1, line_of(&x, i + 1) + j, r, p - i - 1));
            if (j > 0)
                rest = plus(rest, inner(line_of(&x, i), b.at + j, r, j));
            const Complex gap = minus(row[i], pole);
            fine = !is_zero(gap); /* an error of the function */
            if (fine)
                line_of(&x, i)[j] = quotient(rest, gap);
            fine = fine && moderate(line_of(&x, i)[j].re) && moderate(line_of(&x, i)[j].im);
        }
    }
    if (fine)
        result = grid_to_lists(&x);
    PyMem_Free(room);
    return result;
}

/* (T, B): T^(-1) B for an upper triangular T */
static PyObject *run_upper_solved(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Grid t, b;
    if (names != NULL || count != 2 || !shape_of(args[0], &t) || !shape_of(args[1], &b) ||
        t.rows != t.columns || b.rows != t.rows)
        return NULL;
    const Py_ssize_t n = t.rows, m = b.columns;
    Complex *room = numbers(n * n + n * m);
    if (room == NULL)
        return NULL;
    t.at = room;
    b.at = room + n * n;
    PyObject *result = NULL;
    double work = 0.0;
    int fine = load_grid(args[0], &t) && load_grid(args[1], &b);
    for (Py_ssize_t i = n - 1; fine && i >= 0; i--) {
        Complex *row = line_of(&b, i);
        fine = go_on(&work, 4.0 * (double)(n - i) * (double)m);
        for (Py_ssize_t k = i + 1; k < n; k++) {
            const Complex share = line_of(&t, i)[k], *other = line_of(&b, k);
            if (!is_zero(share))
                for (Py_ssize_t j = 0; j < m; j++)
                    row[j] = minus(row[j], times(share, other[j]));
        }
        const Complex head = line_of(&t, i)[i];
        fine = fine && !is_zero(head);
        for (Py_ssize_t j = 0; fine && j < m; j++) {
            row[j] = quotient(row[j], head);
            fine = moderate(row[j].re) && moderate(row[j].im);
        }
    }
    if (fine)
        result = grid_to_lists(&b);
    PyMem_Free(room);
    return result;
}

/* (T, roots of its diagonal): the root of T, column by column */
static PyObject *run_triangular_root(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Grid t, heads = {1, 0, NULL};
    if (names != NULL || count != 2 || !shape_of(args[0], &t) || t.rows != t.columns ||
        length_of(args[1]) != t.rows)
        return NULL;
    const Py_ssize_t n = t.rows;
    Complex *room = numbers(2 * n * n + n);
    if (room == NULL)
        return NULL;
    t.at = room;
    Grid root = {n, n, room + n * n};
    heads = (Grid){1, n, root.at + n * n};
    memset(root.at, 0, sizeof(Complex) * (size_t)n * (size_t)n);
    PyObject *result = NULL, *alone = PyTuple_Pack(1, args[1]);
    double work = 0.0;
    int fine = alone != NULL && load_grid(args[0], &t) && load_grid(alone, &heads);
    for (Py_ssize_t j = 0; fine && j < n; j++) {
        fine = go_on(&work, 2.0 * (double)j * (double)j);
        line_of(&root, j)[j] = heads.at[j];
        for (Py_ssize_t i = j - 1; fine && i >= 0; i--) {
            const Complex *row = line_of(&root, i);
            Complex rest = line_of(&t, i)[j];
            int nothing = is_zero(rest);
            for (Py_ssize_t k = i + 1; nothing && k < j; k++)
                nothing = is_zero(times(row[k], line_of(&root, k)[j]));
            if (nothing)
                continue;
            if (i < j - 1)
                rest = minus(rest, inner(row + i + 1, line_of(&root, i + 1) + j, n, j - i - 1));
            const Complex both = plus(row[i], heads.at[j]);
            fine = !is_zero(both);
            if (fine)
                line_of(&root, i)[j] = quotient(rest, both);
            fine = fine && moderate(row[j].re) && moderate(row[j].im);
        }
    }
    if (fine)
        result = grid_to_lists(&root);
    Py_XDECREF(alone);
    PyMem_Free(room);
    return result;
}

/* (A, B) or (A, B, share): A + share B */
static PyObject *run_combined(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Grid a, b;
    if (names != NULL || count < 2 || count > 3 || !shape_of(args[0], &a) ||
        !shape_of(args[1], &b) || a.rows != b.rows || a.columns != b.columns)
        return NULL;
    const int real = count < 3 || PyFloat_CheckExact(args[2]);
    if (!real && !PyComplex_CheckExact(args[2]))
        return NULL;
    Complex share = {1.0, 0.0};
    if (count == 3 && real)
        share.re = PyFloat_AS_DOUBLE(args[2]);
    else if (!real)
        share = (Complex){PyComplex_RealAsDouble(args[2]), PyComplex_ImagAsDouble(args[2])};
    if (!moderate(share.re) || !moderate(share.im))
        return NULL;
    const Py_ssize_t cells = a.rows * a.columns;
    a.at = numbers(2 * cells);
    if (a.at == NULL)
        return NULL;
    b.at = a.at + cells;
    PyObject *result = NULL;
    if (load_grid(args[0], &a) && load_grid(args[1], &b)) {
        for (Py_ssize_t k = 0; k < cells; k++)
            a.at[k] = plus(a.at[k], real ? scaled(share.re, b.at[k]) : times(share, b.at[k]));
        result = grid_to_lists(&a);
    }
    PyMem_Free(a.at);
    return result;
}

/* (A,): the root of the sum of the squares of all parts, as math.hypot forms it */
static PyObject *run_grid_size(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Grid a;
    if (names != NULL || count != 1 || !shape_of(args[0], &a))
        return NULL;
    a.at = numbers(a.rows * a.columns);
    if (a.at == NULL)
        return NULL;
    const double size =
        load_grid(args[0], &a) ? python_length(&a.at[0].re, 2 * a.rows * a.columns) : -1.0;
    PyMem_Free(a.at);
    return size < 0.0 ? NULL : PyFloat_FromDouble(size);
}

const KernelEntry triangle_kernels[] = {
    {"complex_product", run_complex_product},
    {"triangular_sylvester", run_triangular_sylvester},
    {"upper_solved", run_upper_solved},
    {"triangular_root", run_triangular_root},
    {"complex_combined", run_combined},
    {"complex_size", run_grid_size},
    {NULL},
};
