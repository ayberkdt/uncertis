/* Checks of numbers, vectors and matrices, and short sums.
 *
 * A check only confirms the ordinary case: exact floats, finite, in tuples or lists. The
 * Python function deals with everything else and writes the messages. */
#include "kernels.h"
#include "exact.h"

static int is_finite_float(PyObject *object)
{
    if (!PyFloat_CheckExact(object))
        return 0;
    const double value = PyFloat_AS_DOUBLE(object);
    return value - value == 0.0;
}

static int only_name(PyObject *names, const char *name)
{
    return names == NULL ||
           (PyTuple_GET_SIZE(names) == 1 &&
            PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), name) == 0);
}

/* (value, *, name): the value itself */
static PyObject *run_finite_real(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    /* The name is needed for a message only, but it has to be there. */
    if (count != 1 || names == NULL || !only_name(names, "name") || !is_finite_float(args[0]))
        return NULL;
    return Py_NewRef(args[0]);
}

/* A tuple of finite floats: the object itself, or the entries of a list */
static PyObject *finite_vector(PyObject *object, int may_be_empty)
{
    const Py_ssize_t size = length_of(object);
    if (size < 0 || (size == 0 && !may_be_empty))
        return NULL;
    PyObject *const *items = items_of(object);
    for (Py_ssize_t k = 0; k < size; k++)
        if (!is_finite_float(items[k]))
            return NULL;
    return PyTuple_CheckExact(object) ? Py_NewRef(object) : PyList_AsTuple(object);
}

static PyObject *run_as_vector(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return count == 1 && only_name(names, "name") ? finite_vector(args[0], 1) : NULL;
}

static PyObject *run_finite_sample(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return count == 1 && only_name(names, "name") ? finite_vector(args[0], 0) : NULL;
}

/* (values, size, name, *, allow_text): a tuple of ``size`` finite floats */
static PyObject *run_vector_of_size(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (count != 3 || !only_name(names, "allow_text") || !PyLong_CheckExact(args[1]))
        return NULL;
    const Py_ssize_t size = PyLong_AsSsize_t(args[1]);
    if (size == -1)
        PyErr_Clear();
    return length_of(args[0]) == size ? finite_vector(args[0], 0) : NULL;
}

/* (values, *, name, square) */
static PyObject *run_as_matrix(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t rows = count == 1 ? length_of(args[0]) : -1;
    if (rows < 1)
        return NULL;
    PyObject *const *lines = items_of(args[0]);
    const Py_ssize_t columns = length_of(lines[0]);
    if (columns < 1)
        return NULL;
    const Py_ssize_t given = names == NULL ? 0 : PyTuple_GET_SIZE(names);
    for (Py_ssize_t k = 0; k < given; k++) {
        PyObject *name = PyTuple_GET_ITEM(names, k);
        if (PyUnicode_CompareWithASCIIString(name, "square") == 0) {
            if (args[count + k] == Py_True ? rows != columns : args[count + k] != Py_False)
                return NULL;
        } else if (PyUnicode_CompareWithASCIIString(name, "name") != 0)
            return NULL;
    }
    PyObject *made = PyTuple_New(rows);
    if (made == NULL)
        return NULL;
    for (Py_ssize_t i = 0; i < rows; i++) {
        PyObject *line = length_of(lines[i]) == columns ? finite_vector(lines[i], 0) : NULL;
        if (line == NULL) {
            Py_DECREF(made);
            return NULL;
        }
        PyTuple_SET_ITEM(made, i, line);
    }
    return made;
}

/* Sum of the products from the first on, one rounding per addition */
static PyObject *run_plain_dot(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = count == 2 && names == NULL ? length_of(args[0]) : -1;
    if (size < 0 || length_of(args[1]) != size)
        return NULL;
    PyObject *const *x = items_of(args[0]), *const *y = items_of(args[1]);
    double total = 0.0;
    for (Py_ssize_t k = 0; k < size; k++) {
        if (!PyFloat_CheckExact(x[k]) || !PyFloat_CheckExact(y[k]))
            return NULL;
        total += PyFloat_AS_DOUBLE(x[k]) * PyFloat_AS_DOUBLE(y[k]);
    }
    return PyFloat_FromDouble(total);
}

/* The root of the sum of squares, if the squares are far from both ends of the range */
static PyObject *run_euclidean_norm(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double few[32], total;
    const Py_ssize_t size = count == 1 && names == NULL ? length_of(args[0]) : -1;
    if (size < 1 || size > MOST_TERMS)
        return NULL;
    double *x = size <= 32 ? few : doubles(size);
    if (x == NULL)
        return NULL;
    const int fine = load_vector(args[0], size, x, 1) &&
                     dot_rounded_once(x, x, size, &total) && total >= 0x1p-960;
    if (x != few)
        PyMem_Free(x);
    return fine ? PyFloat_FromDouble(sqrt(total)) : NULL;
}

/* (values, *, name, relative_tolerance): the mean of a matrix and its transpose */
static PyObject *run_symmetrize(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a;
    double tolerance = 1e-12;
    const Py_ssize_t given = names == NULL ? 0 : PyTuple_GET_SIZE(names);
    for (Py_ssize_t k = 0; k < given; k++) {
        PyObject *name = PyTuple_GET_ITEM(names, k);
        if (PyUnicode_CompareWithASCIIString(name, "relative_tolerance") == 0) {
            if (!is_finite_float(args[count + k]))
                return NULL;
            tolerance = PyFloat_AS_DOUBLE(args[count + k]);
        } else if (PyUnicode_CompareWithASCIIString(name, "name") != 0)
            return NULL;
    }
    if (count != 1 || !load_table(args[0], &a, 1))
        return NULL;
    PyObject *result = NULL;
    const Py_ssize_t n = a.rows;
    if (a.columns == n) {
        double largest = 0.0;
        int fine = 1;
        for (Py_ssize_t k = 0; k < n * n; k++)
            if (fabs(a.at[k]) > largest)
                largest = fabs(a.at[k]);
        const double allowed = tolerance * largest;
        for (Py_ssize_t i = 0; fine && i < n; i++)
            for (Py_ssize_t j = 0; j <= i; j++) {
                double *own = a.at + i * n + j, *mirror = a.at + j * n + i;
                if (!(fabs(*own - *mirror) <= allowed)) {
                    fine = 0;
                    break;
                }
                *own = *mirror = 0.5 * (*own + *mirror);
            }
        if (fine)
            result = table_to_tuple(a.at, n, n);
    }
    PyMem_Free(a.at);
    return result;
}

const KernelEntry check_kernels[] = {
    {"finite_real", run_finite_real, 0, 1},
    {"finite_sample", run_finite_sample, 0, 1},
    {"as_vector", run_as_vector, 0, 1},
    {"vector_of_size", run_vector_of_size, 0, 1},
    {"as_matrix", run_as_matrix, 0, 1},
    {"plain_dot", run_plain_dot},
    {"euclidean_norm", run_euclidean_norm, 0, 1 | IF_DOUBLE},
    {"symmetrize", run_symmetrize, 0, 1},
    {NULL, NULL},
};
