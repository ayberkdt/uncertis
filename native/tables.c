/* Numbers from tuples and lists of Python into arrays, and back. */
#include "kernels.h"

double *doubles(Py_ssize_t count)
{
    double *found = PyMem_Malloc(sizeof(double) * (size_t)(count > 0 ? count : 1));
    if (found == NULL)
        PyErr_NoMemory();
    return found;
}

PyObject *copied(PyObject *object, int levels)
{
    const int list = PyList_CheckExact(object);
    if (levels > 0 && PyDict_CheckExact(object))
        return PyDict_Copy(object);
    if (levels == 0 || (!list && !PyTuple_CheckExact(object)))
        return Py_NewRef(object);
    /* The list is locked while its entries are taken over. */
    PyObject *made =
        list ? PyList_GetSlice(object, 0, PyList_GET_SIZE(object)) : Py_NewRef(object);
    for (Py_ssize_t k = 0; made != NULL && k < length_of(made); k++) {
        PyObject *item = items_of(made)[k];
        if (PyFloat_CheckExact(item))
            continue;
        PyObject *own = copied(item, levels - 1);
        if (own == item) {
            Py_DECREF(own);
            continue;
        }
        if (own != NULL && made == object) { /* a tuple of the caller, which must not change */
            PyObject *other = PyTuple_New(PyTuple_GET_SIZE(object));
            for (Py_ssize_t j = 0; other != NULL && j < PyTuple_GET_SIZE(object); j++)
                PyTuple_SET_ITEM(other, j, Py_NewRef(PyTuple_GET_ITEM(object, j)));
            Py_SETREF(made, other);
        }
        if (own == NULL || made == NULL) {
            Py_XDECREF(own);
            Py_CLEAR(made);
            break;
        }
        if (list)
            PyList_SET_ITEM(made, k, own);
        else
            PyTuple_SET_ITEM(made, k, own);
        Py_DECREF(item);
    }
    return made;
}

/* Copy floats; 0 if one of them is not exactly a float or lies out of range. */
static int load_items(PyObject *const *items, Py_ssize_t size, double *into, int limited)
{
    int fine = 1;
    for (Py_ssize_t k = 0; k < size; k++) {
        PyObject *item = items[k];
        if (!PyFloat_CheckExact(item))
            return 0;
        const double value = PyFloat_AS_DOUBLE(item);
        into[k] = value;
        fine &= limited ? moderate(value) : value - value == 0.0;
    }
    return fine;
}

/* Copy a tuple or list of exactly ``size`` floats. ``limited`` asks for moderate
 * numbers, otherwise all finite numbers are accepted. */
int load_vector(PyObject *object, Py_ssize_t size, double *into, int limited)
{
    return length_of(object) == size && load_items(items_of(object), size, into, limited);
}

/* One moderate float */
int load_number(PyObject *object, double *into)
{
    return load_items(&object, 1, into, 1);
}

/* An integer that is not negative */
int load_count(PyObject *object, Py_ssize_t *into)
{
    if (!PyLong_CheckExact(object))
        return 0;
    *into = PyLong_AsSsize_t(object);
    if (*into == -1 && PyErr_Occurred())
        PyErr_Clear();
    return *into >= 0;
}

/* Copy a rectangular matrix. Return 0 if it is something else or if memory runs out;
 * in the second case an exception is set. */
int load_table(PyObject *object, Table *table, int limited)
{
    const Py_ssize_t rows = length_of(object);
    table->at = NULL;
    if (rows < 1)
        return 0;
    PyObject *const *lines = items_of(object);
    const Py_ssize_t columns = length_of(lines[0]);
    if (columns < 1 || columns > PY_SSIZE_T_MAX / 16 / rows)
        return 0;
    double *at = doubles(rows * columns);
    if (at == NULL)
        return 0;
    for (Py_ssize_t i = 0; i < rows; i++)
        if (!load_vector(lines[i], columns, at + i * columns, limited)) {
            PyMem_Free(at);
            return 0;
        }
    table->rows = rows;
    table->columns = columns;
    table->at = at;
    return 1;
}

/* Copy one triangle of a square matrix with its diagonal and fill the rest with zeros.
 * Only the entries of the triangle are looked at, as in the Python routines. Rows have
 * to have ``size`` entries, or at least the ones that are read if ``exact_rows`` is 0. */
int load_triangle(PyObject *object, Py_ssize_t size, enum part part, int exact_rows,
                  double *into)
{
    if (length_of(object) != size)
        return 0;
    PyObject *const *lines = items_of(object);
    memset(into, 0, sizeof(double) * (size_t)size * (size_t)size);
    for (Py_ssize_t i = 0; i < size; i++) {
        const Py_ssize_t found = length_of(lines[i]);
        const Py_ssize_t first = part == UPPER ? i : 0;
        const Py_ssize_t stop = part == LOWER ? i + 1 : size;
        if (exact_rows ? found != size : found < stop)
            return 0;
        if (!load_items(items_of(lines[i]) + first, stop - first, into + i * size + first, 1))
            return 0;
    }
    return 1;
}

PyObject *vector_to_tuple(const double *from, Py_ssize_t size)
{
    PyObject *made = PyTuple_New(size);
    if (made == NULL)
        return NULL;
    for (Py_ssize_t k = 0; k < size; k++) {
        PyObject *value = PyFloat_FromDouble(from[k]);
        if (value == NULL) {
            Py_DECREF(made);
            return NULL;
        }
        PyTuple_SET_ITEM(made, k, value);
    }
    return made;
}

PyObject *vector_to_list(const double *from, Py_ssize_t size)
{
    PyObject *made = PyList_New(size);
    for (Py_ssize_t k = 0; made != NULL && k < size; k++) {
        PyObject *value = PyFloat_FromDouble(from[k]);
        if (value == NULL)
            Py_CLEAR(made);
        else
            PyList_SET_ITEM(made, k, value);
    }
    return made;
}

PyObject *table_to_tuple(const double *from, Py_ssize_t rows, Py_ssize_t columns)
{
    PyObject *made = PyTuple_New(rows);
    if (made == NULL)
        return NULL;
    for (Py_ssize_t i = 0; i < rows; i++) {
        PyObject *line = vector_to_tuple(from + i * columns, columns);
        if (line == NULL) {
            Py_DECREF(made);
            return NULL;
        }
        PyTuple_SET_ITEM(made, i, line);
    }
    return made;
}
