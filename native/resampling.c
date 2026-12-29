/* Resamples and permutations of any objects, as the methods ``choices``, ``randrange`` and
 * ``shuffle`` of random.Random draw them; see uncertis.core._draws. */
#include "twister.h"

#define MOST_ROWS ((Py_ssize_t)1 << 40)

enum way { CHOICES, PICKS };

/* A copy of a tuple or a list as a tuple; NULL without an exception for other objects */
static PyObject *as_tuple(PyObject *items)
{
    return length_of(items) < 0 ? NULL : PySequence_Tuple(items);
}

/* Whether the collector of garbage can leave out tuples of these objects: none of them can
 * refer to something else. */
static int are_plain(PyObject *items)
{
    for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(items); k++) {
        PyObject *item = PyTuple_GET_ITEM(items, k);
        if (!PyFloat_CheckExact(item) && !PyLong_CheckExact(item))
            return 0;
    }
    return 1;
}

/* The next index below ``limit``, as choices() or randrange() draws it */
static inline Py_ssize_t next_index(Twister *twister, Py_ssize_t limit, enum way way)
{
    return way == CHOICES ? (Py_ssize_t)floor(uniform(twister) * (double)limit)
                          : (Py_ssize_t)below(twister, (uint32_t)limit);
}

/* (state, items, size, count, way): ``count`` rows of ``size`` items that are drawn with
 * replacement, and the next state */
static PyObject *run_resampled_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Py_ssize_t size, rows, way;
    Twister twister;
    const Py_ssize_t limit = names == NULL && count == 5 ? length_of(args[1]) : -1;
    if (limit < 1 || limit > INT32_MAX || !load_count(args[2], &size) ||
        !load_count(args[3], &rows) || !load_count(args[4], &way) || way > PICKS ||
        (size > 0 && rows > MOST_ROWS / size) || !load_state(&twister, args[0]))
        return NULL;
    PyObject *items = as_tuple(args[1]);
    if (items == NULL)
        return NULL;
    const int plain = are_plain(items);
    PyObject *found = PyTuple_New(rows);
    double work = 0.0;
    for (Py_ssize_t k = 0; found != NULL && k < rows; k++) {
        PyObject *row = go_on(&work, 5.0 * (double)size) ? PyTuple_New(size) : NULL;
        for (Py_ssize_t i = 0; row != NULL && i < size; i++) {
            const Py_ssize_t at = next_index(&twister, limit, (enum way)way);
            PyTuple_SET_ITEM(row, i, Py_NewRef(PyTuple_GET_ITEM(items, at)));
        }
        if (row == NULL) {
            Py_CLEAR(found);
            break;
        }
        if (plain && size > 0)
            PyObject_GC_UnTrack(row);
        PyTuple_SET_ITEM(found, k, row);
    }
    Py_DECREF(items);
    return with_state(found, &twister);
}

/* (state, items, first, count): the ``first`` items after each of ``count`` calls of shuffle()
 * one after the other, all items after the last one, and the next state */
static PyObject *run_shuffled_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Py_ssize_t first, rows;
    Twister twister;
    const Py_ssize_t size = names == NULL && count == 4 ? length_of(args[1]) : -1;
    if (size < 0 || size > INT32_MAX || !load_count(args[2], &first) || first > size ||
        !load_count(args[3], &rows) || (size > 0 && rows > MOST_ROWS / size) ||
        !load_state(&twister, args[0]))
        return NULL;
    PyObject *order = as_tuple(args[1]);
    if (order == NULL)
        return NULL;
    /* The references move with the pointers. */
    PyObject **at = PyMem_Malloc(sizeof(*at) * (size_t)(size + 1));
    PyObject *found = at == NULL ? PyErr_NoMemory() : PyTuple_New(rows);
    for (Py_ssize_t i = 0; found != NULL && i < size; i++)
        at[i] = PyTuple_GET_ITEM(order, i);
    const int plain = are_plain(order);
    double work = 0.0;
    for (Py_ssize_t k = 0; found != NULL && k < rows; k++) {
        for (Py_ssize_t i = size - 1; i > 0; i--) {
            const uint32_t j = below(&twister, (uint32_t)i + 1);
            PyObject *moved = at[i];
            at[i] = at[j];
            at[j] = moved;
        }
        PyObject *row = go_on(&work, 5.0 * (double)size) ? PyTuple_New(first) : NULL;
        for (Py_ssize_t i = 0; row != NULL && i < first; i++)
            PyTuple_SET_ITEM(row, i, Py_NewRef(at[i]));
        if (row == NULL) {
            Py_CLEAR(found);
            break;
        }
        if (plain && first > 0)
            PyObject_GC_UnTrack(row);
        PyTuple_SET_ITEM(found, k, row);
    }
    PyObject *last = found == NULL ? NULL : PyTuple_New(size);
    for (Py_ssize_t i = 0; last != NULL && i < size; i++)
        PyTuple_SET_ITEM(last, i, Py_NewRef(at[i]));
    PyObject *both = last == NULL ? NULL : PyTuple_Pack(2, found, last);
    Py_XDECREF(last);
    Py_XDECREF(found);
    Py_DECREF(order);
    PyMem_Free(at);
    return with_state(both, &twister);
}

const KernelEntry resampling_kernels[] = {
    {"resampled_rows", run_resampled_rows, 1},
    {"shuffled_rows", run_shuffled_rows, 1},
    {NULL, NULL},
};
