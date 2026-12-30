/* Reading and writing the places of a sparse matrix.
 *
 * The places come from Python objects, so every one of them is checked before it is used; if one
 * does not fit, the kernel steps aside. */
#ifndef UNCERTIS_SPARSE_H
#define UNCERTIS_SPARSE_H

#include "kernels.h"

#include <limits.h>

#define MOST_ENTRIES (INT_MAX / 8)

/* Integers from ``low`` to ``high`` - 1; 0 for everything else */
static inline int load_places(PyObject *object, Py_ssize_t size, int low, Py_ssize_t high, int *into)
{
    if (length_of(object) != size)
        return 0;
    PyObject *const *items = items_of(object);
    for (Py_ssize_t k = 0; k < size; k++) {
        int beyond = 0;
        if (!PyLong_CheckExact(items[k]))
            return 0;
        const long value = PyLong_AsLongAndOverflow(items[k], &beyond);
        if (beyond || value < low || value >= high)
            return 0;
        into[k] = (int)value;
    }
    return 1;
}

/* Pointers to ``slices`` slices of ``entries`` entries, which begin at 0 and do not shrink */
static inline int load_pointers(PyObject *object, Py_ssize_t slices, Py_ssize_t entries, int *into)
{
    if (!load_places(object, slices + 1, 0, entries + 1, into) || into[0] != 0 ||
        into[slices] != entries)
        return 0;
    for (Py_ssize_t k = 0; k < slices; k++)
        if (into[k] > into[k + 1])
            return 0;
    return 1;
}

static inline PyObject *places_to_tuple(const int *from, Py_ssize_t size)
{
    PyObject *made = PyTuple_New(size);
    for (Py_ssize_t k = 0; made != NULL && k < size; k++) {
        PyObject *value = PyLong_FromLong(from[k]);
        if (value == NULL)
            Py_CLEAR(made);
        else
            PyTuple_SET_ITEM(made, k, value);
    }
    return made;
}

/* Space for integers and for doubles in one block that begins with the doubles */
static inline double *space(Py_ssize_t numbers, Py_ssize_t integers, int **places)
{
    double *room = doubles(numbers + integers / 2 + 1);
    *places = room == NULL ? NULL : (int *)(room + numbers);
    return room;
}

/* The length of a tuple or list, or -1 if it is too long for this file */
static inline Py_ssize_t count_of(PyObject *object)
{
    const Py_ssize_t size = length_of(object);
    return size <= MOST_ENTRIES ? size : -1;
}

#endif
