/* Numbers as users have them.
 *
 * Kernels read floats of Python from tuples and lists. The functions they stand in for take
 * more than that: arrays of NumPy and of the standard library, numbers of NumPy in a list, and
 * whole numbers. ``plain_argument`` returns the same numbers as floats of Python. It is asked
 * when a kernel has stepped aside, and the kernel is then called once more. This must not
 * change a result, so it knows how a function reads its numbers (see ``numbers`` in kernels.h). */
#include "kernels.h"

/* Whether an object is an array whose buffer holds the numbers that a loop over it gives. A
 * masked array of NumPy has a buffer as well, but some of the numbers there do not count; it
 * has another type, and so have all classes that a user derives. */
static int is_array(PyObject *object)
{
    const char *name = Py_TYPE(object)->tp_name;
    return strcmp(name, "numpy.ndarray") == 0 || strcmp(name, "array.array") == 0;
}

/* The number at ``at`` as a double, rounded as float() does it; 0 for another kind of entry */
static int read_entry(char kind, const char *at, double *value)
{
    switch (kind) {
#define ENTRY(letter, type)                                                            \
    case letter: {                                                                     \
        type entry;                                                                    \
        memcpy(&entry, at, sizeof entry);                                              \
        *value = (double)entry;                                                        \
        return 1;                                                                      \
    }
        ENTRY('d', double)
        ENTRY('f', float)
        ENTRY('b', signed char)
        ENTRY('B', unsigned char)
        ENTRY('h', short)
        ENTRY('H', unsigned short)
        ENTRY('i', int)
        ENTRY('I', unsigned int)
        ENTRY('l', long)
        ENTRY('L', unsigned long)
        ENTRY('q', long long)
        ENTRY('Q', unsigned long long)
#undef ENTRY
    default:
        return 0;
    }
}

/* ``count`` entries, ``step`` bytes apart, as a tuple of floats */
static PyObject *entries(char kind, const char *at, Py_ssize_t count, Py_ssize_t step)
{
    PyObject *made = PyTuple_New(count);
    for (Py_ssize_t k = 0; made != NULL && k < count; k++, at += step) {
        double value;
        PyObject *number = read_entry(kind, at, &value) ? PyFloat_FromDouble(value) : NULL;
        if (number == NULL)
            Py_CLEAR(made);
        else
            PyTuple_SET_ITEM(made, k, number);
    }
    return made;
}

/* The vector or matrix in an array as tuples of floats; NULL for everything else */
static PyObject *from_array(PyObject *object, int only_doubles)
{
    Py_buffer view;
    if (PyObject_GetBuffer(object, &view, PyBUF_RECORDS_RO) < 0) {
        PyErr_Clear(); /* for example an array of objects */
        return NULL;
    }
    PyObject *made = NULL;
    /* One letter stands for a number in the order of the bytes of this machine. */
    const char *format = view.format == NULL ? "B" : view.format, *at = view.buf;
    const char kind = format[0];
    if (kind != '\0' && format[1] == '\0' && (kind == 'd' || !only_doubles)) {
        if (view.ndim == 1)
            made = entries(kind, at, view.shape[0], view.strides[0]);
        else if (view.ndim == 2) {
            made = PyTuple_New(view.shape[0]);
            for (Py_ssize_t i = 0; made != NULL && i < view.shape[0]; i++) {
                PyObject *row =
                    entries(kind, at + i * view.strides[0], view.shape[1], view.strides[1]);
                if (row == NULL)
                    Py_CLEAR(made);
                else
                    PyTuple_SET_ITEM(made, i, row);
            }
        }
    }
    PyBuffer_Release(&view);
    return made;
}

/* Whether an object is a real number of NumPy, such as one with 32 bits */
static int is_scalar(PyObject *object)
{
    const char *name = Py_TYPE(object)->tp_name;
    return strncmp(name, "numpy.float", 11) == 0 || strncmp(name, "numpy.int", 9) == 0 ||
           strncmp(name, "numpy.uint", 10) == 0;
}

/* A new reference to float(object) for floats of all types, whole numbers and numbers of NumPy,
 * else NULL. ``only_doubles``: only if a product with it is that of the doubles */
static PyObject *plain_number(PyObject *object, int only_doubles)
{
    PyObject *made = NULL;
    if (PyLong_CheckExact(object)) {
        const double value = PyLong_AsDouble(object);
        if (!(value == -1.0 && PyErr_Occurred()) &&
            (!only_doubles || fabs(value) <= 0x1p53))
            made = PyFloat_FromDouble(value);
    } else if (only_doubles ? strcmp(Py_TYPE(object)->tp_name, "numpy.float64") == 0
                            : PyFloat_Check(object) || is_scalar(object))
        made = PyNumber_Float(object);
    if (made == NULL && PyErr_Occurred() && !PyErr_ExceptionMatches(PyExc_MemoryError))
        PyErr_Clear(); /* such as an integer that is too large; the function says it */
    return made;
}

/* The same numbers as floats of Python in tuples and lists, at most ``levels`` inside of each
 * other. This is ``object`` itself if they are that already, else ``changed`` is set. NULL if
 * something is no number of these types, with an exception only if there is no memory. */
static PyObject *plain_form(PyObject *object, int levels, int only_doubles, int *changed)
{
    if (PyFloat_CheckExact(object))
        return Py_NewRef(object);
    const Py_ssize_t size = length_of(object);
    if (size < 0) {
        *changed = 1;
        return levels > 0 && is_array(object) ? from_array(object, only_doubles)
                                              : plain_number(object, only_doubles);
    }
    PyObject *made = levels > 0 ? Py_NewRef(object) : NULL;
    for (Py_ssize_t k = 0; made != NULL && k < size; k++) {
        /* float() of a type that the user wrote may run anything, also change this list. */
        PyObject *item = k < length_of(made) ? Py_NewRef(items_of(made)[k]) : NULL;
        int other = 0;
        PyObject *own = item == NULL ? NULL : plain_form(item, levels - 1, only_doubles, &other);
        Py_XDECREF(item);
        if (own != NULL && other && made == object) {
            Py_SETREF(made, PySequence_List(object));
            *changed = 1;
        }
        if (own == NULL || made == NULL) {
            Py_XDECREF(own);
            Py_CLEAR(made);
        } else if (!other)
            Py_DECREF(own);
        else if (PyList_SetItem(made, k, own) < 0) /* this takes the reference */
            Py_CLEAR(made);
    }
    return made;
}

/* Whether the first number is a float of Python, or there is none. The entries of an array of
 * the standard library are such floats. */
static int begins_with_float(PyObject *object)
{
    while (length_of(object) > 0)
        object = items_of(object)[0];
    return PyFloat_CheckExact(object) || length_of(object) == 0 ||
           strcmp(Py_TYPE(object)->tp_name, "array.array") == 0;
}

/* The numbers in the buffer of a vector; complex ones have a Z before their letter */
static int load_array(PyObject *object, Py_ssize_t size, int parts, double *into)
{
    Py_buffer view;
    if (PyObject_GetBuffer(object, &view, PyBUF_RECORDS_RO) < 0) {
        PyErr_Clear();
        return 0;
    }
    const char *format = view.format == NULL ? "B" : view.format, *at = view.buf;
    const int both = parts == 2 && format[0] == 'Z';
    const char kind = format[both];
    int fine = kind != '\0' && format[both + 1] == '\0' && view.ndim == 1 &&
               view.shape[0] == size;
    for (Py_ssize_t k = 0; fine && k < size; k++, at += view.strides[0], into += parts) {
        fine = read_entry(kind, at, into);
        if (both)
            fine = fine && read_entry(kind, at + view.itemsize / 2, into + 1);
        else if (parts == 2)
            into[1] = 0.0;
    }
    PyBuffer_Release(&view);
    return fine;
}

int load_numbers(PyObject *object, Py_ssize_t size, int parts, double *into)
{
    if (is_array(object))
        return load_array(object, size, parts, into);
    if (length_of(object) != size)
        return 0;
    int fine = 1;
    for (Py_ssize_t k = 0; fine && k < size && k < length_of(object); k++, into += parts) {
        PyObject *item = items_of(object)[k];
        if (parts == 2)
            into[1] = 0.0;
        if (PyFloat_CheckExact(item)) {
            into[0] = PyFloat_AS_DOUBLE(item);
            continue;
        }
        Py_INCREF(item); /* the methods of other numbers may change the list */
        if (parts == 2 && PyComplex_Check(item)) {
            const Py_complex value = PyComplex_AsCComplex(item);
            into[0] = value.real;
            into[1] = value.imag;
        } else {
            PyObject *number = plain_number(item, 0);
            fine = number != NULL;
            into[0] = fine ? PyFloat_AS_DOUBLE(number) : 0.0;
            Py_XDECREF(number);
        }
        Py_DECREF(item);
    }
    return fine && length_of(object) == size && !PyErr_Occurred();
}

PyObject *plain_argument(PyObject *object, int levels, int numbers, int *changed)
{
    if (numbers & BY_THE_FIRST && begins_with_float(object))
        return Py_NewRef(object);
    const int converted = numbers & WHOLE_ARRAYS && is_array(object);
    return plain_form(object, levels, numbers & IF_DOUBLE && !converted, changed);
}
