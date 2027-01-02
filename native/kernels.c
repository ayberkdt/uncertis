/* The extension module uncertis.core._compiled.
 *
 * ``wrap(name, function)`` puts a kernel in front of a Python function. A call goes to the
 * kernel first; if the kernel steps aside, the function runs with the same arguments. The
 * mode decides whether kernels are used at all, and whether every result is compared with
 * the function, bit by bit. */
#include "kernels.h"
#include "exact.h"
#include "structmember.h"

#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
/* A number that setup.py forms from all C files. The Python side compares it with the files
 * of its checkout, so a module that is older than they are is not used. */
#ifndef UNCERTIS_SOURCES
#define UNCERTIS_SOURCES 0
#endif

int add_programs(PyObject *module);
int add_powers(PyObject *module);
int add_replay(PyObject *module);
int add_stiff(PyObject *module);
int add_intervals(PyObject *module);
int add_transforms(PyObject *module);
int add_laws(PyObject *module);
int add_samples(PyObject *module);

#if defined(_MSC_VER)
#define ONE_PER_THREAD __declspec(thread)
#else
#define ONE_PER_THREAD _Thread_local
#endif

static int mode = ON;
#ifdef Py_GIL_DISABLED
#define MODE_NOW ((enum mode)_Py_atomic_load_int_relaxed(&mode))
#define SET_MODE(value) _Py_atomic_store_int_relaxed(&mode, (value))
#else
#define MODE_NOW ((enum mode)mode)
#define SET_MODE(value) ((void)(mode = (value)))
#endif
/* Set while a thread runs the Python function of a comparison, which works without kernels.
 * It is not a part of the mode: the other threads go on comparing. */
static ONE_PER_THREAD int comparing;
static PyObject *mismatch; /* the exception for a result that differs, set by Python */
static PyObject *wrappers; /* a list of all wrapped functions */

PyObject refused; /* only its address is used */

typedef struct {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    PyObject *function, *attributes, *references;
    PyObject *error; /* an exception for the answer REFUSED, or NULL */
    const KernelEntry *kernel;
    const char *name;
    unsigned long long taken, declined;
} Wrapper;

static const KernelEntry *const tables[] = {dense_kernels, check_kernels, interval_kernels,
                                            surrogate_kernels, sparse_kernels, moment_kernels,
                                            bin_kernels, statistics_kernels, elimination_kernels,
                                            law_kernels, count_kernels, sample_kernels,
                                            design_kernels, resampling_kernels, pair_kernels,
                                            fit_kernels, chain_kernels, convergence_kernels,
                                            spectral_kernels, triangle_kernels, sparse_lu_kernels,
                                            krylov_kernels, taylor_kernels, NULL};

#define LEVELS_OF(kernel) ((kernel)->levels > 0 ? (kernel)->levels : 2)

static const KernelEntry *find_kernel(const char *name)
{
    for (int t = 0; tables[t] != NULL; t++)
        for (const KernelEntry *entry = tables[t]; entry->name != NULL; entry++)
            if (strcmp(entry->name, name) == 0)
                return entry;
    PyErr_Format(PyExc_ValueError, "there is no kernel named %s", name);
    return NULL;
}

/* Whether two results have the same types and bits. -1 with an exception on failure. */
static int same_bits(PyObject *a, PyObject *b)
{
    if (a == b)
        return 1;
    if (Py_TYPE(a) != Py_TYPE(b))
        return 0;
    if (PyFloat_CheckExact(a)) {
        const double x = PyFloat_AS_DOUBLE(a), y = PyFloat_AS_DOUBLE(b);
        return memcmp(&x, &y, sizeof x) == 0 || (x != x && y != y);
    }
    const Py_ssize_t size = length_of(a);
    if (size < 0) {
        const int same = same_intervals(a, b);
        return same >= 0 ? same : PyObject_RichCompareBool(a, b, Py_EQ);
    }
    if (length_of(b) != size)
        return 0;
    for (Py_ssize_t k = 0; k < size; k++) {
        const int same = same_bits(items_of(a)[k], items_of(b)[k]);
        if (same != 1)
            return same;
    }
    return 1;
}

enum mode kernel_mode(void)
{
    const enum mode now = MODE_NOW;
    return now == CHECK && comparing ? OFF : now;
}

/* Raise the error for two results that differ: the first place, such as [2][0], and what
 * is there. */
static void report_difference(const char *name, PyObject *found, PyObject *expected)
{
    char place[80] = "";
    size_t used = 0;
    while (Py_TYPE(found) == Py_TYPE(expected) && used < sizeof place - 24) {
        const Py_ssize_t size = length_of(found);
        Py_ssize_t k = 0;
        if (size < 0 || length_of(expected) != size)
            break;
        while (k < size && same_bits(items_of(found)[k], items_of(expected)[k]) == 1)
            k++;
        PyErr_Clear(); /* two values that cannot be compared are a difference */
        if (k == size)
            break;
        used += (size_t)snprintf(place + used, sizeof place - used, "[%zd]", k);
        found = items_of(found)[k];
        expected = items_of(expected)[k];
    }
    const char *at = used > 0 ? " at " : "";
    if (Py_TYPE(found) != Py_TYPE(expected))
        PyErr_Format(mismatch,
                     "the kernel %s returned the type %s%s%s, the Python function the type %s",
                     name, Py_TYPE(found)->tp_name, at, place, Py_TYPE(expected)->tp_name);
    else
        PyErr_Format(mismatch, "the kernel %s returned %.200R%s%s, the Python function %.200R",
                     name, found, at, place, expected);
}

/* Run the Python function without kernels and compare. 0 with an exception if it fails. */
int confirmed(const char *name, PyObject *function, PyObject *const *args, size_t flags,
              PyObject *names, PyObject *found)
{
    comparing = 1;
    PyObject *expected = PyObject_Vectorcall(function, args, flags, names);
    comparing = 0;
    if (expected == NULL) {
        PyObject *type, *value, *trace;
        /* An interrupt or a lack of memory says nothing about the kernel. */
        if (!PyErr_ExceptionMatches(PyExc_Exception) ||
            PyErr_ExceptionMatches(PyExc_MemoryError) ||
            PyErr_ExceptionMatches(PyExc_RecursionError))
            return 0;
        PyErr_Fetch(&type, &value, &trace);
        PyErr_NormalizeException(&type, &value, &trace);
        PyErr_Format(mismatch, "the kernel %s returned %.200R, the Python function raised %R",
                     name, found, value == NULL ? Py_None : value);
        Py_XDECREF(type);
        Py_XDECREF(value);
        Py_XDECREF(trace);
        return 0;
    }
    const int same = same_bits(found, expected);
    if (same == 0)
        report_difference(name, found, expected);
    Py_DECREF(expected);
    return same == 1;
}

/* The result of a kernel, compared with the one of the function unless that is NULL */
static PyObject *result_for(const KernelEntry *kernel, PyObject *function,
                            PyObject *const *args, size_t flags, PyObject *names)
{
    PyObject *found = kernel->run(args, PyVectorcall_NARGS(flags), names);
    if (found != NULL && found != REFUSED && function != NULL &&
        !confirmed(kernel->name, function, args, flags, names, found))
        Py_CLEAR(found);
    return found;
}

/* The same from copies of the arguments, which no other thread can change, where another
 * thread may run before the result is there (see ``own_copy``) */
static PyObject *answer(const KernelEntry *kernel, PyObject *function, PyObject *const *args,
                        size_t flags, PyObject *names)
{
#ifndef Py_GIL_DISABLED
    if (function == NULL)
        return result_for(kernel, NULL, args, flags, names);
#endif
    const Py_ssize_t all =
        PyVectorcall_NARGS(flags) + (names == NULL ? 0 : PyTuple_GET_SIZE(names));
    PyObject *few[16] = {NULL}, **own = few, *found = NULL;
    Py_ssize_t made = 0;
    if (all > 16 && (own = PyMem_Malloc(sizeof(*own) * (size_t)all)) == NULL)
        return PyErr_NoMemory();
    while (made < all && (own[made] = copied(args[made], LEVELS_OF(kernel))) != NULL)
        made++;
    if (made == all)
        found = result_for(kernel, function, own, (size_t)PyVectorcall_NARGS(flags), names);
    while (made > 0)
        Py_DECREF(own[--made]);
    if (own != few)
        PyMem_Free(own);
    return found;
}

/* A second attempt with the numbers as floats of Python, if they were something else and the
 * function reads them so (see plain.c). A result is compared with the one that the function
 * returns for the arguments as they were given. */
static PyObject *answer_for_plain_numbers(const KernelEntry *kernel, PyObject *function,
                                          PyObject *const *args, size_t flags, PyObject *names)
{
    const Py_ssize_t count = PyVectorcall_NARGS(flags);
    const Py_ssize_t all = count + (names == NULL ? 0 : PyTuple_GET_SIZE(names));
    PyObject *plain[16], *found = NULL;
    Py_ssize_t made = 0;
    int changed = 0;
    for (; made < all && all <= 16; made++) {
        PyObject *own = own_copy(args[made], LEVELS_OF(kernel));
        if (own != NULL && made < count && made < 8 && (kernel->numbers >> made & 1))
            Py_SETREF(own, plain_argument(own, LEVELS_OF(kernel), kernel->numbers, &changed));
        if (own == NULL)
            break;
        plain[made] = own;
    }
    if (changed && made == all)
        found = kernel->run(plain, count, names);
    while (made > 0)
        Py_DECREF(plain[--made]);
    if (found != NULL && found != REFUSED && function != NULL &&
        !confirmed(kernel->name, function, args, flags, names, found))
        Py_CLEAR(found);
    return found;
}

/* The same type of error with the same text and the same causes, as a new object */
static PyObject *copied_error(PyObject *error)
{
    PyObject *args = attribute(error, "args"), *made = NULL;
    PyObject *cause = PyException_GetCause(error);
    if (args != NULL)
        made = PyObject_Call((PyObject *)Py_TYPE(error), args, NULL);
    if (made != NULL && cause != NULL) {
        PyObject *reason = copied_error(cause);
        if (reason == NULL)
            Py_CLEAR(made);
        else
            PyException_SetCause(made, reason); /* it keeps the reference */
    }
    Py_XDECREF(args);
    Py_XDECREF(cause);
    return made;
}

/* Whether two errors have the same type, the same text and the same causes */
static int same_errors(PyObject *one, PyObject *other)
{
    if (Py_TYPE(one) != Py_TYPE(other))
        return 0;
    PyObject *a = attribute(one, "args");
    PyObject *b = attribute(other, "args");
    PyObject *c = PyException_GetCause(one), *d = PyException_GetCause(other);
    int same = a != NULL && b != NULL && PyObject_RichCompareBool(a, b, Py_EQ) == 1;
    if (same)
        same = c == NULL || d == NULL ? c == d : same_errors(c, d);
    Py_XDECREF(a);
    Py_XDECREF(b);
    Py_XDECREF(c);
    Py_XDECREF(d);
    return same;
}

/* Raise the error of the function, whose reason a kernel has found. In the checked mode the
 * function has to raise the same one. */
static void raise_refusal(Wrapper *self, int checked, PyObject *const *args, size_t flags,
                          PyObject *names)
{
    if (checked) {
        PyObject *type, *value, *trace;
        comparing = 1;
        PyObject *found = PyObject_Vectorcall(self->function, args, flags, names);
        comparing = 0;
        if (found == NULL && (!PyErr_ExceptionMatches(PyExc_Exception) ||
                              PyErr_ExceptionMatches(PyExc_MemoryError)))
            return; /* see taken_back() */
        PyErr_Fetch(&type, &value, &trace);
        PyErr_NormalizeException(&type, &value, &trace);
        const int same = value != NULL && same_errors(value, self->error);
        PyErr_Clear();
        if (!same)
            PyErr_Format(mismatch, "the kernel %s refused with %R, the Python function %s %R",
                         self->name, self->error, found != NULL ? "returned" : "raised",
                         found != NULL ? found : value);
        Py_XDECREF(found);
        Py_XDECREF(type);
        Py_XDECREF(value);
        Py_XDECREF(trace);
        if (!same)
            return;
    }
    PyObject *error = copied_error(self->error);
    if (error != NULL)
        PyErr_SetObject((PyObject *)Py_TYPE(error), error);
    Py_XDECREF(error);
}

static PyObject *call_wrapper(Wrapper *self, PyObject *const *args, size_t flags,
                              PyObject *names)
{
    const enum mode now = kernel_mode();
    if (now != OFF) {
        if (names != NULL && PyTuple_GET_SIZE(names) == 0)
            names = NULL;
        PyObject *function = now == CHECK ? self->function : NULL;
        PyObject *found = answer(self->kernel, function, args, flags, names);
        if (found == NULL && self->kernel->numbers && !PyErr_Occurred())
            found = answer_for_plain_numbers(self->kernel, function, args, flags, names);
        if (found == REFUSED && self->error != NULL) {
            COUNT_UP(self->taken, 1);
            raise_refusal(self, now == CHECK, args, flags, names);
            return NULL;
        }
        if (found != NULL && found != REFUSED) {
            COUNT_UP(self->taken, 1);
            return found;
        }
        if (PyErr_Occurred())
            return NULL;
        COUNT_UP(self->declined, 1);
    }
    return PyObject_Vectorcall(self->function, args, flags, names);
}

static PyObject *show_wrapper(Wrapper *self)
{
    return PyUnicode_FromFormat("<compiled %R>", self->function);
}

/* In a class the callable is a method, as a function is. */
static PyObject *bind_wrapper(PyObject *self, PyObject *object, PyObject *type)
{
    (void)type;
    return object == NULL || object == Py_None ? Py_NewRef(self) : PyMethod_New(self, object);
}

/* Pickled by its name, as a function is. */
static PyObject *reduce_wrapper(PyObject *self, PyObject *unused)
{
    (void)unused;
    return attribute(self, "__qualname__");
}

static int visit_wrapper(Wrapper *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(self->function);
    Py_VISIT(self->error);
    Py_VISIT(self->attributes);
    return 0;
}

static int clear_wrapper(Wrapper *self)
{
    Py_CLEAR(self->function);
    Py_CLEAR(self->error);
    Py_CLEAR(self->attributes);
    return 0;
}

static void free_wrapper(Wrapper *self)
{
    PyTypeObject *type = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    if (self->references != NULL)
        PyObject_ClearWeakRefs((PyObject *)self);
    clear_wrapper(self);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

static PyMemberDef wrapper_members[] = {
    {"__vectorcalloffset__", T_PYSSIZET, offsetof(Wrapper, vectorcall), READONLY, NULL},
    {"__dictoffset__", T_PYSSIZET, offsetof(Wrapper, attributes), READONLY, NULL},
    {"__weaklistoffset__", T_PYSSIZET, offsetof(Wrapper, references), READONLY, NULL},
    {"kernel", T_STRING, offsetof(Wrapper, name), READONLY, "name of the kernel"},
    {"taken", T_ULONGLONG, offsetof(Wrapper, taken), READONLY, "calls the kernel answered"},
    {"declined", T_ULONGLONG, offsetof(Wrapper, declined), READONLY,
     "calls the kernel passed on"},
    {NULL},
};

static PyGetSetDef wrapper_attributes[] = {
    {"__dict__", PyObject_GenericGetDict, PyObject_GenericSetDict, NULL, NULL},
    {NULL},
};

static PyMethodDef wrapper_methods[] = {
    {"__reduce__", reduce_wrapper, METH_NOARGS, NULL},
    {NULL},
};

static PyType_Slot wrapper_slots[] = {
    {Py_tp_dealloc, free_wrapper},     {Py_tp_traverse, visit_wrapper},
    {Py_tp_clear, clear_wrapper},      {Py_tp_call, PyVectorcall_Call},
    {Py_tp_repr, show_wrapper},        {Py_tp_members, wrapper_members},
    {Py_tp_getset, wrapper_attributes}, {Py_tp_methods, wrapper_methods},
    {Py_tp_descr_get, bind_wrapper},
    {0, NULL},
};

static PyType_Spec wrapper_spec = {
    .name = "uncertis.core._compiled.CompiledFunction",
    .basicsize = sizeof(Wrapper),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC |
             Py_TPFLAGS_METHOD_DESCRIPTOR | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = wrapper_slots,
};

static PyTypeObject *wrapper_type;

static PyObject *wrap(PyObject *module, PyObject *args)
{
    const char *name;
    PyObject *function, *error = NULL;
    (void)module;
    if (!PyArg_ParseTuple(args, "sO|O", &name, &function, &error))
        return NULL;
    const KernelEntry *kernel = find_kernel(name);
    if (kernel == NULL)
        return NULL;
    if (error == Py_None)
        error = NULL;
    if (error != NULL && !PyExceptionInstance_Check(error)) {
        PyErr_SetString(PyExc_TypeError, "an exception or None is needed");
        return NULL;
    }
    Wrapper *self = (Wrapper *)wrapper_type->tp_alloc(wrapper_type, 0);
    if (self == NULL)
        return NULL;
    self->vectorcall = (vectorcallfunc)call_wrapper;
    self->function = Py_NewRef(function);
    self->error = Py_XNewRef(error);
    self->kernel = kernel;
    self->name = kernel->name;
    if (PyList_Append(wrappers, (PyObject *)self) < 0)
        Py_CLEAR(self);
    return (PyObject *)self;
}

/* attempt(name, *args): the result of a kernel, or NotImplemented if it steps aside */
static PyObject *attempt(PyObject *module, PyObject *const *args, Py_ssize_t count,
                         PyObject *names)
{
    const char *name = count > 0 ? PyUnicode_AsUTF8(args[0]) : NULL;
    (void)module;
    if (name == NULL) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_TypeError, "attempt needs the name of a kernel");
        return NULL;
    }
    const KernelEntry *kernel = find_kernel(name);
    if (kernel == NULL)
        return NULL;
    PyObject *found = answer(kernel, NULL, args + 1, (size_t)(count - 1), names);
    if (found == REFUSED || (found == NULL && !PyErr_Occurred()))
        return Py_NewRef(Py_NotImplemented);
    return found;
}

/* confirm(name, found, function, *args): the result of a loop, in the checked mode only if
 * the function returns the same */
static PyObject *confirm(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module;
    if (count < 3) {
        PyErr_SetString(PyExc_TypeError, "confirm needs a name, a result and a function");
        return NULL;
    }
    if (kernel_mode() == CHECK) {
        const char *name = PyUnicode_AsUTF8(args[0]);
        if (name == NULL ||
            !confirmed(name, args[2], args + 3, (size_t)(count - 3), NULL, args[1]))
            return NULL;
    }
    return Py_NewRef(args[1]);
}

static PyObject *set_mode(PyObject *module, PyObject *value)
{
    const long given = PyLong_AsLong(value);
    const int before = MODE_NOW;
    (void)module;
    if (given == -1 && PyErr_Occurred())
        return NULL;
    if (given < OFF || given > CHECK) {
        PyErr_SetString(PyExc_ValueError, "the mode is 0, 1 or 2");
        return NULL;
    }
    SET_MODE((int)given);
    return PyLong_FromLong((long)before);
}

static PyObject *set_error(PyObject *module, PyObject *type)
{
    (void)module;
    if (!PyExceptionClass_Check(type)) {
        PyErr_SetString(PyExc_TypeError, "an exception class is needed");
        return NULL;
    }
    Py_XSETREF(mismatch, Py_NewRef(type));
    Py_RETURN_NONE;
}

/* sum_products(x, y, way): (sum, whether the rounding test decided). way 0: as the
 * kernels do it; 1: the sum without errors alone; 2: the test alone, one lane; 4: the test with
 * twice the digits alone; 5: in one of eight columns, and in the last one the opposite sum.
 * sum_products(x, y, 3, limit): (sum, False), or (0.0, True) if the sum is certain to be
 * at most ``limit`` in size. */
static PyObject *sum_products(PyObject *module, PyObject *args)
{
    PyObject *x, *y;
    int way;
    double limit = -1.0;
    (void)module;
    if (!PyArg_ParseTuple(args, "OOi|d", &x, &y, &way, &limit))
        return NULL;
    const Py_ssize_t size = length_of(x);
    double *room = size < 0 ? NULL : doubles(2 * size);
    if (room == NULL || size > MOST_TERMS || !load_vector(x, size, room, 1) ||
        !load_vector(y, size, room + size, 1)) {
        PyMem_Free(room);
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_ValueError, "two vectors of moderate floats are needed");
        return NULL;
    }
    double value = 0.0, s = 0.0, c = 0.0, a = 0.0;
    int decided = 0;
    for (Py_ssize_t k = 0; k < size; k++) {
        const double p = room[k] * room[size + k];
        double error;
        TWO_SUM(s, p, error);
        c += error;
        a += fabs(error);
    }
    decided = settled(s, c, a, (double)size, &value);
    int fine = 1;
    if (way == 0)
        fine = dot_rounded_once(room, room + size, size, &value);
    else if (way == 1)
        fine = sum_of_parts(room, 1, room + size, size, &value);
    else if (way == 4)
        decided = sum_with_more_digits(room, 1, room + size, size, &value);
    else if (way == 5) {
        double sums[LANES] = {0.0}, *rows = doubles(LANES * size);
        fine = rows != NULL;
        for (Py_ssize_t k = 0; fine && k < LANES * size; k++)
            rows[k] = k % LANES == 2 ? room[k / LANES] : k % LANES == 7 ? -room[k / LANES] : 1.0;
        fine = fine && sums_of_columns(rows, LANES, size, 2, 8, room + size, sums);
        PyMem_Free(rows);
        value = sums[2];
        decided = value == -sums[7];
    }
    else if (way == 3) {
        fine = dot_unless_small(room, room + size, size, limit, &value);
        decided = fine == 2;
        if (decided)
            value = 0.0;
    }
    PyMem_Free(room);
    if (!fine)
        return PyErr_NoMemory();
    return Py_BuildValue("(dO)", value, decided ? Py_True : Py_False);
}

/* length_in_lanes(x): (length, whether its last digit is certain) */
static PyObject *length_in_lanes(PyObject *module, PyObject *vector)
{
    const Py_ssize_t size = length_of(vector);
    double value = 0.0, largest = 0.0, *x = size < 1 ? NULL : doubles(size);
    (void)module;
    int fine = x != NULL && load_vector(vector, size, x, 1), exponent;
    for (Py_ssize_t k = 0; fine && k < size; k++)
        largest = fabs(x[k]) > largest ? fabs(x[k]) : largest;
    fine = fine && largest > LEAST_LENGTH;
    if (fine) {
        frexp(largest, &exponent);
        fine = 1 + quick_length(x, 1, size, ldexp(1.0, -exponent), &value);
        value = ldexp(value, exponent);
    }
    PyMem_Free(x);
    if (!fine) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_ValueError, "a vector of moderate floats is needed");
        return NULL;
    }
    return Py_BuildValue("(dO)", value, fine == 2 ? Py_True : Py_False);
}

/* python_sum(x, y): the sum of products as math.sumprod or math.fsum forms it */
static PyObject *python_sum(PyObject *module, PyObject *args)
{
    PyObject *x, *y;
    (void)module;
    if (!PyArg_ParseTuple(args, "OO", &x, &y))
        return NULL;
    const Py_ssize_t size = length_of(x);
    double value, *room = size < 0 ? NULL : doubles(2 * size);
    const int fine = room != NULL && load_vector(x, size, room, 1) &&
                     load_vector(y, size, room + size, 1) &&
                     product_sum(room, room + size, size, &value);
    PyMem_Free(room);
    if (!fine && !PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "two vectors of moderate floats are needed");
    return fine ? PyFloat_FromDouble(value) : NULL;
}

static PyObject *square_of(PyObject *module, PyObject *number)
{
    const double x = PyFloat_AsDouble(number);
    (void)module;
    return x == -1.0 && PyErr_Occurred() ? NULL : PyFloat_FromDouble(square(x));
}

/* What the kernels take for granted about the arithmetic; the first violated statement,
 * or None. The numbers are read through volatile, so that the compiler cannot do the
 * operations itself. */
static PyObject *arithmetic(PyObject *module, PyObject *unused)
{
    volatile double one = 1.0, tiny = 0x1p-53, a = 1.0 + 0x1p-30, b = 1.0 - 0x1p-30,
                    minus = -1.0, small = 0x1p-530, least = 0x1p-1060, third = 3.0;
    (void)module;
    (void)unused;
    const double x = a, y = b, z = minus;
    if (x * y + z != 0.0)
        return PyUnicode_FromString("a product and a sum are fused into one operation");
    if (one + tiny != 1.0 || one + tiny * 1.5 != 1.0 + DBL_EPSILON ||
        minus - tiny != -1.0 || minus - tiny * 1.5 != -1.0 - DBL_EPSILON)
        return PyUnicode_FromString("sums are not rounded to the nearest double");
    if (small * small == 0.0)
        return PyUnicode_FromString("results below the normal range become zero");
    if (least + least == 0.0)
        return PyUnicode_FromString("operands below the normal range count as zero");
    if (one / third != 0x1.5555555555555p-2)
        return PyUnicode_FromString("quotients are not rounded to the nearest double");
    if (sqrt(one + one) != 0x1.6a09e667f3bcdp+0)
        return PyUnicode_FromString("square roots are not rounded to the nearest double");
    Py_RETURN_NONE;
}

/* Whether the C library rounds fma once. The start is volatile, so that the compiler cannot find
 * the answer itself. */
static PyObject *exact_rests(PyObject *module, PyObject *unused)
{
    volatile unsigned long long start = 1;
    (void)module;
    (void)unused;
    return PyBool_FromLong(rests_are_exact(start));
}

/* Options such as -Ofast can add code to a module that lets the processor replace small
 * numbers by zero, in the whole thread and as soon as the module is loaded. This takes it
 * back. Return whether that is possible here. */
static PyObject *keep_small_numbers(PyObject *module, PyObject *unused)
{
    (void)module;
    (void)unused;
#if defined(__SSE2__) || defined(_M_X64)
    _mm_setcsr(_mm_getcsr() & ~0x8040u);
    Py_RETURN_TRUE;
#else
    Py_RETURN_FALSE;
#endif
}

double between_looks = 2e8;

/* The thread may have given the lock of the interpreter away. Only the main thread sees
 * signals; for the others this does nothing. */
int look(double *work)
{
    *work = 0.0;
    const PyGILState_STATE state = PyGILState_Ensure();
    const int stopped = PyErr_CheckSignals() < 0;
    PyGILState_Release(state);
    return !stopped;
}

PyObject *attribute(PyObject *object, const char *name)
{
    PyObject *key = PyUnicode_InternFromString(name);
    PyObject *found = key == NULL ? NULL : PyObject_GetAttr(object, key);
    Py_XDECREF(key);
    return found;
}

PyObject *call_method(PyObject *object, const char *name, PyObject *argument)
{
    PyObject *method = attribute(object, name), *found = NULL;
    if (method != NULL)
        found = PyObject_Vectorcall(method, &argument, argument != NULL, NULL);
    Py_XDECREF(method);
    return found;
}

int taken_back(void)
{
    if (PyErr_Occurred() == NULL)
        return 1;
    if (!PyErr_ExceptionMatches(PyExc_Exception) || PyErr_ExceptionMatches(PyExc_MemoryError))
        return 0;
    PyErr_Clear();
    return 1;
}

static PyObject *look_after(PyObject *module, PyObject *number)
{
    const double given = PyFloat_AsDouble(number), before = between_looks;
    (void)module;
    if (given == -1.0 && PyErr_Occurred())
        return NULL;
    between_looks = given;
    return PyFloat_FromDouble(before);
}

/* All kernels with their ``levels`` */
static PyObject *kernel_names(PyObject *module, PyObject *unused)
{
    PyObject *found = PyDict_New();
    (void)module;
    (void)unused;
    for (int t = 0; found != NULL && tables[t] != NULL; t++)
        for (const KernelEntry *entry = tables[t]; found != NULL && entry->name != NULL; entry++) {
            PyObject *levels = PyLong_FromLong(LEVELS_OF(entry));
            if (levels == NULL || PyDict_SetItemString(found, entry->name, levels) < 0)
                Py_CLEAR(found);
            Py_XDECREF(levels);
        }
    return found;
}

/* The kernels that may read other numbers than floats of Python, with their ``numbers`` */
static PyObject *kernel_numbers(PyObject *module, PyObject *unused)
{
    PyObject *found = PyDict_New();
    (void)module;
    (void)unused;
    for (int t = 0; found != NULL && tables[t] != NULL; t++)
        for (const KernelEntry *entry = tables[t]; found != NULL && entry->name != NULL; entry++) {
            PyObject *numbers = entry->numbers ? PyLong_FromLong(entry->numbers) : NULL;
            if (numbers != NULL && PyDict_SetItemString(found, entry->name, numbers) < 0)
                Py_CLEAR(found);
            Py_XDECREF(numbers);
        }
    if (PyErr_Occurred())
        Py_CLEAR(found);
    return found;
}

static PyMethodDef functions_of_module[] = {
    {"wrap", wrap, METH_VARARGS,
     "wrap(name, function, error=None)\n--\n\nReturn a callable that asks a kernel before the "
     "function. ``error`` is what the function raises when the kernel refuses."},
    {"attempt", (PyCFunction)(void (*)(void))attempt, METH_FASTCALL | METH_KEYWORDS,
     "attempt(name, *args, **kwargs)\n--\n\nReturn the result of a kernel, or "
     "NotImplemented."},
    {"confirm", (PyCFunction)(void (*)(void))confirm, METH_FASTCALL,
     "confirm(name, found, function, *args)\n--\n\nReturn found; in the checked mode, only "
     "if the function returns the same."},
    {"kernel_names", kernel_names, METH_NOARGS,
     "kernel_names()\n--\n\nReturn the names of all kernels, and how many containers lie "
     "inside of each other in their arguments."},
    {"kernel_numbers", kernel_numbers, METH_NOARGS,
     "kernel_numbers()\n--\n\nReturn which arguments of a kernel may hold other numbers than "
     "floats of Python."},
    {"set_mode", set_mode, METH_O,
     "set_mode(mode)\n--\n\nSet 0 (off), 1 (on) or 2 (check) and return the mode before."},
    {"set_error", set_error, METH_O,
     "set_error(cls)\n--\n\nSet the exception for a result that differs."},
    {"look_after", look_after, METH_O,
     "look_after(operations)\n--\n\nSet how often long loops look for signals; return the "
     "number before."},
    {"length_in_lanes", length_in_lanes, METH_O,
     "length_in_lanes(x)\n--\n\nReturn the length and whether its last digit is certain."},
    {"sum_products", sum_products, METH_VARARGS,
     "sum_products(x, y, way)\n--\n\nReturn the sum and whether the rounding test decided."},
    {"python_sum", python_sum, METH_VARARGS,
     "python_sum(x, y)\n--\n\nReturn a sum of products as the interpreter forms it."},
    {"square", square_of, METH_O, "square(x)\n--\n\nReturn x ** 2 as the kernels form it."},
    {"exact_rests", exact_rests, METH_NOARGS,
     "exact_rests()\n--\n\nReturn whether fma gives the rest of a rounded product."},
    {"arithmetic", arithmetic, METH_NOARGS,
     "arithmetic()\n--\n\nReturn the first violated assumption about arithmetic, or None."},
    {"keep_small_numbers", keep_small_numbers, METH_NOARGS,
     "keep_small_numbers()\n--\n\nLet the processor keep numbers below the normal range."},
    {NULL},
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT,
    .m_name = "uncertis.core._compiled",
    .m_doc = "Kernels with the bits of the Python functions they stand in for.",
    .m_size = -1,
    .m_methods = functions_of_module,
};

#if defined(__clang__)
#define BUILT_BY "Clang " __clang_version__
#elif defined(__GNUC__)
#define BUILT_BY "GCC " __VERSION__
#elif defined(_MSC_VER)
#define TEXT_OF(x) #x
#define TEXT(x) TEXT_OF(x)
#define BUILT_BY "MSVC " TEXT(_MSC_VER)
#else
#define BUILT_BY "unknown"
#endif

/* Whether exp, log and the like come from a library that only this module uses. MinGW puts
 * its own versions into the module, while Python for Windows calls those of Microsoft. For
 * processors with 32 bits their compiler has two versions of each, and Python uses both. */
#ifndef OWN_FUNCTIONS
#if defined(__MINGW32__) || defined(_M_IX86)
#define OWN_FUNCTIONS 1
#else
#define OWN_FUNCTIONS 0
#endif
#endif

static int add_sources(PyObject *module)
{
    PyObject *number = PyLong_FromUnsignedLongLong(UNCERTIS_SOURCES);
    const int status = number == NULL ? -1 : PyModule_AddObjectRef(module, "SOURCES", number);
    Py_XDECREF(number);
    return status;
}

PyMODINIT_FUNC PyInit__compiled(void)
{
    PyObject *module = PyModule_Create(&definition);
    if (module == NULL)
        return NULL;
    wrapper_type = (PyTypeObject *)PyType_FromModuleAndSpec(module, &wrapper_spec, NULL);
    mismatch = Py_NewRef(PyExc_RuntimeError);
    wrappers = PyList_New(0);
    if (wrapper_type == NULL || wrappers == NULL ||
        PyModule_AddObjectRef(module, "wrappers", wrappers) < 0 ||
        PyModule_AddStringConstant(module, "COMPILER", BUILT_BY) < 0 ||
        PyModule_AddIntConstant(module, "OWN_FUNCTIONS", OWN_FUNCTIONS) < 0 ||
        PyModule_AddIntConstant(module, "LANES", LANES) < 0 || add_programs(module) < 0 ||
        add_powers(module) < 0 || add_replay(module) < 0 || add_stiff(module) < 0 ||
        add_intervals(module) < 0 || add_transforms(module) < 0 || add_laws(module) < 0 ||
        add_samples(module) < 0 || add_sources(module) < 0) {
        Py_DECREF(module);
        return NULL;
    }
#ifdef Py_GIL_DISABLED
    if (PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED) < 0)
        Py_CLEAR(module);
#endif
    return module;
}
