/* Declarations shared by the files of the extension module uncertis.core._compiled. */
#ifndef UNCERTIS_KERNELS_H
#define UNCERTIS_KERNELS_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>

/* A kernel gets the arguments of a Python function as they were passed. It returns a new
 * reference to the result, or NULL. NULL without an exception means that the kernel steps
 * aside; the Python function then runs with the same arguments. So a kernel never raises
 * an error of its own, except when memory runs out. A long loop passes on what the handler
 * of a signal raises. */
typedef PyObject *(*Kernel)(PyObject *const *args, Py_ssize_t positional, PyObject *names);

typedef struct {
    const char *name;
    Kernel run;
} KernelEntry;

extern const KernelEntry dense_kernels[];
extern const KernelEntry check_kernels[];
extern const KernelEntry interval_kernels[];
extern const KernelEntry surrogate_kernels[];
extern const KernelEntry sparse_kernels[];
extern const KernelEntry moment_kernels[];
extern const KernelEntry statistics_kernels[];
extern const KernelEntry elimination_kernels[];

/* Matrices as rows of doubles. */
typedef struct {
    Py_ssize_t rows, columns;
    double *at;
} Table;

/* Entries that a loader reads; the others are left as zeros and are not looked at. */
enum part { WHOLE, LOWER, UPPER };

int load_vector(PyObject *object, Py_ssize_t size, double *into, int limited);
int load_number(PyObject *object, double *into);
int load_table(PyObject *object, Table *table, int limited);
int load_triangle(PyObject *object, Py_ssize_t size, enum part part, int exact_rows,
                  double *into);
PyObject *vector_to_tuple(const double *from, Py_ssize_t size);
PyObject *table_to_tuple(const double *from, Py_ssize_t rows, Py_ssize_t columns);
double *doubles(Py_ssize_t count);

/* Length of a tuple or list, or -1 for every other object. */
static inline Py_ssize_t length_of(PyObject *object)
{
    if (PyTuple_CheckExact(object))
        return PyTuple_GET_SIZE(object);
    if (PyList_CheckExact(object))
        return PyList_GET_SIZE(object);
    return -1;
}

static inline PyObject *const *items_of(PyObject *object)
{
    return PyTuple_CheckExact(object) ? &PyTuple_GET_ITEM(object, 0)
                                      : &PyList_GET_ITEM(object, 0);
}

/* The mode of all kernels, and the comparison of a result with the Python function in the
 * mode CHECK: 0 with an exception if they differ. */
enum mode { OFF, ON, CHECK };
enum mode kernel_mode(void);
int confirmed(const char *name, PyObject *function, PyObject *const *args, size_t flags,
              PyObject *names, PyObject *found);

/* Calls of all objects of one type: answered, passed on to Python */
enum loop { PROGRAM, SERIES, FLOW, RECORD, STEPS, BOXES, TRANSFORM, LOOPS };
extern unsigned long long answered[LOOPS], passed_on[LOOPS];

/* 1 or 0 for two intervals with the same bits or not; -1 if they are something else */
int same_intervals(PyObject *a, PyObject *b);

/* The factor of Cholesky of a (lower triangle), rounded as in Python; 0 if there is none,
 * if a number leaves the range, if there is no memory or if the user wants to stop. */
int factor(const double *a, Py_ssize_t size, double *lower);

/* The sum of x[k] * y[k] as math.sumprod forms it, before Python 3.12 as math.fsum does;
 * 0 if there is no memory */
int product_sum(const double *x, const double *y, Py_ssize_t n, double *value);

/* x ** 2; the power function need not return the rounded product */
double square(double x);

/* base ** exponent as float.__pow__ and math.pow form it; 0 for infinite and missing numbers
 * and for everything that is an error */
int python_power(double base, double exponent, double *value);


/* math.hypot of finite numbers, or -1 if Python has to form it */
double python_length(const double *x, Py_ssize_t size);

/* The functions of one number, in the order of ``FUNCTIONS`` of the module */
int python_functions(void);
double python_function(int index, double x);

/* Work of this size is done without the lock of the interpreter. */
#define LONG_WORK 200000.0

#define UNLOCKED_IF(large, statement)                                                  \
    do {                                                                               \
        if (large) {                                                                   \
            Py_BEGIN_ALLOW_THREADS statement;                                          \
            Py_END_ALLOW_THREADS                                                       \
        } else                                                                         \
            statement;                                                                 \
    } while (0)

/* A long loop tells how much it has done. After ``between_looks`` operations it looks for
 * signals, so that Ctrl-C does not wait for its end. 0 with an exception: the user wants to
 * stop, and the kernel has to end without a result. */
extern double between_looks;
int look(double *work);
static inline int go_on(double *work, double more)
{
    *work += more;
    return *work < between_looks || look(work);
}

/* 2^500: products of smaller numbers and sums of a million of them stay finite. */
#define LARGEST 0x1p500

/* Whether a computed number may go on into products. False for nan and infinity. */
static inline int moderate(double value)
{
    return value < LARGEST && value > -LARGEST;
}

#endif
