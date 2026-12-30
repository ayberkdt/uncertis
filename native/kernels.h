/* Declarations shared by the files of the extension module uncertis.core._compiled. */
#ifndef UNCERTIS_KERNELS_H
#define UNCERTIS_KERNELS_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <math.h>

/* A kernel gets the arguments of a Python function as they were passed. It returns a new
 * reference to the result, or NULL. NULL without an exception means that the kernel steps
 * aside; the Python function then runs with the same arguments. So a kernel never raises
 * an error of its own, except when memory runs out. A long loop passes on what the handler
 * of a signal raises.
 *
 * REFUSED instead of a result says that the function raises its error for these numbers, such
 * as "matrix must be positive definite". The text of the error comes from Python, together
 * with the function. Without a text REFUSED means the same as NULL. */
typedef PyObject *(*Kernel)(PyObject *const *args, Py_ssize_t positional, PyObject *names);
extern PyObject refused;
#define REFUSED (&refused)

/* Which other numbers than floats of Python a kernel may read, because the function forms the
 * same results with them; see plain.c. Bit k of ``numbers`` stands for argument k. Without a
 * further bit the function reads all numbers with float().
 * BY_THE_FIRST: it does so only if the first number is no float of Python.
 * IF_DOUBLE: it uses the numbers as they are, so they have to be doubles, or whole numbers of
 * Python below 2^53. With WHOLE_ARRAYS it reads an argument that is an array with float(). */
#define BY_THE_FIRST 0x100
#define IF_DOUBLE 0x200
#define WHOLE_ARRAYS 0x400
typedef struct {
    const char *name;
    Kernel run;
    int levels; /* how many containers lie inside of each other in an argument; 0: two */
    int numbers;
} KernelEntry;

extern const KernelEntry dense_kernels[];
extern const KernelEntry check_kernels[];
extern const KernelEntry interval_kernels[];
extern const KernelEntry surrogate_kernels[];
extern const KernelEntry sparse_kernels[];
extern const KernelEntry moment_kernels[];
extern const KernelEntry bin_kernels[];
extern const KernelEntry statistics_kernels[];
extern const KernelEntry elimination_kernels[];
extern const KernelEntry law_kernels[];
extern const KernelEntry count_kernels[];
extern const KernelEntry sample_kernels[];
extern const KernelEntry design_kernels[];
extern const KernelEntry resampling_kernels[];
extern const KernelEntry pair_kernels[];
extern const KernelEntry fit_kernels[];
extern const KernelEntry chain_kernels[];
extern const KernelEntry convergence_kernels[];
extern const KernelEntry spectral_kernels[];
extern const KernelEntry triangle_kernels[];
extern const KernelEntry sparse_lu_kernels[];
extern const KernelEntry krylov_kernels[];
extern const KernelEntry taylor_kernels[];

/* Matrices as rows of doubles. */
typedef struct {
    Py_ssize_t rows, columns;
    double *at;
} Table;

/* Entries that a loader reads; the others are left as zeros and are not looked at. */
enum part { WHOLE, LOWER, UPPER };

int load_vector(PyObject *object, Py_ssize_t size, double *into, int limited);
int load_number(PyObject *object, double *into);
int load_count(PyObject *object, Py_ssize_t *into);
int load_table(PyObject *object, Table *table, int limited);
int load_triangle(PyObject *object, Py_ssize_t size, enum part part, int exact_rows,
                  double *into);
/* Look at the numbers of an array.array("d") with ``size`` of them; 0 if it is something else.
 * PyBuffer_Release the view. */
int view_row(PyObject *object, Py_ssize_t size, Py_buffer *view);
PyObject *vector_to_tuple(const double *from, Py_ssize_t size);
PyObject *vector_to_list(const double *from, Py_ssize_t size);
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

/* Python may run without its global lock (3.13t and later). Then another thread may change
 * a list while a kernel reads it, and two threads may count at the same time. So whoever
 * calls a kernel hands over ``own_copy`` of its arguments: copies of the lists and of the
 * dictionaries, for as many ``levels`` of containers as the kernel looks into. Counters are
 * changed by COUNT_UP, and the one kind of object that changes, the records of a function,
 * is locked while it changes. ``between_looks`` and the choice of ``quick_powers`` are for
 * tests, which set them while no other thread works.
 *
 * With the global lock only a comparison needs copies: the Python function that it runs lets
 * other threads go on, and would find another list than the kernel. */
PyObject *copied(PyObject *object, int levels);
/* An argument with its numbers as floats of Python; see plain.c. */
PyObject *plain_argument(PyObject *object, int levels, int numbers, int *changed);
/* Read ``size`` numbers of an array, a tuple or a list as float() does, or with two ``parts`` for
 * each number as complex() does. 0 for everything else, also with an exception */
int load_numbers(PyObject *object, Py_ssize_t size, int parts, double *into);
#ifdef Py_GIL_DISABLED
#define own_copy(object, levels) copied(object, levels)
#define COUNT_UP(counter, more)                                                        \
    ((void)_Py_atomic_add_uint64((uint64_t *)(void *)&(counter), (uint64_t)(more)))
#define COUNT_OF(counter)                                                              \
    ((unsigned long long)_Py_atomic_load_uint64_relaxed((uint64_t *)(void *)&(counter)))
#else
#define own_copy(object, levels)                                                       \
    (kernel_mode() == CHECK ? copied(object, levels) : Py_NewRef(object))
#define COUNT_UP(counter, more) ((void)((counter) += (unsigned long long)(more)))
#define COUNT_OF(counter) (counter)
#endif
#ifndef Py_BEGIN_CRITICAL_SECTION /* before Python 3.13 there is always the global lock */
#define Py_BEGIN_CRITICAL_SECTION(object) {
#define Py_END_CRITICAL_SECTION() }
#endif

/* The mode of all kernels, and the comparison of a result with the Python function in the
 * mode CHECK: 0 with an exception if they differ. */
enum mode { OFF, ON, CHECK };
enum mode kernel_mode(void);
int confirmed(const char *name, PyObject *function, PyObject *const *args, size_t flags,
              PyObject *names, PyObject *found);

/* Calls of all objects of one type: answered, passed on to Python */
enum loop { PROGRAM, SERIES, FLOW, RECORD, STEPS, BOXES, TRANSFORM, STIFF, LOOPS };
extern unsigned long long answered[LOOPS], passed_on[LOOPS];

/* 1 or 0 for two intervals with the same bits or not; -1 if they are something else */
int same_intervals(PyObject *a, PyObject *b);

/* The factor of Cholesky of a (lower triangle), rounded as in Python. Without it: NO_FACTOR if
 * the matrix is not positive definite, or STOPPED if a number leaves the range, if there is no
 * memory or if the user wants to stop. */
enum factored { STOPPED, FACTORED, NO_FACTOR };
enum factored factor(const double *a, Py_ssize_t size, double *lower);

/* The sum of x[k] * y[k] as math.sumprod forms it, before Python 3.12 as math.fsum does;
 * 0 if there is no memory */
int product_sum(const double *x, const double *y, Py_ssize_t n, double *value);

/* x ** 2; the power function need not return the rounded product */
double square(double x);

/* base ** exponent as float.__pow__ and math.pow form it; 0 for infinite and missing numbers
 * and for everything that is an error */
int python_power(double base, double exponent, double *value);

/* Functions of the mathematical library that Python calls as well. The pointers are volatile,
 * so that no compiler can know what stands behind them. If it knows, it may take other
 * functions in a loop, which return several values at once and have other last digits. The
 * compiler of Microsoft does so also with /fp:precise. A loop over operations is safe: every
 * turn does something else, and atan2 is called by its name there. */
extern double (*volatile const library_exp)(double);
extern double (*volatile const library_expm1)(double);
extern double (*volatile const library_log)(double);
extern double (*volatile const library_log1p)(double);
extern double (*volatile const library_sinh)(double);
extern double (*volatile const library_erf)(double);
extern double (*volatile const library_tan)(double);
extern double (*volatile const library_sin)(double);
extern double (*volatile const library_cos)(double);
extern double (*volatile const library_erfc)(double);
extern double (*volatile const library_pow)(double, double);
extern double (*volatile const library_atan2)(double, double);

/* math.ldexp(x, shift), or 0 for a result below the normal range: some libraries of Windows
 * do not round it, and newer versions of Python do. */
static inline int shifted(double x, int shift, double *value)
{
    *value = ldexp(x, shift);
    return x == 0.0 || fabs(*value) >= DBL_MIN;
}

/* math.hypot of finite numbers, or -1 if Python has to form it */
double python_length(const double *x, Py_ssize_t size);

/* Reflections that turn the first ``columns`` of ``all`` columns, stored as rows, into a
 * triangle; 0 if a number leaves the range or the user wants to stop */
int reduced_columns(double *a, Py_ssize_t rows, Py_ssize_t columns, Py_ssize_t all,
                    double *vectors);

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

/* An attribute, or a method, by the one string that Python has for a name. The cache of Python
 * for the attributes of types keeps the strings: with a new one at every call it fills up with
 * entries that nobody finds again. */
PyObject *attribute(PyObject *object, const char *name);
/* What the method returns for one argument, or without one if it is NULL */
PyObject *call_method(PyObject *object, const char *name, PyObject *argument);

/* After a function of Python that has failed. The caller leaves the work to Python, which meets
 * the same exception there, so it is taken back. 0 if it has to go on: the user wants to stop,
 * or there is no memory. Also 1 if there is no exception. */
int taken_back(void);

/* 2^500: products of smaller numbers and sums of a million of them stay finite. */
#define LARGEST 0x1p500

/* Whether a computed number may go on into products. False for nan and infinity. */
static inline int moderate(double value)
{
    return value < LARGEST && value > -LARGEST;
}

#endif
