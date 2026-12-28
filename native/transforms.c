/* Discrete Fourier transforms: the sums of uncertis.numerics.transforms._kernels.
 *
 * A Transform holds the tables that the Python class has computed and performs the same
 * products and additions on the same numbers. Python forms them with complex numbers; the
 * functions below do what its complex type does, down to the signs of zeros. */
#include "kernels.h"
#include "exact.h"

typedef struct {
    double re, im;
} Complex;

static inline Complex plus(Complex a, Complex b)
{
    return (Complex){a.re + b.re, a.im + b.im};
}

static inline Complex minus(Complex a, Complex b)
{
    return (Complex){a.re - b.re, a.im - b.im};
}

/* Whether Python fuses the first product of a sum with the addition. Clang compiles it so for
 * processors that have such an operation, GCC does not. x86-64 has none in general. */
#if defined(__x86_64__) || defined(_M_X64)
enum { fused = 0 };
#else
static int fused = 0;
#endif

static inline Complex times(Complex a, Complex b)
{
    if (fused)
        return (Complex){fma(a.re, b.re, -(a.im * b.im)), fma(a.re, b.im, a.im * b.re)};
    return (Complex){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static inline Complex conjugate(Complex a)
{
    return (Complex){a.re, -a.im};
}

/* The built-in sum of complex numbers, term by term. It starts with the integer 0. */
typedef struct {
    Complex total, rest;
} Sum;

#if PY_VERSION_HEX < 0x030E0000
/* A float in front of a complex number counts as one with the imaginary part 0.0. */
static inline Complex scaled(double a, Complex b)
{
    return times((Complex){a, 0.0}, b);
}

/* a / b for a positive float b; Python divides by the complex number b + 0i. */
static inline Complex divided(Complex a, double b)
{
    return (Complex){(a.re + a.im * 0.0) / b, (a.im - a.re * 0.0) / b};
}

static inline Sum first_term(Complex first)
{
    return (Sum){{0.0 + first.re, 0.0 + first.im}, {0.0, 0.0}};
}

static inline void next_term(Sum *sum, Complex next)
{
    sum->total = plus(sum->total, next);
}

static inline Complex end_of(const Sum *sum)
{
    return sum->total;
}
#else
/* From Python 3.14 on a float has no imaginary part, and the sum keeps the errors. */
static inline Complex scaled(double a, Complex b)
{
    return (Complex){a * b.re, a * b.im};
}

static inline Complex divided(Complex a, double b)
{
    return (Complex){a.re / b, a.im / b};
}

static inline Sum first_term(Complex first)
{
    return (Sum){{0.0 + first.re, first.im}, {0.0, 0.0}};
}

static inline void next_term(Sum *sum, Complex next)
{
    double error;
    TWO_SUM(sum->total.re, next.re, error);
    sum->rest.re += error;
    TWO_SUM(sum->total.im, next.im, error);
    sum->rest.im += error;
}

/* A correction of 0.0 is not added, because -0.0 would become 0.0. */
static inline Complex end_of(const Sum *sum)
{
    const Complex a = sum->total, b = sum->rest;
    return (Complex){b.re != 0.0 && b.re - b.re == 0.0 ? a.re + b.re : a.re,
                     b.im != 0.0 && b.im - b.im == 0.0 ? a.im + b.im : a.im};
}
#endif

/* One stage of a transform whose length is a product of small numbers */
typedef struct {
    Py_ssize_t radix, span;
    Complex *twiddle; /* (radix - 1) * span numbers */
    Complex *root;    /* radix numbers for an odd radix */
} Stage;

/* What the sums of a Transform are formed with */
enum kind { DIRECT, MIXED, CHIRP, REAL_EVEN, REAL_FULL };

typedef struct Transform {
    PyObject_HEAD
    enum kind kind;
    Py_ssize_t length, room; /* room: numbers of working space that perform() needs */
    double work;
    Py_ssize_t *order; /* MIXED: the element that comes to each place */
    Stage *stage;
    Py_ssize_t stages;
    /* DIRECT: the roots. CHIRP: the chirp and the transform of its conjugate. REAL_EVEN: the
     * factors after a transform and before one */
    Complex *first, *second;
    struct Transform *inner;
} Transform;

/* -- The sums -------------------------------------------------------------------------------- */

/* The defining sum; every component is rounded once. 0 if there is no memory. */
static int direct(const Transform *self, const Complex *data, Complex *out, Complex *room)
{
    const Py_ssize_t n = self->length;
    double *x = (double *)room, *y = x + 2 * n, *minus_re = y + 2 * n;
    Py_ssize_t terms = n;
    for (Py_ssize_t j = 0; j < n; j++) {
        x[j] = data[j].re;
        x[n + j] = data[j].im;
        minus_re[j] = -data[j].re;
        if (data[j].im != 0.0)
            terms = 2 * n;
    }
    int fine = 1;
    for (Py_ssize_t k = 0; fine && k < n; k++) {
        if (k == 0) {
            for (Py_ssize_t j = 0; j < n; j++)
                y[j] = 1.0;
            fine = dot_rounded_once(x, y, n, &out[0].re) &&
                   dot_rounded_once(x + n, y, n, &out[0].im);
            continue;
        }
        for (Py_ssize_t j = 0, at = 0; j < n; j++) {
            y[j] = self->first[at].re;
            y[n + j] = -self->first[at].im;
            at = at + k < n ? at + k : at + k - n;
        }
        fine = dot_rounded_once(x, y, terms, &out[k].re);
        /* im cos - re sin: the same numbers in another order */
        for (Py_ssize_t j = 0; j < n; j++) {
            const double cosine = y[j], sine = y[n + j];
            y[j] = sine;
            y[n + j] = cosine;
        }
        memcpy(minus_re + n, x + n, sizeof(double) * (size_t)n);
        fine = fine && dot_rounded_once(minus_re, y, terms, &out[k].im);
    }
    return fine;
}

static inline void butterfly_two(Complex *x, Py_ssize_t span, Complex b)
{
    const Complex a = x[0];
    x[0] = plus(a, b);
    x[span] = minus(a, b);
}

static inline void butterfly_four(Complex *x, Py_ssize_t span, Complex b, Complex c, Complex d)
{
    const Complex a = x[0];
    const Complex even_sum = plus(a, c), even_diff = minus(a, c);
    const Complex odd_sum = plus(b, d);
    const Complex odd_diff = times(minus(b, d), (Complex){0.0, -1.0});
    x[0] = plus(even_sum, odd_sum);
    x[span] = plus(even_diff, odd_diff);
    x[2 * span] = minus(even_sum, odd_sum);
    x[3 * span] = minus(even_diff, odd_diff);
}

/* The butterfly of an odd radix in its symmetric form. */
static void butterfly_odd(Complex *x, const Stage *stage, const Complex *t, Complex *room)
{
    const Py_ssize_t radix = stage->radix, span = stage->span, half = radix / 2;
    Complex *sum = room, *diff = room + half;
    for (Py_ssize_t j = 1; j <= half; j++) {
        sum[j - 1] = plus(t[j], t[radix - j]);
        diff[j - 1] = minus(t[j], t[radix - j]);
    }
    Sum all = first_term(sum[0]);
    for (Py_ssize_t j = 1; j < half; j++)
        next_term(&all, sum[j]);
    x[0] = plus(t[0], end_of(&all));
    for (Py_ssize_t q = 1; q <= half; q++) {
        Complex root = stage->root[q];
        Sum cosines = first_term(scaled(root.re, sum[0]));
        Sum sines = first_term(times((Complex){0.0, root.im}, diff[0]));
        for (Py_ssize_t j = 1, at = q; j < half; j++) {
            at = at + q < radix ? at + q : at + q - radix;
            root = stage->root[at];
            next_term(&cosines, scaled(root.re, sum[j]));
            next_term(&sines, times((Complex){0.0, root.im}, diff[j]));
        }
        const Complex even = plus(t[0], end_of(&cosines)), odd = end_of(&sines);
        x[q * span] = plus(even, odd);
        x[(radix - q) * span] = minus(even, odd);
    }
}

/* All butterflies of one stage. Python goes across the blocks while there are more blocks
 * than positions and then leaves out the products with the factor one at position 0. They
 * would only change signs of zeros. */
FOR_THIS_PROCESSOR
static void run_stage(const Stage *stage, Complex *x, Py_ssize_t n, Complex *room)
{
    const Py_ssize_t radix = stage->radix, span = stage->span, block = radix * span;
    const Py_ssize_t first = span <= n / block;
    const Complex *u = stage->twiddle;
    for (Py_ssize_t start = 0; start < n; start += block) {
        Complex *at = x + start;
        if (radix == 2) {
            if (first)
                butterfly_two(at, span, at[span]);
            for (Py_ssize_t k = first; k < span; k++)
                butterfly_two(at + k, span, times(u[k], at[span + k]));
        } else if (radix == 4) {
            if (first)
                butterfly_four(at, span, at[span], at[2 * span], at[3 * span]);
            for (Py_ssize_t k = first; k < span; k++)
                butterfly_four(at + k, span, times(u[k], at[span + k]),
                               times(u[span + k], at[2 * span + k]),
                               times(u[2 * span + k], at[3 * span + k]));
        } else
            for (Py_ssize_t k = 0; k < span; k++) {
                room[0] = at[k];
                for (Py_ssize_t r = 1; r < radix; r++) {
                    const Complex value = at[r * span + k];
                    room[r] = k < first ? value : times(u[(r - 1) * span + k], value);
                }
                butterfly_odd(at + k, stage, room, room + radix);
            }
    }
}

/* The sums of ``data``; ``out`` must be another array. 0 if there is no memory. */
static int perform(const Transform *self, const Complex *data, Complex *out, Complex *room)
{
    const Py_ssize_t n = self->length;
    if (self->kind == DIRECT)
        return direct(self, data, out, room);
    if (self->kind == MIXED) {
        for (Py_ssize_t j = 0; j < n; j++)
            out[j] = data[self->order[j]];
        for (Py_ssize_t s = 0; s < self->stages; s++)
            run_stage(self->stage + s, out, n, room);
        return 1;
    }
    /* CHIRP: one cyclic convolution of the length of the inner transform */
    const Py_ssize_t size = self->inner->length;
    Complex *padded = room, *spectrum = room + size, *rest = room + 2 * size;
    for (Py_ssize_t j = 0; j < size; j++)
        padded[j] = j < n ? times(data[j], self->first[j]) : (Complex){0.0, 0.0};
    if (!perform(self->inner, padded, spectrum, rest))
        return 0;
    for (Py_ssize_t j = 0; j < size; j++)
        spectrum[j] = times(spectrum[j], self->second[j]);
    if (!perform(self->inner, spectrum, padded, rest))
        return 0;
    /* The inverse transform is the forward one read backwards. */
    for (Py_ssize_t j = 0; j < n; j++)
        out[j] = times(self->first[j], padded[j == 0 ? 0 : size - j]);
    return 1;
}

/* Bins 0 to n / 2 of the transform of n real numbers */
static int forward(const Transform *self, const double *data, Complex *out, Complex *room)
{
    const Py_ssize_t n = self->length, inner = self->inner->length;
    Complex *packed = room, *spectrum = room + inner, *rest = room + 2 * inner;
    const int even = self->kind == REAL_EVEN;
    for (Py_ssize_t j = 0; j < inner; j++)
        packed[j] = even ? (Complex){data[2 * j], data[2 * j + 1]} : (Complex){data[j], 0.0};
    if (!perform(self->inner, packed, spectrum, rest))
        return 0;
    if (!even) {
        memcpy(out, spectrum, sizeof(Complex) * (size_t)(n / 2 + 1));
        out[0].im = 0.0;
        return 1;
    }
    for (Py_ssize_t k = 0; k < inner; k++) {
        const Complex a = spectrum[k], b = conjugate(spectrum[k == 0 ? 0 : inner - k]);
        out[k] = plus(scaled(0.5, plus(a, b)), times(self->first[k], minus(a, b)));
    }
    out[0] = (Complex){spectrum[0].re + spectrum[0].im, 0.0};
    out[inner] = (Complex){spectrum[0].re - spectrum[0].im, 0.0};
    return 1;
}

/* n times the real numbers whose bins 0 to n / 2 are given */
static int backward(const Transform *self, const Complex *spectrum, double *out, Complex *room)
{
    const Py_ssize_t n = self->length, inner = self->inner->length;
    Complex *packed = room, *found = room + inner, *rest = room + 2 * inner;
    if (self->kind == REAL_FULL) {
        for (Py_ssize_t k = 0; k < n; k++)
            packed[k] = k <= n / 2 ? conjugate(spectrum[k]) : spectrum[n - k];
        if (!perform(self->inner, packed, found, rest))
            return 0;
        for (Py_ssize_t j = 0; j < n; j++)
            out[j] = found[j].re;
        return 1;
    }
    for (Py_ssize_t k = 0; k < inner; k++) {
        const Complex a = conjugate(spectrum[k]), b = spectrum[inner - k];
        packed[k] = plus(plus(a, b), times(self->second[k], minus(a, b)));
    }
    if (!perform(self->inner, packed, found, rest))
        return 0;
    for (Py_ssize_t j = 0; j < inner; j++) {
        out[2 * j] = found[j].re;
        out[2 * j + 1] = -found[j].im;
    }
    return 1;
}

/* -- From and to Python ------------------------------------------------------------------------ */

/* Load complex numbers; floats, too, if ``floats``. 0 for everything else. */
static int load_complex(PyObject *object, Py_ssize_t size, int floats, Complex *into)
{
    if (length_of(object) != size)
        return 0;
    PyObject *const *items = items_of(object);
    for (Py_ssize_t k = 0; k < size; k++) {
        if (PyComplex_CheckExact(items[k])) {
            const Py_complex value = ((PyComplexObject *)items[k])->cval;
            into[k] = (Complex){value.real, value.imag};
        } else if (floats && PyFloat_CheckExact(items[k]))
            into[k] = (Complex){PyFloat_AS_DOUBLE(items[k]), 0.0};
        else
            return 0;
    }
    return 1;
}

/* A list or a tuple of complex numbers or of floats */
static PyObject *store(const double *from, Py_ssize_t size, int complex, int list)
{
    PyObject *made = list ? PyList_New(size) : PyTuple_New(size);
    for (Py_ssize_t k = 0; made != NULL && k < size; k++) {
        PyObject *value = complex ? PyComplex_FromDoubles(from[2 * k], from[2 * k + 1])
                                  : PyFloat_FromDouble(from[k]);
        if (value == NULL)
            Py_CLEAR(made);
        else if (list)
            PyList_SET_ITEM(made, k, value);
        else
            PyTuple_SET_ITEM(made, k, value);
    }
    return made;
}

/* Whether all numbers are finite and none needs the scaling by a power of two that Python
 * does for very large and very small ones (planning._shift) */
static int in_range(const double *data, Py_ssize_t count, Py_ssize_t n)
{
    double peak = 0.0;
    int exponent, digits = 0;
    for (Py_ssize_t k = 0; k < count; k++) {
        const double size = fabs(data[k]);
        if (!(size <= DBL_MAX))
            return 0;
        peak = size > peak ? size : peak;
    }
    for (Py_ssize_t rest = n; rest > 0; rest >>= 1)
        digits++;
    (void)frexp(peak, &exponent);
    return peak == 0.0 || (exponent + 2 * digits + 4 <= 1024 && exponent >= -900);
}

/* What a method does with its data: in and out are arrays of this many doubles. */
enum task { RUN, FORWARD, BACKWARD };

/* Load, transform and store. ``plan``: check the range, take floats for complex numbers,
 * divide by ``divisor`` unless it is 0, and return a tuple; ``inverse``: conjugate before and
 * after. None if the numbers have to go through the Python functions. */
static PyObject *complete(Transform *self, PyObject *values, enum task task, int plan,
                          double divisor, int inverse)
{
    const int real = self->kind == REAL_EVEN || self->kind == REAL_FULL;
    const Py_ssize_t n = self->length, bins = n / 2 + 1;
    const Py_ssize_t in = task == RUN ? 2 * n : task == FORWARD ? n : 2 * bins;
    const Py_ssize_t out = task == RUN ? 2 * n : task == FORWARD ? 2 * bins : n;
    if (real != (task != RUN)) {
        PyErr_SetString(PyExc_TypeError, "this transform is for other data");
        return NULL;
    }
    if (kernel_mode() == OFF)
        Py_RETURN_NONE;
    const Py_ssize_t doubles_of_room = 2 * self->room;
    double *data = doubles(in + out + doubles_of_room);
    if (data == NULL)
        return NULL;
    double *found = data + in;
    Complex *room = (Complex *)(found + out);
    PyObject *result = NULL;
    int fine = task == FORWARD ? load_vector(values, n, data, 0)
                               : load_complex(values, in / 2, plan, (Complex *)data);
    if (fine && (plan || self->kind == DIRECT))
        fine = in_range(data, in, n);
    if (fine && plan && task == BACKWARD)
        fine = data[1] == 0.0 && (n % 2 == 1 || data[in - 1] == 0.0);
    if (fine && self->kind == DIRECT) /* the sums need more distance to the largest number */
        for (Py_ssize_t k = 0; k < in; k++)
            fine &= moderate(data[k]);
    if (fine) {
        int enough = 1;
        if (inverse)
            for (Py_ssize_t k = 1; k < in; k += 2)
                data[k] = -data[k];
        UNLOCKED_IF(self->work > LONG_WORK,
                    enough = task == RUN ? perform(self, (Complex *)data, (Complex *)found, room)
                             : task == FORWARD ? forward(self, data, (Complex *)found, room)
                                               : backward(self, (Complex *)data, found, room));
        if (inverse)
            for (Py_ssize_t k = 1; k < out; k += 2)
                found[k] = -found[k];
        if (divisor != 0.0) {
            if (task == BACKWARD)
                for (Py_ssize_t k = 0; k < out; k++)
                    found[k] /= divisor;
            else
                for (Py_ssize_t k = 0; k < out / 2; k++)
                    ((Complex *)found)[k] = divided(((Complex *)found)[k], divisor);
        }
        if (!enough)
            PyErr_NoMemory();
        else if (task == BACKWARD)
            result = store(found, out, 0, !plan);
        else
            result = store(found, out / 2, 1, !plan);
        answered[TRANSFORM]++;
    } else {
        result = Py_NewRef(Py_None);
        passed_on[TRANSFORM]++;
    }
    PyMem_Free(data);
    return result;
}

static PyObject *run(Transform *self, PyObject *data)
{
    return complete(self, data, RUN, 0, 0.0, 0);
}

static PyObject *run_forward(Transform *self, PyObject *data)
{
    return complete(self, data, FORWARD, 0, 0.0, 0);
}

static PyObject *run_backward(Transform *self, PyObject *spectrum)
{
    return complete(self, spectrum, BACKWARD, 0, 0.0, 0);
}

/* The divisor of a plan: None or a positive float */
static int read_divisor(PyObject *object, double *divisor)
{
    *divisor = 0.0;
    if (object == Py_None)
        return 1;
    *divisor = PyFloat_AsDouble(object);
    if (*divisor == -1.0 && PyErr_Occurred())
        return 0;
    if (!(*divisor > 0.0 && *divisor <= DBL_MAX)) {
        PyErr_SetString(PyExc_ValueError, "the divisor must be positive");
        return 0;
    }
    return 1;
}

/* fft(values, divisor, inverse) */
static PyObject *run_fft(Transform *self, PyObject *args)
{
    PyObject *values, *given;
    double divisor;
    int inverse;
    if (!PyArg_ParseTuple(args, "OOp", &values, &given, &inverse) ||
        !read_divisor(given, &divisor))
        return NULL;
    return complete(self, values, RUN, 1, divisor, inverse);
}

/* rfft(values, divisor) and irfft(spectrum, divisor) */
static PyObject *run_real(Transform *self, PyObject *args, enum task task)
{
    PyObject *values, *given;
    double divisor;
    if (!PyArg_ParseTuple(args, "OO", &values, &given) || !read_divisor(given, &divisor))
        return NULL;
    return complete(self, values, task, 1, divisor, 0);
}

static PyObject *run_rfft(Transform *self, PyObject *args)
{
    return run_real(self, args, FORWARD);
}

static PyObject *run_irfft(Transform *self, PyObject *args)
{
    return run_real(self, args, BACKWARD);
}

/* -- The type ---------------------------------------------------------------------------------- */

/* A table of complex numbers; NULL with an exception if it is not one of this length */
static Complex *read_table(PyObject *object, Py_ssize_t size)
{
    Complex *table = (Complex *)doubles(2 * size);
    if (table != NULL && !load_complex(object, size, 0, table)) {
        PyErr_SetString(PyExc_ValueError, "a table has the wrong length or other numbers");
        PyMem_Free(table);
        return NULL;
    }
    return table;
}

/* The stages (radix, twiddles, roots) and the order of the elements */
static int read_stages(Transform *self, PyObject *stages, PyObject *order)
{
    const Py_ssize_t n = self->length, count = length_of(stages);
    Py_ssize_t span = 1, largest = 1;
    if (count < 0 || length_of(order) != n) {
        PyErr_SetString(PyExc_ValueError, "stages and an order of all elements are needed");
        return 0;
    }
    self->stage = PyMem_Calloc((size_t)count + 1, sizeof(Stage));
    self->order = PyMem_Malloc(sizeof(Py_ssize_t) * (size_t)(n + 1));
    if (self->stage == NULL || self->order == NULL) {
        PyErr_NoMemory();
        return 0;
    }
    for (Py_ssize_t s = 0; s < count; s++) {
        Stage *stage = self->stage + s;
        PyObject *twiddles, *roots;
        if (!PyTuple_Check(items_of(stages)[s]) ||
            !PyArg_ParseTuple(items_of(stages)[s], "nOO", &stage->radix, &twiddles, &roots)) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_TypeError, "a stage is a tuple");
            return 0;
        }
        if (stage->radix < 2 || (stage->radix > 2 && stage->radix != 4 && stage->radix % 2 == 0) ||
            stage->radix > n / span) {
            PyErr_SetString(PyExc_ValueError, "a radix does not fit");
            return 0;
        }
        stage->span = span;
        self->stages = s + 1;
        stage->twiddle = read_table(twiddles, (stage->radix - 1) * span);
        stage->root = read_table(roots, stage->radix % 2 == 1 ? stage->radix : 0);
        if (stage->twiddle == NULL || stage->root == NULL)
            return 0;
        span *= stage->radix;
        largest = stage->radix > largest ? stage->radix : largest;
        self->work += 10.0 * (double)n * (double)(stage->radix % 2 == 1 ? stage->radix : 2);
    }
    if (span != n) {
        PyErr_SetString(PyExc_ValueError, "the product of the radices is not the length");
        return 0;
    }
    for (Py_ssize_t j = 0; j < n; j++) {
        const Py_ssize_t place = PyLong_AsSsize_t(items_of(order)[j]);
        if (place < 0 || place >= n) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_ValueError, "an element of the order is not there");
            return 0;
        }
        self->order[j] = place;
    }
    self->room = 2 * largest;
    return 1;
}

static void free_transform(Transform *self)
{
    PyTypeObject *type = Py_TYPE(self);
    for (Py_ssize_t s = 0; self->stage != NULL && s < self->stages; s++) {
        PyMem_Free(self->stage[s].twiddle);
        PyMem_Free(self->stage[s].root);
    }
    PyMem_Free(self->stage);
    PyMem_Free(self->order);
    PyMem_Free(self->first);
    PyMem_Free(self->second);
    Py_XDECREF(self->inner);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

/* Transform(kind, length, first, second, stages, order, inner). What a kind does not need is
 * left out; everything else is checked, because the loops trust it. */
static PyObject *new_transform(PyTypeObject *type, PyObject *args, PyObject *names)
{
    static char *known[] = {"kind",   "length", "first", "second",
                            "stages", "order",  "inner", NULL};
    static const char *const kinds[] = {"direct", "mixed", "chirp", "real_even", "real_full"};
    const char *name;
    Py_ssize_t length;
    PyObject *empty = PyTuple_New(0), *first = empty, *second = empty, *stages = empty,
             *order = empty, *inner = Py_None;
    Transform *self = NULL;
    int kind = 0, fine = 0;
    if (empty == NULL || !PyArg_ParseTupleAndKeywords(args, names, "sn|OOOOO", known, &name,
                                                      &length, &first, &second, &stages,
                                                      &order, &inner))
        goto end;
    while (kind < 5 && strcmp(kinds[kind], name) != 0)
        kind++;
    if (kind == 5 || length < 1 || length > PY_SSIZE_T_MAX / 256) {
        PyErr_SetString(PyExc_ValueError, "no such transform");
        goto end;
    }
    self = (Transform *)type->tp_alloc(type, 0);
    if (self == NULL)
        goto end;
    self->kind = (enum kind)kind;
    self->length = length;
    if (kind >= CHIRP) {
        if (!Py_IS_TYPE(inner, type) || ((Transform *)inner)->kind > CHIRP) {
            PyErr_SetString(PyExc_TypeError, "a transform of complex numbers is needed inside");
            goto end;
        }
        self->inner = (Transform *)Py_NewRef(inner);
        const Py_ssize_t size = self->inner->length;
        if (kind == CHIRP   ? size < 2 * length - 1
            : kind == REAL_EVEN ? length != 2 * size
                                : length != size || length % 2 == 0) {
            PyErr_SetString(PyExc_ValueError, "the transform inside has the wrong length");
            goto end;
        }
        self->room = 2 * size + self->inner->room;
        self->work = 2.0 * self->inner->work;
    }
    const Py_ssize_t inside = self->inner == NULL ? 0 : self->inner->length;
    self->first = read_table(first, kind == DIRECT || kind == CHIRP ? length
                                    : kind == REAL_EVEN             ? inside
                                                                    : 0);
    if (self->first != NULL)
        self->second = read_table(second, kind == CHIRP || kind == REAL_EVEN ? inside : 0);
    fine = self->second != NULL && (kind != MIXED || read_stages(self, stages, order));
    if (kind == DIRECT) {
        self->room = 3 * length;
        self->work = 4.0 * (double)length * (double)length;
    }
end:
    Py_XDECREF(empty);
    if (!fine)
        Py_CLEAR(self);
    return (PyObject *)self;
}

/* A copy or a pickle has none; the Python object makes a new one when it needs it. */
static PyObject *reduce_transform(PyObject *self, PyObject *unused)
{
    (void)self;
    (void)unused;
    return Py_BuildValue("O()", Py_TYPE(Py_None));
}

static PyMethodDef transform_methods[] = {
    {"run", (PyCFunction)run, METH_O,
     "run(data)\n--\n\nReturn the sums of a list of complex numbers, or None."},
    {"forward", (PyCFunction)run_forward, METH_O,
     "forward(data)\n--\n\nReturn bins 0 to n / 2 of a list of floats, or None."},
    {"inverse_sum", (PyCFunction)run_backward, METH_O,
     "inverse_sum(spectrum)\n--\n\nReturn n times the real signal of a half spectrum, or None."},
    {"fft", (PyCFunction)run_fft, METH_VARARGS,
     "fft(values, divisor, inverse)\n--\n\nReturn the result of a plan, or None."},
    {"rfft", (PyCFunction)run_rfft, METH_VARARGS,
     "rfft(values, divisor)\n--\n\nReturn the result of a plan, or None."},
    {"irfft", (PyCFunction)run_irfft, METH_VARARGS,
     "irfft(spectrum, divisor)\n--\n\nReturn the result of a plan, or None."},
    {"__reduce__", reduce_transform, METH_NOARGS, NULL},
    {NULL},
};

static PyType_Slot transform_slots[] = {
    {Py_tp_new, new_transform},
    {Py_tp_dealloc, free_transform},
    {Py_tp_methods, transform_methods},
    {Py_tp_doc, "Transform(kind, length, first=(), second=(), stages=(), order=(), inner=None)"
                "\n--\n\nThe sums of a discrete Fourier transform of one length."},
    {0, NULL},
};

static PyType_Spec transform_spec = {
    .name = "uncertis.core._compiled.Transform",
    .basicsize = sizeof(Transform),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = transform_slots,
};

/* complex_operations(z, w, x): what this file takes for the operations of Python: z + w,
 * z - w, z * w, x * z, z / x and sum([z, w, -z]), for the test when the module is loaded */
static PyObject *complex_operations(PyObject *module, PyObject *args)
{
    Py_complex a, b;
    double x;
    (void)module;
    if (!PyArg_ParseTuple(args, "DDd", &a, &b, &x))
        return NULL;
    const Complex z = {a.real, a.imag}, w = {b.real, b.imag};
    Sum sum = first_term(z);
    next_term(&sum, w);
    next_term(&sum, (Complex){-z.re, -z.im});
    const Complex found[6] = {plus(z, w),   minus(z, w),   times(z, w),
                              scaled(x, z), divided(z, x), end_of(&sum)};
    return store(&found[0].re, 6, 1, 0);
}

/* fuse_products(flag): choose the way of ``times``; False if there is no choice */
static PyObject *fuse_products(PyObject *module, PyObject *flag)
{
    const int given = PyObject_IsTrue(flag);
    (void)module;
    if (given < 0)
        return NULL;
#if defined(__x86_64__) || defined(_M_X64)
    return PyBool_FromLong(given == fused);
#else
    fused = given;
    Py_RETURN_TRUE;
#endif
}

static PyMethodDef transform_functions[] = {
    {"fuse_products", fuse_products, METH_O,
     "fuse_products(flag)\n--\n\nFuse one product of a complex product with the sum, or not; "
     "return whether that is possible here."},
    {"complex_operations", complex_operations, METH_VARARGS,
     "complex_operations(z, w, x)\n--\n\nReturn z + w, z - w, z * w, x * z, z / x and "
     "sum([z, w, -z])."},
    {NULL},
};

int add_transforms(PyObject *module)
{
    PyObject *type = PyType_FromModuleAndSpec(module, &transform_spec, NULL);
    const int fine = type != NULL && PyModule_AddObjectRef(module, "Transform", type) == 0 &&
                     PyModule_AddFunctions(module, transform_functions) == 0;
    Py_XDECREF(type);
    return fine ? 0 : -1;
}
