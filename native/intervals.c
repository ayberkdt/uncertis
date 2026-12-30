/* Interval arithmetic with the bits of uncertis.numerics.verified.interval.
 *
 * Sums are exact or moved outwards by one double, as the sign of their rounding error
 * says. Products are always moved outwards. Every function follows the branches of the
 * Python method of the same name, also for infinite bounds and zeros. */
#include "kernels.h"
#include "exact.h"
#include "structmember.h"

typedef struct {
    double lo, hi;
} Pair;

/* Longer vectors are left to Python, so that no size overflows. */
#define MOST_NUMBERS (1 << 24)

/* The class Interval and the places of its two slots; NULL until it is known. */
static PyTypeObject *interval_type;
static Py_ssize_t lo_place, hi_place;

static inline double below(double x)
{
    return nextafter(x, -INFINITY);
}

static inline double above(double x)
{
    return nextafter(x, INFINITY);
}

/* A lower bound of a + b: the sum, or the double below it */
static inline double add_down(double a, double b)
{
    const double s = a + b;
    const double z = s - a;
    const double error = (a - (s - z)) + (b - z);
    if (error >= 0.0 && error < INFINITY)
        return s;
    if (a - a == 0.0 && b - b == 0.0)
        return below(s);
    return s == s ? s : -INFINITY;
}

static inline double add_up(double a, double b)
{
    return -add_down(-a, -b);
}

static inline Pair sum(Pair x, Pair y)
{
    return (Pair){add_down(x.lo, y.lo), add_up(x.hi, y.hi)};
}

static inline Pair difference(Pair x, Pair y)
{
    return (Pair){add_down(x.lo, -y.hi), add_up(x.hi, -y.lo)};
}

/* min and max keep their first argument unless the second is really smaller or larger */
static inline double smaller(double x, double y)
{
    return y < x ? y : x;
}

static inline double larger(double x, double y)
{
    return y > x ? y : x;
}

static Pair product_of_bounds(Pair x, Pair y)
{
    const double left[2] = {x.lo, x.hi}, right[2] = {y.lo, y.hi};
    double lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            if (left[i] == 0.0 || right[j] == 0.0) {
                lo = smaller(lo, 0.0);
                hi = larger(hi, 0.0);
            } else {
                const double p = left[i] * right[j];
                lo = smaller(lo, below(p));
                hi = larger(hi, above(p));
            }
        }
    return (Pair){lo, hi};
}

static inline Pair product(Pair x, Pair y)
{
    const double a = x.lo, b = x.hi, c = y.lo, d = y.hi;
    double lo, hi;
    if (a >= 0.0) {
        lo = c >= 0.0 ? a * c : b * c;
        hi = c < 0.0 && d <= 0.0 ? a * d : b * d;
    } else if (b <= 0.0) {
        lo = c < 0.0 && d <= 0.0 ? b * d : a * d;
        hi = c >= 0.0 ? b * c : a * c;
    } else if (c >= 0.0) {
        lo = a * d;
        hi = b * d;
    } else if (d <= 0.0) {
        lo = b * c;
        hi = a * c;
    } else {
        lo = smaller(a * d, b * c);
        hi = larger(a * c, b * d);
    }
    if (lo == 0.0 || hi == 0.0 || lo != lo || hi != hi)
        return product_of_bounds(x, y);
    return (Pair){below(lo), above(hi)};
}

/* 0 if the divisor contains zero */
static int quotient(Pair x, Pair y, Pair *value)
{
    double a = x.lo, b = x.hi, c = y.lo, d = y.hi;
    if (c <= 0.0 && d >= 0.0)
        return 0;
    if (d < 0.0) {
        const double p = a, q = c;
        a = -b;
        b = -p;
        c = -d;
        d = -q;
    }
    double lo = a == 0.0 ? 0.0 : below(a / (a > 0.0 ? d : c));
    double hi = b == 0.0 ? 0.0 : above(b / (b > 0.0 ? c : d));
    if (lo != lo)
        lo = a > 0.0 ? 0.0 : -INFINITY;
    if (hi != hi)
        hi = b < 0.0 ? 0.0 : INFINITY;
    *value = (Pair){lo, hi};
    return 1;
}

/* The smallest and the largest size of a number in the interval: max(0, lo, -hi) and
 * max(-lo, hi), with the first of equal numbers as in Python */
static inline Pair sizes(Pair x)
{
    return (Pair){larger(larger(0.0, x.lo), -x.hi), larger(-x.lo, x.hi)};
}

static inline Pair squared(Pair x)
{
    const Pair size = sizes(x);
    return (Pair){size.lo != 0.0 ? nextafter(size.lo * size.lo, 0.0) : 0.0,
                  size.hi != 0.0 ? above(size.hi * size.hi) : 0.0};
}

/* -- Objects ------------------------------------------------------------------------- */

static int read_interval(PyObject *object, Pair *value)
{
    if (Py_TYPE(object) != interval_type || interval_type == NULL)
        return 0;
    PyObject *lo = *(PyObject **)((char *)object + lo_place);
    PyObject *hi = *(PyObject **)((char *)object + hi_place);
    if (lo == NULL || hi == NULL || !PyFloat_CheckExact(lo) || !PyFloat_CheckExact(hi))
        return 0;
    *value = (Pair){PyFloat_AS_DOUBLE(lo), PyFloat_AS_DOUBLE(hi)};
    return 1;
}

int same_intervals(PyObject *a, PyObject *b)
{
    Pair x, y;
    if (!read_interval(a, &x) || !read_interval(b, &y))
        return -1;
    return memcmp(&x, &y, sizeof x) == 0;
}

/* An interval, or a float or a moderate integer as an interval of one point */
static int read_operand(PyObject *object, Pair *value)
{
    if (PyFloat_CheckExact(object)) {
        const double x = PyFloat_AS_DOUBLE(object);
        *value = (Pair){x, x};
        return x == x;
    }
    if (PyLong_CheckExact(object)) {
        int overflow;
        const long long whole = PyLong_AsLongLongAndOverflow(object, &overflow);
        if (overflow || whole > (1LL << 53) || whole < -(1LL << 53))
            return 0;
        *value = (Pair){(double)whole, (double)whole};
        return 1;
    }
    return read_interval(object, value);
}

static PyObject *new_interval(Pair value)
{
    PyObject *made = interval_type->tp_alloc(interval_type, 0);
    if (made == NULL)
        return NULL;
    PyObject *lo = PyFloat_FromDouble(value.lo), *hi = PyFloat_FromDouble(value.hi);
    if (lo == NULL || hi == NULL) {
        Py_XDECREF(lo);
        Py_XDECREF(hi);
        Py_DECREF(made);
        return NULL;
    }
    *(PyObject **)((char *)made + lo_place) = lo;
    *(PyObject **)((char *)made + hi_place) = hi;
    return made;
}

/* -- Kernels --------------------------------------------------------------------------- */

#define BINARY(name, statement)                                                        \
    static PyObject *name(PyObject *const *args, Py_ssize_t count, PyObject *names)    \
    {                                                                                  \
        Pair x, y, value;                                                              \
        if (count != 2 || names != NULL || !read_interval(args[0], &x) ||              \
            !read_operand(args[1], &y))                                                \
            return NULL;                                                               \
        statement;                                                                     \
        return new_interval(value);                                                    \
    }

BINARY(run_interval_add, value = sum(x, y))
BINARY(run_interval_sub, value = difference(x, y))
BINARY(run_interval_mul, value = product(x, y))
BINARY(run_interval_div, if (!quotient(x, y, &value)) return NULL)
/* The operand on the left is a number: number - interval, number / interval */
BINARY(run_interval_rsub, value = difference(y, x))
BINARY(run_interval_rdiv, if (!quotient(y, x, &value)) return NULL)

static PyObject *run_interval_square(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Pair x;
    if (count != 1 || names != NULL || !read_interval(args[0], &x))
        return NULL;
    return new_interval(squared(x));
}

static PyObject *run_interval_neg(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Pair x;
    if (count != 1 || names != NULL || !read_interval(args[0], &x))
        return NULL;
    return new_interval((Pair){-x.hi, -x.lo});
}

static PyObject *run_interval_abs(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Pair x;
    if (count != 1 || names != NULL || !read_interval(args[0], &x))
        return NULL;
    return new_interval(sizes(x));
}

/* The sum of the products from the first on. A left factor that is the float zero adds
 * nothing, even beside an infinite interval; ``skip`` marks these. */
static Pair add_products(const Pair *x, const char *skip, const Pair *y, Py_ssize_t step,
                         Py_ssize_t size)
{
    Pair total = {0.0, 0.0};
    for (Py_ssize_t k = 0; k < size; k++)
        if (!skip[k])
            total = sum(total, product(y[k * step], x[k]));
    return total;
}

static int read_left(PyObject *object, Py_ssize_t size, Pair *into, char *skip)
{
    if (length_of(object) != size)
        return 0;
    for (Py_ssize_t k = 0; k < size; k++) {
        PyObject *item = items_of(object)[k];
        if (!read_operand(item, into + k))
            return 0;
        skip[k] = PyFloat_CheckExact(item) && PyFloat_AS_DOUBLE(item) == 0.0;
    }
    return 1;
}

static int read_right(PyObject *object, Py_ssize_t size, Pair *into)
{
    if (length_of(object) != size)
        return 0;
    for (Py_ssize_t k = 0; k < size; k++)
        if (!read_interval(items_of(object)[k], into + k))
            return 0;
    return 1;
}

static PyObject *run_interval_dot(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = count == 2 && names == NULL ? length_of(args[0]) : -1;
    if (size < 1 || size > MOST_NUMBERS)
        return NULL;
    Pair *x = PyMem_Malloc((2 * sizeof(Pair) + 1) * (size_t)size);
    if (x == NULL)
        return PyErr_NoMemory();
    Pair *y = x + size;
    char *skip = (char *)(y + size);
    PyObject *result = NULL;
    if (read_left(args[0], size, x, skip) && read_right(args[1], size, y))
        result = new_interval(add_products(x, skip, y, 1, size));
    PyMem_Free(x);
    return result;
}

static PyObject *run_interval_product(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (count != 2 || names != NULL)
        return NULL;
    const Py_ssize_t rows = length_of(args[0]), inner = length_of(args[1]);
    if (rows < 1 || inner < 1 || rows > 4096 || inner > 4096)
        return NULL;
    const Py_ssize_t columns = length_of(items_of(args[1])[0]);
    if (columns < 1 || columns > 4096)
        return NULL;
    Pair *x = PyMem_Malloc(sizeof(Pair) * (size_t)(rows * inner + inner * columns) +
                           (size_t)(rows * inner));
    if (x == NULL)
        return PyErr_NoMemory();
    Pair *y = x + rows * inner;
    char *skip = (char *)(y + inner * columns);
    int fine = 1;
    for (Py_ssize_t i = 0; fine && i < rows; i++)
        fine = read_left(items_of(args[0])[i], inner, x + i * inner, skip + i * inner);
    for (Py_ssize_t k = 0; fine && k < inner; k++)
        fine = read_right(items_of(args[1])[k], columns, y + k * columns);
    PyObject *result = fine ? PyTuple_New(rows) : NULL;
    for (Py_ssize_t i = 0; result != NULL && i < rows; i++) {
        PyObject *line = PyTuple_New(columns);
        if (line != NULL)
            PyTuple_SET_ITEM(result, i, line);
        for (Py_ssize_t j = 0; line != NULL && j < columns; j++) {
            PyObject *value =
                new_interval(add_products(x + i * inner, skip + i * inner, y + j, columns, inner));
            if (value == NULL)
                line = NULL;
            else
                PyTuple_SET_ITEM(line, j, value);
        }
        if (line == NULL)
            Py_CLEAR(result);
    }
    PyMem_Free(x);
    return result;
}

const KernelEntry interval_kernels[] = {
    {"interval_add", run_interval_add},
    {"interval_sub", run_interval_sub},
    {"interval_mul", run_interval_mul},
    {"interval_div", run_interval_div},
    {"interval_rsub", run_interval_rsub},
    {"interval_rdiv", run_interval_rdiv},
    {"interval_neg", run_interval_neg},
    {"interval_square", run_interval_square},
    {"interval_abs", run_interval_abs},
    {"interval_dot", run_interval_dot},
    {"interval_product", run_interval_product},
    {NULL, NULL},
};

/* -- Programs on boxes -------------------------------------------------------------------- */

enum { BOX_ADD, BOX_SUBTRACT, BOX_MULTIPLY, BOX_DIVIDE, BOX_NEGATE, BOX_SQUARE, BOX_ABS, BOX_CALLED };
static const char *const box_operations[] = {"add", "sub", "mul", "div",
                                             "neg", "sqr", "abs", "called"};

typedef struct {
    int code, out, first, second, third;
} BoxStep;

typedef struct {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    Py_ssize_t places, steps, inputs, outputs;
    Pair *constant;
    BoxStep *step;
    int *input, *output;
    PyObject *called, *reference;
} Boxes;

/* A tuple of two floats, neither of them nan */
static int read_pair(PyObject *object, Pair *value)
{
    if (!PyTuple_CheckExact(object) || PyTuple_GET_SIZE(object) != 2)
        return 0;
    PyObject *lo = PyTuple_GET_ITEM(object, 0), *hi = PyTuple_GET_ITEM(object, 1);
    if (!PyFloat_CheckExact(lo) || !PyFloat_CheckExact(hi))
        return 0;
    *value = (Pair){PyFloat_AS_DOUBLE(lo), PyFloat_AS_DOUBLE(hi)};
    return value->lo == value->lo && value->hi == value->hi;
}

static PyObject *new_pair(Pair value)
{
    PyObject *made = PyTuple_New(2);
    PyObject *lo = PyFloat_FromDouble(value.lo), *hi = PyFloat_FromDouble(value.hi);
    if (made == NULL || lo == NULL || hi == NULL) {
        Py_XDECREF(made);
        Py_XDECREF(lo);
        Py_XDECREF(hi);
        return NULL;
    }
    PyTuple_SET_ITEM(made, 0, lo);
    PyTuple_SET_ITEM(made, 1, hi);
    return made;
}

/* Apply a Python function of one or two intervals. 0 if it fails, also with an exception that
 * has to go on. */
static int call_rule(PyObject *rule, Pair x, const Pair *y, Pair *value)
{
    PyObject *given[2] = {new_interval(x), y != NULL ? new_interval(*y) : NULL};
    PyObject *found = NULL;
    if (given[0] != NULL && (y == NULL || given[1] != NULL))
        found = PyObject_Vectorcall(rule, given, y != NULL ? 2 : 1, NULL);
    const int fine = found != NULL && read_interval(found, value);
    taken_back();
    Py_XDECREF(given[0]);
    Py_XDECREF(given[1]);
    Py_XDECREF(found);
    return fine;
}

static PyObject *results_in(Boxes *self, PyObject *box)
{
    if (length_of(box) != self->inputs || kernel_mode() == OFF)
        Py_RETURN_NONE;
    Pair few[128];
    Pair *v = self->places <= 128 ? few : PyMem_Malloc(sizeof(Pair) * (size_t)self->places);
    if (v == NULL)
        return PyErr_NoMemory();
    memcpy(v, self->constant, sizeof(Pair) * (size_t)self->places);
    int fine = 1;
    for (Py_ssize_t k = 0; fine && k < self->inputs; k++) {
        Pair given;
        fine = read_pair(items_of(box)[k], &given);
        if (fine && self->input[k] >= 0)
            v[self->input[k]] = given;
    }
    const BoxStep *step = self->step, *end = step + self->steps;
    for (; fine && step < end; step++) {
        const Pair x = v[step->first], y = v[step->second];
        Pair *out = v + step->out;
        switch (step->code) {
        case BOX_ADD: *out = sum(x, y); break;
        case BOX_SUBTRACT: *out = difference(x, y); break;
        case BOX_MULTIPLY: *out = product(x, y); break;
        case BOX_DIVIDE: fine = quotient(x, y, out); break;
        case BOX_NEGATE: *out = (Pair){-x.hi, -x.lo}; break;
        case BOX_SQUARE: *out = squared(x); break;
        case BOX_ABS: *out = sizes(x); break;
        default:
            fine = call_rule(PyTuple_GET_ITEM(self->called, step->third), x,
                             step->second != step->out ? &y : NULL, out);
        }
    }
    PyObject *result = NULL;
    if (fine)
        result = PyList_New(self->outputs);
    else if (PyErr_Occurred() == NULL)
        result = Py_NewRef(Py_None);
    for (Py_ssize_t k = 0; fine && result != NULL && k < self->outputs; k++) {
        PyObject *value = new_pair(v[self->output[k]]);
        if (value == NULL)
            Py_CLEAR(result);
        else
            PyList_SET_ITEM(result, k, value);
    }
    if (v != few)
        PyMem_Free(v);
    if (fine)
        COUNT_UP(answered[BOXES], 1);
    else
        COUNT_UP(passed_on[BOXES], 1);
    if (fine && result != NULL && kernel_mode() == CHECK &&
        !confirmed("boxes", self->reference, &box, 1, NULL, result))
        Py_CLEAR(result);
    return result;
}

static PyObject *run_boxes(Boxes *self, PyObject *const *args, size_t flags, PyObject *names)
{
    if (PyVectorcall_NARGS(flags) != 1 || (names != NULL && PyTuple_GET_SIZE(names) > 0)) {
        PyErr_SetString(PyExc_TypeError, "a program takes one box");
        return NULL;
    }
    PyObject *box = own_copy(args[0], 1), *result = box == NULL ? NULL : results_in(self, box);
    Py_XDECREF(box);
    return result;
}

static int visit_boxes(Boxes *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(self->called);
    Py_VISIT(self->reference);
    return 0;
}

static int clear_boxes(Boxes *self)
{
    Py_CLEAR(self->called);
    Py_CLEAR(self->reference);
    return 0;
}

static void free_boxes(Boxes *self)
{
    PyTypeObject *type = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    PyMem_Free(self->constant);
    PyMem_Free(self->step);
    PyMem_Free(self->input);
    PyMem_Free(self->output);
    clear_boxes(self);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

/* Integers from ``lowest`` to below ``limit`` out of a tuple; NULL with an exception */
static int *read_indices(PyObject *tuple, long lowest, Py_ssize_t limit, Py_ssize_t *count)
{
    *count = PyTuple_GET_SIZE(tuple);
    int *found = PyMem_Malloc(sizeof(int) * (size_t)(*count + 1));
    if (found == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    for (Py_ssize_t k = 0; k < *count; k++) {
        const long value = PyLong_AsLong(PyTuple_GET_ITEM(tuple, k));
        if (!PyErr_Occurred() && (value < lowest || value >= limit))
            PyErr_SetString(PyExc_ValueError, "a place is not there");
        if (PyErr_Occurred()) {
            PyMem_Free(found);
            return NULL;
        }
        found[k] = (int)value;
    }
    return found;
}

static PyObject *new_boxes(PyTypeObject *type, PyObject *args, PyObject *names)
{
    PyObject *constants, *steps, *inputs, *outputs, *called, *reference;
    static char *known[] = {"constants", "steps",     "inputs", "outputs",
                            "called",    "reference", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, names, "O!O!O!O!O!O", known, &PyTuple_Type,
                                     &constants, &PyTuple_Type, &steps, &PyTuple_Type, &inputs,
                                     &PyTuple_Type, &outputs, &PyTuple_Type, &called,
                                     &reference))
        return NULL;
    Boxes *self = (Boxes *)type->tp_alloc(type, 0);
    if (self == NULL)
        return NULL;
    self->vectorcall = (vectorcallfunc)run_boxes;
    self->called = Py_NewRef(called);
    self->reference = Py_NewRef(reference);
    self->places = PyTuple_GET_SIZE(constants);
    self->steps = PyTuple_GET_SIZE(steps);
    self->constant = PyMem_Malloc(sizeof(Pair) * (size_t)(self->places + 1));
    self->step = PyMem_Malloc(sizeof(BoxStep) * (size_t)(self->steps + 1));
    int fine = self->constant != NULL && self->step != NULL;
    if (!fine)
        PyErr_NoMemory();
    for (Py_ssize_t k = 0; fine && k < self->places; k++)
        if (!read_pair(PyTuple_GET_ITEM(constants, k), self->constant + k)) {
            PyErr_SetString(PyExc_TypeError, "a constant must be a pair of floats");
            fine = 0;
        }
    for (Py_ssize_t k = 0; fine && k < self->steps; k++) {
        BoxStep *s = self->step + k;
        PyObject *item = PyTuple_GET_ITEM(steps, k);
        fine = PyTuple_Check(item) && PyArg_ParseTuple(item, "iiiii", &s->code, &s->out,
                                                       &s->first, &s->second, &s->third);
        if (fine && (s->code < 0 || s->code > BOX_CALLED || s->out < 0 || s->first < 0 ||
                     s->second < 0 || s->third < 0 || s->out >= self->places ||
                     s->first >= self->places || s->second >= self->places ||
                     (s->code == BOX_CALLED && s->third >= PyTuple_GET_SIZE(called)))) {
            PyErr_SetString(PyExc_ValueError, "a step names a place that is not there");
            fine = 0;
        }
        if (!fine && !PyErr_Occurred())
            PyErr_SetString(PyExc_TypeError, "a step must be a tuple of five integers");
    }
    if (fine) {
        self->input = read_indices(inputs, -1, self->places, &self->inputs);
        self->output = self->input == NULL
                           ? NULL
                           : read_indices(outputs, 0, self->places, &self->outputs);
        fine = self->output != NULL;
    }
    if (!fine)
        Py_CLEAR(self);
    return (PyObject *)self;
}

static PyMemberDef boxes_members[] = {
    {"__vectorcalloffset__", T_PYSSIZET, offsetof(Boxes, vectorcall), READONLY, NULL},
    {NULL},
};

static PyType_Slot boxes_slots[] = {
    {Py_tp_new, new_boxes},
    {Py_tp_dealloc, free_boxes},
    {Py_tp_traverse, visit_boxes},
    {Py_tp_clear, clear_boxes},
    {Py_tp_call, PyVectorcall_Call},
    {Py_tp_members, boxes_members},
    {Py_tp_doc, "Boxes(constants, steps, inputs, outputs, called, reference)\n--\n\n"
                "A list of operations on intervals. A call with a list of pairs returns a\n"
                "list of pairs, or None if the Python path has to decide."},
    {0, NULL},
};

static PyType_Spec boxes_spec = {
    .name = "uncertis.core._compiled.Boxes",
    .basicsize = sizeof(Boxes),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC |
             Py_TPFLAGS_IMMUTABLETYPE,
    .slots = boxes_slots,
};

/* use_intervals(cls): learn the class. False if its two slots cannot be read. */
static PyObject *use_intervals(PyObject *module, PyObject *type)
{
    Py_ssize_t places[2] = {-1, -1};
    const char *const slots[2] = {"lo", "hi"};
    (void)module;
    if (!PyType_Check(type)) {
        PyErr_SetString(PyExc_TypeError, "a class is needed");
        return NULL;
    }
    for (int j = 0; j < 2; j++) {
        PyObject *slot = PyObject_GetAttrString(type, slots[j]);
        if (slot == NULL)
            return NULL;
        if (Py_IS_TYPE(slot, &PyMemberDescr_Type)) {
            const PyMemberDef *member = ((PyMemberDescrObject *)slot)->d_member;
            if (member->type == T_OBJECT_EX)
                places[j] = member->offset;
        }
        Py_DECREF(slot);
    }
    if (places[0] < 0 || places[1] < 0)
        Py_RETURN_FALSE;
    lo_place = places[0];
    hi_place = places[1];
    interval_type = (PyTypeObject *)Py_NewRef(type);
    Py_RETURN_TRUE;
}

static PyMethodDef interval_functions[] = {
    {"use_intervals", use_intervals, METH_O,
     "use_intervals(cls)\n--\n\nLearn the class of intervals; return whether it fits."},
    {NULL},
};

int add_intervals(PyObject *module)
{
    PyObject *boxes = PyType_FromModuleAndSpec(module, &boxes_spec, NULL);
    PyObject *codes = PyDict_New();
    int fine = boxes != NULL && codes != NULL;
    for (int k = 0; fine && k <= BOX_CALLED; k++) {
        PyObject *code = PyLong_FromLong(k);
        fine = code != NULL && PyDict_SetItemString(codes, box_operations[k], code) == 0;
        Py_XDECREF(code);
    }
    fine = fine && PyModule_AddObjectRef(module, "Boxes", boxes) == 0 &&
           PyModule_AddObjectRef(module, "BOX_OPERATIONS", codes) == 0 &&
           PyModule_AddFunctions(module, interval_functions) == 0;
    Py_XDECREF(codes);
    Py_XDECREF(boxes);
    return fine ? 0 : -1;
}
