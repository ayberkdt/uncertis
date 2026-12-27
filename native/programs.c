/* Recorded programs and their Taylor coefficients on plain numbers.
 *
 * The Python side translates a recording into lists of operations on numbered places.
 * ``Program`` performs them once, ``Series`` order by order. Both return None as soon as
 * something happens that Python treats specially: a division by zero, a function outside
 * its domain, an infinite result of a function. The caller then takes the Python path,
 * which finds the right value or the right error. Sums, differences and products need no
 * test, because infinities and missing numbers behave the same in C. */
#include "exact.h"
#include "kernels.h"
#include "structmember.h"

/* -- Functions of one number --------------------------------------------------------- */

typedef double (*Function)(double);

static const struct {
    const char *name;
    Function call;
} functions[] = {
    {"sqrt", sqrt},   {"exp", exp},     {"expm1", expm1}, {"log", log},   {"log1p", log1p},
    {"log2", log2},   {"log10", log10}, {"sin", sin},     {"cos", cos},   {"tan", tan},
    {"asin", asin},   {"acos", acos},   {"atan", atan},   {"sinh", sinh}, {"cosh", cosh},
    {"tanh", tanh},   {"erf", erf},     {"erfc", erfc},
};
#define FUNCTIONS ((int)(sizeof functions / sizeof functions[0]))

enum operation {
    ADD, SUBTRACT, MULTIPLY, DIVIDE, NEGATE, SQUARE, SIZE, SIGN, POWER, ANGLE, FUNCTION,
    CALLED, COPY, /* values and orders */
    CHANGE, LOGARITHM, EXPONENTIAL, ROOT, COMPOSED, /* orders above zero only */
};

static const struct {
    const char *name;
    enum operation code;
} operations[] = {
    {"add", ADD},           {"sub", SUBTRACT},     {"mul", MULTIPLY},
    {"div", DIVIDE},        {"neg", NEGATE},       {"sqr", SQUARE},
    {"abs", SIZE},          {"sign", SIGN},        {"pow", POWER},
    {"atan2", ANGLE},       {"function", FUNCTION}, {"called", CALLED},
    {"copy", COPY},         {"change", CHANGE},    {"log", LOGARITHM},
    {"exp", EXPONENTIAL},   {"sqrt", ROOT},        {"composed", COMPOSED},
};

/* One operation: out = code(first, second), with a number or an index beside it. */
typedef struct {
    int code, out, first, second, third, fourth;
    int fixed; /* bit 0: the first operand does not depend on time, bit 1: the second */
    double number;
} Step;

static int is_finite(double value)
{
    return value - value == 0.0;
}

/* base ** exponent as float.__pow__ forms it; 0 for all special cases */
static int power(double base, double exponent, double *value)
{
    if (exponent == 0.0) {
        *value = 1.0;
        return 1;
    }
    if (!is_finite(base) || !is_finite(exponent) || base == 0.0)
        return 0;
    int negative = 0;
    if (base < 0.0) {
        if (exponent != floor(exponent))
            return 0;
        negative = fmod(fabs(exponent), 2.0) == 1.0;
        base = -base;
    }
    double found = 1.0;
    if (base != 1.0) {
        found = pow(base, exponent);
        /* Underflow and overflow set errno, which Python looks at. */
        if (!(found >= DBL_MIN && found <= DBL_MAX))
            return 0;
    }
    *value = negative ? -found : found;
    return 1;
}

/* Call a Python function of one float. 0 if it fails or returns something else. */
static int call_python(PyObject *function, double argument, double *value)
{
    PyObject *given = PyFloat_FromDouble(argument);
    PyObject *found = given == NULL ? NULL : PyObject_CallOneArg(function, given);
    const int fine = found != NULL && PyFloat_CheckExact(found);
    if (fine)
        *value = PyFloat_AS_DOUBLE(found);
    else
        PyErr_Clear();
    Py_XDECREF(given);
    Py_XDECREF(found);
    return fine;
}

/* The result of one operation on numbers; 0 if Python has to look at it. */
static int perform(const Step *step, double a, double b, PyObject *called, double *value)
{
    switch (step->code) {
    case ADD: *value = a + b; return 1;
    case SUBTRACT: *value = a - b; return 1;
    case MULTIPLY: *value = a * b; return 1;
    case DIVIDE:
        if (b == 0.0)
            return 0;
        *value = a / b;
        return 1;
    case NEGATE: *value = -a; return 1;
    case SQUARE: *value = a * a; return 1;
    case SIZE: *value = fabs(a); return 1;
    case SIGN: *value = (double)((a > 0.0) - (a < 0.0)); return 1;
    case POWER: return power(a, step->number, value);
    case ANGLE:
        *value = atan2(a, b);
        return is_finite(a) && is_finite(b);
    case FUNCTION:
        *value = functions[step->third].call(a);
        return is_finite(a) && is_finite(*value);
    case CALLED: return call_python(PyTuple_GET_ITEM(called, step->third), a, value);
    case COPY: *value = a; return 1;
    default: return 0;
    }
}

/* -- Reading the lists of Python ------------------------------------------------------ */

/* Steps from a sequence of (code, out, first, second, third, fourth, fixed, number). */
static Step *read_steps(PyObject *list, Py_ssize_t places, Py_ssize_t callables,
                        Py_ssize_t *count)
{
    PyObject *fast = PySequence_Fast(list, "the steps must be a sequence");
    if (fast == NULL)
        return NULL;
    *count = PySequence_Fast_GET_SIZE(fast);
    Step *steps = PyMem_Malloc(sizeof(Step) * (size_t)(*count + 1));
    if (steps == NULL)
        PyErr_NoMemory();
    for (Py_ssize_t k = 0; steps != NULL && k < *count; k++) {
        Step *s = steps + k;
        PyObject *item = PySequence_Fast_GET_ITEM(fast, k);
        if (!PyTuple_Check(item) ||
            !PyArg_ParseTuple(item, "iiiiiiid", &s->code, &s->out, &s->first, &s->second,
                              &s->third, &s->fourth, &s->fixed, &s->number)) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_TypeError, "a step must be a tuple");
        } else {
            int fine = s->code >= ADD && s->code <= COMPOSED;
            const int used[5] = {s->out, s->first, s->second, s->third, s->fourth};
            for (int j = 0; j < 5; j++)
                fine = fine && used[j] >= 0;
            fine = fine && s->out < places && s->first < places && s->second < places;
            if (s->code == FUNCTION)
                fine = fine && s->third < FUNCTIONS;
            else if (s->code == CALLED)
                fine = fine && s->third < callables;
            else
                fine = fine && s->third < places;
            fine = fine && s->fourth < places;
            if (!fine)
                PyErr_SetString(PyExc_ValueError, "a step names a place that is not there");
        }
        if (PyErr_Occurred()) {
            PyMem_Free(steps);
            steps = NULL;
        }
    }
    Py_DECREF(fast);
    return steps;
}

/* Integers from ``lowest``, which is 0 or -1 for "none", to below ``limit`` */
static int *read_places(PyObject *list, int lowest, Py_ssize_t limit, Py_ssize_t *count)
{
    PyObject *fast = PySequence_Fast(list, "the places must be a sequence");
    if (fast == NULL)
        return NULL;
    *count = PySequence_Fast_GET_SIZE(fast);
    int *found = PyMem_Malloc(sizeof(int) * (size_t)(*count + 1));
    if (found == NULL)
        PyErr_NoMemory();
    for (Py_ssize_t k = 0; found != NULL && k < *count; k++) {
        const long value = PyLong_AsLong(PySequence_Fast_GET_ITEM(fast, k));
        if (!PyErr_Occurred() && (value < lowest || value >= limit))
            PyErr_SetString(PyExc_ValueError, "a place is not there");
        if (PyErr_Occurred()) {
            PyMem_Free(found);
            found = NULL;
        } else
            found[k] = (int)value;
    }
    Py_DECREF(fast);
    return found;
}

/* The numbers at the places before the program runs; constants, zeros elsewhere */
static double *read_numbers(PyObject *list, Py_ssize_t *count)
{
    PyObject *fast = PySequence_Fast(list, "the numbers must be a sequence");
    if (fast == NULL)
        return NULL;
    *count = PySequence_Fast_GET_SIZE(fast);
    double *found = doubles(*count);
    for (Py_ssize_t k = 0; found != NULL && k < *count; k++) {
        found[k] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fast, k));
        if (PyErr_Occurred()) {
            PyMem_Free(found);
            found = NULL;
        }
    }
    Py_DECREF(fast);
    return found;
}

/* -- Program: one evaluation ------------------------------------------------------------ */

typedef struct {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    Py_ssize_t places, steps, inputs, outputs;
    double *numbers;
    Step *step;
    int *input, *output; /* -1: an input that is not used, a result that is constant */
    PyObject *constants, *called, *reference;
} Program;

unsigned long long answered[LOOPS], passed_on[LOOPS];

static PyObject *run_program(Program *self, PyObject *const *args, size_t flags, PyObject *names)
{
    if (PyVectorcall_NARGS(flags) != 1 || (names != NULL && PyTuple_GET_SIZE(names) > 0)) {
        PyErr_SetString(PyExc_TypeError, "a program takes one point");
        return NULL;
    }
    double few[256];
    if (length_of(args[0]) != self->inputs || kernel_mode() == OFF)
        Py_RETURN_NONE;
    double *v = self->places <= 256 ? few : doubles(self->places);
    if (v == NULL)
        return NULL;
    memcpy(v, self->numbers, sizeof(double) * (size_t)self->places);
    PyObject *const *point = items_of(args[0]);
    int fine = 1;
    for (Py_ssize_t k = 0; fine && k < self->inputs; k++) {
        fine = PyFloat_CheckExact(point[k]);
        if (fine && self->input[k] >= 0)
            v[self->input[k]] = PyFloat_AS_DOUBLE(point[k]);
    }
    const Step *step = self->step, *end = step + self->steps;
    for (; fine && step < end; step++)
        fine = perform(step, v[step->first], v[step->second], self->called, v + step->out);
    PyObject *result = NULL;
    if (fine)
        result = PyTuple_New(self->outputs);
    else
        result = Py_NewRef(Py_None);
    for (Py_ssize_t k = 0; fine && result != NULL && k < self->outputs; k++) {
        const int place = self->output[k];
        PyObject *value = place >= 0 ? PyFloat_FromDouble(v[place])
                                     : Py_NewRef(PyTuple_GET_ITEM(self->constants, k));
        if (value == NULL)
            Py_CLEAR(result);
        else
            PyTuple_SET_ITEM(result, k, value);
    }
    if (v != few)
        PyMem_Free(v);
    if (fine && result != NULL && kernel_mode() == CHECK &&
        !confirmed("program", self->reference, args, 1, NULL, result))
        Py_CLEAR(result);
    if (fine)
        answered[PROGRAM]++;
    else
        passed_on[PROGRAM]++;
    return result;
}

static int visit_program(Program *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(self->constants);
    Py_VISIT(self->called);
    Py_VISIT(self->reference);
    return 0;
}

static int clear_program(Program *self)
{
    Py_CLEAR(self->constants);
    Py_CLEAR(self->called);
    Py_CLEAR(self->reference);
    return 0;
}

static void free_program(Program *self)
{
    PyTypeObject *type = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    PyMem_Free(self->numbers);
    PyMem_Free(self->step);
    PyMem_Free(self->input);
    PyMem_Free(self->output);
    clear_program(self);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

static PyObject *new_program(PyTypeObject *type, PyObject *args, PyObject *names)
{
    PyObject *numbers, *steps, *inputs, *outputs, *constants, *called, *reference;
    static char *known[] = {"numbers",   "steps",  "inputs",    "outputs",
                            "constants", "called", "reference", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, names, "OOOOO!O!O", known, &numbers, &steps,
                                     &inputs, &outputs, &PyTuple_Type, &constants,
                                     &PyTuple_Type, &called, &reference))
        return NULL;
    Program *self = (Program *)type->tp_alloc(type, 0);
    if (self == NULL)
        return NULL;
    self->vectorcall = (vectorcallfunc)run_program;
    self->constants = Py_NewRef(constants);
    self->called = Py_NewRef(called);
    self->reference = Py_NewRef(reference);
    self->numbers = read_numbers(numbers, &self->places);
    if (self->numbers != NULL)
        self->step = read_steps(steps, self->places, PyTuple_GET_SIZE(called), &self->steps);
    if (self->step != NULL)
        self->input = read_places(inputs, -1, self->places, &self->inputs);
    if (self->input != NULL)
        self->output = read_places(outputs, -1, self->places, &self->outputs);
    if (self->output != NULL && PyTuple_GET_SIZE(constants) != self->outputs) {
        PyErr_SetString(PyExc_ValueError, "every result needs an entry in the constants");
        PyMem_Free(self->output);
        self->output = NULL;
    }
    if (self->output == NULL)
        Py_CLEAR(self);
    return (PyObject *)self;
}

static PyMemberDef program_members[] = {
    {"__vectorcalloffset__", T_PYSSIZET, offsetof(Program, vectorcall), READONLY, NULL},
    {NULL},
};

static PyType_Slot program_slots[] = {
    {Py_tp_new, new_program},
    {Py_tp_dealloc, free_program},
    {Py_tp_traverse, visit_program},
    {Py_tp_clear, clear_program},
    {Py_tp_call, PyVectorcall_Call},
    {Py_tp_members, program_members},
    {Py_tp_doc, "Program(numbers, steps, inputs, outputs, constants, called, "
                "reference)\n--\n\n"
                "A list of operations on floats. A call with a point returns a tuple of\n"
                "floats, or None if the Python path has to decide."},
    {0, NULL},
};

static PyType_Spec program_spec = {
    .name = "uncertis.core._compiled.Program",
    .basicsize = sizeof(Program),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC |
             Py_TPFLAGS_IMMUTABLETYPE,
    .slots = program_slots,
};

/* -- Series: Taylor coefficients of a solution ------------------------------------------- */

/* sum(map(mul, u, reversed(v))) for n terms, where ``v`` points at the last one. The
 * built-in sum starts with the integer 0 and keeps the errors from Python 3.12 on. */
static double sum_against(const double *u, const double *v, Py_ssize_t n)
{
    if (n < 1)
        return 0.0;
    double total = 0.0 + u[0] * v[0];
#if PY_VERSION_HEX >= 0x030C0000
    double rest = 0.0;
    for (Py_ssize_t k = 1; k < n; k++) {
        const double p = u[k] * v[-k];
        double error;
        TWO_SUM(total, p, error);
        rest += error;
    }
    if (rest != 0.0 && is_finite(rest))
        total += rest;
#else
    for (Py_ssize_t k = 1; k < n; k++)
        total += u[k] * v[-k];
#endif
    return total;
}

typedef struct {
    PyObject_HEAD
    Py_ssize_t places, starts, steps, inputs, states;
    double *numbers;
    Step *start, *step;
    int *input, *state, *slope;
    char *moving; /* places with coefficients above order zero */
    PyObject *called, *reference;
} Series;

/* The coefficient k >= 1 of one operation. s holds the coefficients of all places, with
 * ``wide`` numbers for each. A place of a change holds k u_k at k - 1. */
static int extend(const Step *step, double *s, Py_ssize_t wide, Py_ssize_t k,
                  const char *moving)
{
    double *w = s + step->out * wide;
    const double *u = s + step->first * wide, *v = s + step->second * wide;
    const double *x = s + step->third * wide, *y = s + step->fourth * wide;
    const double order = (double)k;
    switch (step->code) {
    case COPY: w[k] = u[k]; return 1;
    case ADD:
        w[k] = step->fixed == 1 ? v[k] : step->fixed == 2 ? u[k] : u[k] + v[k];
        return 1;
    case SUBTRACT:
        w[k] = step->fixed == 1 ? -v[k] : step->fixed == 2 ? u[k] : u[k] - v[k];
        return 1;
    case MULTIPLY:
        w[k] = step->fixed == 1   ? u[0] * v[k]
               : step->fixed == 2 ? u[k] * v[0]
                                  : sum_against(u, v + k, k + 1);
        return 1;
    case DIVIDE:
        if (step->fixed == 2)
            w[k] = u[k] / v[0];
        else if (step->fixed == 1)
            w[k] = -(sum_against(v + 1, w + k - 1, k) / v[0]);
        else
            w[k] = (u[k] - sum_against(v + 1, w + k - 1, k)) / v[0];
        return v[0] != 0.0;
    case NEGATE: w[k] = -u[k]; return 1;
    case SQUARE:
        if (k == 1)
            w[1] = 2.0 * (u[0] * u[1]);
        else {
            const double middle = k % 2 ? 0.0 : u[k / 2] * u[k / 2];
            w[k] = 2.0 * sum_against(u, u + k, (k + 1) / 2) + middle;
        }
        return 1;
    case SIZE:
        w[k] = (u[0] > 0.0 ? 1.0 : -1.0) * u[k];
        return u[0] != 0.0 && u[0] == u[0];
    case SIGN: w[k] = 0.0 * u[k]; return 1;
    case CHANGE: w[k - 1] = order * u[k]; return 1;
    case ROOT:
        w[k] = (u[k] - sum_against(w + 1, w + k - 1, k - 1)) / (2.0 * w[0]);
        return w[0] != 0.0;
    case LOGARITHM: /* x: the change of the logarithm itself */
        w[k] = (u[k] - sum_against(x, u + k - 1, k - 1) / order) / u[0];
        return u[0] != 0.0;
    case EXPONENTIAL: /* x: the change of the argument */
        w[k] = sum_against(x, w + k - 1, k) / order;
        return 1;
    case POWER: /* x: the change of the argument, y: of the power itself */
        w[k] = (step->number * sum_against(x, w + k - 1, k) -
                sum_against(y, u + k - 1, k - 1)) /
               (order * u[0]);
        return u[0] != 0.0;
    case COMPOSED: /* v: the slope, x: the change of the argument */
        w[k] = step->fixed == 2 ? v[0] * u[k] : sum_against(x, v + k - 1, k) / order;
        return 1;
    case ANGLE: { /* (u, x) and (v, y): pairs of a change and a slope; fixed: missing */
        double total = 0.0;
        double part[2];
        int parts = 0;
        const double *changes[2] = {u, v}, *slopes[2] = {x, y};
        const int places[2] = {step->third, step->fourth};
        for (int j = 0; j < 2; j++) {
            if (step->fixed & (1 << j))
                continue;
            if (moving[places[j]])
                part[parts++] = sum_against(changes[j], slopes[j] + k - 1, k);
            else {
                /* The slope is a number with zeros behind it. */
                double single = 0.0 + changes[j][0] * (k == 1 ? slopes[j][0] : 0.0);
#if PY_VERSION_HEX >= 0x030C0000
                double rest = 0.0;
#endif
                for (Py_ssize_t i = 1; i < k; i++) {
                    const double p = changes[j][i] * (i == k - 1 ? slopes[j][0] : 0.0);
#if PY_VERSION_HEX >= 0x030C0000
                    double error;
                    TWO_SUM(single, p, error);
                    rest += error;
#else
                    single += p;
#endif
                }
#if PY_VERSION_HEX >= 0x030C0000
                if (rest != 0.0 && is_finite(rest))
                    single += rest;
#endif
                part[parts++] = single;
            }
        }
        const double ones[2] = {1.0, 1.0};
        /* The outer sum of the parts, by the same rule. */
        if (parts > 0)
            total = sum_against(part, ones, 1);
        if (parts > 1) {
#if PY_VERSION_HEX >= 0x030C0000
            double error;
            TWO_SUM(total, part[1], error);
            if (error != 0.0 && is_finite(error))
                total += error;
#else
            total += part[1];
#endif
        }
        w[k] = total / order;
        return 1;
    }
    default: return 0;
    }
}

/* expand(values, order): the coefficients 0 ... order of every state, or None */
static PyObject *expand(Series *self, PyObject *const *args, Py_ssize_t count)
{
    if (count != 2) {
        PyErr_SetString(PyExc_TypeError, "expand takes the values and the order");
        return NULL;
    }
    const Py_ssize_t order = PyLong_AsSsize_t(args[1]);
    if (order == -1 && PyErr_Occurred())
        return NULL;
    if (order < 1 || order > 1000 || length_of(args[0]) != self->inputs ||
        kernel_mode() == OFF)
        Py_RETURN_NONE;
    const Py_ssize_t wide = order + 1;
    double *s = doubles(self->places * wide);
    if (s == NULL)
        return NULL;
    PyObject *const *values = items_of(args[0]);
    int fine = 1;
    double first = 0.0;
    for (Py_ssize_t n = 0; n < self->places; n++)
        s[n * wide] = self->numbers[n];
    for (Py_ssize_t k = 0; fine && k < self->inputs; k++) {
        fine = PyFloat_CheckExact(values[k]);
        if (fine && self->input[k] >= 0)
            s[self->input[k] * wide] = PyFloat_AS_DOUBLE(values[k]);
    }
    if (fine && self->states > 0)
        first = s[self->state[0] * wide];
    for (Py_ssize_t j = 0; fine && j < self->starts; j++) {
        const Step *step = self->start + j;
        fine = perform(step, s[step->first * wide], s[step->second * wide], self->called,
                       s + step->out * wide);
        /* The integer 0 has no sign, the double 0 has one. */
        if (step->code == SIGN && s[step->out * wide] == 0.0)
            fine = 0;
    }
    for (Py_ssize_t k = 0; fine && k < order; k++) {
        if (k > 0)
            for (Py_ssize_t j = 0; fine && j < self->steps; j++)
                fine = extend(self->step + j, s, wide, k, self->moving);
        for (Py_ssize_t j = 0; j < self->states; j++) {
            const int slope = self->slope[j];
            /* An operation on constants alone has no coefficient above zero. */
            s[self->state[j] * wide + k + 1] =
                k == 0 || self->moving[slope] ? s[slope * wide + k] / (double)(k + 1)
                                              : 0.0 * first;
        }
    }
    PyObject *result = fine ? PyList_New(self->states) : Py_NewRef(Py_None);
    for (Py_ssize_t j = 0; fine && result != NULL && j < self->states; j++) {
        PyObject *line = PyList_New(wide);
        if (line != NULL)
            PyList_SET_ITEM(result, j, line);
        for (Py_ssize_t k = 0; line != NULL && k < wide; k++) {
            PyObject *value = PyFloat_FromDouble(s[self->state[j] * wide + k]);
            if (value == NULL)
                line = NULL;
            else
                PyList_SET_ITEM(line, k, value);
        }
        if (line == NULL)
            Py_CLEAR(result);
    }
    PyMem_Free(s);
    if (fine && result != NULL && kernel_mode() == CHECK &&
        !confirmed("series", self->reference, args, 2, NULL, result))
        Py_CLEAR(result);
    if (fine)
        answered[SERIES]++;
    else
        passed_on[SERIES]++;
    return result;
}

static int visit_series(Series *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(self->called);
    Py_VISIT(self->reference);
    return 0;
}

static int clear_series(Series *self)
{
    Py_CLEAR(self->called);
    Py_CLEAR(self->reference);
    return 0;
}

static void free_series(Series *self)
{
    PyTypeObject *type = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    PyMem_Free(self->numbers);
    PyMem_Free(self->start);
    PyMem_Free(self->step);
    PyMem_Free(self->input);
    PyMem_Free(self->state);
    PyMem_Free(self->slope);
    PyMem_Free(self->moving);
    clear_series(self);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

static PyObject *new_series(PyTypeObject *type, PyObject *args, PyObject *names)
{
    PyObject *numbers, *starts, *steps, *inputs, *states, *slopes, *moving, *called, *reference;
    static char *known[] = {"numbers", "starts", "steps",  "inputs",    "states",
                            "slopes",  "moving", "called", "reference", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, names, "OOOOOOOO!O", known, &numbers, &starts,
                                     &steps, &inputs, &states, &slopes, &moving, &PyTuple_Type,
                                     &called, &reference))
        return NULL;
    Series *self = (Series *)type->tp_alloc(type, 0);
    if (self == NULL)
        return NULL;
    Py_ssize_t slope_count = 0, moving_count = 0;
    const Py_ssize_t callables = PyTuple_GET_SIZE(called);
    int *place = NULL;
    self->called = Py_NewRef(called);
    self->reference = Py_NewRef(reference);
    self->numbers = read_numbers(numbers, &self->places);
    if (self->numbers != NULL)
        self->start = read_steps(starts, self->places, callables, &self->starts);
    if (self->start != NULL)
        self->step = read_steps(steps, self->places, callables, &self->steps);
    if (self->step != NULL)
        self->input = read_places(inputs, -1, self->places, &self->inputs);
    if (self->input != NULL)
        self->state = read_places(states, 0, self->places, &self->states);
    if (self->state != NULL)
        self->slope = read_places(slopes, 0, self->places, &slope_count);
    if (self->slope != NULL)
        place = read_places(moving, 0, self->places, &moving_count);
    if (place != NULL) {
        self->moving = PyMem_Calloc((size_t)self->places + 1, 1);
        if (self->moving == NULL)
            PyErr_NoMemory();
        else
            for (Py_ssize_t k = 0; k < moving_count; k++)
                self->moving[place[k]] = 1;
        PyMem_Free(place);
        if (self->moving != NULL && slope_count != self->states) {
            PyErr_SetString(PyExc_ValueError, "every state needs one slope");
            PyMem_Free(self->moving);
            self->moving = NULL;
        }
    }
    if (self->moving == NULL)
        Py_CLEAR(self);
    return (PyObject *)self;
}

static PyMethodDef series_methods[] = {
    {"expand", (PyCFunction)(void (*)(void))expand, METH_FASTCALL,
     "expand(values, order)\n--\n\nReturn the coefficients of the states, or None."},
    {NULL},
};

static PyType_Slot series_slots[] = {
    {Py_tp_new, new_series},
    {Py_tp_dealloc, free_series},
    {Py_tp_traverse, visit_series},
    {Py_tp_clear, clear_series},
    {Py_tp_methods, series_methods},
    {Py_tp_doc, "Series(numbers, starts, steps, inputs, states, slopes, moving, called, "
                "reference)\n--\n\n"
                "Taylor coefficients of the solution of a differential equation."},
    {0, NULL},
};

static PyType_Spec series_spec = {
    .name = "uncertis.core._compiled.Series",
    .basicsize = sizeof(Series),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = series_slots,
};

/* -- For the tests that compare this file with the interpreter ----------------------------- */

/* function_value(index, x): the value of a function of the mathematical library */
static PyObject *function_value(PyObject *module, PyObject *args)
{
    int index;
    double x;
    (void)module;
    if (!PyArg_ParseTuple(args, "id", &index, &x))
        return NULL;
    if (index < 0 || index >= FUNCTIONS) {
        PyErr_SetString(PyExc_ValueError, "no such function");
        return NULL;
    }
    return PyFloat_FromDouble(functions[index].call(x));
}

/* sum_reversed(x, y): sum(map(mul, x, reversed(y))) */
static PyObject *sum_reversed(PyObject *module, PyObject *args)
{
    PyObject *x, *y;
    Py_ssize_t m, n;
    (void)module;
    if (!PyArg_ParseTuple(args, "OO", &x, &y))
        return NULL;
    double *u = read_numbers(x, &m);
    double *v = u == NULL ? NULL : read_numbers(y, &n);
    PyObject *result = NULL;
    if (v != NULL && m == n)
        result = PyFloat_FromDouble(sum_against(u, v + n - 1, n));
    else if (v != NULL)
        PyErr_SetString(PyExc_ValueError, "the vectors differ in length");
    PyMem_Free(u);
    PyMem_Free(v);
    return result;
}

/* program_calls(): how many calls of programs, series and transforms were answered and
 * passed on */
static PyObject *program_calls(PyObject *module, PyObject *unused)
{
    (void)module;
    (void)unused;
    return Py_BuildValue("{s(KK)s(KK)s(KK)s(KK)}", "program", answered[PROGRAM],
                         passed_on[PROGRAM], "series", answered[SERIES], passed_on[SERIES],
                         "boxes", answered[BOXES], passed_on[BOXES], "transform",
                         answered[TRANSFORM], passed_on[TRANSFORM]);
}

static PyMethodDef program_functions[] = {
    {"program_calls", program_calls, METH_NOARGS,
     "program_calls()\n--\n\nReturn how many calls were answered and passed on."},
    {"function_value", function_value, METH_VARARGS,
     "function_value(index, x)\n--\n\nReturn a function of the mathematical library."},
    {"sum_reversed", sum_reversed, METH_VARARGS,
     "sum_reversed(x, y)\n--\n\nReturn sum(map(mul, x, reversed(y)))."},
    {NULL},
};

/* Add the types, the functions and the names of all operations to the module. */
int add_programs(PyObject *module)
{
    PyObject *program = PyType_FromModuleAndSpec(module, &program_spec, NULL);
    PyObject *series = PyType_FromModuleAndSpec(module, &series_spec, NULL);
    PyObject *codes = PyDict_New(), *names = PyTuple_New(FUNCTIONS);
    int fine = program != NULL && series != NULL && codes != NULL && names != NULL;
    for (size_t k = 0; fine && k < sizeof operations / sizeof operations[0]; k++) {
        PyObject *code = PyLong_FromLong((long)operations[k].code);
        fine = code != NULL && PyDict_SetItemString(codes, operations[k].name, code) == 0;
        Py_XDECREF(code);
    }
    for (int k = 0; fine && k < FUNCTIONS; k++) {
        PyObject *name = PyUnicode_FromString(functions[k].name);
        fine = name != NULL;
        if (fine)
            PyTuple_SET_ITEM(names, k, name);
    }
    fine = fine && PyModule_AddObjectRef(module, "Program", program) == 0 &&
           PyModule_AddObjectRef(module, "Series", series) == 0 &&
           PyModule_AddObjectRef(module, "OPERATIONS", codes) == 0 &&
           PyModule_AddObjectRef(module, "FUNCTIONS", names) == 0 &&
           PyModule_AddFunctions(module, program_functions) == 0;
    Py_XDECREF(program);
    Py_XDECREF(series);
    Py_XDECREF(codes);
    Py_XDECREF(names);
    return fine ? 0 : -1;
}
