/* Recorded programs and their Taylor coefficients on plain numbers.
 *
 * The Python side translates a recording into lists of operations on numbered places.
 * ``Program`` performs them once, ``Series`` order by order. Both return None as soon as
 * something happens that Python treats specially: a division by zero, a function outside
 * its domain, an infinite result of a function. The caller then takes the Python path,
 * which finds the right value or the right error. Sums, differences and products need no
 * test, because infinities and missing numbers behave the same in C. */
#include "programs.h"
#include "exact.h"
#include "structmember.h"

/* -- Functions of one number --------------------------------------------------------- */

typedef double (*Function)(double);

/* Python keeps the sign of a zero itself, because some libraries lose it. */
static double log1p_of(double x)
{
    return x == 0.0 ? x : log1p(x);
}

/* For the compiler of Microsoft the address of a function of its library can be unknown until the
 * program runs, and the table below needs constants. */
#if defined(_MSC_VER)
#define FROM_LIBRARY(name) static double name##_of(double x) { return name(x); }
#define ENTRY(name) {#name, name##_of}
FROM_LIBRARY(sqrt) FROM_LIBRARY(exp) FROM_LIBRARY(expm1) FROM_LIBRARY(log) FROM_LIBRARY(log2)
FROM_LIBRARY(log10) FROM_LIBRARY(sin) FROM_LIBRARY(cos) FROM_LIBRARY(tan) FROM_LIBRARY(asin)
FROM_LIBRARY(acos) FROM_LIBRARY(atan) FROM_LIBRARY(sinh) FROM_LIBRARY(cosh) FROM_LIBRARY(tanh)
FROM_LIBRARY(erf) FROM_LIBRARY(erfc)
#else
#define ENTRY(name) {#name, name}
#endif

static const struct {
    const char *name;
    Function call;
} functions[] = {
    ENTRY(sqrt), ENTRY(exp),  ENTRY(expm1), ENTRY(log),  {"log1p", log1p_of},
    ENTRY(log2), ENTRY(log10), ENTRY(sin),  ENTRY(cos),  ENTRY(tan),
    ENTRY(asin), ENTRY(acos), ENTRY(atan),  ENTRY(sinh), ENTRY(cosh),
    ENTRY(tanh), ENTRY(erf),  ENTRY(erfc),
};
#undef ENTRY
#define FUNCTIONS ((int)(sizeof functions / sizeof functions[0]))

int python_functions(void)
{
    return FUNCTIONS;
}

double python_function(int index, double x)
{
    return functions[index].call(x);
}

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

static int is_finite(double value)
{
    return value - value == 0.0;
}

/* Call a Python function of one float. 0 if it fails or returns something else, also with an
 * exception that has to go on. */
static int call_python(PyObject *function, double argument, double *value)
{
    PyObject *given = PyFloat_FromDouble(argument);
    PyObject *found = given == NULL ? NULL : PyObject_CallOneArg(function, given);
    const int fine = found != NULL && PyFloat_CheckExact(found);
    if (fine)
        *value = PyFloat_AS_DOUBLE(found);
    else
        taken_back();
    Py_XDECREF(given);
    Py_XDECREF(found);
    return fine;
}

/* The result of one operation on numbers; 0 if Python has to look at it. */
static ALWAYS_INLINE int perform(const Step *step, double a, double b, PyObject *called,
                                 double *value)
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
    case POWER: return python_power(a, step->number, value);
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

static PyObject *results_at(Program *self, PyObject *given)
{
    double few[256];
    if (length_of(given) != self->inputs || kernel_mode() == OFF)
        Py_RETURN_NONE;
    double *v = self->places <= 256 ? few : doubles(self->places);
    if (v == NULL)
        return NULL;
    memcpy(v, self->numbers, sizeof(double) * (size_t)self->places);
    PyObject *const *point = items_of(given);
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
    else if (PyErr_Occurred() == NULL)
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
        !confirmed("program", self->reference, &given, 1, NULL, result))
        Py_CLEAR(result);
    if (fine)
        COUNT_UP(answered[PROGRAM], 1);
    else
        COUNT_UP(passed_on[PROGRAM], 1);
    return result;
}

static PyObject *run_program(Program *self, PyObject *const *args, size_t flags,
                             PyObject *names)
{
    if (PyVectorcall_NARGS(flags) != 1 || (names != NULL && PyTuple_GET_SIZE(names) > 0)) {
        PyErr_SetString(PyExc_TypeError, "a program takes one point");
        return NULL;
    }
    PyObject *point = own_copy(args[0], 1);
    PyObject *result = point == NULL ? NULL : results_at(self, point);
    Py_XDECREF(point);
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

#define Real double
#define Truth int
#define CHOOSE(t, a, b) ((t) ? (a) : (b))
#define NAME(name) name##_alone
#include "recurrence.h"
#undef Real
#undef Truth
#undef CHOOSE
#undef NAME

int begin_series(const Series *self, double *s, Py_ssize_t stride)
{
    int fine = 1;
    for (Py_ssize_t j = 0; fine && j < self->starts; j++) {
        const Step *step = self->start + j;
        fine = perform(step, s[step->first * stride], s[step->second * stride], self->called,
                       s + step->out * stride);
        /* The integer 0 has no sign, the double 0 has one. */
        if (step->code == SIGN && s[step->out * stride] == 0.0)
            fine = 0;
    }
    return fine;
}

static PyObject *expanded(Series *self, PyObject *const *args)
{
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
    int fine = 1, lost = 0;
    for (Py_ssize_t n = 0; n < self->places; n++)
        s[n * wide] = self->numbers[n];
    for (Py_ssize_t k = 0; fine && k < self->inputs; k++) {
        fine = PyFloat_CheckExact(values[k]);
        if (fine && self->input[k] >= 0)
            s[self->input[k] * wide] = PyFloat_AS_DOUBLE(values[k]);
    }
    fine = fine && begin_series(self, s, wide);
    if (fine)
        grow_alone(self, s, order, &lost);
    fine = fine && !lost;
    PyObject *result = NULL;
    if (fine)
        result = PyList_New(self->states);
    else if (PyErr_Occurred() == NULL)
        result = Py_NewRef(Py_None);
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
        COUNT_UP(answered[SERIES], 1);
    else
        COUNT_UP(passed_on[SERIES], 1);
    return result;
}

/* expand(values, order): the coefficients 0 ... order of every state, or None */
static PyObject *expand(Series *self, PyObject *const *args, Py_ssize_t count)
{
    if (count != 2) {
        PyErr_SetString(PyExc_TypeError, "expand takes the values and the order");
        return NULL;
    }
    PyObject *own[2] = {own_copy(args[0], 1), args[1]};
    PyObject *result = own[0] == NULL ? NULL : expanded(self, own);
    Py_XDECREF(own[0]);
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
    int clock;
    static char *known[] = {"numbers", "starts", "steps", "inputs", "states",    "slopes",
                            "clock",   "moving", "called", "reference", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, names, "OOOOOOiOO!O", known, &numbers, &starts,
                                     &steps, &inputs, &states, &slopes, &clock, &moving,
                                     &PyTuple_Type, &called, &reference))
        return NULL;
    Series *self = (Series *)type->tp_alloc(type, 0);
    if (self == NULL)
        return NULL;
    Py_ssize_t slope_count = 0, moving_count = 0;
    const Py_ssize_t callables = PyTuple_GET_SIZE(called);
    int *place = NULL;
    self->called = Py_NewRef(called);
    self->reference = Py_NewRef(reference);
    self->clock = clock;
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
        if (self->moving != NULL &&
            (slope_count != self->states || clock < -1 || clock >= self->places)) {
            PyErr_SetString(PyExc_ValueError, "every state needs one slope, and the time a place");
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
    {"flow", flow_of, METH_VARARGS,
     "flow(values, others, start, duration, group, parameters, order, tolerance, most, "
     "dense)\n--\n\nReturn times, coefficients and final values of a solution, or None."},
    {"flows", flows_of, METH_VARARGS,
     "flows(starts, others, start, duration, group, parameters, order, tolerance, most)\n--"
     "\n\nReturn the final values from every start, None where Python has to integrate."},
    {NULL},
};

static PyType_Slot series_slots[] = {
    {Py_tp_new, new_series},
    {Py_tp_dealloc, free_series},
    {Py_tp_traverse, visit_series},
    {Py_tp_clear, clear_series},
    {Py_tp_methods, series_methods},
    {Py_tp_doc, "Series(numbers, starts, steps, inputs, states, slopes, clock, moving, called, "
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
        result = PyFloat_FromDouble(n < 1 ? 0.0 : sum_against_alone(u, v + n - 1, n));
    else if (v != NULL)
        PyErr_SetString(PyExc_ValueError, "the vectors differ in length");
    PyMem_Free(u);
    PyMem_Free(v);
    return result;
}

/* program_calls(): how many calls of each kind of loop were answered and passed on */
static PyObject *program_calls(PyObject *module, PyObject *unused)
{
    (void)module;
    (void)unused;
    static const char *const names[LOOPS] = {"program", "series", "flow",      "record",
                                             "steps",   "boxes",  "transform", "stiff"};
    PyObject *calls = PyDict_New();
    for (int k = 0; calls != NULL && k < LOOPS; k++) {
        PyObject *pair = Py_BuildValue("(KK)", COUNT_OF(answered[k]), COUNT_OF(passed_on[k]));
        if (pair == NULL || PyDict_SetItemString(calls, names[k], pair) < 0)
            Py_CLEAR(calls);
        Py_XDECREF(pair);
    }
    return calls;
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
