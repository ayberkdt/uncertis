/* Recorded functions of the user, repeated on plain numbers.
 *
 * The Python side runs a function once and writes down what happens to its numbers
 * (uncertis.numerics.autodiff.recording). A ``Record`` is such a list: operations, and the
 * comparisons with their outcomes. ``Paths`` holds the records of one function and asks one
 * after the other. If no record holds at a point, or if something happens that Python treats
 * specially, the answer is False, and Python calls the function itself.
 *
 * With both functions of an initial value problem in this form, the loops over the steps
 * need no Python either: ``fixed_steps`` and ``steps_to_event``. They stop in front of a
 * step that Python has to look at. */
#include "replay.h"
#include "exact.h"
#include "structmember.h"
#include "sums.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))

static const char *const names_of_operations[REPLAYED] = {
    "add", "sub", "mul", "div", "neg", "abs", "pow", "function", "atan2", "accumulate",
    "mod", "floordiv",
    "fsum", "sum", "hypot", "call", "step",
    "less", "not less", "at_most", "not at_most", "equal", "not equal",
    "isfinite", "not isfinite", "isnan", "not isnan", "isinf", "not isinf",
};

static PyTypeObject *record_type, *paths_type;

/* Recorded functions inside of recorded functions, at most this deep */
#define DEEPEST 40
/* A run with at most this many numbers has them on the stack. */
#define ON_STACK 1024
/* What a record returns if Python has to perform one of its operations, for example because a
 * power is too small. Its comparisons may come out as they were recorded. */
#define UNSURE 2
/* The status of a function inside of another one whose value is infinite, so that it has no
 * derivatives */
#define INFINITE_VALUE 3

static int run_paths(Paths *paths, const double *point, double *found, int depth);

/* 1 if a Python function of floats returned a float, 0 if it did not, -1 with an exception
 * that has nothing to do with the numbers */
static int call_with(PyObject *function, const double *v, const int *places, int count,
                     double *value)
{
    PyObject *few[8], **given = count <= 8 ? few : PyMem_Malloc(sizeof(*given) * (size_t)count);
    int made = 0, status = -1;
    if (given == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    while (made < count && (given[made] = PyFloat_FromDouble(v[places[made]])) != NULL)
        made++;
    PyObject *found =
        made == count ? PyObject_Vectorcall(function, given, (size_t)count, NULL) : NULL;
    if (found != NULL) {
        status = PyFloat_CheckExact(found);
        if (status)
            *value = PyFloat_AS_DOUBLE(found);
        Py_DECREF(found);
    } else if (PyErr_ExceptionMatches(PyExc_ArithmeticError) ||
               PyErr_ExceptionMatches(PyExc_ValueError)) {
        PyErr_Clear();
        status = 0;
    }
    while (made > 0)
        Py_DECREF(given[--made]);
    if (given != few)
        PyMem_Free(given);
    return status;
}

int sum_at(const double *v, const int *places, int count, double *value)
{
    double s = 0.0, c = 0.0, a = 0.0;
    int fine = 1;
    for (int k = 0; k < count; k++) {
        const double term = v[places[k]];
        double error;
        fine &= moderate(term);
        TWO_SUM(s, term, error);
        c += error;
        a += fabs(error);
    }
    if (!fine)
        return 0;
    double rounded = s;
    if (count <= 2 || settled(s, c, a, (double)count, &rounded)) {
        *value = rounded;
        return 1;
    }
    double *room = malloc(sizeof(double) * 2 * (size_t)count);
    if (room == NULL)
        return 0;
    for (int k = 0; k < count; k++) {
        room[k] = v[places[k]];
        room[count + k] = 1.0;
    }
    fine = exact_sum(room, 1, room + count, count, value);
    free(room);
    return fine;
}

static int is_finite(double value)
{
    return value - value == 0.0;
}

int python_remainder(double x, double y, double *value)
{
    if (y == 0.0 || !is_finite(x) || !is_finite(y))
        return 0;
    double rest = fmod(x, y); /* exact */
    if (rest == 0.0)
        rest = copysign(0.0, y);
    else if ((y < 0.0) != (rest < 0.0))
        rest += y;
    *value = rest;
    return 1;
}

int python_floor_division(double x, double y, double *value)
{
    if (y == 0.0 || !is_finite(x) || !is_finite(y))
        return 0;
    const double rest = fmod(x, y);
    double quotient = (x - rest) / y;
    if (rest != 0.0 && (y < 0.0) != (rest < 0.0))
        quotient -= 1.0;
    if (quotient == 0.0) {
        *value = copysign(0.0, x / y);
        return 1;
    }
    double whole = floor(quotient);
    if (quotient - whole > 0.5)
        whole += 1.0;
    *value = whole;
    return is_finite(whole);
}

/* An operation with a list of operands: 1, or 0 or -1 as below */
static int run_listed(const Record *record, const Operation *o, double *v, int depth)
{
    switch ((enum replayed)o->code) {
    case SUMMED: {
        const int *list = record->listed + o->third;
        if (!sum_at(v, list + 1, list[0], v + o->out))
            return UNSURE;
        break;
    }
    case SUMMED_IN_TURN: { /* the built-in sum; the first number is its start */
        const int *list = record->listed + o->third;
        double total = v[list[1]], rest = 0.0;
        for (int k = 1; k < list[0]; k++)
            PLUS_TERM(total, rest, v[list[1 + k]]);
        v[o->out] = WITH_REST(total, rest);
        break;
    }
    case LENGTH: {
        const int *list = record->listed + o->third;
        double few[8];
        int fine = list[0] <= 8;
        for (int k = 0; fine && k < list[0]; k++) {
            few[k] = v[list[1 + k]];
            fine = is_finite(few[k]);
        }
        const double length = fine ? python_length(few, list[0]) : -1.0;
        if (!(length >= 0.0) || length > DBL_MAX)
            return UNSURE;
        v[o->out] = length;
        break;
    }
    case CALLED_FUNCTION: {
        const int *list = record->listed + o->third;
        const int status = call_with(PyTuple_GET_ITEM(record->called, list[1]), v,
                                     list + 2, list[0], v + o->out);
        if (status != 1)
            return status == 0 ? UNSURE : status;
        break;
    }
    case STEP_INSIDE: {
        const int *list = record->listed + o->third;
        Paths *inner = (Paths *)PyTuple_GET_ITEM(record->called, list[1]);
        double few[16], *given = few;
        if (depth >= DEEPEST || list[0] != inner->inputs)
            return UNSURE;
        if (list[0] > 16 && (given = doubles(list[0])) == NULL)
            return -1;
        for (int k = 0; k < list[0]; k++)
            given[k] = v[list[2 + k]];
        const int status = run_paths(inner, given, v + o->out, depth + 1);
        if (given != few)
            PyMem_Free(given);
        if (status == INFINITE_VALUE)
            return 0;
        if (status != 1)
            return status == 0 ? UNSURE : status;
        break;
    }
    default: return UNSURE;
    }
    return 1;
}

/* Perform the operations. v holds the inputs and the constants. 1 if the record holds, 0 if
 * a comparison comes out in another way, UNSURE if Python has to perform an operation, -1 with an
 * exception. */
static int run_record(const Record *record, double *v, int depth)
{
    const Operation *o = record->arranged;
    const Run *run = record->run, *last = run + record->runs;
    for (; run < last; run++) {
        const Operation *stop = record->arranged + run->stop;
/* The operations of a run, with the operands x and y */
#define EACH(statement)                                                                    \
    for (; o < stop; o++) {                                                            \
        const double x = v[o->first], y = v[o->second];                                    \
        statement;                                                                         \
    }                                                                                      \
    break
#define ONLY_IF(condition) EACH(if (!(condition)) return 0)
        switch ((enum replayed)run->code) {
        case PLUS: EACH(v[o->out] = x + y);
        case MINUS: EACH(v[o->out] = x - y);
        case TIMES: EACH(v[o->out] = x * y);
        case OVER: EACH(if (y == 0.0) return UNSURE; v[o->out] = x / y);
        case NEGATIVE: EACH((void)y; v[o->out] = -x);
        case ABSOLUTE: EACH((void)y; v[o->out] = fabs(x));
        case POWERED: EACH(if (!python_power(x, y, v + o->out)) return UNSURE);
        case APPLIED:
            EACH((void)y; const double value = python_function(o->third, x);
                 if (!is_finite(x) || !is_finite(value)) return UNSURE;
                 v[o->out] = value);
        case DIRECTION:
            EACH(if (!is_finite(x) || !is_finite(y)) return UNSURE; v[o->out] = atan2(x, y));
        case ACCUMULATED:
            /* The reverse mode does not look at a node whose adjoint is zero. */
            EACH(v[o->out] = y == 0.0 ? x : x + y * v[o->third]);
        case REMAINDER: EACH(if (!python_remainder(x, y, v + o->out)) return UNSURE);
        case FLOORED: EACH(if (!python_floor_division(x, y, v + o->out)) return UNSURE);
        case IF_LESS: ONLY_IF(x < y);
        case IF_NOT_LESS: ONLY_IF(!(x < y));
        case IF_AT_MOST: ONLY_IF(x <= y);
        case IF_NOT_AT_MOST: ONLY_IF(!(x <= y));
        case IF_EQUAL: ONLY_IF(x == y);
        case IF_NOT_EQUAL: ONLY_IF(x != y);
        case IF_FINITE: ONLY_IF(((void)y, is_finite(x)));
        case IF_NOT_FINITE: ONLY_IF(((void)y, !is_finite(x)));
        case IF_MISSING: ONLY_IF(((void)y, x != x));
        case IF_NOT_MISSING: ONLY_IF(((void)y, x == x));
        case IF_INFINITE: ONLY_IF(((void)y, x == x && !is_finite(x)));
        case IF_NOT_INFINITE: ONLY_IF(((void)y, x != x || is_finite(x)));
        default:
            for (; o < stop; o++) {
                const int status = run_listed(record, o, v, depth);
                if (status != 1)
                    return status;
            }
        }
#undef EACH
#undef ONLY_IF
    }
    return 1;
}

PyObject *records_of(Paths *paths)
{
    PyObject *found;
    Py_BEGIN_CRITICAL_SECTION(paths);
    found = Py_NewRef(paths->records);
    Py_END_CRITICAL_SECTION();
    return found;
}

/* A new tuple with a record in front of all others but the one at a place */
static PyObject *with_front(PyObject *records, PyObject *first, Py_ssize_t without)
{
    const Py_ssize_t count = PyTuple_GET_SIZE(records);
    PyObject *made = PyTuple_New(count + (without < 0));
    if (made == NULL)
        return NULL;
    PyTuple_SET_ITEM(made, 0, Py_NewRef(first));
    for (Py_ssize_t k = 0, at = 1; k < count; k++)
        if (k != without)
            PyTuple_SET_ITEM(made, at++, Py_NewRef(PyTuple_GET_ITEM(records, k)));
    return made;
}

/* Put another tuple in the place of the one that the caller knows and take over the
 * reference to it. 0 if another thread was quicker, 1 if not, -1 without another tuple */
static int replace_records(Paths *paths, PyObject *known, PyObject *other)
{
    int same;
    if (other == NULL)
        return -1;
    Py_BEGIN_CRITICAL_SECTION(paths);
    same = paths->records == known;
    if (same)
        paths->records = other;
    Py_END_CRITICAL_SECTION();
    Py_DECREF(same ? known : other);
    return same;
}

/* Put the record at a place in front. -1 with an exception */
static int to_front(Paths *paths, PyObject *known, Py_ssize_t k)
{
#ifndef Py_GIL_DISABLED
    if (paths->records == known && Py_REFCNT(known) == 2) { /* nobody else reads it */
        PyObject **item = &PyTuple_GET_ITEM(known, 0), *record = item[k];
        memmove(item + 1, item, sizeof(*item) * (size_t)k);
        item[0] = record;
        return 1;
    }
#endif
    return replace_records(paths, known, with_front(known, PyTuple_GET_ITEM(known, k), k));
}

/* Ask the records one after the other. 1 with the results, 0 if none holds, UNSURE if one of them
 * may hold, -1 with an exception. */
static int ask_records(Paths *paths, PyObject *records, const double *point, double *found,
                       int depth)
{
    int left = 0;
    for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(records); k++) {
        const Record *record = (Record *)PyTuple_GET_ITEM(records, k);
        double few[ON_STACK];
        double *v = record->room <= ON_STACK ? few : doubles(record->room);
        if (v == NULL)
            return -1;
        memcpy(v, point, sizeof(double) * (size_t)record->inputs);
        memcpy(v + record->inputs, record->constant,
               sizeof(double) * (size_t)record->constants);
        int status = run_record(record, v, depth);
        /* Where a value is infinite there are no derivatives, and a function that uses this one
         * goes another way there. */
        if (status == 1 && depth > 0 && record->outputs < paths->outputs)
            status = INFINITE_VALUE;
        if (status == 1)
            for (Py_ssize_t j = 0; j < paths->outputs; j++)
                found[j] = j < record->outputs ? v[record->found[j]] : Py_NAN;
        if (v != few)
            PyMem_Free(v);
        if (status == 1 && k > 0 && to_front(paths, records, k) < 0)
            return -1;
        if (status == UNSURE)
            left = UNSURE;
        else if (status != 0)
            return status;
    }
    return left;
}

/* The same for the records of an object */
static int look_in_records(Paths *paths, const double *point, double *found, int depth)
{
    PyObject *records = records_of(paths);
    const int status = ask_records(paths, records, point, found, depth);
    Py_DECREF(records);
    return status;
}

/* 1 with the results, 0 if Python has to do it, -1 with an exception */

static int run_paths(Paths *paths, const double *point, double *found, int depth)
{
    const int status = look_in_records(paths, point, found, depth);
    return status == UNSURE ? 0 : status;
}

/* -- For loops in other files ---------------------------------------------------------------- */

Paths *paths_of(PyObject *object, Py_ssize_t inputs, Py_ssize_t outputs)
{
    Paths *paths = (Paths *)object;
    const int fits = object != NULL && Py_TYPE(object) == paths_type &&
                     paths->inputs == inputs && paths->outputs == outputs;
    return fits ? paths : NULL;
}

double operations_of(Paths *paths)
{
    PyObject *records = records_of(paths);
    double most = 0.0;
    if (PyTuple_GET_SIZE(records) > 0)
        most = (double)((Record *)PyTuple_GET_ITEM(records, 0))->operations;
    Py_DECREF(records);
    return most;
}

int may_replay(Paths *paths, Py_ssize_t points)
{
    return COUNT_OF(paths->uses) + (unsigned long long)points < COUNT_OF(paths->check_at);
}

int replay_at(Paths *paths, const double *point, double *found)
{
    return may_replay(paths, 1) ? run_paths(paths, point, found, 0) : 0;
}

int replay_in_loop(Paths *paths, const double *point, double *found)
{
    return run_paths(paths, point, found, 0);
}

void count_replay(Paths *paths)
{
    COUNT_UP(answered[RECORD], 1);
    COUNT_UP(paths->uses, 1);
}

/* -- Record: a list of operations -------------------------------------------------------- */

/* Integers from an array of C ints; NULL with an exception */
static int *read_integers(PyObject *given, Py_ssize_t *count)
{
    Py_buffer view;
    if (PyObject_GetBuffer(given, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0)
        return NULL;
    int *found = NULL;
    if (view.itemsize != (Py_ssize_t)sizeof(int) || view.format == NULL ||
        strcmp(view.format, "i") != 0)
        PyErr_SetString(PyExc_TypeError, "an array of C integers is needed");
    else if ((found = PyMem_Malloc((size_t)view.len + 1)) == NULL)
        PyErr_NoMemory();
    else {
        memcpy(found, view.buf, (size_t)view.len);
        *count = view.len / (Py_ssize_t)sizeof(int);
    }
    PyBuffer_Release(&view);
    return found;
}

static int among(int place, Py_ssize_t limit)
{
    return place >= 0 && place < limit;
}

/* Whether an operation stays inside of the record */
static int is_inside(const Record *record, const Operation *o)
{
    const Py_ssize_t places = record->places, operands = record->operands;
    if (o->code < 0 || o->code >= REPLAYED || !among(o->out, places) ||
        !among(o->first, places) || !among(o->second, places) || o->third < 0)
        return 0;
    if (o->code == APPLIED)
        return o->third < python_functions();
    if (o->code == ACCUMULATED)
        return o->third < places;
    if (o->code < SUMMED || o->code > STEP_INSIDE)
        return 1;
    const int alone = o->code <= LENGTH, more = alone ? 1 : 2;
    if (o->third + more > operands)
        return 0;
    const int *list = record->operand + o->third;
    if (list[0] < (o->code == SUMMED_IN_TURN) || list[0] > operands - o->third - more)
        return 0;
    for (int k = 0; k < list[0]; k++)
        if (!among(list[more + k], places))
            return 0;
    if (alone)
        return 1;
    if (!among(list[1], PyTuple_GET_SIZE(record->called)))
        return 0;
    PyObject *called = PyTuple_GET_ITEM(record->called, list[1]);
    if (o->code == CALLED_FUNCTION)
        return PyCallable_Check(called);
    return Py_TYPE(called) == paths_type && ((Paths *)called)->outputs <= places - o->out;
}

static PyObject *new_record(PyTypeObject *type, PyObject *args, PyObject *names)
{
    PyObject *constants, *operations, *operands, *outputs, *called;
    Py_ssize_t inputs, places, count = 0;
    static char *known[] = {"inputs",   "constants", "places", "operations",
                            "operands", "outputs",   "called", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, names, "nO!nOOOO!", known, &inputs, &PyTuple_Type,
                                     &constants, &places, &operations, &operands, &outputs,
                                     &PyTuple_Type, &called))
        return NULL;
    Record *self = (Record *)type->tp_alloc(type, 0);
    if (self == NULL)
        return NULL;
    self->called = Py_NewRef(called);
    self->inputs = inputs;
    self->places = places;
    self->constants = PyTuple_GET_SIZE(constants);
    int fine = inputs >= 0 && places > 0 && places < INT_MAX && inputs <= places &&
               self->constants <= places - inputs;
    if (fine && (self->constant = doubles(self->constants)) != NULL)
        for (Py_ssize_t k = 0; k < self->constants; k++) {
            PyObject *item = PyTuple_GET_ITEM(constants, k);
            fine = fine && PyFloat_CheckExact(item);
            self->constant[k] = fine ? PyFloat_AS_DOUBLE(item) : 0.0;
        }
    if (fine && !PyErr_Occurred())
        self->operand = read_integers(operands, &self->operands);
    if (fine && !PyErr_Occurred())
        self->output = read_integers(outputs, &self->outputs);
    if (fine && !PyErr_Occurred())
        self->operation = (Operation *)read_integers(operations, &count);
    if (fine && !PyErr_Occurred()) {
        const int numbers = (int)(sizeof(Operation) / sizeof(int));
        self->operations = count / numbers;
        fine = count % numbers == 0 && self->outputs > 0;
        for (Py_ssize_t k = 0; k < self->outputs; k++)
            fine = fine && among(self->output[k], places);
        self->alone = 1;
        for (Py_ssize_t k = 0; k < self->operations; k++) {
            const Operation *o = self->operation + k;
            fine = fine && is_inside(self, o);
            self->alone &= o->code != CALLED_FUNCTION && o->code != STEP_INSIDE;
        }
    }
    fine = fine && !PyErr_Occurred() && arrange(self);
    if (!fine && !PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "an operation names a place that is not there");
    if (PyErr_Occurred())
        Py_CLEAR(self);
    return (PyObject *)self;
}

static int visit_record(Record *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(self->called);
    return 0;
}

static int clear_record(Record *self)
{
    /* The operations refer to the callables by their position. */
    self->operations = self->runs = 0;
    Py_CLEAR(self->called);
    return 0;
}

static void free_record(Record *self)
{
    PyTypeObject *type = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    PyMem_Free(self->constant);
    PyMem_Free(self->operation);
    PyMem_Free(self->operand);
    PyMem_Free(self->output);
    PyMem_Free(self->arranged);
    PyMem_Free(self->run);
    PyMem_Free(self->listed);
    PyMem_Free(self->found);
    clear_record(self);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

static PyType_Slot record_slots[] = {
    {Py_tp_new, new_record},
    {Py_tp_dealloc, free_record},
    {Py_tp_traverse, visit_record},
    {Py_tp_clear, clear_record},
    {Py_tp_doc, "Record(inputs, constants, places, operations, operands, outputs, called)\n"
                "--\n\nA list of operations on floats and of comparisons that have to hold."},
    {0, NULL},
};

static PyType_Spec record_spec = {
    .name = "uncertis.core._compiled.Record",
    .basicsize = sizeof(Record),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = record_slots,
};

/* -- Paths: the records of one function ---------------------------------------------------- */

static PyObject *results_of(const Paths *self, const double *found)
{
    return self->scalar ? PyFloat_FromDouble(found[0])
                        : vector_to_tuple(found, self->outputs);
}

/* The floats of a vector; 0 if it is something else or has another length */
static int floats_of(PyObject *vector, Py_ssize_t length, double *into)
{
    if (length_of(vector) != length)
        return 0;
    PyObject *const *items = items_of(vector);
    for (Py_ssize_t k = 0; k < length; k++) {
        if (!PyFloat_CheckExact(items[k]))
            return 0;
        into[k] = PyFloat_AS_DOUBLE(items[k]);
    }
    return 1;
}

/* The floats of all arguments in a row; 0 if one of them is something else */
static int numbers_of(const Paths *self, PyObject *const *args, double *into)
{
    PyObject *const *lengths = items_of(self->shape);
    for (Py_ssize_t a = 0; a < PyTuple_GET_SIZE(self->shape); a++) {
        const Py_ssize_t length = PyLong_AsSsize_t(lengths[a]);
        if (length >= 0 && !floats_of(args[a], length, into))
            return 0;
        if (length < 0 && !PyFloat_CheckExact(args[a]))
            return 0;
        if (length < 0)
            *into = PyFloat_AS_DOUBLE(args[a]);
        into += length < 0 ? 1 : length;
    }
    return 1;
}

/* The results at a point, False if no record holds, True if one may hold and Python has to perform
 * one of its operations, or NULL. The numbers
 * are in the arguments of the function, or in one vector if there are none. */
static PyObject *ask(Paths *self, PyObject *const *args, PyObject *point)
{
    double few[32], *room = few;
    const Py_ssize_t numbers = self->inputs + self->outputs;
    if (numbers > 32 && (room = doubles(numbers)) == NULL)
        return NULL;
    PyObject *result = NULL;
    int status = args == NULL ? floats_of(point, self->inputs, room)
                              : numbers_of(self, args, room);
    if (status == 1)
        status = look_in_records(self, room, room + self->inputs, 0);
    if (status == 1)
        result = results_of(self, room + self->inputs);
    else if (status >= 0) {
        result = Py_NewRef(status == UNSURE ? Py_True : Py_False);
        COUNT_UP(passed_on[RECORD], 1);
    }
    if (status == 1 && result != NULL) {
        COUNT_UP(answered[RECORD], 1);
        COUNT_UP(self->uses, 1);
        if (kernel_mode() == CHECK) {
            PyObject *all = vector_to_tuple(room, self->inputs);
            if (all == NULL ||
                !confirmed("record", self->reference, &all, 1, NULL, result))
                Py_CLEAR(result);
            Py_XDECREF(all);
        }
    }
    if (room != few)
        PyMem_Free(room);
    return result;
}

static PyObject *call_paths(Paths *self, PyObject *const *args, size_t flags, PyObject *names)
{
    if (names != NULL && PyTuple_GET_SIZE(names) > 0) {
        PyErr_SetString(PyExc_TypeError, "a recorded function has no names of arguments");
        return NULL;
    }
    if (kernel_mode() == OFF)
        Py_RETURN_NONE;
    if (COUNT_OF(self->uses) + 1 >= COUNT_OF(self->check_at) ||
        PyVectorcall_NARGS(flags) != PyTuple_GET_SIZE(self->shape))
        Py_RETURN_FALSE;
#ifdef Py_GIL_DISABLED
    PyObject *few[8] = {NULL}, **own = few, *found = NULL;
    const Py_ssize_t count = PyTuple_GET_SIZE(self->shape);
    Py_ssize_t made = 0;
    if (count > 8 && (own = PyMem_Malloc(sizeof(*own) * (size_t)count)) == NULL)
        return PyErr_NoMemory();
    while (made < count && (own[made] = own_copy(args[made], 1)) != NULL)
        made++;
    if (made == count)
        found = ask(self, own, NULL);
    while (made > 0)
        Py_DECREF(own[--made]);
    if (own != few)
        PyMem_Free(own);
    return found;
#else
    return ask(self, args, NULL);
#endif
}

/* The same, also when the next comparison with the function is due */
static PyObject *run_now(Paths *self, PyObject *point)
{
    if (kernel_mode() == OFF)
        Py_RETURN_NONE;
    PyObject *own = own_copy(point, 1), *found = own == NULL ? NULL : ask(self, NULL, own);
    Py_XDECREF(own);
    return found;
}

/* along(first, last): the results at (*first, x) for the numbers x one after the other, up to
 * one for which Python has to call the function. The caller counts the uses. */
static PyObject *results_along(Paths *self, PyObject *const *args)
{
    if (kernel_mode() == OFF)
        Py_RETURN_NONE;
    const Py_ssize_t shared = self->inputs - 1, most = length_of(args[1]);
    if (!self->scalar || shared < 0 || most < 0)
        return PyTuple_New(0);
    double *room = doubles(self->inputs + self->outputs + most), work = 0.0;
    if (room == NULL)
        return NULL;
    double *found = room + self->inputs + self->outputs;
    int status = floats_of(args[0], shared, room);
    Py_ssize_t done = 0;
    /* A function that a record calls might change the list. */
    while (status == 1 && done < most && done < length_of(args[1])) {
        PyObject *next = items_of(args[1])[done];
        if (!PyFloat_CheckExact(next))
            break;
        room[shared] = PyFloat_AS_DOUBLE(next);
        status = go_on(&work, 50.0) ? run_paths(self, room, room + self->inputs, 0) : -1;
        if (status == 1)
            found[done++] = room[self->inputs];
    }
    PyObject *result = status < 0 ? NULL : vector_to_tuple(found, done);
    COUNT_UP(answered[RECORD], result == NULL ? 0 : done);
    PyMem_Free(room);
    return result;
}

static PyObject *run_along(Paths *self, PyObject *const *args, Py_ssize_t count)
{
    if (count != 2) {
        PyErr_SetString(PyExc_TypeError, "the first numbers and the last ones are needed");
        return NULL;
    }
    PyObject *own[2] = {own_copy(args[0], 1), own_copy(args[1], 1)};
    PyObject *found = own[0] == NULL || own[1] == NULL ? NULL : results_along(self, own);
    Py_XDECREF(own[0]);
    Py_XDECREF(own[1]);
    return found;
}

/* -- Many points ---------------------------------------------------------------------- */

#define TOGETHER 1024 /* so many points are read before they are run */

/* The points of a sequence, each with as many floats as the function has inputs less the
 * ``shared`` ones that are the same for all points */
typedef struct {
    Paths *paths;
    PyObject *points, *records;
    Py_ssize_t shared, operations;
    double *x, *found, *room;
    int alone;
} Batch;

static int start_batch(Batch *batch, Paths *paths, PyObject *points, PyObject *shared)
{
    const Py_ssize_t inputs = paths->inputs, outputs = paths->outputs;
    batch->paths = paths;
    batch->points = points;
    batch->shared = length_of(shared);
    if (batch->shared < 0 || batch->shared > inputs)
        return 0;
    batch->records = records_of(paths);
    batch->alone = 1;
    for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(batch->records); k++) {
        const Record *record = (const Record *)PyTuple_GET_ITEM(batch->records, k);
        batch->alone &= record->alone;
        batch->operations += record->operations;
    }
    batch->x = doubles((inputs + outputs) * TOGETHER);
    batch->room = doubles(batch->alone ? room_for(batch->records) : inputs + outputs);
    if (batch->x == NULL || batch->room == NULL)
        return 0;
    batch->found = batch->x + inputs * TOGETHER;
    double *last = batch->x + (inputs - batch->shared) * TOGETHER;
    for (Py_ssize_t i = 0; i < batch->shared; i++) {
        PyObject *item = items_of(shared)[i];
        if (!PyFloat_CheckExact(item))
            return 0;
        for (Py_ssize_t k = 0; k < TOGETHER; k++)
            last[i * TOGETHER + k] = PyFloat_AS_DOUBLE(item);
    }
    return 1;
}

static void end_batch(Batch *batch)
{
    Py_XDECREF(batch->records);
    PyMem_Free(batch->x);
    PyMem_Free(batch->room);
}

/* Run the points from ``start`` on, but not more than TOGETHER. The number of points with
 * results in front of the first one that Python has to handle, or -1 with an exception */
static Py_ssize_t run_batch(Batch *batch, Py_ssize_t start, Py_ssize_t stop)
{
    Paths *paths = batch->paths;
    const Py_ssize_t own = paths->inputs - batch->shared;
    Py_ssize_t count = 0;
    for (; count < TOGETHER && start + count < stop; count++) {
        /* A function that a record calls might change the list. */
        if (start + count >= length_of(batch->points))
            break;
        PyObject *point = items_of(batch->points)[start + count];
        int fine = length_of(point) == own;
        for (Py_ssize_t i = 0; fine && i < own; i++) {
            PyObject *item = items_of(point)[i];
            fine = PyFloat_CheckExact(item);
            if (fine)
                batch->x[i * TOGETHER + count] = PyFloat_AS_DOUBLE(item);
        }
        if (!fine)
            break;
    }
    if (count == 0 || PyTuple_GET_SIZE(batch->records) == 0)
        return 0;
    Py_ssize_t done = 0;
    if (batch->alone) {
        UNLOCKED_IF((double)count * (double)batch->operations > LONG_WORK,
                    done = run_columns(batch->records, batch->x, count, TOGETHER,
                                       batch->found, batch->room));
        return done;
    }
    double work = 0.0;
    for (; done < count; done++) {
        for (Py_ssize_t i = 0; i < paths->inputs; i++)
            batch->room[i] = batch->x[i * TOGETHER + done];
        const int status = go_on(&work, 50.0)
                               ? run_paths(paths, batch->room, batch->room + paths->inputs, 0)
                               : -1;
        if (status < 0)
            return -1;
        if (status == 0)
            break;
        for (Py_ssize_t j = 0; j < paths->outputs; j++)
            batch->found[j * TOGETHER + done] = batch->room[paths->inputs + j];
    }
    return done;
}

/* The results at a point of a batch */
static PyObject *results_at(const Batch *batch, Py_ssize_t k)
{
    const Paths *paths = batch->paths;
    if (paths->scalar)
        return PyFloat_FromDouble(batch->found[k]);
    PyObject *made = PyTuple_New(paths->outputs);
    for (Py_ssize_t j = 0; made != NULL && j < paths->outputs; j++) {
        PyObject *value = PyFloat_FromDouble(batch->found[j * TOGETHER + k]);
        if (value == NULL)
            Py_CLEAR(made);
        else
            PyTuple_SET_ITEM(made, j, value);
    }
    return made;
}

/* Put the results of the first points of a batch into lists: one list with the results of
 * every point, or a list for each result. In the second case infinite and missing results are
 * left to Python. The number of points that were entered, or -1 with an exception */
static Py_ssize_t enter(const Batch *batch, Py_ssize_t count, PyObject *into, int apart)
{
    for (Py_ssize_t k = 0; k < count; k++) {
        const Py_ssize_t outputs = apart ? batch->paths->outputs : 1;
        for (Py_ssize_t j = 0; apart && j < outputs; j++)
            if (!is_finite(batch->found[j * TOGETHER + k]))
                return k;
        for (Py_ssize_t j = 0; j < outputs; j++) {
            PyObject *value = apart ? PyFloat_FromDouble(batch->found[j * TOGETHER + k])
                                    : results_at(batch, k);
            const int done =
                value == NULL ? -1 : PyList_Append(apart ? items_of(into)[j] : into, value);
            Py_XDECREF(value);
            if (done < 0)
                return -1;
        }
    }
    return count;
}

/* many(points, shared, start, stop): a list with the results at the points from ``start`` on,
 * up to ``stop`` or to one for which Python has to call the function. The numbers in
 * ``shared`` are the last inputs of all points. The caller counts the uses.
 *
 * enter(points, shared, start, stop, columns): the same with a list for each result; returns
 * the position at which it ended. */
static PyObject *run_many(Paths *self, PyObject *const *args, Py_ssize_t count)
{
    const int apart = count == 5;
    Py_ssize_t start, stop, at;
    if (count < 4 || count > 5 || !load_count(args[2], &start) ||
        !load_count(args[3], &stop) || length_of(args[0]) < 0 ||
        (apart && (!PyTuple_CheckExact(args[4]) || PyTuple_GET_SIZE(args[4]) != self->outputs))) {
        PyErr_SetString(PyExc_TypeError, "a list of points, the shared numbers, two positions "
                                         "and lists for the results are needed");
        return NULL;
    }
    for (Py_ssize_t j = 0; apart && j < self->outputs; j++)
        if (!PyList_CheckExact(PyTuple_GET_ITEM(args[4], j))) {
            PyErr_SetString(PyExc_TypeError, "a list for each result is needed");
            return NULL;
        }
    PyObject *points = own_copy(args[0], 2), *shared = own_copy(args[1], 1);
    PyObject *into = apart ? Py_NewRef(args[4]) : PyList_New(0);
    Batch batch;
    memset(&batch, 0, sizeof batch);
    double work = 0.0;
    int fine = points != NULL && shared != NULL && into != NULL && kernel_mode() != OFF &&
               start_batch(&batch, self, points, shared);
    at = start;
    while (fine && at < stop) {
        const Py_ssize_t done = run_batch(&batch, at, stop);
        const Py_ssize_t entered = done > 0 ? enter(&batch, done, into, apart) : done;
        if (entered > 0)
            at += entered;
        fine = entered == TOGETHER && go_on(&work, 50.0 * TOGETHER);
    }
    end_batch(&batch);
    COUNT_UP(answered[RECORD], at - start);
    PyObject *result = PyErr_Occurred() ? NULL : apart ? PyLong_FromSsize_t(at) : Py_NewRef(into);
    Py_XDECREF(points);
    Py_XDECREF(shared);
    Py_XDECREF(into);
    return result;
}

/* central(point, steps): the central differences of all results around a point, one row for
 * each result, or the only row of a function that returns a number. None where no record holds
 * on both sides of every coordinate with finite results. The caller counts the uses. */
static PyObject *differences(Paths *self, PyObject *const *args)
{
    const Py_ssize_t n = self->inputs, m = self->outputs;
    double *x = doubles((2 + m) * n + 1), work = 0.0;
    if (x == NULL)
        return NULL;
    double *h = x + n, *rows = h + n;
    int fine = n > 0 && kernel_mode() != OFF && floats_of(args[0], n, x) == 1 &&
               floats_of(args[1], n, h) == 1;
    for (Py_ssize_t i = 0; fine && i < n; i++)
        fine = fabs(h[i]) > 0.0;
    PyObject *records = records_of(self), *result = NULL;
    int found = 0;
    for (Py_ssize_t k = 0; fine && !found && k < PyTuple_GET_SIZE(records); k++) {
        const Record *record = (const Record *)PyTuple_GET_ITEM(records, k);
        const double size = (double)ABREAST * (double)record->operations;
        if (!record->alone)
            continue;
        double *room = doubles((ABREAST + 1) * record->places);
        if (room == NULL)
            break;
        uint64_t *own = (uint64_t *)(room + ABREAST * record->places);
        found = 1;
        for (Py_ssize_t first = 0; found && first < n; first += PAIRS) {
            fine = found = go_on(&work, size);
            if (fine)
                UNLOCKED_IF(size > LONG_WORK,
                            found = run_differences(record, x, h, first, rows, room, own));
        }
        PyMem_Free(room);
    }
    if (found) {
        COUNT_UP(answered[RECORD], 2 * n);
        result = self->scalar ? vector_to_tuple(rows, n) : table_to_tuple(rows, m, n);
    } else if (!PyErr_Occurred())
        result = Py_NewRef(Py_None);
    Py_DECREF(records);
    PyMem_Free(x);
    return result;
}

static PyObject *run_central(Paths *self, PyObject *const *args, Py_ssize_t count)
{
    if (count != 2) {
        PyErr_SetString(PyExc_TypeError, "a point and its steps are needed");
        return NULL;
    }
    PyObject *own[2] = {own_copy(args[0], 1), own_copy(args[1], 1)};
    PyObject *found = own[0] == NULL || own[1] == NULL ? NULL : differences(self, own);
    Py_XDECREF(own[0]);
    Py_XDECREF(own[1]);
    return found;
}

static PyObject *add_record(Paths *self, PyObject *given)
{
    Record *record = (Record *)given;
    if (Py_TYPE(given) != record_type || record->inputs != self->inputs ||
        record->outputs > self->outputs) {
        PyErr_SetString(PyExc_ValueError, "a record with the same number of inputs and not "
                                          "more results is needed");
        return NULL;
    }
    /* Loops over many points know no results that are missing. */
    if (record->outputs < self->outputs)
        record->alone = 0;
    int done = 0;
    while (done == 0) {
        PyObject *known = records_of(self);
        done = replace_records(self, known, with_front(known, given, -1));
        Py_DECREF(known);
    }
    return done < 0 ? NULL : Py_NewRef(Py_None);
}

static PyObject *new_paths(PyTypeObject *type, PyObject *args, PyObject *names)
{
    PyObject *shape, *reference;
    Py_ssize_t inputs = 0, outputs;
    int scalar;
    static char *known[] = {"shape", "outputs", "scalar", "reference", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, names, "O!npO", known, &PyTuple_Type, &shape,
                                     &outputs, &scalar, &reference))
        return NULL;
    for (Py_ssize_t a = 0; a < PyTuple_GET_SIZE(shape); a++) {
        PyObject *length = PyTuple_GET_ITEM(shape, a);
        const long numbers = PyLong_CheckExact(length) ? PyLong_AsLong(length) : -2;
        if (numbers < -1 || numbers > INT_MAX / 2 - inputs || PyErr_Occurred()) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_ValueError, "a length or -1 is needed in the shape");
            return NULL;
        }
        inputs += numbers < 0 ? 1 : numbers;
    }
    if (outputs < 1 || outputs > INT_MAX / 2) {
        PyErr_SetString(PyExc_ValueError, "a function needs at least one result");
        return NULL;
    }
    Paths *self = (Paths *)type->tp_alloc(type, 0);
    if (self == NULL)
        return NULL;
    self->vectorcall = (vectorcallfunc)call_paths;
    self->inputs = inputs;
    self->outputs = outputs;
    self->scalar = scalar;
    self->check_at = 1;
    self->shape = Py_NewRef(shape);
    self->reference = Py_NewRef(reference);
    self->records = PyTuple_New(0);
    if (self->records == NULL)
        Py_CLEAR(self);
    return (PyObject *)self;
}

static int visit_paths(Paths *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(self->shape);
    Py_VISIT(self->reference);
    Py_VISIT(self->records);
    return 0;
}

static int clear_paths(Paths *self)
{
    Py_SETREF(self->reference, Py_NewRef(Py_None));
    Py_SETREF(self->records, PyTuple_New(0)); /* there is only one empty tuple */
    return 0;
}

static void free_paths(Paths *self)
{
    PyTypeObject *type = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    Py_XDECREF(self->reference);
    Py_XDECREF(self->records);
    Py_XDECREF(self->shape);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

static PyMemberDef paths_members[] = {
    {"__vectorcalloffset__", T_PYSSIZET, offsetof(Paths, vectorcall), READONLY, NULL},
    {"uses", T_ULONGLONG, offsetof(Paths, uses), 0, "how often a record gave the results"},
    {"check_at", T_ULONGLONG, offsetof(Paths, check_at), 0,
     "number of the use at which Python compares the results with the function"},
    {NULL},
};

static PyMethodDef paths_methods[] = {
    {"add", (PyCFunction)(void (*)(void))add_record, METH_O,
     "add(record)\n--\n\nPut a record in front of the others."},
    {"run", (PyCFunction)(void (*)(void))run_now, METH_O,
     "run(point)\n--\n\nReturn the results also when a comparison is due."},
    {"along", (PyCFunction)(void (*)(void))run_along, METH_FASTCALL,
     "along(first, last)\n--\n\nReturn the results at (*first, x) for the numbers x in last, up "
     "to one for\nwhich the function has to be called."},
    {"many", (PyCFunction)(void (*)(void))run_many, METH_FASTCALL,
     "many(points, shared, start, stop)\n--\n\nReturn the results at (*point, *shared) for the "
     "points from start to stop, up to\none for which the function has to be called."},
    {"enter", (PyCFunction)(void (*)(void))run_many, METH_FASTCALL,
     "enter(points, shared, start, stop, columns)\n--\n\nAppend the results to one list each "
     "and return the position of the first point\nwithout finite results."},
    {"central", (PyCFunction)(void (*)(void))run_central, METH_FASTCALL,
     "central(point, steps)\n--\n\nReturn the central differences around a point, or None if "
     "single results are needed."},
    {"survey", (PyCFunction)(void (*)(void))run_survey, METH_FASTCALL,
     "survey(state, lower, laws, inverses, shared, size, limits, digits)\n--\n\nDraw points and "
     "return sums and counts of their outputs."},
    {NULL},
};

static PyType_Slot paths_slots[] = {
    {Py_tp_new, new_paths},
    {Py_tp_dealloc, free_paths},
    {Py_tp_traverse, visit_paths},
    {Py_tp_clear, clear_paths},
    {Py_tp_call, PyVectorcall_Call},
    {Py_tp_members, paths_members},
    {Py_tp_methods, paths_methods},
    {Py_tp_doc, "Paths(shape, outputs, scalar, reference)\n--\n\n"
                "The records of one function. The shape has the length of every argument, or\n"
                "-1 for a number. A call with the arguments returns the results, False if the\n"
                "function has to be called, or None if kernels are off."},
    {0, NULL},
};

static PyType_Spec paths_spec = {
    .name = "uncertis.core._compiled.Paths",
    .basicsize = sizeof(Paths),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC |
             Py_TPFLAGS_IMMUTABLETYPE,
    .slots = paths_slots,
};

/* -- Initial value problems with a fixed step ------------------------------------------------ */

enum method { EULER, HEUN, CLASSICAL };

/* The rates f(t, y) of a system with ``size`` states, and room for one step */
typedef struct {
    Paths *rates;
    Py_ssize_t size;
    enum method method;
    double h, *in, *q, *r, *s, *middle;
} System;

static int rates_at(const System *system, double t, const double *y, double *k)
{
    system->in[0] = t;
    memcpy(system->in + 1, y, sizeof(double) * (size_t)system->size);
    return run_paths(system->rates, system->in, k, 0);
}

/* The state after a step from (t, y) with the rates k there; the formulas and their order
 * are those of ``_advance`` in uncertis.numerics.ode.fixed_step. 0 if Python has to look, also
 * for a state that is not finite. */
static int advance(const System *system, double t, const double *y, const double *k,
                   double *new)
{
    const Py_ssize_t n = system->size;
    const double h = system->h, half = 0.5 * h, sixth = h / 6.0;
    double *q = system->q, *r = system->r, *s = system->s, *at = system->middle;
    int status = 1;
    switch (system->method) {
    case EULER:
        for (Py_ssize_t i = 0; i < n; i++)
            new[i] = y[i] + h * k[i];
        break;
    case HEUN:
        for (Py_ssize_t i = 0; i < n; i++)
            at[i] = y[i] + h * k[i];
        if ((status = rates_at(system, t + h, at, q)) != 1)
            return status;
        for (Py_ssize_t i = 0; i < n; i++)
            new[i] = y[i] + half * (k[i] + q[i]);
        break;
    default:
        for (Py_ssize_t i = 0; i < n; i++)
            at[i] = y[i] + half * k[i];
        if ((status = rates_at(system, t + half, at, q)) != 1)
            return status;
        for (Py_ssize_t i = 0; i < n; i++)
            at[i] = y[i] + half * q[i];
        if ((status = rates_at(system, t + half, at, r)) != 1)
            return status;
        for (Py_ssize_t i = 0; i < n; i++)
            at[i] = y[i] + h * r[i];
        if ((status = rates_at(system, t + h, at, s)) != 1)
            return status;
        for (Py_ssize_t i = 0; i < n; i++)
            new[i] = y[i] + sixth * (k[i] + 2.0 * q[i] + 2.0 * r[i] + s[i]);
    }
    for (Py_ssize_t i = 0; i < n; i++)
        status = status && is_finite(new[i]);
    return status;
}

/* Room for a system and ``more`` further vectors; 0 with an exception */
static double *prepare(System *system, Paths *rates, int method, double h, Py_ssize_t more)
{
    const Py_ssize_t n = rates->outputs;
    double *room = doubles((5 + more) * n + 1);
    if (room == NULL)
        return NULL;
    system->rates = rates;
    system->size = n;
    system->method = (enum method)method;
    system->h = h;
    system->in = room;
    system->q = room + n + 1;
    system->r = system->q + n;
    system->s = system->r + n;
    system->middle = system->s + n;
    return room;
}

/* The work of one step, for go_on */
static double work_of(const System *system)
{
    PyObject *records = records_of(system->rates);
    double most = 1.0;
    for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(records); k++)
        most = fmax(most, (double)((Record *)PyTuple_GET_ITEM(records, k))->operations);
    Py_DECREF(records);
    return 4.0 * most + 20.0 * (double)system->size;
}

static int is_system(PyObject *rates, PyObject *state)
{
    return Py_TYPE(rates) == paths_type && ((Paths *)rates)->outputs == length_of(state) &&
           ((Paths *)rates)->inputs == length_of(state) + 1;
}

/* Add a time and a state to two lists; -1 with an exception */
static int keep(PyObject *times, PyObject *states, double t, const double *y, Py_ssize_t n)
{
    PyObject *time = PyFloat_FromDouble(t), *state = vector_to_tuple(y, n);
    const int status = time != NULL && state != NULL && PyList_Append(times, time) == 0 &&
                               PyList_Append(states, state) == 0
                           ? 1
                           : -1;
    Py_XDECREF(time);
    Py_XDECREF(state);
    return status;
}

/* The steps after ``done`` of ``integrate_fixed_step``, until ``last`` or until a step that
 * Python has to look at. The times and the states after them, or None. */
static PyObject *steps_of(PyObject *module, PyObject *args)
{
    PyObject *rates, *state;
    int method;
    double start, t, h, work = 0.0;
    Py_ssize_t done, last;
    System system;
    (void)module;
    if (!PyArg_ParseTuple(args, "OidndOdn", &rates, &method, &start, &done, &t, &state, &h,
                          &last))
        return NULL;
    if (kernel_mode() == OFF || !is_system(rates, state) || done < 0 || method < EULER ||
        method > CLASSICAL)
        Py_RETURN_NONE;
    double *room = prepare(&system, (Paths *)rates, method, h, 3);
    if (room == NULL)
        return NULL;
    const Py_ssize_t n = system.size;
    double *y = system.middle + n, *new = y + n, *k = new + n;
    const double each = work_of(&system);
    PyObject *times = PyList_New(0), *states = PyList_New(0), *result = NULL;
    int status = times == NULL || states == NULL ? -1 : load_vector(state, n, y, 0);
    for (Py_ssize_t index = done + 1; status == 1 && index <= last; index++) {
        const double after = start + (double)index * h;
        if (after == t)
            break;
        if (!go_on(&work, each))
            status = -1;
        if (status == 1)
            status = rates_at(&system, t, y, k);
        if (status == 1)
            status = advance(&system, t, y, k, new);
        if (status == 1)
            status = keep(times, states, after, new, n);
        memcpy(y, new, sizeof(double) * (size_t)n);
        t = after;
    }
    PyMem_Free(room);
    if (status >= 0) {
        result = PyTuple_Pack(2, times, states);
        (PyList_GET_SIZE(times) > 0 ? answered : passed_on)[STEPS]++;
    }
    Py_XDECREF(times);
    Py_XDECREF(states);
    return result;
}

/* Whether the samples of the event function show a dip to zero inside of a step that ends
 * above zero: the decision of ``_judge_samples`` in uncertis.numerics.ode.fixed_step */
static int dips(const double *seen, int count)
{
    for (int k = 0; k < count; k++)
        if (seen[k] <= 0.0)
            return 1;
    for (int k = 0; k + 2 < count; k++) {
        const double a = seen[k], b = seen[k + 1], c = seen[k + 2];
        const double curvature = c - 2.0 * b + a;
        if (curvature > 0.0 && fabs((c - a) / (2.0 * curvature)) < 1.0 &&
            b - square(c - a) / (8.0 * curvature) < 0.0)
            return 1;
    }
    return 0;
}

/* The loop of ``integrate_to_event`` after ``count`` steps, until the event, until the last
 * step or until a step that Python has to look at. The result is that of the written-out
 * loop in uncertis.numerics.ode._event_loop with the points of the path, or None. */
static PyObject *steps_before(PyObject *module, PyObject *args)
{
    PyObject *rates, *event, *state, *slope, *places, *path = NULL, *result = NULL;
    int method, with_path;
    double start, t, h, g, far_from_zero, value, work = 0.0;
    Py_ssize_t count, last;
    System system;
    (void)module;
    if (!PyArg_ParseTuple(args, "OOidndOOddnOdp", &rates, &event, &method, &start, &count, &t,
                          &state, &slope, &g, &h, &last, &places, &far_from_zero, &with_path))
        return NULL;
    const Py_ssize_t samples = length_of(places);
    if (kernel_mode() == OFF || !is_system(rates, state) || length_of(slope) != length_of(state) ||
        Py_TYPE(event) != paths_type || ((Paths *)event)->inputs != ((Paths *)rates)->inputs ||
        ((Paths *)event)->outputs != 1 || samples < 0 || samples > INT_MAX / 8 || count < 0 ||
        method < EULER || method > CLASSICAL)
        Py_RETURN_NONE;
    double *room = prepare(&system, (Paths *)rates, method, h, 5);
    double *weights = room == NULL ? NULL : doubles(6 * (samples + 1));
    if (weights == NULL) {
        PyMem_Free(room);
        return NULL;
    }
    const Py_ssize_t n = system.size;
    double *y = system.middle + n, *new = y + n, *k = new + n, *l = k + n, *at = l + n;
    double *seen = weights + 5 * samples;
    const double each = work_of(&system) + 20.0 * (double)(samples * n);
    int status = load_vector(state, n, y, 0) && load_vector(slope, n, k, 0), found = 0;
    for (Py_ssize_t j = 0; status == 1 && j < samples; j++)
        status = load_vector(items_of(places)[j], 5, weights + 5 * j, 0);
    if (status == 1 && with_path && (path = PyList_New(0)) == NULL)
        status = -1;
    double after = t, reached = g;
    const Py_ssize_t before_the_first = count;
    while (status == 1 && !found && count < last) {
        after = start + (double)(count + 1) * h;
        if (after == t)
            break;
        if (!go_on(&work, each)) {
            status = -1;
            break;
        }
        if ((status = advance(&system, t, y, k, new)) != 1)
            break;
        system.in[0] = after;
        memcpy(system.in + 1, new, sizeof(double) * (size_t)n);
        status = run_paths((Paths *)event, system.in, &reached, 0);
        if (status != 1 || !is_finite(reached)) {
            status = status < 0 ? -1 : 0;
            break;
        }
        found = reached <= 0.0;
        if (!found) {
            if ((status = rates_at(&system, after, new, l)) != 1)
                break;
            double low = g < reached ? g : reached, high = g < reached ? reached : g;
            seen[0] = g;
            for (Py_ssize_t j = 0; status == 1 && j < samples; j++) {
                const double *w = weights + 5 * j;
                for (Py_ssize_t i = 0; i < n; i++)
                    at[i] = w[1] * y[i] + w[2] * k[i] + w[3] * new[i] + w[4] * l[i];
                system.in[0] = t + w[0];
                memcpy(system.in + 1, at, sizeof(double) * (size_t)n);
                status = run_paths((Paths *)event, system.in, &value, 0);
                if (status == 1 && !is_finite(value))
                    status = 0;
                seen[j + 1] = value;
                low = value < low ? value : low;
                high = value > high ? value : high;
            }
            seen[samples + 1] = reached;
            if (status == 1 && samples > 0 && !(low > far_from_zero * (high - low)) &&
                dips(seen, (int)samples + 2))
                status = 0;
            if (status != 1)
                break;
        }
        if (path != NULL) {
            PyObject *line = vector_to_tuple(new, n);
            PyObject *point = line == NULL ? NULL : Py_BuildValue("(dN)", after, line);
            if (point == NULL || PyList_Append(path, point) < 0)
                status = -1;
            Py_XDECREF(point);
            if (status != 1)
                break;
        }
        count++;
        if (found)
            break;
        t = after;
        g = reached;
        memcpy(y, new, sizeof(double) * (size_t)n);
        memcpy(k, l, sizeof(double) * (size_t)n);
    }
    if (status >= 0) {
        (count > before_the_first ? answered : passed_on)[STEPS]++;
        PyObject *before = vector_to_list(y, n), *rate = vector_to_list(k, n);
        PyObject *then = found ? vector_to_list(new, n) : Py_NewRef(Py_None);
        PyObject *points = path == NULL ? Py_NewRef(Py_None) : Py_NewRef(path);
        if (before == NULL || rate == NULL || then == NULL) {
            Py_XDECREF(before);
            Py_XDECREF(rate);
            Py_XDECREF(then);
            Py_DECREF(points);
        } else if (found)
            result = Py_BuildValue("n(dNNd)(dNd)N", count, t, before, rate, g, after, then,
                                   reached, points);
        else
            result = Py_BuildValue("n(dNNd)NN", count, t, before, rate, g, then, points);
    }
    Py_XDECREF(path);
    PyMem_Free(weights);
    PyMem_Free(room);
    return result;
}

/* -- The module ---------------------------------------------------------------------------- */

static PyObject *fixed_steps(PyObject *module, PyObject *args)
{
    PyObject *own = own_copy(args, 2), *result = own == NULL ? NULL : steps_of(module, own);
    Py_XDECREF(own);
    return result;
}

static PyObject *steps_to_event(PyObject *module, PyObject *args)
{
    PyObject *own = own_copy(args, 2), *result = own == NULL ? NULL : steps_before(module, own);
    Py_XDECREF(own);
    return result;
}

static PyMethodDef replay_methods[] = {
    {"fixed_steps", fixed_steps, METH_VARARGS,
     "fixed_steps(rates, method, start, done, time, state, step, last)\n--\n\nReturn the "
     "times and states after the next steps, or None if kernels are off."},
    {"steps_to_event", steps_to_event, METH_VARARGS,
     "steps_to_event(rates, event, method, start, count, time, state, slope, value, step, "
     "last, places, far, with_path)\n--\n\nReturn what the written-out loop returns, and "
     "the path; None if kernels are off."},
    {NULL},
};

int add_replay(PyObject *module)
{
    PyObject *codes = PyDict_New();
    for (int k = 0; codes != NULL && k < REPLAYED; k++) {
        PyObject *number = PyLong_FromLong(k);
        if (number == NULL || PyDict_SetItemString(codes, names_of_operations[k], number) < 0)
            Py_CLEAR(codes);
        Py_XDECREF(number);
    }
    record_type = (PyTypeObject *)PyType_FromModuleAndSpec(module, &record_spec, NULL);
    paths_type = (PyTypeObject *)PyType_FromModuleAndSpec(module, &paths_spec, NULL);
    const int fine = codes != NULL && record_type != NULL && paths_type != NULL &&
                     PyModule_AddObjectRef(module, "REPLAYED", codes) == 0 &&
                     PyModule_AddType(module, record_type) == 0 &&
                     PyModule_AddType(module, paths_type) == 0 &&
                     PyModule_AddFunctions(module, replay_methods) == 0;
    Py_XDECREF(codes);
    return fine ? 0 : -1;
}
