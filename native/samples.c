/* Points of a study: designs, and the way from random numbers to the inputs of a model */
#include "exact.h"
#include "laws.h"

#define ROOT_OF_TWO 0x1.6a09e667f3bcdp+0

/* A new tuple of floats. The collector of garbage need not look at it: it takes tuples of
 * floats off its list as soon as it meets them, and here there are millions. */
static PyObject *row_of(const double *from, Py_ssize_t size)
{
    PyObject *row = vector_to_tuple(from, size);
    if (row != NULL && size > 0)
        PyObject_GC_UnTrack(row);
    return row;
}

/* -- From random numbers to inputs -------------------------------------------------------- */

typedef struct {
    int known;
    Law law;
    PyObject *quantile, *survival; /* the methods of the law; the second one may be None */
} Input;

/* The value of a Python function of one float as a float; 0 with an exception */
static int ask(PyObject *function, double argument, double *value)
{
    PyObject *given = PyFloat_FromDouble(argument);
    PyObject *found = given == NULL ? NULL : PyObject_CallOneArg(function, given);
    Py_XDECREF(given);
    if (found == NULL)
        return 0;
    *value = PyFloat_CheckExact(found) ? PyFloat_AS_DOUBLE(found) : PyFloat_AsDouble(found);
    Py_DECREF(found);
    return !(*value == -1.0 && PyErr_Occurred());
}

/* The quantile, or the point with a given upper tail; from Python where the C code does not
 * know the law or steps aside */
static int input_at(Input *input, double p, int upper, double *x)
{
    if (input->known && law_quantile(&input->law, p, upper, x))
        return 1;
    return ask(upper ? input->survival : input->quantile, p, x);
}

/* The input that belongs to a value of its normal variable */
static int input_from_latent(Input *input, double z, double *x)
{
    if (z > 0.0 && input->survival != Py_None) {
        const double q = 0.5 * library_erfc(z / ROOT_OF_TWO);
        return input_at(input, q < 1e-300 ? 1e-300 : q, 1, x);
    }
    const double p = 0.5 * library_erfc(-z / ROOT_OF_TWO), above = 1.0 - 0x1p-53;
    return input_at(input, p < 1e-300 ? 1e-300 : p > above ? above : p, 0, x);
}

/* The inputs from (family, parameters) or None, and from pairs of methods */
static Input *load_inputs(PyObject *laws, PyObject *inverses, Py_ssize_t size)
{
    if (length_of(laws) != size || length_of(inverses) != size)
        return NULL;
    Input *inputs = PyMem_Calloc((size_t)size, sizeof(*inputs));
    for (Py_ssize_t k = 0; inputs != NULL && k < size; k++) {
        PyObject *known = items_of(laws)[k], *pair = items_of(inverses)[k];
        if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2) {
            PyMem_Free(inputs);
            return NULL;
        }
        inputs[k].quantile = PyTuple_GET_ITEM(pair, 0);
        inputs[k].survival = PyTuple_GET_ITEM(pair, 1);
        inputs[k].known =
            PyTuple_CheckExact(known) && PyTuple_GET_SIZE(known) == 2 &&
            load_law(PyTuple_GET_ITEM(known, 0), PyTuple_GET_ITEM(known, 1), &inputs[k].law);
    }
    return inputs;
}

/* One point in place: random numbers or normal variables become inputs. ``lower`` is the
 * factor of the correlations, or NULL. -1 with an exception, 0 if Python has to do it */
static int to_inputs(Input *inputs, const double *lower, Py_ssize_t size, int unit, double *x,
                     double *room)
{
    if (unit) {
        for (Py_ssize_t k = 0; k < size; k++)
            if (!(x[k] > 0.0 && x[k] < 1.0))
                return 0;
        if (lower == NULL) {
            for (Py_ssize_t k = 0; k < size; k++)
                if (!input_at(inputs + k, x[k], 0, x + k))
                    return -1;
            return 1;
        }
        for (Py_ssize_t k = 0; k < size; k++)
            x[k] = normal_quantile(x[k], 0.0, 1.0);
    }
    const double *latent = x;
    if (lower != NULL) {
        for (Py_ssize_t k = 0; k < size; k++)
            if (!dot_rounded_once(lower + k * size, x, size, room + k) || !moderate(room[k]))
                return 0;
        latent = room;
    }
    for (Py_ssize_t k = 0; k < size; k++)
        if (!input_from_latent(inputs + k, latent[k], x + k))
            return -1;
    return 1;
}

/* (points, unit, lower, laws, inverses): the inputs that belong to the points */
static PyObject *run_physical_points(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t points = names == NULL && count == 5 ? length_of(args[0]) : -1;
    const Py_ssize_t size = points < 0 ? -1 : length_of(args[4]);
    if (size < 1 || size > 10000 || !PyBool_Check(args[1]))
        return NULL;
    Table lower = {0, 0, NULL};
    double *x = doubles(2 * size), work = 0.0;
    Input *inputs = x == NULL ? NULL : load_inputs(args[3], args[4], size);
    int status = inputs != NULL;
    if (status && args[2] != Py_None)
        status = load_table(args[2], &lower, 1) && lower.rows == size && lower.columns == size;
    PyObject *found = status == 1 ? PyTuple_New(points) : NULL;
    status = found != NULL;
    for (Py_ssize_t k = 0; status == 1 && k < points; k++) {
        status = load_vector(items_of(args[0])[k], size, x, 1) &&
                 go_on(&work, 100.0 * (double)size);
        if (status == 1)
            status = to_inputs(inputs, lower.at, size, args[1] == Py_True, x, x + size);
        PyObject *row = status == 1 ? row_of(x, size) : NULL;
        if (row != NULL)
            PyTuple_SET_ITEM(found, k, row);
        else
            status = 0;
    }
    if (status != 1)
        Py_CLEAR(found); /* what a law raises is the error that Python would report */
    PyMem_Free(lower.at);
    PyMem_Free(inputs);
    PyMem_Free(x);
    return found;
}

/* -- Runs of a model ---------------------------------------------------------------------- */

/* (points, dimension): whether all points are tuples of so many finite floats */
static PyObject *run_are_vectors(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 2 || !PyTuple_CheckExact(args[0]) || !PyLong_CheckExact(args[1]))
        return NULL;
    const Py_ssize_t points = PyTuple_GET_SIZE(args[0]), size = PyLong_AsSsize_t(args[1]);
    if (size == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return NULL;
    }
    for (Py_ssize_t k = 0; k < points; k++) {
        PyObject *point = PyTuple_GET_ITEM(args[0], k);
        if (!PyTuple_CheckExact(point) || PyTuple_GET_SIZE(point) != size)
            Py_RETURN_FALSE;
        for (Py_ssize_t i = 0; i < size; i++) {
            PyObject *value = PyTuple_GET_ITEM(point, i);
            if (!PyFloat_CheckExact(value) || !isfinite(PyFloat_AS_DOUBLE(value)))
                Py_RETURN_FALSE;
        }
    }
    Py_RETURN_TRUE;
}

/* The exception that is set, with its traceback, as a new reference */
static PyObject *raised(void)
{
#if PY_VERSION_HEX >= 0x030C0000
    return PyErr_GetRaisedException();
#else
    PyObject *type, *value, *trace;
    PyErr_Fetch(&type, &value, &trace);
    PyErr_NormalizeException(&type, &value, &trace);
    if (value != NULL && trace != NULL)
        PyException_SetTraceback(value, trace);
    Py_XDECREF(type);
    Py_XDECREF(trace);
    return value;
#endif
}

/* The outputs that are wanted, appended to the columns. 1; 0 if one is no finite float or
 * missing, and then nothing was appended; -1 with an exception */
static int enter(PyObject *output, PyObject *wanted, PyObject *columns)
{
    const Py_ssize_t size = PyTuple_GET_SIZE(wanted);
    for (int entering = 0; entering < 2; entering++)
        for (Py_ssize_t k = 0; k < size; k++) {
            PyObject *value = PyDict_GetItemWithError(output, PyTuple_GET_ITEM(wanted, k));
            if (value == NULL)
                return PyErr_Occurred() ? -1 : 0;
            if (!PyFloat_CheckExact(value) || !isfinite(PyFloat_AS_DOUBLE(value)))
                return 0;
            if (entering && PyList_Append(PyTuple_GET_ITEM(columns, k), value) < 0)
                return -1;
        }
    return 1;
}

/* model_runs(function, names, fixed, wanted, points, start, stop, columns): see _next_runs in
 * uq/modeling/_runs.py. The function gets a new mapping for every point: it may keep it. */
static PyObject *model_runs(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module;
    if (count != 8 || !PyTuple_CheckExact(args[1]) || !PyDict_CheckExact(args[2]) ||
        !PyTuple_CheckExact(args[3]) || !PyTuple_CheckExact(args[4]) ||
        !PyLong_CheckExact(args[5]) || !PyLong_CheckExact(args[6]) || !PyTuple_CheckExact(args[7]))
        goto wrong;
    PyObject *function = args[0], *names = args[1], *wanted = args[3], *points = args[4];
    PyObject *columns = args[7];
    const Py_ssize_t size = PyTuple_GET_SIZE(names), outputs = PyTuple_GET_SIZE(wanted);
    const Py_ssize_t start = PyLong_AsSsize_t(args[5]), stop = PyLong_AsSsize_t(args[6]);
    if (start < 0 || stop < start || stop > PyTuple_GET_SIZE(points) ||
        PyTuple_GET_SIZE(columns) != outputs)
        goto wrong;
    for (Py_ssize_t k = 0; k < outputs; k++)
        if (!PyList_CheckExact(PyTuple_GET_ITEM(columns, k)))
            goto wrong;
    /* The names in their order, and behind them the fixed parameters */
    PyObject *pattern = PyDict_New(), *result = NULL;
    for (Py_ssize_t k = 0; pattern != NULL && k < size; k++)
        if (PyDict_SetItem(pattern, PyTuple_GET_ITEM(names, k), Py_None) < 0)
            Py_CLEAR(pattern);
    if (pattern != NULL && PyDict_Update(pattern, args[2]) < 0)
        Py_CLEAR(pattern);
    double work = 0.0;
    Py_ssize_t at = start;
    for (; pattern != NULL && result == NULL && at < stop; at++) {
        PyObject *point = PyTuple_GET_ITEM(points, at);
        if (!PyTuple_CheckExact(point) || PyTuple_GET_SIZE(point) != size) {
            Py_DECREF(pattern);
            goto wrong;
        }
        PyObject *parameters = PyDict_Copy(pattern);
        for (Py_ssize_t k = 0; parameters != NULL && k < size; k++)
            if (PyDict_SetItem(parameters, PyTuple_GET_ITEM(names, k),
                               PyTuple_GET_ITEM(point, k)) < 0)
                Py_CLEAR(parameters);
        PyObject *given = parameters == NULL ? NULL : PyDictProxy_New(parameters);
        Py_XDECREF(parameters);
        if (given == NULL)
            break;
        PyObject *output = PyObject_CallOneArg(function, given);
        Py_DECREF(given);
        if (output == NULL) {
            if (!PyErr_ExceptionMatches(PyExc_Exception))
                break;
            output = raised();
            result = output == NULL ? NULL : Py_BuildValue("(nOO)", at, Py_True, output);
            Py_XDECREF(output);
            break;
        }
        const int entered = PyDict_CheckExact(output) ? enter(output, wanted, columns) : 0;
        if (entered == 0)
            result = Py_BuildValue("(nOO)", at, Py_False, output);
        Py_DECREF(output);
        if (entered != 1 || !go_on(&work, 1000.0))
            break;
    }
    if (pattern != NULL && result == NULL && at == stop)
        result = Py_BuildValue("(nOO)", stop, Py_False, Py_None);
    Py_XDECREF(pattern);
    return result;
wrong:
    if (!PyErr_Occurred())
        PyErr_SetString(PyExc_TypeError, "model_runs needs the arguments of _next_runs");
    return NULL;
}

static PyMethodDef functions_of_samples[] = {
    {"model_runs", (PyCFunction)(void (*)(void))model_runs, METH_FASTCALL,
     "model_runs(function, names, fixed, wanted, points, start, stop, columns)\n--\n\n"
     "Run a model at points[start:stop], as long as it returns a dict of finite floats."},
    {NULL},
};

int add_samples(PyObject *module)
{
    return PyModule_AddFunctions(module, functions_of_samples);
}

/* (point, steps): the places of all central differences, x + h and x - h for one coordinate
 * after the other */
static PyObject *run_both_sides(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = names == NULL && count == 2 ? length_of(args[0]) : -1;
    double few[32], *x = few;
    if (size < 0 || size > 100000 || (size > 16 && (x = doubles(2 * size)) == NULL))
        return NULL;
    PyObject *found = NULL;
    if (PyTuple_CheckExact(args[0]) && load_vector(args[0], size, x, 0) &&
        load_vector(args[1], size, x + size, 0))
        found = PyList_New(2 * size);
    for (Py_ssize_t k = 0; found != NULL && k < 2 * size; k++) {
        const Py_ssize_t i = k / 2;
        PyObject *moved = PyTuple_New(size);
        PyObject *value = PyFloat_FromDouble(k % 2 ? x[i] - x[size + i] : x[i] + x[size + i]);
        if (moved == NULL || value == NULL) {
            Py_XDECREF(moved);
            Py_XDECREF(value);
            Py_CLEAR(found);
            break;
        }
        for (Py_ssize_t j = 0; j < size; j++)
            PyTuple_SET_ITEM(moved, j,
                             j == i ? value : Py_NewRef(PyTuple_GET_ITEM(args[0], j)));
        PyList_SET_ITEM(found, k, moved);
    }
    if (x != few)
        PyMem_Free(x);
    return found;
}

/* (outcomes, steps): the quotients (f(x + h) - f(x - h)) / (2 h), or None if one of the outcomes
 * is not a finite float */
static PyObject *run_quotients(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = names == NULL && count == 2 ? length_of(args[1]) : -1;
    if (size < 0 || length_of(args[0]) != 2 * size)
        return NULL;
    PyObject *const *outcomes = items_of(args[0]), *const *steps = items_of(args[1]);
    for (Py_ssize_t k = 0; k < size; k++)
        if (!PyFloat_CheckExact(steps[k]) || !(fabs(PyFloat_AS_DOUBLE(steps[k])) > 0.0))
            return NULL;
    for (Py_ssize_t k = 0; k < 2 * size; k++)
        if (!PyFloat_CheckExact(outcomes[k]) || !isfinite(PyFloat_AS_DOUBLE(outcomes[k])))
            Py_RETURN_NONE;
    PyObject *found = PyTuple_New(size);
    for (Py_ssize_t k = 0; found != NULL && k < size; k++) {
        const double upper = PyFloat_AS_DOUBLE(outcomes[2 * k]);
        const double lower = PyFloat_AS_DOUBLE(outcomes[2 * k + 1]);
        const double both = 2.0 * PyFloat_AS_DOUBLE(steps[k]);
        PyObject *value = PyFloat_FromDouble((upper - lower) / both);
        if (value == NULL)
            Py_CLEAR(found);
        else
            PyTuple_SET_ITEM(found, k, value);
    }
    return found;
}

const KernelEntry sample_kernels[] = {
    {"both_sides", run_both_sides},
    {"quotients", run_quotients, 1},
    {"physical_points", run_physical_points, 3},
    {"are_vectors", run_are_vectors, 2},
    {NULL, NULL},
};
