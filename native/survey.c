/* A study without Python: random numbers, the inputs that belong to them, the record of the
 * model, and what is kept of its outputs. The memory does not depend on the number of points.
 *
 * What is kept are integers: exact sums, counts of bins and counts above some limits. So the
 * parts of a study can be put together in any order. */
#include "bins.h"
#include "exact.h"
#include "moments.h"
#include "replay.h"
#include "samples.h"

#define CHUNK 1024 /* points that are formed before the model is run */
#define SLICE 65536 /* points between two looks for signals */

/* What is kept of an output */
typedef struct {
    Moments moments;
    Bins bins;
    double low, high;
    double *limit;
    Py_ssize_t limits;
    long long *above;
} Summary;

typedef struct {
    Input *inputs;
    double *lower, *shared; /* the factor of the correlations, or NULL; the fixed inputs */
    Py_ssize_t own, all, outputs;
    PyObject *records;
    Twister twister;
    double *row, *x, *found, *room;
    Summary *summary;
    double *last; /* the inputs of the last point */
} Survey;

static int summarize(Summary *summary, const double *y, Py_ssize_t size)
{
    for (Py_ssize_t k = 0; k < size; k++) {
        const double value = y[k] + 0.0; /* minus zero becomes zero */
        summary->low = value < summary->low ? value : summary->low;
        summary->high = value > summary->high ? value : summary->high;
    }
    for (Py_ssize_t m = 0; m < summary->limits; m++) {
        const double limit = summary->limit[m];
        long long above = 0;
        for (Py_ssize_t k = 0; k < size; k++)
            above += y[k] > limit;
        summary->above[m] += above;
    }
    return add_to_moments(&summary->moments, y, size) && add_to_bins(&summary->bins, y, size);
}

/* Run up to CHUNK points. The number of points in front of the first one that Python has to
 * look at; the generator then stands in front of its numbers. -1 if there is no memory */
static Py_ssize_t run_chunk(Survey *survey, Py_ssize_t size)
{
    const Py_ssize_t own = survey->own;
    const Twister before = survey->twister;
    Py_ssize_t ready = 0;
    for (; ready < size; ready++) {
        for (Py_ssize_t i = 0; i < own; i++)
            survey->row[i] = inside(uniform(&survey->twister));
        if (to_inputs(survey->inputs, survey->lower, own, 1, survey->row, survey->row + own) != 1)
            break;
        for (Py_ssize_t i = 0; i < own; i++)
            survey->x[i * CHUNK + ready] = survey->row[i];
    }
    Py_ssize_t done = ready == 0 ? 0
                                 : run_columns(survey->records, survey->x, ready, CHUNK,
                                               survey->found, survey->room);
    for (Py_ssize_t j = 0; j < survey->outputs; j++)
        for (Py_ssize_t k = 0; k < done; k++)
            if (!isfinite(survey->found[j * CHUNK + k]))
                done = k;
    if (done < size) {
        survey->twister = before;
        for (Py_ssize_t k = 0; k < done * own; k++)
            (void)uniform(&survey->twister);
    }
    for (Py_ssize_t i = 0; done > 0 && i < own; i++)
        survey->last[i] = survey->x[i * CHUNK + done - 1];
    for (Py_ssize_t j = 0; done > 0 && j < survey->outputs; j++)
        if (!summarize(survey->summary + j, survey->found + j * CHUNK, done))
            return -1;
    return done;
}

/* Run points until all are done, or Python has to look at one of them */
static Py_ssize_t run_slice(Survey *survey, Py_ssize_t size)
{
    Py_ssize_t done = 0;
    while (done < size) {
        const Py_ssize_t some = size - done < CHUNK ? size - done : CHUNK;
        const Py_ssize_t ended = run_chunk(survey, some);
        if (ended < 0)
            return -1;
        done += ended;
        if (ended < some)
            break;
    }
    return done;
}

static void end_survey(Survey *survey)
{
    for (Py_ssize_t j = 0; survey->summary != NULL && j < survey->outputs; j++) {
        free_bins(&survey->summary[j].bins);
        PyMem_Free(survey->summary[j].limit);
        PyMem_Free(survey->summary[j].above);
    }
    PyMem_Free(survey->summary);
    PyMem_Free(survey->inputs);
    PyMem_Free(survey->lower);
    PyMem_Free(survey->row);
    PyMem_Free(survey->x);
    PyMem_Free(survey->room);
    Py_XDECREF(survey->records);
}

/* Read the limits of the outputs. 0 if they are something else, or with an exception */
static int start_summaries(Survey *survey, PyObject *limits, int digits)
{
    if (length_of(limits) != survey->outputs)
        return 0;
    survey->summary = PyMem_Calloc((size_t)survey->outputs, sizeof(*survey->summary));
    if (survey->summary == NULL) {
        PyErr_NoMemory();
        return 0;
    }
    for (Py_ssize_t j = 0; j < survey->outputs; j++) {
        Summary *summary = survey->summary + j;
        PyObject *given = items_of(limits)[j];
        clear_moments(&summary->moments);
        start_bins(&summary->bins, digits);
        summary->low = Py_HUGE_VAL;
        summary->high = -Py_HUGE_VAL;
        summary->limits = length_of(given);
        if (summary->limits < 0)
            return 0;
        summary->limit = doubles(summary->limits);
        summary->above = PyMem_Calloc((size_t)summary->limits + 1, sizeof(*summary->above));
        if (summary->above == NULL && !PyErr_Occurred())
            PyErr_NoMemory();
        if (summary->limit == NULL || summary->above == NULL ||
            !load_vector(given, summary->limits, summary->limit, 0))
            return 0;
    }
    return 1;
}

/* (sum, squares, smallest, largest, keys, counts, numbers above the limits) of an output */
static PyObject *summary_as_tuple(Summary *summary)
{
    PyObject *above = PyTuple_New(summary->limits);
    for (Py_ssize_t m = 0; above != NULL && m < summary->limits; m++) {
        PyObject *count = PyLong_FromLongLong(summary->above[m]);
        if (count == NULL)
            Py_CLEAR(above);
        else
            PyTuple_SET_ITEM(above, m, count);
    }
    PyObject *sums = above == NULL ? NULL
                                   : moments_as_integers(summary->moments.sum,
                                                         summary->moments.squares);
    PyObject *bins = sums == NULL ? NULL : bins_as_lists(&summary->bins);
    PyObject *found = NULL;
    if (bins != NULL)
        found = Py_BuildValue("(OOddOOO)", PyTuple_GET_ITEM(sums, 0), PyTuple_GET_ITEM(sums, 1),
                              summary->low, summary->high, PyTuple_GET_ITEM(bins, 0),
                              PyTuple_GET_ITEM(bins, 1), above);
    Py_XDECREF(above);
    Py_XDECREF(sums);
    Py_XDECREF(bins);
    return found;
}

/* survey(state, lower, laws, inverses, shared, size, limits, digits)
 *
 * (points, next state, inputs of the last point, a summary for each output), or None if Python
 * has to run the study: there is no record, a record calls functions, or a law is not known.
 * Fewer than ``size`` points are run if Python has to look at the next one. */
PyObject *run_survey(Paths *self, PyObject *const *args, Py_ssize_t count)
{
    Py_ssize_t size, digits, done = 0;
    if (count != 8 || !load_count(args[5], &size) || !load_count(args[7], &digits) ||
        digits < 1 || digits > MOST_DIGITS) {
        PyErr_SetString(PyExc_TypeError, "survey needs the state of a generator, a factor or None, "
                                         "laws and their quantiles, the shared numbers, a size, "
                                         "limits for each output and a number of digits");
        return NULL;
    }
    Survey *survey = PyMem_Calloc(1, sizeof(*survey));
    if (survey == NULL)
        return PyErr_NoMemory();
    const Py_ssize_t shared = length_of(args[4]);
    PyObject *result = NULL;
    survey->records = records_of(self);
    survey->all = self->inputs;
    survey->own = self->inputs - shared;
    survey->outputs = self->outputs;
    int fine = shared >= 0 && survey->own >= 1 && PyTuple_GET_SIZE(survey->records) > 0 &&
               load_state(&survey->twister, args[0]);
    for (Py_ssize_t k = 0; fine && k < PyTuple_GET_SIZE(survey->records); k++)
        fine = ((const Record *)PyTuple_GET_ITEM(survey->records, k))->alone;
    if (fine) {
        survey->inputs = load_inputs(args[2], args[3], survey->own);
        fine = survey->inputs != NULL;
    }
    for (Py_ssize_t k = 0; fine && k < survey->own; k++) {
        fine = survey->inputs[k].known;
        survey->inputs[k].quantile = NULL; /* Python is not asked. */
    }
    if (fine && args[1] != Py_None) {
        Table lower = {0, 0, NULL};
        fine = load_table(args[1], &lower, 1) && lower.rows == survey->own &&
               lower.columns == survey->own;
        survey->lower = lower.at;
    }
    if (fine) {
        survey->row = doubles(2 * survey->own);
        survey->x = doubles((survey->all + survey->outputs) * CHUNK + survey->all);
        survey->room = doubles(room_for(survey->records));
        fine = survey->row != NULL && survey->x != NULL && survey->room != NULL;
    }
    if (fine) {
        survey->found = survey->x + survey->all * CHUNK;
        survey->last = survey->found + survey->outputs * CHUNK;
        fine = load_vector(args[4], shared, survey->last + survey->own, 0);
        for (Py_ssize_t i = survey->own; fine && i < survey->all; i++)
            for (Py_ssize_t k = 0; k < CHUNK; k++)
                survey->x[i * CHUNK + k] = survey->last[i];
    }
    fine = fine && start_summaries(survey, args[6], (int)digits);
    int more = fine;
    while (more && done < size) {
        const Py_ssize_t some = size - done < SLICE ? size - done : SLICE;
        Py_ssize_t ended;
        UNLOCKED_IF((double)some * (double)survey->all > LONG_WORK / 50.0,
                    ended = run_slice(survey, some));
        if (ended < 0)
            PyErr_NoMemory();
        fine = ended >= 0 && PyErr_CheckSignals() == 0;
        done += ended;
        more = fine && ended == some;
    }
    if (fine) {
        PyObject *state = made_state(&survey->twister);
        PyObject *last = state == NULL ? NULL : vector_to_tuple(survey->last, survey->all);
        PyObject *parts = last == NULL ? NULL : PyTuple_New(survey->outputs);
        for (Py_ssize_t j = 0; parts != NULL && j < survey->outputs; j++) {
            PyObject *part = summary_as_tuple(survey->summary + j);
            if (part == NULL)
                Py_CLEAR(parts);
            else
                PyTuple_SET_ITEM(parts, j, part);
        }
        if (parts != NULL)
            result = Py_BuildValue("(nOOO)", done, state, last, parts);
        Py_XDECREF(state);
        Py_XDECREF(last);
        Py_XDECREF(parts);
    } else if (!PyErr_Occurred())
        result = Py_NewRef(Py_None);
    end_survey(survey);
    PyMem_Free(survey);
    return result;
}
