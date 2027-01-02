/* Recorded functions of the user: what a record consists of, and how it is run at one point or
 * at many (see replay.c and abreast.c). */
#ifndef UNCERTIS_REPLAY_H
#define UNCERTIS_REPLAY_H

#include "kernels.h"
#include <stdint.h>

enum replayed {
    PLUS, MINUS, TIMES, OVER, NEGATIVE, ABSOLUTE, POWERED, APPLIED, DIRECTION, ACCUMULATED,
    REMAINDER, FLOORED,
    SUMMED, SUMMED_IN_TURN, LENGTH, CALLED_FUNCTION, STEP_INSIDE,
    IF_LESS, IF_NOT_LESS, IF_AT_MOST, IF_NOT_AT_MOST, IF_EQUAL, IF_NOT_EQUAL,
    IF_FINITE, IF_NOT_FINITE, IF_MISSING, IF_NOT_MISSING, IF_INFINITE, IF_NOT_INFINITE,
    REPLAYED
};

/* out = code(first, second, third). Sums, calls and steps have a list of operands: ``third``
 * is its position in the operands of the record; it begins with its length. */
typedef struct {
    int code, out, first, second, third;
} Operation;

/* Equal operations one after the other, up to the one in front of ``stop`` */
typedef struct {
    int code, stop;
} Run;

typedef struct {
    PyObject_HEAD
    /* The numbers of a run: inputs, constants, then the results of operations. */
    Py_ssize_t inputs, constants, places, operations, operands, outputs;
    double *constant;
    Operation *operation;
    int *operand, *output;
    PyObject *called; /* functions and Paths */
    int alone;        /* whether nothing is called, so that Python is not needed */
    /* The same operations in runs of equal ones, for one point; see arrange.c. Every result
     * has a place of its own there, so there are more places. */
    Operation *arranged;
    Run *run;
    int *listed, *found;
    Py_ssize_t runs, room;
} Record;

typedef struct {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    Py_ssize_t inputs, outputs;
    int scalar;
    PyObject *records; /* a tuple; the one that held last is in front */
    unsigned long long uses, check_at;
    PyObject *shape; /* the length of every argument, or -1 for a number */
    PyObject *reference;
} Paths;

/* Bring the operations of a new record into runs. 0 with an exception, or without one if a
 * place is read before it is written */
int arrange(Record *record);

/* A new reference to the records. A search goes through the tuple that it got here, while a
 * Python function or another thread may put another one in its place. */
PyObject *records_of(Paths *paths);
/* The records of a function with so many inputs and outputs, for loops in other files; NULL
 * for every other object */
Paths *paths_of(PyObject *object, Py_ssize_t inputs, Py_ssize_t outputs);
/* The number of operations of the record that is asked first */
double operations_of(Paths *paths);
/* The results at a point: 1, 0 if the function has to be called there, because no record holds
 * or because a comparison with the function is due, or -1 with an exception. Whoever uses the
 * results calls count_replay. */
int replay_at(Paths *paths, const double *point, double *found);
/* The same without a look at the comparisons, for a loop whose uses are counted at its end */
int replay_in_loop(Paths *paths, const double *point, double *found);
/* Whether so many points may be run before the next comparison with the function */
int may_replay(Paths *paths, Py_ssize_t points);
void count_replay(Paths *paths);
/* A study from random numbers to the sums of the outputs; see survey.c */
PyObject *run_survey(Paths *self, PyObject *const *args, Py_ssize_t count);

/* x % y and x // y of floats as Python forms them; 0 if it raises an error or if a number is
 * infinite or missing */
int python_remainder(double x, double y, double *value);
int python_floor_division(double x, double y, double *value);
/* The numbers at some places, summed as math.fsum does; 0 if Python has to do it */
int sum_at(const double *v, const int *places, int count, double *value);

/* So many points are run at the same time. */
#define ABREAST 64

/* The results of recorded paths at many points. Input i of point k is x[i * apart + k], and
 * result j goes to found[j * apart + k]. ``records`` is a tuple of records without calls. It
 * returns the number of points in front of the first one where no record holds. Python is
 * not needed meanwhile. ``room`` has places for ``room_for(records)`` numbers. */
Py_ssize_t room_for(PyObject *records);
Py_ssize_t run_columns(PyObject *records, const double *x, Py_ssize_t size, Py_ssize_t apart,
                       double *found, double *room);

/* So many inputs have their differences in one run, with the point itself in front. */
#define PAIRS ((ABREAST - 1) / 2)
/* The central differences of a record without calls around x with the steps h, for up to PAIRS
 * inputs from ``first`` on: rows[j * inputs + i] for result j and input i. 0 where the record
 * does not hold on both sides of every input, or where a result is infinite or missing.
 * ``room`` as above, and as many masks as the record has places */
int run_differences(const Record *record, const double *x, const double *h, Py_ssize_t first,
                    double *rows, double *room, uint64_t *own);

#endif
