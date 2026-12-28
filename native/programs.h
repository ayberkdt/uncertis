/* Recorded operations and series of Taylor coefficients, for programs.c and flow.c */
#ifndef UNCERTIS_PROGRAMS_H
#define UNCERTIS_PROGRAMS_H

#include "kernels.h"

enum operation {
    ADD, SUBTRACT, MULTIPLY, DIVIDE, NEGATE, SQUARE, SIZE, SIGN, POWER, ANGLE, FUNCTION,
    CALLED, COPY, /* values and orders */
    CHANGE, LOGARITHM, EXPONENTIAL, ROOT, COMPOSED, /* orders above zero only */
};

/* One operation: out = code(first, second), with a number or an index beside it. */
typedef struct {
    int code, out, first, second, third, fourth;
    int fixed; /* bit 0: the first operand does not depend on time, bit 1: the second */
    double number;
} Step;

typedef struct {
    PyObject_HEAD
    Py_ssize_t places, starts, steps, inputs, states;
    double *numbers;
    Step *start, *step;
    int *input, *state, *slope;
    int clock;    /* place of the time, or -1 */
    char *moving; /* places with coefficients above order zero */
    PyObject *called, *reference;
} Series;

/* The result of one operation on numbers; 0 if Python has to look at it. */
int perform(const Step *step, double a, double b, PyObject *called, double *value);

/* The coefficients of order zero: the operations on numbers that come first. ``s`` holds
 * them ``stride`` numbers apart. 0 if Python has to look at one of them. */
int begin_series(const Series *self, double *s, Py_ssize_t stride);

/* Methods of ``Series``: one solution, and the final values of many */
PyObject *flow_of(PyObject *self, PyObject *args);
PyObject *flows_of(PyObject *self, PyObject *args);

#endif
