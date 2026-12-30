/* Linear systems with a narrow profile, and one round of the iteration for the stages of an
 * implicit step, on arrays (elimination.c). stiff.c has the steps themselves. */
#ifndef UNCERTIS_ELIMINATION_H
#define UNCERTIS_ELIMINATION_H

#include "complexes.h"

/* The matrices have floats and complex numbers side by side. Python treats them in different
 * ways, so every entry remembers which of both it is. */
typedef struct {
    Complex value;
    int is_float;
} Number;

static inline Number a_float(double x)
{
    return (Number){{x, 0.0}, 1};
}

static inline Number a_complex(Complex z)
{
    return (Number){z, 0};
}

static inline Number product(Number a, Number b)
{
    if (a.is_float && b.is_float)
        return a_float(a.value.re * b.value.re);
    if (a.is_float)
        return a_complex(scaled(a.value.re, b.value));
    return a_complex(b.is_float ? times_float(a.value, b.value.re) : times(a.value, b.value));
}

static inline Number difference(Number a, Number b)
{
    if (a.is_float && b.is_float)
        return a_float(a.value.re - b.value.re);
    if (a.is_float)
        return a_complex(float_minus(a.value.re, b.value));
    /* A float has no imaginary part, or 0.0; both change nothing. */
    return a_complex(b.is_float ? (Complex){a.value.re - b.value.re, a.value.im}
                                : minus(a.value, b.value));
}

/* The rows of a matrix, each from its first to its last entry */
typedef struct {
    Number *room, *at; /* the entries from the first column that is left */
    Py_ssize_t count, space;
    double scale; /* the size of the largest entry */
} Row;

typedef struct {
    Py_ssize_t size;
    Row *row;
    Py_ssize_t *first; /* the column in which each row begins */
    Py_ssize_t *work;
} Lines;

/* The factors of a matrix by columns: the row of the pivot, the other rows with their factors,
 * the entries behind the pivot, and its inverse */
typedef struct {
    Py_ssize_t size;
    Number *inverse, *by, *tail;
    Py_ssize_t *pivot, *moves, *tails; /* ``moves`` and ``tails`` say where a column ends */
    Py_ssize_t *row;
    Py_ssize_t many_moves, many_tails; /* places for them */
    double weakest;
} Factor;

int open_lines(Lines *lines, Py_ssize_t size);
void close_lines(Lines *lines);
/* Begin a row that goes from one column to another one, with zeros; 0 without memory */
int begin_line(Lines *lines, Py_ssize_t i, Py_ssize_t low, Py_ssize_t high);

/* Memory for the factors of a matrix; it becomes more if it is not enough. */
int open_factor(Factor *factor, Py_ssize_t size, Py_ssize_t moves, Py_ssize_t tails);
void close_factor(Factor *factor);

/* The factors of the rows, which are used up. NO_FACTOR for a matrix without them, and STOPPED if
 * Python has to look, because a number is too large or there is no memory, or if the user
 * wants to stop */
enum factored factor_lines(Lines *lines, Factor *into, double *work);

/* found = the solution for ``values``, which is overwritten; 0 if Python has to look. All numbers
 * of the first one are floats. */
int solve_floats(const Factor *factor, double *values, double *found);
int solve_complexes(const Factor *factor, Complex *values, Complex *found);

/* What the rounds of the iteration for one step have in common */
typedef struct {
    Py_ssize_t size;
    const Factor *real, *pair;
    double share; /* in front of the mass in both matrices */
    Complex pair_share;
    const double *back, *turn; /* three rows of three weights */
    const double *scale;
    const Py_ssize_t *order;
    double *room; /* places for 6 times the size */
} Round;

/* The new turned stages and stages, all with three rows of ``size`` numbers, from the slopes and
 * the mass times the turned stages; the sum of the squares of the changes in units of
 * ``scale``. 0 if Python has to look */
int improve_stages(const Round *round, const double *slopes, const double *loads,
                   double *turned, double *stages, double *total);

/* found = three rows with the weights a, b, c, for ``count`` triples of weights; with a state and
 * a start the rows y + a p + b q + c r - s */
void combine_rows(const double *rows, Py_ssize_t size, const double *weights, Py_ssize_t count,
                  const double *state, const double *start, double *found);

#endif
