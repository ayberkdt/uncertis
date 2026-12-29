/* Exact sums of floats and of their squares (see moments.c) */
#ifndef UNCERTIS_MOMENTS_H
#define UNCERTIS_MOMENTS_H

#include "kernels.h"
#include <stdint.h>

/* Up to this many values no piece can overflow: a value adds less than 2^35 to one. */
#define MOST_VALUES ((Py_ssize_t)1 << 27)
#define SUM_PIECES (2045 / 32 + 6)
#define SQUARE_PIECES (4090 / 32 + 8)
#define EXPONENTS 2046 /* from 0 for numbers below the normal range */

/* The numbers with one exponent. Their mantissas m = 2^27 high + low are below 2^53, so 512 of
 * them can be added, and as many of each product, before an integer of 64 places is full. */
#define MOST_ALIKE 512
typedef struct {
    int64_t sum;
    uint64_t low, cross, high; /* sums of low^2, 2 high low and high^2 */
} Alike;

typedef struct {
    int64_t sum[SUM_PIECES], squares[SQUARE_PIECES];
    int first, last; /* the exponents that occur since they were put into the pieces */
    Alike alike[EXPONENTS + 1];
} Moments;

void clear_moments(Moments *moments);
/* Add finite numbers; 0 if one of them is infinite or missing. Python is not needed. */
int add_to_moments(Moments *moments, const double *x, Py_ssize_t size);
/* (sum in units of 2^-1074, squares in units of 2^-2148) as Python integers */
PyObject *moments_as_integers(int64_t *sum, int64_t *squares);

#endif
