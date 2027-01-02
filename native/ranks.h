/* Ranks of numbers, and sums that are rounded once, for the files with loops of statistics */
#ifndef UNCERTIS_RANKS_H
#define UNCERTIS_RANKS_H

#include "kernels.h"
#include "exact.h"

/* The sum of numbers, rounded once, as math.fsum forms it. ``ones`` holds as many ones. The
 * caller sees to it that the numbers are moderate and not more than the method allows. */
static inline int sum_once(const double *x, const double *ones, Py_ssize_t n, double *value)
{
    *value = 0.0;
    return n == 0 || dot_rounded_once(x, ones, n, value);
}

/* Put in the place of every number its rank from 1 on; equal numbers get the mean of their
 * ranks. 0 if a number is missing, if there is no memory or if the user wants to stop */
int average_ranks(double *numbers, Py_ssize_t size);

#endif
