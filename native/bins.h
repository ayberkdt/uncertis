/* Counts of doubles in bins that are given by their leading binary digits (see bins.c) */
#ifndef UNCERTIS_BINS_H
#define UNCERTIS_BINS_H

#include "kernels.h"
#include <stdint.h>

#define PAGES 4096 /* one for each sign and exponent */
#define MOST_DIGITS 20

typedef struct {
    int digits;
    uint64_t *page[PAGES]; /* 2^digits counts each, made when they are needed */
} Bins;

void start_bins(Bins *bins, int digits);
/* Count finite numbers; 0 if there is no memory. Python is not needed. */
int add_to_bins(Bins *bins, const double *x, Py_ssize_t size);
void free_bins(Bins *bins);
/* (keys, counts): two lists in the order of the numbers, or NULL with an exception */
PyObject *bins_as_lists(const Bins *bins);

#endif
