/* The way from random numbers to the inputs of a model (see samples.c) */
#ifndef UNCERTIS_SAMPLES_H
#define UNCERTIS_SAMPLES_H

#include "laws.h"

typedef struct {
    int known; /* whether the C code has the law */
    Law law;
    /* The methods of the law; the second one may be None. If the first one is NULL, Python is
     * not asked. */
    PyObject *quantile, *survival;
} Input;

/* The inputs from (family, parameters) or None, and from pairs of methods. NULL without an
 * exception if the arguments are something else. PyMem_Free it. */
Input *load_inputs(PyObject *laws, PyObject *inverses, Py_ssize_t size);
/* One point in place: random numbers or normal variables become inputs. ``lower`` is the
 * factor of the correlations, or NULL. -1 with an exception, 0 if Python has to do it */
int to_inputs(Input *inputs, const double *lower, Py_ssize_t size, int unit, double *x,
              double *room);

#endif
