/* Counts of floats for uncertis.stats.descriptive.BinnedCounts.
 *
 * All floats with the same sign, exponent and first digits behind the point share a bin. The
 * bits of a positive double, read as an integer, are in the order of the numbers. So the
 * leading ones are the key of the bin, and the keys are in the order of the bins. The key of
 * a negative number is -1 - k if k is the one of its absolute value. */
#include "bins.h"

void start_bins(Bins *bins, int digits)
{
    memset(bins, 0, sizeof *bins);
    bins->digits = digits;
}

int add_to_bins(Bins *bins, const double *x, Py_ssize_t size)
{
    const int shift = 52 - bins->digits;
    const uint64_t inside = ((uint64_t)1 << bins->digits) - 1;
    for (Py_ssize_t k = 0; k < size; k++) {
        const double number = x[k] + 0.0; /* minus zero becomes zero */
        uint64_t bits;
        memcpy(&bits, &number, sizeof bits);
        uint64_t **page = bins->page + (bits >> 52);
        if (*page == NULL &&
            (*page = PyMem_RawCalloc((size_t)inside + 1, sizeof(**page))) == NULL)
            return 0;
        (*page)[bits >> shift & inside]++;
    }
    return 1;
}

void free_bins(Bins *bins)
{
    for (int k = 0; k < PAGES; k++)
        PyMem_RawFree(bins->page[k]);
    memset(bins->page, 0, sizeof bins->page);
}

static int append(PyObject *list, PyObject *item)
{
    const int done = item == NULL ? -1 : PyList_Append(list, item);
    Py_XDECREF(item);
    return done == 0;
}

PyObject *bins_as_lists(const Bins *bins)
{
    const Py_ssize_t wide = (Py_ssize_t)1 << bins->digits, half = PAGES / 2;
    PyObject *keys = PyList_New(0), *counts = PyList_New(0);
    int fine = keys != NULL && counts != NULL;
    for (Py_ssize_t turn = 0; fine && turn < PAGES; turn++) {
        /* First the negative numbers, from the largest exponent down to the smallest */
        const int negative = turn < half;
        const Py_ssize_t exponent = negative ? half - 1 - turn : turn - half;
        const uint64_t *page = bins->page[negative ? half + exponent : exponent];
        for (Py_ssize_t k = 0; fine && page != NULL && k < wide; k++) {
            const Py_ssize_t place = negative ? wide - 1 - k : k;
            const long long key = (long long)exponent * wide + place;
            if (page[place] != 0)
                fine = append(keys, PyLong_FromLongLong(negative ? -1 - key : key)) &&
                       append(counts, PyLong_FromUnsignedLongLong(page[place]));
        }
    }
    PyObject *found = fine ? PyTuple_Pack(2, keys, counts) : NULL;
    Py_XDECREF(keys);
    Py_XDECREF(counts);
    return found;
}

/* (values, digits): the keys and the counts of the bins, the smallest and the largest value;
 * None if one of the values is not a finite float */
static PyObject *run_binned_counts(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = names == NULL && count == 2 ? length_of(args[0]) : -1;
    Py_ssize_t digits;
    if (size < 1 || !load_count(args[1], &digits) || digits < 1 || digits > MOST_DIGITS)
        return NULL;
    double *x = doubles(size), low = 0.0, high = 0.0;
    if (x == NULL)
        return NULL;
    PyObject *const *items = items_of(args[0]);
    int finite = 1;
    for (Py_ssize_t k = 0; finite && k < size; k++) {
        finite = PyFloat_CheckExact(items[k]) && isfinite(PyFloat_AS_DOUBLE(items[k]));
        if (finite) {
            x[k] = PyFloat_AS_DOUBLE(items[k]) + 0.0;
            low = k == 0 || x[k] < low ? x[k] : low;
            high = k == 0 || x[k] > high ? x[k] : high;
        }
    }
    PyObject *found = finite ? NULL : Py_NewRef(Py_None);
    Bins *bins = finite ? PyMem_Malloc(sizeof(*bins)) : NULL;
    if (bins != NULL) {
        start_bins(bins, (int)digits);
        PyObject *lists = add_to_bins(bins, x, size) ? bins_as_lists(bins) : PyErr_NoMemory();
        if (lists != NULL)
            found = Py_BuildValue("(OOdd)", PyTuple_GET_ITEM(lists, 0),
                                  PyTuple_GET_ITEM(lists, 1), low, high);
        Py_XDECREF(lists);
        free_bins(bins);
        PyMem_Free(bins);
    } else if (finite)
        PyErr_NoMemory();
    PyMem_Free(x);
    return found;
}

const KernelEntry bin_kernels[] = {
    {"binned_counts", run_binned_counts, 1},
    {NULL, NULL},
};
