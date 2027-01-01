/* The exact sum of floats and of their squares as integers, for
 * uncertis.stats.descriptive.exact_moments.
 *
 * A finite double is an integer m below 2^53 times 2^(p - 1074), with p from 0 to 2045. The
 * sum is kept in pieces of 32 binary places, each in an integer of 64: additions need no carry
 * until the end (Neal 2015, the small superaccumulator). The square of m is split into three
 * products that fit, and its place is 2 p.
 *
 * Numbers with the same exponent can be added as they are, so the sums for all exponents come
 * first. Most data have few of them, and then a number takes some additions only. */
#include "moments.h"
#include "exact.h"

#define PIECE 0xffffffffu

/* Add sign * value * 2^place for a value below 2^55. */
static inline void add_at(int64_t *piece, uint64_t value, int place, int64_t sign)
{
    const int shift = place & 31;
    const uint64_t low = (value & PIECE) << shift, high = (value >> 32) << shift;
    piece += place >> 5;
    piece[0] += sign * (int64_t)(low & PIECE);
    piece[1] += sign * (int64_t)((low >> 32) + (high & PIECE));
    piece[2] += sign * (int64_t)(high >> 32);
}

/* The Python integer of all pieces */
static PyObject *as_integer(int64_t *piece, int pieces)
{
    unsigned char digits[4 * SQUARE_PIECES];
    int64_t carry = 0;
    for (int k = 0; k < pieces; k++) {
        const int64_t total = piece[k] + carry;
        piece[k] = (int64_t)((uint64_t)total & PIECE);
        carry = (total - piece[k]) / ((int64_t)1 << 32);
    }
    /* What is left over is 0, or -1 for a negative number. */
    const int negative = carry < 0;
    uint64_t more = 1;
    for (int k = 0; k < pieces; k++) {
        uint64_t value = (uint64_t)piece[k];
        if (negative) {
            value = (~value & PIECE) + more;
            more = value >> 32;
        }
        for (int b = 0; b < 4; b++)
            digits[4 * k + b] = (unsigned char)(value >> (8 * b) & 0xff);
    }
    PyObject *from_bytes = attribute((PyObject *)&PyLong_Type, "from_bytes"), *found = NULL;
    if (from_bytes != NULL)
        found = PyObject_CallFunction(from_bytes, "y#s", (const char *)digits,
                                      (Py_ssize_t)(4 * pieces), "little");
    Py_XDECREF(from_bytes);
    if (found != NULL && negative)
        Py_SETREF(found, PyNumber_Negative(found));
    return found;
}

void clear_moments(Moments *moments)
{
    memset(moments, 0, sizeof *moments);
    moments->first = EXPONENTS;
}

/* The parts of a finite number: its mantissa, and 0 for infinite and missing ones */
static inline int parts_of(double number, uint64_t *whole, int *exponent, int64_t *negative)
{
    uint64_t bits;
    memcpy(&bits, &number, sizeof bits);
    *exponent = (int)(bits >> 52 & 0x7ff);
    /* Numbers below the normal range have no hidden digit. */
    *whole = (bits & 0xfffffffffffffu) | (uint64_t)(*exponent > 0) << 52;
    *negative = -(int64_t)(bits >> 63);
    return *exponent != 0x7ff;
}

/* Put the sums of all exponents into the pieces. */
static void flush(Moments *moments)
{
    for (int e = moments->first; e <= moments->last; e++) {
        Alike *alike = moments->alike + e;
        const int place = e > 0 ? e - 1 : 0;
        const int64_t sign = alike->sum < 0 ? -1 : 1;
        const uint64_t size = (uint64_t)(sign * alike->sum);
        /* add_at takes numbers below 2^55. */
        add_at(moments->sum, size & 0xffffffffu, place, sign);
        add_at(moments->sum, size >> 32, place + 32, sign);
        const uint64_t part[3] = {alike->low, alike->cross, alike->high};
        for (int k = 0; k < 3; k++) {
            add_at(moments->squares, part[k] & 0xffffffffu, 2 * place + 27 * k, 1);
            add_at(moments->squares, part[k] >> 32, 2 * place + 27 * k + 32, 1);
        }
        memset(alike, 0, sizeof *alike);
    }
    moments->first = EXPONENTS;
    moments->last = 0;
}

int add_to_moments(Moments *moments, const double *x, Py_ssize_t size)
{
    for (Py_ssize_t start = 0; start < size; start += MOST_ALIKE) {
        const Py_ssize_t stop = size - start < MOST_ALIKE ? size : start + MOST_ALIKE;
        int first = moments->first, last = moments->last, exponent;
        for (Py_ssize_t k = start; k < stop; k++) {
            uint64_t whole;
            int64_t negative;
            if (!parts_of(x[k], &whole, &exponent, &negative))
                return 0;
            const uint64_t high = whole >> 27, low = whole & 0x7ffffff;
            Alike *alike = moments->alike + exponent;
            alike->sum += ((int64_t)whole ^ negative) - negative;
            alike->low += low * low;
            alike->cross += 2 * high * low;
            alike->high += high * high;
            first = exponent < first ? exponent : first;
            last = exponent > last ? exponent : last;
        }
        moments->first = first;
        moments->last = last;
        flush(moments);
    }
    return 1;
}

PyObject *moments_as_integers(int64_t *sum, int64_t *squares)
{
    PyObject *total = as_integer(sum, SUM_PIECES);
    PyObject *of_squares = total == NULL ? NULL : as_integer(squares, SQUARE_PIECES);
    PyObject *result = of_squares == NULL ? NULL : PyTuple_Pack(2, total, of_squares);
    Py_XDECREF(total);
    Py_XDECREF(of_squares);
    return result;
}

/* The same sums for a few numbers, which are not worth the table of exponents */
static PyObject *few_sums(PyObject *const *items, Py_ssize_t size)
{
    int64_t sum[SUM_PIECES] = {0}, squares[SQUARE_PIECES] = {0}, negative;
    for (Py_ssize_t k = 0; k < size; k++) {
        uint64_t whole;
        int exponent;
        if (!PyFloat_CheckExact(items[k]) ||
            !parts_of(PyFloat_AS_DOUBLE(items[k]), &whole, &exponent, &negative))
            Py_RETURN_NONE;
        const int place = exponent > 0 ? exponent - 1 : 0;
        const uint64_t high = whole >> 27, low = whole & 0x7ffffff;
        add_at(sum, whole, place, negative ? -1 : 1);
        add_at(squares, low * low, 2 * place, 1);
        add_at(squares, 2 * high * low, 2 * place + 27, 1);
        add_at(squares, high * high, 2 * place + 54, 1);
    }
    return moments_as_integers(sum, squares);
}

/* (values,): the sum in units of 2^-1074 and the sum of squares in units of 2^-2148; None
 * if one of the values is not a finite float */
static PyObject *run_exact_sums(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = names == NULL && count == 1 ? length_of(args[0]) : -1;
    if (size < 0 || size > MOST_VALUES)
        return NULL;
    PyObject *const *items = items_of(args[0]);
    if (size < 64)
        return few_sums(items, size);
    Moments *moments = PyMem_Malloc(sizeof(*moments));
    if (moments == NULL)
        return PyErr_NoMemory();
    clear_moments(moments);
    double few[MOST_ALIKE];
    int fine = 1;
    for (Py_ssize_t start = 0; fine && start < size; start += MOST_ALIKE) {
        const Py_ssize_t some = size - start < MOST_ALIKE ? size - start : MOST_ALIKE;
        for (Py_ssize_t k = 0; fine && k < some; k++) {
            fine = PyFloat_CheckExact(items[start + k]);
            few[k] = fine ? PyFloat_AS_DOUBLE(items[start + k]) : 0.0;
        }
        fine = fine && add_to_moments(moments, few, some);
    }
    PyObject *found =
        fine ? moments_as_integers(moments->sum, moments->squares) : Py_NewRef(Py_None);
    PyMem_Free(moments);
    return found;
}

const KernelEntry moment_kernels[] = {
    {"exact_sums", run_exact_sums},
    {NULL, NULL},
};
