/* The exact sum of floats and of their squares as integers, for
 * uncertis.stats.descriptive.exact_moments.
 *
 * A finite double is an integer m below 2^53 times 2^(p - 1074), with p from 0 to 2045. The
 * sum is kept in pieces of 32 binary places, each in an integer of 64: additions need no carry
 * until the end (Neal 2015, the small superaccumulator). The square of m is split into three
 * products that fit, and its place is 2 p. */
#include "kernels.h"
#include "exact.h"

#include <stdint.h>

/* Up to this many values no piece can overflow: a value adds less than 2^35 to one. */
#define MOST_VALUES ((Py_ssize_t)1 << 27)
#define SUM_PIECES (2045 / 32 + 6)
#define SQUARE_PIECES (4090 / 32 + 8)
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
    PyObject *found = PyObject_CallMethod((PyObject *)&PyLong_Type, "from_bytes", "y#s",
                                          (const char *)digits, (Py_ssize_t)(4 * pieces),
                                          "little");
    if (found != NULL && negative)
        Py_SETREF(found, PyNumber_Negative(found));
    return found;
}

/* (values,): the sum in units of 2^-1074 and the sum of squares in units of 2^-2148; None
 * if one of the values is not a finite float */
static PyObject *run_exact_sums(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t size = names == NULL && count == 1 ? length_of(args[0]) : -1;
    if (size < 0 || size > MOST_VALUES)
        return NULL;
    PyObject *const *items = items_of(args[0]);
    int64_t sum[SUM_PIECES] = {0}, squares[SQUARE_PIECES] = {0};
    for (Py_ssize_t k = 0; k < size; k++) {
        if (!PyFloat_CheckExact(items[k]))
            return Py_NewRef(Py_None);
        const double number = PyFloat_AS_DOUBLE(items[k]);
        uint64_t bits;
        memcpy(&bits, &number, sizeof bits);
        const int exponent = (int)(bits >> 52 & 0x7ff);
        if (exponent == 0x7ff)
            return Py_NewRef(Py_None);
        /* Numbers below the normal range have no hidden digit. */
        const uint64_t whole = (bits & 0xfffffffffffffu) | (uint64_t)(exponent > 0) << 52;
        const int place = exponent > 0 ? exponent - 1 : 0;
        const uint64_t high = whole >> 27, low = whole & 0x7ffffff;
        add_at(sum, whole, place, bits >> 63 ? -1 : 1);
        add_at(squares, low * low, 2 * place, 1);
        add_at(squares, 2 * high * low, 2 * place + 27, 1);
        add_at(squares, high * high, 2 * place + 54, 1);
    }
    PyObject *total = as_integer(sum, SUM_PIECES);
    PyObject *total_of_squares = total == NULL ? NULL : as_integer(squares, SQUARE_PIECES);
    PyObject *result =
        total_of_squares == NULL ? NULL : PyTuple_Pack(2, total, total_of_squares);
    Py_XDECREF(total);
    Py_XDECREF(total_of_squares);
    return result;
}

const KernelEntry moment_kernels[] = {
    {"exact_sums", run_exact_sums},
    {NULL, NULL},
};
