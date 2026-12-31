/* Sums as the built-in function sum of Python forms them.
 *
 * ``Real`` is a double, or several of them side by side; CHOOSE(condition, yes, no) selects
 * in every one. The sum starts with 0.0 + the first term, because the built-in sum starts
 * with the integer 0. */
#ifndef UNCERTIS_SUMS_H
#define UNCERTIS_SUMS_H

#include <Python.h>

/* From Python 3.12 on the sum keeps the errors of its additions. */
#if PY_VERSION_HEX >= 0x030C0000
#define PLUS_TERM(total, rest, term)                                                   \
    do {                                                                               \
        const Real p_ = (term), t_ = (total) + p_, z_ = t_ - (total);                  \
        (rest) += ((total) - (t_ - z_)) + (p_ - z_);                                   \
        (total) = t_;                                                                  \
    } while (0)
#define WITH_REST(total, rest)                                                         \
    CHOOSE(((rest) != 0.0) & ((rest) - (rest) == 0.0), (total) + (rest), (total))
#else
#define PLUS_TERM(total, rest, term) ((void)(rest), (total) += (term))
#define WITH_REST(total, rest) (total)
#endif

#endif
