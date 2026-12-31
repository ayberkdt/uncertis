/* Sums of products as math.sumprod forms them, and before Python 3.12 math.fsum
 *
 * Since Python 3.12 this is a sum of three doubles that takes the exact error of every product
 * along (Ogita, Rump and Oishi 2005, Algorithm 5.10 with K = 3). Its last digit may depend on
 * the order of the terms. So the terms are added in the order of Python, but many sums advance
 * at the same time. Before 3.12 it is math.fsum of the rounded products, for which exact.h has
 * the rule.
 *
 * In both cases a sum has three numbers: high, low and tiny part, or the sum, the sum of the
 * errors and the sum of their sizes. END_SUM is 0 if the exact sum has to be formed. */
#ifndef UNCERTIS_PRODUCTS_H
#define UNCERTIS_PRODUCTS_H

#include <Python.h>

#include "exact.h"

#if PY_VERSION_HEX >= 0x030C0000
#define ADD_PRODUCT(first, second, third, v, w)                                        \
    do {                                                                               \
        const double p_ = (v) * (w), rest_ = fma((v), (w), -p_);                       \
        double high_ = (first), low_ = (second), e1_, e2_, e3_;                        \
        TWO_SUM(high_, p_, e1_);                                                       \
        TWO_SUM(low_, rest_, e2_);                                                     \
        TWO_SUM(low_, e1_, e3_);                                                       \
        (first) = high_;                                                               \
        (second) = low_;                                                               \
        (third) = (third) + e2_ + e3_;                                                 \
    } while (0)
#define END_SUM(first, second, third, terms, value) (*(value) = three(first, second, third), 1)

static inline double three(double high, double low, double tiny)
{
    double rest;
    TWO_SUM(low, high, rest);
    return tiny + rest + low;
}
#else
#define ADD_PRODUCT(first, second, third, v, w)                                        \
    do {                                                                               \
        const double p_ = (v) * (w);                                                   \
        double sum_ = (first), error_;                                                 \
        TWO_SUM(sum_, p_, error_);                                                     \
        (first) = sum_;                                                                \
        (second) += error_;                                                            \
        (third) += fabs(error_);                                                       \
    } while (0)
#define END_SUM(first, second, third, terms, value)                                    \
    settled(first, second, third, (double)(terms) + 8.0, value)
#endif

#endif
