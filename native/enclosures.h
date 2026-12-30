/* Interval arithmetic with the bits of uncertis.numerics.verified.interval.
 *
 * Sums are exact or moved outwards by one double, as the sign of their rounding error
 * says. Products are always moved outwards. Every function follows the branches of the
 * Python method of the same name, also for infinite bounds and zeros. */
#ifndef UNCERTIS_ENCLOSURES_H
#define UNCERTIS_ENCLOSURES_H

#include "kernels.h"

typedef struct {
    double lo, hi;
} Pair;

static inline double below(double x)
{
    return nextafter(x, -INFINITY);
}

static inline double above(double x)
{
    return nextafter(x, INFINITY);
}

/* A lower bound of a + b: the sum, or the double below it */
static inline double add_down(double a, double b)
{
    const double s = a + b;
    const double z = s - a;
    const double error = (a - (s - z)) + (b - z);
    if (error >= 0.0 && error < INFINITY)
        return s;
    if (a - a == 0.0 && b - b == 0.0)
        return below(s);
    return s == s ? s : -INFINITY;
}

static inline double add_up(double a, double b)
{
    return -add_down(-a, -b);
}

static inline Pair sum(Pair x, Pair y)
{
    return (Pair){add_down(x.lo, y.lo), add_up(x.hi, y.hi)};
}

static inline Pair difference(Pair x, Pair y)
{
    return (Pair){add_down(x.lo, -y.hi), add_up(x.hi, -y.lo)};
}

/* min and max keep their first argument unless the second is really smaller or larger */
static inline double smaller(double x, double y)
{
    return y < x ? y : x;
}

static inline double larger(double x, double y)
{
    return y > x ? y : x;
}

static inline Pair product_of_bounds(Pair x, Pair y)
{
    const double left[2] = {x.lo, x.hi}, right[2] = {y.lo, y.hi};
    double lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            if (left[i] == 0.0 || right[j] == 0.0) {
                lo = smaller(lo, 0.0);
                hi = larger(hi, 0.0);
            } else {
                const double p = left[i] * right[j];
                lo = smaller(lo, below(p));
                hi = larger(hi, above(p));
            }
        }
    return (Pair){lo, hi};
}

static inline Pair product(Pair x, Pair y)
{
    const double a = x.lo, b = x.hi, c = y.lo, d = y.hi;
    double lo, hi;
    if (a >= 0.0) {
        lo = c >= 0.0 ? a * c : b * c;
        hi = c < 0.0 && d <= 0.0 ? a * d : b * d;
    } else if (b <= 0.0) {
        lo = c < 0.0 && d <= 0.0 ? b * d : a * d;
        hi = c >= 0.0 ? b * c : a * c;
    } else if (c >= 0.0) {
        lo = a * d;
        hi = b * d;
    } else if (d <= 0.0) {
        lo = b * c;
        hi = a * c;
    } else {
        lo = smaller(a * d, b * c);
        hi = larger(a * c, b * d);
    }
    if (lo == 0.0 || hi == 0.0 || lo != lo || hi != hi)
        return product_of_bounds(x, y);
    return (Pair){below(lo), above(hi)};
}

/* 0 if the divisor contains zero */
static inline int quotient(Pair x, Pair y, Pair *value)
{
    double a = x.lo, b = x.hi, c = y.lo, d = y.hi;
    if (c <= 0.0 && d >= 0.0)
        return 0;
    if (d < 0.0) {
        const double p = a, q = c;
        a = -b;
        b = -p;
        c = -d;
        d = -q;
    }
    double lo = a == 0.0 ? 0.0 : below(a / (a > 0.0 ? d : c));
    double hi = b == 0.0 ? 0.0 : above(b / (b > 0.0 ? c : d));
    if (lo != lo)
        lo = a > 0.0 ? 0.0 : -INFINITY;
    if (hi != hi)
        hi = b < 0.0 ? 0.0 : INFINITY;
    *value = (Pair){lo, hi};
    return 1;
}

/* The smallest and the largest size of a number in the interval: max(0, lo, -hi) and
 * max(-lo, hi), with the first of equal numbers as in Python */
static inline Pair sizes(Pair x)
{
    return (Pair){larger(larger(0.0, x.lo), -x.hi), larger(-x.lo, x.hi)};
}

static inline Pair squared(Pair x)
{
    const Pair size = sizes(x);
    return (Pair){size.lo != 0.0 ? nextafter(size.lo * size.lo, 0.0) : 0.0,
                  size.hi != 0.0 ? above(size.hi * size.hi) : 0.0};
}

#endif
