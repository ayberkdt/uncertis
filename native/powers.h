/* Squares and cubes that a good function pow certainly returns.
 *
 * The power is formed with one rounding, and what the rounding left out is formed as well.
 * If the exact power is at most 0.45 units in the last place away from the rounded one, every
 * other double is at least 0.55 units away from it. A function pow whose error stays below
 * 0.55 units has to return the rounded power then.
 *
 * This file does not need Python. native/tests/powers.c compares it with pow. */
#ifndef UNCERTIS_POWERS_H
#define UNCERTIS_POWERS_H

#include <float.h>
#include <math.h>
#include <string.h>

/* a * b without a rounding is product + the result (Veltkamp and Dekker). The numbers are
 * moderate, so nothing overflows and nothing is lost below the smallest double. */
static inline double rest_by_halves(double product, double a, double b)
{
    const double splitter = 134217729.0; /* 2**27 + 1 */
    const double s = splitter * a, a1 = s - (s - a), a2 = a - a1;
    const double t = splitter * b, b1 = t - (t - b), b2 = b - b1;
    return ((a1 * b1 - product) + a1 * b2 + a2 * b1) + a2 * b2;
}

static inline double rest_of_product(double product, double a, double b)
{
#ifdef __FMA__
    return fma(a, b, -product);
#else
    return rest_by_halves(product, a, b);
#endif
}

/* x * x or x * x * x for x > 0, rounded once, the distance to the exact power, and a unit in
 * the last place. 0 if x is not moderate, or if the result is a power of two: below it the
 * doubles lie closer together. */
static inline int rounded_power(double x, int cube, double *value, double *rest, double *unit)
{
    if (!(x > 0x1p-300 && x < 0x1p300))
        return 0;
    double near = x * x, left = rest_of_product(near, x, x);
    if (cube) {
        const double product = near * x;
        left = rest_of_product(product, near, x) + left * x;
        near = product + left;
        left = (product - near) + left;
    }
    unsigned long long bits;
    double power_of_two;
    memcpy(&bits, &near, sizeof bits);
    if (!(bits << 12))
        return 0;
    bits = bits >> 52 << 52;
    memcpy(&power_of_two, &bits, sizeof power_of_two);
    *value = near;
    *rest = fabs(left);
    *unit = DBL_EPSILON * power_of_two;
    return 1;
}

/* The rounded power if pow certainly returns it; else 0 */
static inline int certain_power(double x, int cube, double *value)
{
    double rest, unit;
    return rounded_power(x, cube, value, &rest, &unit) && rest <= 0.45 * unit;
}

#endif
