/* Numbers that are the sum of two doubles, about 106 bits long.
 *
 * Every function performs the operations of the Python function of the same meaning in
 * uncertis.numerics.special._double_double, in the same order, so it returns the same bits.
 * That module has the references, the bounds of the errors and the reasons for the method. */
#ifndef UNCERTIS_TWOFOLD_H
#define UNCERTIS_TWOFOLD_H

#include "constants.h"
#include "exact.h"
#include "kernels.h"

typedef struct {
    double head, tail;
} Twofold;

static inline Twofold twofold(double head, double tail)
{
    const Twofold made = {head, tail};
    return made;
}

static inline Twofold minus(Twofold x)
{
    return twofold(-x.head, -x.tail);
}

/* a + b and its rounding error */
static inline Twofold sum_of(double a, double b)
{
    const double total = a + b, virtual = total - a;
    return twofold(total, (a - (total - virtual)) + (b - virtual));
}

/* The same if a is the larger one */
static inline Twofold quick_sum_of(double a, double b)
{
    const double total = a + b;
    return twofold(total, b - (total - a));
}

/* a * b and its rounding error, by Veltkamp's splitting into halves */
static inline Twofold product_of(double a, double b)
{
    const double product = a * b;
    if (!(fabs(a) <= 1e300 && fabs(b) <= 1e300) || product - product != 0.0)
        return twofold(product, 0.0);
    double scaled = 134217729.0 * a;
    const double a_high = scaled - (scaled - a), a_low = a - a_high;
    scaled = 134217729.0 * b;
    const double b_high = scaled - (scaled - b), b_low = b - b_high;
    return twofold(product, ((a_high * b_high - product) + a_high * b_low + a_low * b_high) +
                                a_low * b_low);
}

static inline Twofold plus(Twofold x, Twofold y)
{
    const double total = x.head + y.head, virtual = total - x.head;
    const double error =
        (x.head - (total - virtual)) + (y.head - virtual) + x.tail + y.tail;
    const double head = total + error;
    return twofold(head, error - (head - total));
}

static inline Twofold times(Twofold x, Twofold y)
{
    const Twofold product = product_of(x.head, y.head);
    const double error = product.tail + (x.head * y.tail + x.tail * y.head);
    const double head = product.head + error;
    return twofold(head, error - (head - product.head));
}

static inline Twofold over(Twofold x, Twofold y)
{
    const double first = x.head / y.head;
    const Twofold product = product_of(first, y.head);
    const double correction =
        (((x.head - product.head) - product.tail) + x.tail - first * y.tail) / y.head;
    const double head = first + correction;
    return twofold(head, correction - (head - first));
}

/* exp(x) as a double */
static inline double exp_of(Twofold x)
{
    return library_exp(x.head) * (1.0 + x.tail);
}

/* ``fine`` becomes 0 where Python has to look at a number near the end of the range. */
Twofold log_of(Twofold x, int *fine);
/* log(1 + t) - t for |t| <= 1/2 */
Twofold log1p_minus(Twofold t, int *fine);
/* a (log(1 + t) - t) for a (1 + t) = numerator */
Twofold scaled_log_ratio(double a, Twofold numerator, int *fine);
/* log(a) / 2 - sigma(a) with the remainder sigma of Stirling's series */
Twofold half_log_minus_stirling(Twofold a, int *fine);
/* erfc(w) as a double */
double erfc_of(Twofold w);

#endif
