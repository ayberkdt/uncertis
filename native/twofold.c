/* Logarithms and the function erfc of numbers that are the sum of two doubles */
#include "twofold.h"

Twofold log_of(Twofold x, int *fine)
{
    int exponent;
    double low, mantissa = frexp(x.head, &exponent);
    if (mantissa < 0x1.6a09e667f3bcdp-1) { /* the root of 1/2 */
        mantissa *= 2.0;
        exponent -= 1;
    }
    *fine &= shifted(x.tail, -exponent, &low);
    const int index = (int)(mantissa * 64.0 + 0.5);
    if (index < 45 || index > 91) { /* zero, infinite or missing */
        *fine = 0;
        return x;
    }
    const double center = index / 64.0, *table = log_of_64ths[index - 45];
    const Twofold difference = sum_of(mantissa - center, low);
    const Twofold denominator = sum_of(2.0 * center, difference.head);
    const Twofold y =
        over(difference, twofold(denominator.head, denominator.tail + difference.tail));
    const double square = y.head * y.head;
    const double bracket =
        square * (1.0 / 3.0 + square * (1.0 / 5.0 + square * (1.0 / 7.0 + square / 9.0)));
    const double scale = (double)exponent;
    const Twofold first = sum_of(scale * 6.93147180369123816490e-01, table[0]);
    const Twofold second = sum_of(first.head, 2.0 * y.head);
    const double trailing = first.tail + second.tail + scale * 1.90821492927058770002e-10 +
                            table[1] + 2.0 * y.tail + 2.0 * y.head * bracket;
    return quick_sum_of(second.head, trailing);
}

Twofold log1p_minus(Twofold t, int *fine)
{
    if (fabs(t.head) > 1.0 / 16.0) {
        const Twofold one_plus = sum_of(1.0, t.head);
        return plus(log_of(quick_sum_of(one_plus.head, one_plus.tail + t.tail), fine),
                    minus(t));
    }
    static const double inverse[9] = {1.0 / 21.0, 1.0 / 19.0, 1.0 / 17.0, 1.0 / 15.0, 1.0 / 13.0,
                                      1.0 / 11.0, 1.0 / 9.0,  1.0 / 7.0,  1.0 / 5.0};
    const Twofold two_thirds = {0.6666666666666666, 3.700743415417188e-17};
    const Twofold y = over(t, plus(twofold(2.0, 0.0), t));
    const Twofold linear = times(t, y), square = times(y, y);
    const Twofold cubic = times(times(square, y), two_thirds);
    const double s = square.head;
    double bracket = 0.0;
    for (int k = 0; k < 9; k++)
        bracket = bracket * s + inverse[k];
    const double rest = 2.0 * y.head * s * s * bracket;
    return plus(minus(linear), twofold(cubic.head, cubic.tail + rest));
}

Twofold scaled_log_ratio(double a, Twofold numerator, int *fine)
{
    const Twofold shape = {a, 0.0};
    const Twofold t = over(plus(numerator, twofold(-a, 0.0)), shape);
    if (fabs(t.head) <= 0.5)
        return times(shape, log1p_minus(t, fine));
    return times(shape, plus(log_of(over(numerator, shape), fine), minus(t)));
}

/* The remainder of Stirling's series for a >= 15 */
static double stirling_series(double a)
{
    static const double coefficient[7] = {
        1.0 / 156.0,  -691.0 / 360360.0, 1.0 / 1188.0, -1.0 / 1680.0,
        1.0 / 1260.0, -1.0 / 360.0,      1.0 / 12.0,
    };
    const double inverse_square = 1.0 / (a * a);
    double total = 0.0;
    for (int k = 0; k < 7; k++)
        total = total * inverse_square + coefficient[k];
    return total / a;
}

static Twofold stirling_error(Twofold a, int *fine)
{
    if (a.head >= 15.0)
        return twofold(stirling_series(a.head), 0.0);
    const Twofold half = {-0.5, 0.0};
    const int count = (int)ceil(15.0 - a.head);
    Twofold product = a;
    for (int k = 1; k < count; k++)
        product = times(product, plus(a, twofold(k, 0.0)));
    const Twofold lifted = plus(a, twofold(count, 0.0));
    const Twofold lifted_term = times(plus(lifted, half), log_of(lifted, fine));
    const Twofold own_term = times(plus(a, half), log_of(a, fine));
    Twofold total = plus(lifted_term, minus(own_term));
    total = plus(total, twofold(-count, 0.0));
    total = plus(total, twofold(stirling_series(lifted.head), 0.0));
    return plus(total, minus(log_of(product, fine)));
}

Twofold half_log_minus_stirling(Twofold a, int *fine)
{
    const Twofold logarithm = log_of(a, fine);
    return plus(twofold(0.5 * logarithm.head, 0.5 * logarithm.tail),
                minus(stirling_error(a, fine)));
}

double erfc_of(Twofold w)
{
    const double value = library_erfc(w.head);
    if (w.tail == 0.0 || !(fabs(w.head) <= 27.5))
        return value;
    return value - 1.1283791670955126 * library_exp(-w.head * w.head) * w.tail;
}
