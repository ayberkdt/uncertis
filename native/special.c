/* Incomplete gamma and beta functions (see special.h) */
#include "special.h"

#define SERIES_TOLERANCE 0x1p-56
#define NEARLY_ONE 0x1p-49
#define FINE 0x1p-53
#define SMALLEST 1e-300
/* Python goes on with a series up to a limit that grows with the shape. The kernel hands over
 * earlier. */
#define MOST_STEPS 10000

static const Twofold log_sqrt_two_pi = {0.9189385332046728, -3.8782941580672414e-17};

static inline int in_safe_range(double value)
{
    return value >= 1e-280 && value <= 1e280;
}

/* The exponential of an exponent with log sqrt(2 pi) taken off; zero far below the range */
static inline double prefactor(Twofold exponent)
{
    exponent = plus(exponent, minus(log_sqrt_two_pi));
    return exponent.head < -760.0 ? 0.0 : exp_of(exponent);
}

/* -- Gamma ------------------------------------------------------------------------------- */

int gamma_shape(double a, GammaShape *shape)
{
    int fine = in_safe_range(a);
    shape->a = a;
    if (fine)
        shape->fixed = half_log_minus_stirling(twofold(a, 0.0), &fine);
    return fine;
}

/* x^a exp(-x) / Gamma(a) */
static int gamma_prefactor(const GammaShape *shape, double x, double *value)
{
    int fine = in_safe_range(x) && in_safe_range(x / shape->a);
    if (fine)
        *value = prefactor(
            plus(scaled_log_ratio(shape->a, twofold(x, 0.0), &fine), shape->fixed));
    return fine;
}

/* P(a, x) = prefactor * sum x^n / (a (a + 1) ... (a + n)) */
static int by_series(const GammaShape *shape, double x, double *value)
{
    double front, term = 1.0 / shape->a, total = term, denominator = shape->a;
    for (int k = 0; k < MOST_STEPS; k++) {
        denominator += 1.0;
        term *= x / denominator;
        total += term;
        if (fabs(term) <= fabs(total) * SERIES_TOLERANCE) {
            if (!gamma_prefactor(shape, x, &front))
                return 0;
            *value = clamped(total * front);
            return 1;
        }
    }
    return 0;
}

/* Q(a, x) by a continued fraction, with the method of Lentz */
static int by_fraction(const GammaShape *shape, double x, double *value)
{
    const double a = shape->a;
    double b = x + 1.0 - a, front;
    if (fabs(b) < SMALLEST)
        b = SMALLEST;
    double c = 1.0 / SMALLEST, d = 1.0 / b, fraction = d;
    int settled_at = 0;
    for (int k = 1; k <= MOST_STEPS; k++) {
        const double coefficient = -(double)k * ((double)k - a);
        b += 2.0;
        d = coefficient * d + b;
        if (fabs(d) < SMALLEST)
            d = SMALLEST;
        c = b + coefficient / c;
        if (fabs(c) < SMALLEST)
            c = SMALLEST;
        d = 1.0 / d;
        const double delta = d * c, away = fabs(delta - 1.0);
        fraction *= delta;
        if (away <= NEARLY_ONE) {
            if (settled_at == 0)
                settled_at = k;
            if (away <= FINE || k - settled_at >= 32) {
                if (!gamma_prefactor(shape, x, &front))
                    return 0;
                *value = clamped(front * fraction);
                return 1;
            }
        }
    }
    return 0;
}

/* log Gamma(1 + a) for small a */
static double log_gamma_one_plus(double a)
{
    double tail = 0.0;
    for (int k = 19; k >= 0; k--) {
        const double coefficient = zeta[k] / (double)(k + 2);
        tail = (k % 2 == 0 ? coefficient : -coefficient) + a * tail;
    }
    return a * (a * tail - 0.5772156649015329);
}

/* Q(a, x) for a small shape and x < a + 1, without a difference from one */
static int upper_directly(double a, double x, double *value)
{
    const double log_part = library_expm1(a * library_log(x));
    const double gamma_part = library_expm1(-log_gamma_one_plus(a));
    const double combined = log_part + gamma_part + log_part * gamma_part;
    double term = 1.0, total = 0.0;
    for (int k = 1; k <= MOST_STEPS; k++) {
        term *= -x / (double)k;
        const double contribution = term / (a + (double)k);
        total += contribution;
        if (fabs(contribution) <= fabs(total) * SERIES_TOLERANCE) {
            *value = clamped((1.0 + combined) * (-a * total) - combined);
            return 1;
        }
    }
    return 0;
}

#define COLUMNS 13

/* Sums over the powers of eta, all at the same time */
FOR_THIS_PROCESSOR
static void temme_columns(double eta, double *restrict value)
{
    double sums[COLUMNS + 3] = {0.0};
    for (int p = 25; p >= 0; p--)
        for (int k = 0; k < COLUMNS; k++)
            sums[k] = sums[k] * eta + temme[p][k];
    memcpy(value, sums, sizeof(double) * COLUMNS);
}

/* P or Q by Temme's expansion for a >= 20 and x near a */
static int by_expansion(double a, double x, int upper, double *value)
{
    int fine = 1;
    const Twofold shape = {a, 0.0};
    const Twofold t = over(sum_of(x, -a), shape);
    const Twofold exponent = times(shape, log1p_minus(t, &fine)), square = minus(exponent);
    const double root = sqrt(square.head);
    double low = 0.0, column[COLUMNS];
    if (root > 0.0) {
        const Twofold product = product_of(root, root);
        low = (((square.head - product.head) - product.tail) + square.tail) / (2.0 * root);
    }
    const double sign = t.head >= 0.0 ? 1.0 : -1.0;
    const Twofold argument = {sign * root, sign * low};
    const double eta = argument.head / sqrt(0.5 * a), inverse = 1.0 / a;
    double power = 1.0, total = 0.0;
    temme_columns(eta, column);
    for (int k = 0; k < COLUMNS; k++) {
        total += column[k] * power;
        power *= inverse;
        if (power < 1e-22)
            break;
    }
    const double remainder = exp_of(exponent) / sqrt(2.0 * 3.141592653589793 * a) * total;
    *value = clamped(upper ? 0.5 * erfc_of(argument) + remainder
                           : 0.5 * erfc_of(minus(argument)) - remainder);
    return fine && root == root;
}

int incomplete_gamma(const GammaShape *shape, double x, int upper, double *value)
{
    const double a = shape->a;
    if (!(x >= 0.0 && x <= DBL_MAX))
        return 0;
    if (x == 0.0) {
        *value = upper ? 1.0 : 0.0;
        return 1;
    }
    if (a >= 20.0 && fabs(x - a) <= 0.3 * a)
        return by_expansion(a, x, upper, value);
    const int series = x < a + 1.0;
    if (series && upper && a <= 0.05)
        return upper_directly(a, x, value);
    if (!(series ? by_series(shape, x, value) : by_fraction(shape, x, value)))
        return 0;
    if (series == upper)
        *value = clamped(1.0 - *value);
    return 1;
}

/* -- Beta -------------------------------------------------------------------------------- */

int beta_shapes(double a, double b, BetaShapes *shapes)
{
    int fine = in_safe_range(a) && in_safe_range(b);
    shapes->a = a;
    shapes->b = b;
    shapes->total = sum_of(a, b);
    fine = fine && in_safe_range(shapes->total.head);
    if (fine)
        shapes->fixed = plus(plus(half_log_minus_stirling(twofold(a, 0.0), &fine),
                                  half_log_minus_stirling(twofold(b, 0.0), &fine)),
                             minus(half_log_minus_stirling(shapes->total, &fine)));
    return fine;
}

/* x^a y^b / B(a, b) for y = 1 - x */
static int beta_prefactor(const BetaShapes *shapes, double x, double y, double *value)
{
    const double a = shapes->a, b = shapes->b, total = shapes->total.head;
    int fine = in_safe_range(x) && in_safe_range(y) && in_safe_range(x * total / a) &&
               in_safe_range(y * total / b);
    if (!fine)
        return 0;
    const Twofold point = x <= 0.5 ? twofold(x, 0.0) : sum_of(1.0, -y);
    const Twofold other = x <= 0.5 ? sum_of(1.0, -x) : twofold(y, 0.0);
    const Twofold first = scaled_log_ratio(a, times(point, shapes->total), &fine);
    const Twofold second = scaled_log_ratio(b, times(other, shapes->total), &fine);
    *value = prefactor(plus(plus(first, second), shapes->fixed));
    return fine;
}

static inline double away_from_zero(double value)
{
    return fabs(value) < SMALLEST ? SMALLEST : value;
}

/* The continued fraction of I_x(a, b); ``start`` is its first denominator. */
static int beta_fraction(double a, double b, double x, double start, double *value)
{
    const double total = a + b, a_plus_one = a + 1.0, a_minus_one = a - 1.0;
    double c = 1.0, d = 1.0 / away_from_zero(start), fraction = d;
    int settled_at = 0;
    for (int k = 1; k <= MOST_STEPS; k++) {
        const double index = (double)k, doubled = 2.0 * index;
        double coefficient =
            index * (b - index) * x / ((a_minus_one + doubled) * (a + doubled));
        d = away_from_zero(1.0 + coefficient * d);
        c = away_from_zero(1.0 + coefficient / c);
        d = 1.0 / d;
        fraction *= d * c;
        coefficient = -((a + index) * (total + index) * x /
                        ((a + doubled) * (a_plus_one + doubled)));
        d = away_from_zero(1.0 + coefficient * d);
        c = away_from_zero(1.0 + coefficient / c);
        d = 1.0 / d;
        const double delta = d * c, away = fabs(delta - 1.0);
        fraction *= delta;
        if (away <= NEARLY_ONE) {
            if (settled_at == 0)
                settled_at = k;
            if (away <= FINE || k - settled_at >= 32) {
                *value = fraction;
                return 1;
            }
        }
    }
    return 0;
}

int incomplete_beta(const BetaShapes *shapes, double x, double y, double *value)
{
    const double a = shapes->a, b = shapes->b;
    double front, fraction;
    if (!(x >= 0.0 && x <= 1.0 && y >= 0.0 && y <= 1.0) || fabs(x + y - 1.0) > 1e-12)
        return 0;
    if (x == 0.0 || y == 0.0) {
        *value = x == 0.0 ? 0.0 : 1.0;
        return 1;
    }
    if (a >= 1e4 || b >= 1e4 || !beta_prefactor(shapes, x, y, &front))
        return 0;
    if (x < (a + 1.0) / (a + b + 2.0)) {
        if (!beta_fraction(a, b, x, 1.0 - (a + b) * x / (a + 1.0), &fraction))
            return 0;
        *value = clamped(front * fraction / a);
        return 1;
    }
    if (!beta_fraction(b, a, y, 1.0 - (b + a) * y / (b + 1.0), &fraction))
        return 0;
    const double reflected = front * fraction / b;
    if (reflected <= 0.99) {
        *value = clamped(1.0 - reflected);
        return 1;
    }
    if (b <= 0.1 && y * (a + 1.0) <= 0.1)
        return 0;
    if (!beta_fraction(a, b, x, ((1.0 - b) + (a + b) * y) / (a + 1.0), &fraction))
        return 0;
    *value = clamped(front * fraction / a);
    return 1;
}
