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

/* log Gamma(2 + z) for |z| <= 1/2 */
static double log_gamma_near_two(double z)
{
    double tail = 0.0;
    for (int k = (int)(sizeof log_gamma_series / sizeof *log_gamma_series) - 1; k >= 0; k--)
        tail = log_gamma_series[k] + z * tail;
    return z * (z * tail + 0.42278433509846713);
}

/* log Gamma(1 + a) for 0 < a <= 1 */
static double log_gamma_one_plus(double a)
{
    return a > 0.5 ? log_gamma_near_two(a - 1.0) : log_gamma_near_two(a) - library_log1p(a);
}

/* Q(a, x) for a shape below one and x < a + 1, without a difference from one */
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
    if (series && upper && a <= 0.8)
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

/* a + 1 - (a + b) x for y = 1 - x; the smaller of x and y is exact. */
static double first_denominator(const BetaShapes *shapes, double x, double y)
{
    const Twofold a = {shapes->a, 0.0}, less = {-shapes->b, 0.0}, one = {1.0, 0.0};
    const Twofold excess = x <= 0.5 ? plus(a, minus(times(shapes->total, twofold(x, 0.0))))
                                    : plus(times(shapes->total, twofold(y, 0.0)), less);
    return plus(excess, one).head;
}

/* The factor of x^a y^b / (a B(a, b)) in I_x(a, b): the even part of a continued fraction,
 * with the method of Lentz */
static int beta_fraction(const BetaShapes *shapes, double x, double y, double *value)
{
    const double a = shapes->a, b = shapes->b, total = a + b;
    const double start = first_denominator(shapes, x, y);
    double fraction = away_from_zero(start / (a + 1.0)), c = fraction, d = 0.0;
    double lead = 1.0; /* a + k - 1; the factor a of the first numerator is left out */
    int settled_at = 0;
    for (int k = 1; k <= MOST_STEPS; k++) {
        const double index = (double)k, odd = a + (2.0 * index - 1.0);
        const double rise = index * (b - index) * x / odd;
        const double numerator = lead * ((total + (index - 1.0)) * x / odd) * rise;
        lead = a + index;
        const double share = lead / (a + (2.0 * index + 1.0));
        const double denominator = index + rise + share * (start + index * (1.0 + y));
        d = 1.0 / away_from_zero(denominator + numerator * d);
        c = away_from_zero(denominator + numerator / c);
        const double delta = d * c, away = fabs(delta - 1.0);
        fraction *= delta;
        if (away <= NEARLY_ONE) {
            if (settled_at == 0)
                settled_at = k;
            if (away <= FINE || k - settled_at >= 32) {
                *value = 1.0 / fraction;
                return 1;
            }
        }
    }
    return 0;
}

/* log(y^b Gamma(a + b) / Gamma(a)) for b <= 1 */
static double log_scaled_gamma_ratio(double a, double b, double y)
{
    static const double stirling[] = {1.0 / 12.0,   -1.0 / 360.0,      1.0 / 1260.0, -1.0 / 1680.0,
                                      1.0 / 1188.0, -691.0 / 360360.0, 1.0 / 156.0};
    double lift = 0.0, z = a, remainder = 0.0;
    for (; z < 15.0; z += 1.0)
        lift += library_log1p(b / z);
    const double shift = library_log1p(b / z), inverse = 1.0 / z, square = inverse * inverse;
    double power = inverse;
    for (int k = 0; k < 7; k++) {
        remainder += stirling[k] * power * library_expm1(-(2.0 * k + 1.0) * shift);
        power *= square;
    }
    /* A product below the normal range has lost digits. */
    const double product = y * z;
    const double logarithm =
        product >= DBL_MIN ? library_log(product) : library_log(y) + library_log(z);
    return b * logarithm - b + (z + b - 0.5) * shift + remainder - lift;
}

/* I_x(a, b) for b <= 1 and x behind the branch point, from a series in y = 1 - x */
static int small_shape_complement(double a, double b, double y, double *value)
{
    const double exponent = log_scaled_gamma_ratio(a, b, y) - log_gamma_one_plus(b);
    if (!isfinite(exponent))
        return 0;
    const double combined = library_expm1(exponent);
    double coefficient = 1.0, power = 1.0, total = 0.0;
    for (int k = 1; k <= MOST_STEPS; k++) {
        coefficient *= ((double)k - a) / (double)k;
        power *= y;
        const double term = coefficient * power / (b + (double)k);
        total += term;
        if (fabs(term) <= fabs(total) * SERIES_TOLERANCE || term == 0.0) {
            *value = clamped(-combined - (1.0 + combined) * b * total);
            return 1;
        }
    }
    return 0;
}

/* log(Gamma(N + h + 1/2) / (Gamma(N - h + 1/2) N^(2h))) */
static double log_central_gamma_ratio(double center, double half)
{
    const double t = half / center, square = t * t;
    double power = half * square, total = 0.0;
    for (double order = 2.0;; order += 2.0) {
        const double term = power / (order * (order + 1.0));
        total += term;
        if (term <= 1e-17 * total)
            break;
        power *= square;
    }
    const double scale = 1.0 / (center * center * (1.0 - square)), first = half / 12.0 * scale;
    const double second =
        7.0 * half / 1440.0 * (3.0 + square) * scale * scale / (1.0 - square);
    return first - second - 2.0 * total;
}

#define TERMS 80

/* I_t(s, L), or I_(1-t)(L, s) if ``upper`` is 0, for a large shape L by a series of incomplete
 * gamma functions. ``rest`` is 1 - t. */
static int gamma_series(double large, double small, double point, double rest, int upper,
                        double *value)
{
    static const double ones[TERMS] = {
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    int fine = 1, n = 0;
    const Twofold middle = sum_of(large, 0.5 * (small - 1.0));
    const Twofold w =
        point <= 0.5
            ? plus(twofold(point, 0.0), minus(log1p_minus(twofold(-point, 0.0), &fine)))
            : minus(log_of(twofold(rest, 0.0), &fine));
    const Twofold argument = times(middle, w);
    const double big = middle.head, z = argument.head, ratio = z / big;
    double e[TERMS], terms[TERMS], width = 1.0, slope = 0.0, weight = 1.0, total = 0.0;
    if (!fine || !(z >= 0.0))
        return 0;
    const double front = library_exp(log_central_gamma_ratio(big, 0.5 * small));
    for (; n < TERMS; n++) {
        const double shape = small + 2.0 * n;
        double following = 0.0, tail;
        GammaShape gamma;
        e[n] = 1.0;
        if (n > 0) {
            for (int k = 1; k <= n; k++)
                terms[k - 1] = (double)k * sinhc[k - 1] * e[n - k];
            if (!dot_rounded_once(terms, ones, n, &following))
                return 0;
            e[n] = (small - 1.0) * following / (double)n;
            weight *= (n == 1 && small < 1.0 ? small : shape - 2.0) * (shape - 1.0) /
                      (big * big);
        }
        const double factor = e[n] * weight;
        slope += e[n] * width;
        width *= ratio * ratio;
        if (!gamma_shape(shape, &gamma) || !incomplete_gamma(&gamma, z, !upper, &tail))
            return 0;
        const double term = factor * tail;
        total += term;
        if (n > 0 && fabs(term) <= 1e-17 * fabs(total))
            break;
    }
    if (n == TERMS)
        return 0;
    if (z > 0.0) {
        GammaShape gamma;
        double density;
        if (!gamma_shape(small, &gamma) || !gamma_prefactor(&gamma, z, &density))
            return 0;
        const double change = density * (argument.tail / z) * slope;
        total += upper ? change : -change;
    }
    *value = clamped(front * total);
    return 1;
}

/* I_x(a, b) for a very large shape: 1 with the value, 0 if there is another way for these
 * arguments, -1 if Python has to do it */
static int large_shape(double a, double b, double x, double y, double *value)
{
    const int first = a >= b;
    const double large = first ? a : b, small = first ? b : a;
    const double point = first ? y : x, rest = first ? x : y;
    if (large < 1e4 || point > 0x1.43a54e4e98864p-1)
        return 0;
    if (large > 1e100)
        return -1;
    const double big = large + 0.5 * (small - 1.0);
    if (fabs(small - 1.0) * small * (small + 1.0) > 24.0 * big * big)
        return 0;
    double lower, upper;
    if (!gamma_series(large, small, point, rest, 1, &lower))
        return -1;
    upper = 1.0 - lower;
    if (lower > 0.5) {
        if (!gamma_series(large, small, point, rest, 0, &upper))
            return -1;
        lower = 1.0 - upper;
    }
    *value = clamped(first ? upper : lower);
    return 1;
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
    const int found = large_shape(a, b, x, y, value);
    if (found != 0)
        return found == 1;
    if (x < (a + 1.0) / (a + b + 2.0)) {
        if (!beta_fraction(shapes, x, y, &fraction) || !beta_prefactor(shapes, x, y, &front))
            return 0;
        *value = clamped(front * fraction / a);
        return 1;
    }
    if (b <= 1.0)
        return small_shape_complement(a, b, y, value);
    const BetaShapes other = {b, a, shapes->total, shapes->fixed};
    if (!beta_fraction(&other, y, x, &fraction) || !beta_prefactor(shapes, x, y, &front))
        return 0;
    *value = clamped(1.0 - front * fraction / b);
    return 1;
}
