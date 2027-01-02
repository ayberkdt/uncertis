/* Tails and quantiles of laws of probability (see laws.h) */
#include "laws.h"

#define HALF_LOG_TWO_PI 0x1.d67f1c864beb4p-1 /* as 0.5 * math.log(2.0 * math.pi) */
#define ROOT_OF_TWO 0x1.6a09e667f3bcdp+0
#define PI 3.141592653589793

static inline int is_finite(double value)
{
    return value - value == 0.0;
}

/* The smaller one as min(a, b) of Python returns it, and the larger one as max(a, b) */
static inline double least(double a, double b)
{
    return b < a ? b : a;
}

static inline double greatest(double a, double b)
{
    return b > a ? b : a;
}

/* -- The normal law ----------------------------------------------------------------------- */

/* Whether this build of Python fuses products and sums in its quantile of the normal law */
static int fused = 0;

/* a b + c. The two branches differ in the last bit where the product is not exact. */
#define PRODUCT_AND_SUM(a, b, c) (with_fusion ? fma(a, b, c) : (a) * (b) + (c))

static ALWAYS_INLINE double ratio(const double *above, const double *below, double r,
                                  double factor, int with_fusion)
{
    double num = above[0], den = below[0];
    for (int k = 1; k < 8; k++) {
        num = PRODUCT_AND_SUM(num, r, above[k]);
        den = PRODUCT_AND_SUM(den, r, below[k]);
    }
    return num * factor / den;
}

/* The method of Wichura (1988, algorithm AS 241), as statistics.NormalDist.inv_cdf has it */
static ALWAYS_INLINE double quantile_of_normal(double p, double mu, double sigma,
                                               int with_fusion)
{
    static const double above[3][8] = {
        {2.5090809287301226727e+3, 3.3430575583588128105e+4, 6.7265770927008700853e+4,
         4.5921953931549871457e+4, 1.3731693765509461125e+4, 1.9715909503065514427e+3,
         1.3314166789178437745e+2, 3.3871328727963666080e+0},
        {7.74545014278341407640e-4, 2.27238449892691845833e-2, 2.41780725177450611770e-1,
         1.27045825245236838258e+0, 3.64784832476320460504e+0, 5.76949722146069140550e+0,
         4.63033784615654529590e+0, 1.42343711074968357734e+0},
        {2.01033439929228813265e-7, 2.71155556874348757815e-5, 1.24266094738807843860e-3,
         2.65321895265761230930e-2, 2.96560571828504891230e-1, 1.78482653991729133580e+0,
         5.46378491116411436990e+0, 6.65790464350110377720e+0}};
    static const double below[3][8] = {
        {5.2264952788528545610e+3, 2.8729085735721942674e+4, 3.9307895800092710610e+4,
         2.1213794301586595867e+4, 5.3941960214247511077e+3, 6.8718700749205790830e+2,
         4.2313330701600911252e+1, 1.0},
        {1.05075007164441684324e-9, 5.47593808499534494600e-4, 1.51986665636164571966e-2,
         1.48103976427480074590e-1, 6.89767334985100004550e-1, 1.67638483018380384940e+0,
         2.05319162663775882187e+0, 1.0},
        {2.04426310338993978564e-15, 1.42151175831644588870e-7, 1.84631831751005468180e-5,
         7.86869131145613259100e-4, 1.48753612908506148525e-2, 1.36929880922735805310e-1,
         5.99832206555887937690e-1, 1.0}};
    const double q = p - 0.5;
    if (fabs(q) <= 0.425) {
        const double r = with_fusion ? fma(-q, q, 0.180625) : 0.180625 - q * q;
        return PRODUCT_AND_SUM(ratio(above[0], below[0], r, q, with_fusion), sigma, mu);
    }
    const double r = sqrt(-library_log(q <= 0.0 ? p : 1.0 - p));
    const int far = !(r <= 5.0);
    const double x = ratio(above[1 + far], below[1 + far], r - (far ? 5.0 : 1.6), 1.0,
                           with_fusion);
    return PRODUCT_AND_SUM(q < 0.0 ? -x : x, sigma, mu);
}

double normal_quantile(double p, double mu, double sigma)
{
    return fused ? quantile_of_normal(p, mu, sigma, 1) : quantile_of_normal(p, mu, sigma, 0);
}

/* (x - mu) / sigma with its rounding error */
Twofold standardized(double x, double mu, double sigma)
{
    const Twofold difference = sum_of(x, -mu);
    const double high = difference.head / sigma;
    if (fabs(high) < 0.7 || !is_finite(difference.tail) || !is_finite(high))
        return twofold(high, 0.0);
    const Twofold product = product_of(high, sigma);
    const double remainder =
        ((difference.head - product.head) - product.tail) + difference.tail;
    return quick_sum_of(high, remainder / sigma);
}

/* P(Z > z) of the standard normal law */
double normal_upper(Twofold z)
{
    static const double root = 0.7071067811865476, root_high = 0x1.6a09e68p-1,
                        root_low = -0x1.80c433p-29, rest = -4.833646656726457e-17;
    const double argument = z.head * root;
    if (fabs(argument) < 0.7 * root || fabs(z.head) > 1e300)
        return 0.5 * library_erfc(argument);
    const double scaled = 134217729.0 * z.head;
    const double high = scaled - (scaled - z.head), low = z.head - high;
    const double error =
        ((high * root_high - argument) + high * root_low + low * root_high) + low * root_low;
    return 0.5 * erfc_of(twofold(argument, error + z.head * rest + z.tail * root));
}

/* The logarithm of P(Z > z) */
static double log_normal_upper(double z)
{
    if (z == Py_HUGE_VAL)
        return -Py_HUGE_VAL;
    if (z == -Py_HUGE_VAL)
        return 0.0;
    if (z < 35.0) {
        if (z < 0.0)
            return library_log1p(-normal_upper(twofold(-z, -0.0)));
        return library_log(normal_upper(twofold(z, 0.0)));
    }
    double fraction = z;
    for (int k = 40; k > 0; k--)
        fraction = z + (double)k / fraction;
    const Twofold square = product_of(z, z);
    const double tail =
        -0.5 * square.tail - z * 0.0 - 0.9189385332046728 - library_log(fraction);
    return -0.5 * square.head + tail;
}

/* log(exp(larger) - exp(smaller)) */
static double log_difference(double larger, double smaller)
{
    if (larger == -Py_HUGE_VAL || smaller >= larger)
        return -Py_HUGE_VAL;
    if (smaller == -Py_HUGE_VAL)
        return larger;
    const double gap = smaller - larger;
    if (gap > -0x1.62e42fefa39efp-1)
        return larger + library_log(-library_expm1(gap));
    return larger + library_log1p(-library_exp(gap));
}

/* log P(lower <= Z <= upper) */
static double log_interval(double lower, double upper)
{
    if (upper <= lower)
        return -Py_HUGE_VAL;
    if (lower >= 0.0)
        return log_difference(log_normal_upper(lower), log_normal_upper(upper));
    if (upper <= 0.0)
        return log_difference(log_normal_upper(-upper), log_normal_upper(-lower));
    const double high = upper == Py_HUGE_VAL ? 1.0 : library_erf(upper / ROOT_OF_TWO);
    const double low = lower == -Py_HUGE_VAL ? -1.0 : library_erf(lower / ROOT_OF_TWO);
    return library_log(0.5 * (high - low));
}

/* The same for a short interval that begins at ``anchor`` */
static double log_short_interval(double anchor, double width)
{
    double previous = 0.0, current = 1.0, power = width, total = width;
    int small = 0;
    for (int k = 1; k < 200 && small < 2; k++) {
        const double following = (-anchor * current - previous) / (double)k;
        power *= width;
        const double term = following * power / (double)(k + 1);
        total += term;
        previous = current;
        current = following;
        small = fabs(term) <= 1e-17 * fabs(total) ? small + 1 : 0;
    }
    return -0.5 * anchor * anchor - HALF_LOG_TWO_PI + library_log(total);
}

static double log_mass_from(double anchor, double width, double far)
{
    if (width <= 0.0)
        return -Py_HUGE_VAL;
    if (width * (fabs(anchor) + width) <= 0.5)
        return log_short_interval(anchor, width);
    return log_interval(least(anchor, far), greatest(anchor, far));
}

/* -- Tails -------------------------------------------------------------------------------- */

static int gamma_tail(Law *law, double x, int upper, double *value)
{
    if (!law->ready[0] && !(law->ready[0] = gamma_shape(law->p[0], &law->gamma)))
        return 0;
    const double scaled = law->p[1] * x;
    if (!(x > 0.0) || scaled == Py_HUGE_VAL) {
        *value = (x > 0.0) == upper ? 0.0 : 1.0;
        return x == x;
    }
    return incomplete_gamma(&law->gamma, scaled, upper, value);
}

/* I_x(a, b) for the lower tail, I_y(b, a) for the upper one */
static int beta_tail(Law *law, double x, double y, double a, double b, int upper,
                     double *value)
{
    BetaShapes *shapes = law->beta + upper;
    if (!law->ready[upper] &&
        !(law->ready[upper] = upper ? beta_shapes(b, a, shapes) : beta_shapes(a, b, shapes)))
        return 0;
    return upper ? incomplete_beta(shapes, y, x, value) : incomplete_beta(shapes, x, y, value);
}

/* One shape is one, and the point is near the end where the tail is small */
static int closed_tail(double log_base, double shape, double point, double *value)
{
    if (point < 2.0 / (shape + 3.0))
        return 0;
    *value = -library_expm1(shape * log_base);
    return *value < 1e-3;
}

static int unit_beta_tail(Law *law, double x, double a, double b, int upper, double *value)
{
    if (x <= 0.0 || x >= 1.0) {
        *value = (x >= 1.0) == upper ? 0.0 : 1.0;
        return 1;
    }
    if (upper ? b == 1.0 && closed_tail(library_log(x), a, 1.0 - x, value)
              : a == 1.0 && closed_tail(library_log1p(-x), b, x, value))
        return 1;
    return beta_tail(law, x, 1.0 - x, a, b, upper, value);
}

static int student_tail(Law *law, double x, int upper, double *value)
{
    const double nu = law->p[0], z = (x - law->p[1]) / law->p[2], size = fabs(z);
    const double squared = size * size, denominator = nu + squared;
    /* The tail is that of |z| on the side of z. */
    const int far = upper ? z > 0.0 : z < 0.0;
    if (!(denominator < Py_HUGE_VAL) ||
        !beta_tail(law, nu / denominator, squared / denominator, 0.5 * nu, 0.5, 0, value))
        return 0;
    *value = far ? 0.5 * *value : 1.0 - 0.5 * *value;
    return 1;
}

static int fisher_tail(Law *law, double x, int upper, double *value)
{
    const double first = law->p[0], second = law->p[1], numerator = first * x;
    const double denominator = numerator + second;
    if (!(x > 0.0) || !(numerator < Py_HUGE_VAL))
        return 0;
    return beta_tail(law, numerator / denominator, second / denominator, 0.5 * first,
                     0.5 * second, upper, value);
}

/* The logarithm of a tail of the truncated normal law. The parameters are mu, sigma, both
 * ends, both standardized ends and the logarithm of the mass between them. */
static double log_truncated_tail(const double *p, double x, int upper)
{
    if (upper ? x >= p[3] : x <= p[2])
        return -Py_HUGE_VAL;
    if (upper ? x <= p[2] : x >= p[3])
        return 0.0;
    const double z = (x - p[0]) / p[1];
    double mass;
    if (upper)
        mass = p[3] < Py_HUGE_VAL ? log_mass_from(-p[5], (p[3] - x) / p[1], -z)
                                  : log_interval(z, Py_HUGE_VAL);
    else
        mass = p[2] > -Py_HUGE_VAL ? log_mass_from(p[4], (x - p[2]) / p[1], z)
                                   : log_interval(-Py_HUGE_VAL, z);
    return least(0.0, mass - p[6]);
}

int law_tail(Law *law, double x, int upper, double *value)
{
    switch (law->family) {
    case NORMAL: {
        const Twofold z = standardized(x, law->p[0], law->p[1]);
        *value = normal_upper(upper ? z : minus(z));
        return is_finite(x);
    }
    case GAMMA: return is_finite(x) && gamma_tail(law, x, upper, value);
    case BETA:
        return is_finite(x) && unit_beta_tail(law, x, law->p[0], law->p[1], upper, value);
    case STUDENT: return is_finite(x) && student_tail(law, x, upper, value);
    case FISHER: return fisher_tail(law, x, upper, value);
    default: return 0;
    }
}

/* -- Inversion ---------------------------------------------------------------------------- */

/* The equation log(tail at x(t)) = target, for the tail that has the smaller probability */
typedef struct {
    Law *law;
    int upper;
    double target;
} Search;

static double logistic(double t)
{
    if (t >= 0.0)
        return 1.0 / (1.0 + library_exp(-t));
    const double grown = library_exp(t);
    return grown / (1.0 + grown);
}

static double bounded_exp(double t)
{
    if (t == Py_HUGE_VAL || t == -Py_HUGE_VAL)
        return t > 0.0 ? t : 0.0;
    return library_exp(least(greatest(t, -744.0), 709.0));
}

/* The point of the law that belongs to a coordinate */
static double point_at(const Law *law, double t)
{
    const double *p = law->p;
    switch (law->family) {
    case GAMMA:
    case FISHER: return bounded_exp(t);
    case BETA: return logistic(t);
    case STUDENT: return p[1] + p[2] * library_sinh(t);
    default: /* the truncated normal law */
        if (p[2] > -Py_HUGE_VAL && p[3] < Py_HUGE_VAL) {
            const double width = p[3] - p[2];
            return t <= 0.0 ? p[2] + width * logistic(t) : p[3] - width * logistic(-t);
        }
        if (p[2] > -Py_HUGE_VAL)
            return p[2] + p[1] * bounded_exp(t);
        if (p[3] < Py_HUGE_VAL)
            return p[3] - p[1] * bounded_exp(-t);
        return p[0] + p[1] * library_sinh(t);
    }
}

static int residual(const Search *search, double t, double *value)
{
    const double x = point_at(search->law, t);
    double tail;
    if (x == Py_HUGE_VAL || x == -Py_HUGE_VAL) {
        /* The upper tail is zero and the lower one is one at the upper end. */
        const int empty = (x > 0.0) == search->upper;
        tail = empty ? -Py_HUGE_VAL : 0.0;
        *value = search->upper ? search->target - tail : tail - search->target;
    } else {
        if (search->law->family == TRUNCATED_NORMAL) {
            tail = log_truncated_tail(search->law->p, x, search->upper);
        } else {
            if (!law_tail(search->law, x, search->upper, &tail) ||
                (search->law->family == FISHER && !(tail > 0.0)))
                return 0;
            tail = tail > 0.0 ? library_log(tail) : -Py_HUGE_VAL;
        }
        *value = search->upper ? search->target - tail : tail - search->target;
    }
    *value = greatest(-1e200, least(1e200, *value));
    return *value == *value;
}

/* Brent's method between two points with residuals of different signs */
static int root_between(const Search *search, double a, double b, double fa, double fb,
                        double *root)
{
    double c = b, fc = fb, d = b - a, e = d;
    if (fa == 0.0 || fb == 0.0) {
        *root = fa == 0.0 ? a : b;
        return 1;
    }
    for (int k = 0; k < 300; k++) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a;
            fc = fa;
            d = e = b - a;
        }
        if (fabs(fc) < fabs(fb)) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        const double tolerance = 2.0 * DBL_EPSILON * fabs(b) + 0.5e-30;
        const double midpoint = 0.5 * (c - b);
        if (fabs(midpoint) <= tolerance || fb == 0.0)
            break;
        double step = midpoint, last = midpoint;
        if (fabs(e) >= tolerance && fabs(fa) > fabs(fb)) {
            const double s = fb / fa;
            double p, q;
            if (a == c) {
                p = 2.0 * midpoint * s;
                q = 1.0 - s;
            } else {
                const double r = fb / fc;
                q = fa / fc;
                p = s * (2.0 * midpoint * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0)
                q = -q;
            p = fabs(p);
            if (2.0 * p < least(3.0 * midpoint * q - fabs(tolerance * q), fabs(e * q))) {
                last = d;
                step = p / q;
            }
        }
        d = step;
        e = last;
        a = b;
        fa = fb;
        b += fabs(d) > tolerance ? d : copysign(tolerance, midpoint);
        if (!residual(search, b, &fb))
            return 0;
    }
    *root = b;
    return 1;
}

/* Go from ``start`` in growing steps until the residual changes its sign. */
static int coordinate_of(const Search *search, double start, double minimum, double maximum,
                         double *root)
{
    const double origin = least(greatest(start, minimum), maximum);
    double value, step = 1.0, near = origin, near_value;
    if (!residual(search, origin, &value))
        return 0;
    if (value == 0.0) {
        *root = origin;
        return 1;
    }
    near_value = value;
    const int rising = value < 0.0;
    for (int k = 0; k < 64; k++) {
        const double next =
            rising ? least(origin + step, maximum) : greatest(origin - step, minimum);
        double next_value;
        if (!residual(search, next, &next_value))
            return 0;
        if (rising ? next_value >= 0.0 : next_value <= 0.0)
            return rising
                       ? root_between(search, near, next, near_value, next_value, root)
                       : root_between(search, next, near, next_value, near_value, root);
        if (rising ? next >= maximum : next <= minimum)
            return 0; /* beyond the range */
        near = next;
        near_value = next_value;
        step *= 2.0;
    }
    return 0;
}

static int by_inversion(Law *law, double lower, double upper, double *x)
{
    const double *p = law->p;
    const Search search = {law, !(lower <= upper), library_log(lower <= upper ? lower : upper)};
    double start = 0.0, minimum = -744.0, maximum = 709.0, t;
    switch (law->family) {
    case GAMMA: {
        const double center = p[0] / p[1];
        if (!(center > 0.0) || !is_finite(center))
            return 0;
        start = library_log(center);
        break;
    }
    case FISHER: break;
    case BETA: {
        const double center = p[0] / (p[0] + p[1]);
        if (!(center > 0.0 && center < 1.0))
            return 0;
        start = library_log(center) - library_log1p(-center);
        maximum = 744.0;
        break;
    }
    case STUDENT:
        if (lower == upper) {
            *x = p[1];
            return 1;
        }
        minimum = -710.0;
        maximum = 710.0;
        break;
    default:
        if (p[2] > -Py_HUGE_VAL && p[3] < Py_HUGE_VAL) {
            maximum = 744.0;
        } else if (p[2] > -Py_HUGE_VAL) {
            start = library_log(p[4] >= 0.0 ? 1.0 / (1.0 + p[4]) : 1.0 - p[4]);
        } else if (p[3] < Py_HUGE_VAL) {
            start = -library_log(p[5] <= 0.0 ? 1.0 / (1.0 - p[5]) : 1.0 + p[5]);
            minimum = -709.0;
            maximum = 744.0;
        } else {
            minimum = -710.0;
            maximum = 710.0;
        }
    }
    if (!coordinate_of(&search, start, minimum, maximum, &t))
        return 0;
    *x = point_at(law, t);
    /* Near the ends of the range Python looks for the nearest double. */
    if (law->family == BETA)
        return *x >= DBL_MIN && *x < 1.0 - 0x1p-40;
    if (law->family == FISHER)
        return *x >= DBL_MIN && *x < 0x1p1020;
    if (law->family == TRUNCATED_NORMAL) {
        if (p[2] > -Py_HUGE_VAL)
            *x = greatest(*x, p[2]);
        if (p[3] < Py_HUGE_VAL)
            *x = least(*x, p[3]);
    }
    return is_finite(*x);
}

/* -- Quantiles ---------------------------------------------------------------------------- */

/* expm1(power) / xi with its limit for a shape near zero; 0 beyond the range */
static int bent(double power, double xi, double limit, double *value)
{
    if (power > 709.0)
        return 0;
    *value = fabs(power) < 1e-280 ? limit : library_expm1(power) / xi;
    return 1;
}

int law_quantile(Law *law, double p, int upper, double *x)
{
    const double *q = law->p;
    if (!(p > 0.0 && p < 1.0))
        return 0;
    double value, found = 0.0;
    switch (law->family) {
    case NORMAL:
        found = upper ? q[0] - q[1] * normal_quantile(p, 0.0, 1.0)
                      : normal_quantile(p, q[0], q[1]);
        break;
    case LOG_NORMAL:
        found = library_exp(upper ? q[0] - q[1] * normal_quantile(p, 0.0, 1.0)
                                  : normal_quantile(p, q[0], q[1]));
        break;
    case UNIFORM:
        found = upper ? greatest(q[1] - p * (q[1] - q[0]), q[0])
                      : least(q[0] + p * (q[1] - q[0]), q[1]);
        break;
    case EXPONENTIAL: found = -(upper ? library_log(p) : library_log1p(-p)) / q[0]; break;
    case WEIBULL:
        if (!python_power(-(upper ? library_log(p) : library_log1p(-p)), 1.0 / q[0], &value))
            return 0;
        found = q[1] * value;
        break;
    case GUMBEL_MAX:
    case GUMBEL_MIN: {
        const int turned = (law->family == GUMBEL_MIN) != upper;
        const double below = turned ? 1.0 - p : p, above = turned ? p : 1.0 - p;
        value = -library_log(below <= above ? -library_log(below) : -library_log1p(-above));
        found = q[0] + q[1] * (law->family == GUMBEL_MAX ? value : -value);
        break;
    }
    case TRIANGULAR: {
        const double a = q[0], c = q[1], b = q[2], width = b - a, split = (c - a) / width;
        const double below = upper ? 1.0 - p : p, above = upper ? p : 1.0 - p;
        found = below <= split
                    ? least(a + width * sqrt(below * split), b)
                    : greatest(b - width * sqrt(above * ((b - c) / width)), a);
        break;
    }
    case LOGISTIC:
        found = q[0] + q[1] * (upper ? library_log1p(-p) - library_log(p)
                                     : library_log(p) - library_log1p(-p));
        break;
    case LAPLACE:
        value = q[1] * library_log(2.0 * (p <= 0.5 ? p : 1.0 - p));
        found = (p <= 0.5) != upper ? q[0] + value : q[0] - value;
        break;
    case CAUCHY:
        value = p == 0.5 ? 0.0 : q[1] / library_tan(PI * (p < 0.5 ? p : 1.0 - p));
        found = p == 0.5 ? q[0] : (p < 0.5) == upper ? q[0] + value : q[0] - value;
        break;
    case PARETO:
        value = -(upper ? library_log(p) : library_log1p(-p)) / q[1];
        if (!(value < 709.0))
            return 0;
        found = q[0] * library_exp(value);
        break;
    case RAYLEIGH:
        found = q[0] * sqrt(-2.0 * (upper ? library_log(p) : library_log1p(-p)));
        break;
    case EXTREME_VALUE: {
        const double below = upper ? 1.0 - p : p, above = upper ? p : 1.0 - p;
        const double exponent =
            library_log(below <= above ? -library_log(below) : -library_log1p(-above));
        if (!bent(-q[0] * exponent, q[0], -exponent, &value))
            return 0;
        found = q[1] + q[2] * value;
        break;
    }
    case EXCESS: {
        const double exponent = -(upper ? library_log(p) : library_log1p(-p));
        if (!bent(q[0] * exponent, q[0], exponent, &value))
            return 0;
        found = q[1] + q[2] * value;
        if (q[3] < Py_HUGE_VAL)
            found = least(found, q[3]);
        break;
    }
    default:
        if (!by_inversion(law, upper ? 1.0 - p : p, upper ? p : 1.0 - p, &found))
            return 0;
        if (law->placed)
            found = law->shift + law->scale * found;
    }
    *x = found;
    return is_finite(found);
}

int make_law(Law *law, int family, const double *parameters)
{
    memset(law, 0, sizeof *law);
    memcpy(law->p, parameters, sizeof law->p);
    if (family < 0 || family >= FAMILIES)
        return 0;
    law->family = (enum family)family;
    if (family == PERT) { /* a beta law on another interval */
        law->family = BETA;
        law->placed = 1;
        law->shift = parameters[2];
        law->scale = parameters[3];
    }
    return 1;
}

/* -- Draws -------------------------------------------------------------------------------- */

int law_draw(Law *law, Twister *twister, double *x)
{
    const double *q = law->p;
    double found;
    switch (law->family) {
    case NORMAL: found = gauss(twister, q[0], q[1]); break;
    case LOG_NORMAL:
        found = library_exp(gauss(twister, q[0], q[1]));
        if (!(found > 0.0))
            return 0;
        break;
    case UNIFORM: found = q[0] + uniform(twister) * (q[1] - q[0]); break;
    case EXPONENTIAL:
    case WEIBULL: {
        const double u = uniform(twister), exponent = u == 0.0 ? 0.0 : -library_log1p(-u);
        if (law->family == EXPONENTIAL)
            found = exponent / q[0];
        else if (python_power(exponent, 1.0 / q[0], &found))
            found = q[1] * found;
        else
            return 0;
        break;
    }
    case TRIANGULAR: {
        const double u = uniform(twister);
        if (u > 0.0)
            return law_quantile(law, u, 0, x);
        found = least(q[0] + (q[2] - q[0]) * sqrt(0.0), q[2]);
        break;
    }
    case GUMBEL_MIN:
    case EXCESS:
    case PARETO:
    case RAYLEIGH: return law_quantile(law, open_unit(twister), 1, x);
    case GAMMA: {
        const double logarithm = log_gamma_draw(twister, q[0]) + -library_log(q[1]);
        if (logarithm > 709.0)
            return 0;
        found = logarithm > -745.2 ? library_exp(logarithm) : 0.0;
        break;
    }
    case BETA: {
        const double first = log_gamma_draw(twister, q[0]);
        found = logistic(first - log_gamma_draw(twister, q[1]));
        if (law->placed)
            found = law->shift + law->scale * found;
        break;
    }
    case STUDENT: {
        const double normal = gauss(twister, 0.0, 1.0), half = 0.5 * q[0];
        const double logarithm = log_gamma_draw(twister, half);
        const double factor = library_exp(least(0.5 * (library_log(half) - logarithm), 709.0));
        found = q[1] + q[2] * normal * factor;
        break;
    }
    case FISHER: {
        const double first = 0.5 * q[0], second = 0.5 * q[1];
        const double above = log_gamma_draw(twister, first);
        const double below = log_gamma_draw(twister, second);
        const double logarithm = above - below + (library_log(second) - library_log(first));
        if (logarithm > 709.0)
            return 0;
        found = logarithm > -745.2 ? library_exp(logarithm) : 0.0;
        break;
    }
    default: return law_quantile(law, open_unit(twister), 0, x);
    }
    *x = found;
    return is_finite(found);
}

/* -- Kernels ------------------------------------------------------------------------------ */

/* All arguments as numbers; 0 for a wrong count, a keyword or something else than floats */
static int numbers(PyObject *const *args, Py_ssize_t count, PyObject *names, int wanted,
                   double *x)
{
    int fine = names == NULL && count == wanted;
    for (int k = 0; fine && k < wanted; k++)
        fine = load_number(args[k], x + k);
    return fine;
}

/* (a, x) */
static PyObject *gamma_side(PyObject *const *args, Py_ssize_t count, PyObject *names,
                            int upper)
{
    double x[2], value;
    GammaShape shape;
    if (!numbers(args, count, names, 2, x) || !gamma_shape(x[0], &shape) ||
        !incomplete_gamma(&shape, x[1], upper, &value))
        return NULL;
    return PyFloat_FromDouble(value);
}

static PyObject *run_gamma_p(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return gamma_side(args, count, names, 0);
}

static PyObject *run_gamma_q(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return gamma_side(args, count, names, 1);
}

/* (x, 1 - x, a, b) */
static PyObject *run_beta_pair(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double x[4], value;
    BetaShapes shapes;
    if (!numbers(args, count, names, 4, x) || !beta_shapes(x[2], x[3], &shapes) ||
        !incomplete_beta(&shapes, x[0], x[1], &value))
        return NULL;
    return PyFloat_FromDouble(value);
}

/* The number of a family; -1 for something else */
static int family_of(PyObject *given)
{
    const long found = PyLong_CheckExact(given) ? PyLong_AsLong(given) : -1;
    PyErr_Clear();
    return found >= 0 && found < FAMILIES ? (int)found : -1;
}

int load_law(PyObject *family, PyObject *parameters, Law *law)
{
    double given[PARAMETERS] = {0.0};
    const Py_ssize_t count = length_of(parameters);
    if (count < 0 || count > PARAMETERS)
        return 0;
    for (Py_ssize_t k = 0; k < count; k++) {
        PyObject *item = items_of(parameters)[k];
        if (!PyFloat_CheckExact(item))
            return 0;
        given[k] = PyFloat_AS_DOUBLE(item);
        if (given[k] != given[k])
            return 0;
    }
    return make_law(law, family_of(family), given);
}

/* (P(X <= x), P(X > x), family, parameters, solve, law): the point x of a law that is found
 * by inversion. ``solve`` and ``law`` are for the Python function. */
static PyObject *run_law_inverse(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double lower, upper, x;
    Law law;
    if (names != NULL || count != 6 || !load_number(args[0], &lower) ||
        !load_number(args[1], &upper) || !load_law(args[2], args[3], &law) ||
        law.family < TRUNCATED_NORMAL || law.placed || !(lower > 0.0 && lower < 1.0) ||
        !(upper > 0.0 && upper < 1.0) || !by_inversion(&law, lower, upper, &x))
        return NULL;
    return PyFloat_FromDouble(x);
}

/* (seed, size, family, parameters, draw): draws from a law. ``draw`` is for the Python
 * function. */
static PyObject *run_law_draws(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Law law;
    Twister twister;
    double work = 0.0;
    const Py_ssize_t size =
        names == NULL && count == 5 && PyLong_CheckExact(args[1]) ? PyLong_AsSsize_t(args[1])
                                                                  : -1;
    if (size < 0 || !load_law(args[2], args[3], &law) || !start_twister(&twister, args[0])) {
        PyErr_Clear();
        return NULL;
    }
    PyObject *found = PyTuple_New(size);
    for (Py_ssize_t k = 0; found != NULL && k < size; k++) {
        double x;
        PyObject *item = NULL;
        if (go_on(&work, 50.0) && law_draw(&law, &twister, &x))
            item = PyFloat_FromDouble(x);
        if (item == NULL)
            Py_CLEAR(found);
        else
            PyTuple_SET_ITEM(found, k, item);
    }
    return found;
}

const KernelEntry law_kernels[] = {
    {"law_draws", run_law_draws},
    {"law_inverse", run_law_inverse},
    {"regularized_beta", run_beta_pair, 0, 15},
    {"regularized_gamma_p", run_gamma_p, 0, 3},
    {"regularized_gamma_q", run_gamma_q, 0, 3},
    {NULL, NULL},
};

/* Whether the quantile of the normal law fuses products and sums; returns what it did before */
static PyObject *fuse_quantiles(PyObject *module, PyObject *wanted)
{
    const int before = fused, after = PyObject_IsTrue(wanted);
    (void)module;
    if (after < 0)
        return NULL;
    fused = after;
    return PyBool_FromLong(before);
}

/* normal_quantile(p, mu, sigma): only to compare it with the one of Python */
static PyObject *quantile_of(PyObject *module, PyObject *args)
{
    double p, mu, sigma;
    (void)module;
    if (!PyArg_ParseTuple(args, "ddd", &p, &mu, &sigma))
        return NULL;
    return PyFloat_FromDouble(normal_quantile(p, mu, sigma));
}

static PyMethodDef law_methods[] = {
    {"normal_quantile", quantile_of, METH_VARARGS,
     "normal_quantile(p, mu, sigma)\n--\n\nReturn the quantile of a normal law, 0 < p < 1."},
    {"fuse_quantiles", fuse_quantiles, METH_O,
     "fuse_quantiles(wanted)\n--\n\nForm products and sums of this quantile in one step; "
     "return whether it was so before."},
    {NULL},
};

int add_laws(PyObject *module)
{
    return PyModule_AddFunctions(module, law_methods);
}
