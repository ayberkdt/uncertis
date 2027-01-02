/* Long sums of rounded products, rounded once, and lengths of vectors; see exact.h. */
#include "exact.h"
#include "powers.h"

FOR_THIS_PROCESSOR
static Parts add_in_lanes(const double *restrict x, const double *restrict y, ptrdiff_t n)
{
    double s[LANES], c[LANES], a[LANES], error[LANES];
    const ptrdiff_t blocks = n / LANES;
    for (int j = 0; j < LANES; j++)
        s[j] = c[j] = a[j] = 0.0;
    for (ptrdiff_t k = 0; k < blocks; k++)
        for (int j = 0; j < LANES; j++) {
            const double p = x[k * LANES + j] * y[k * LANES + j];
            TWO_SUM(s[j], p, error[j]);
            c[j] += error[j];
            a[j] += fabs(error[j]);
        }
    /* The lanes are added in pairs with their errors, then the terms that filled none. */
    for (int half = LANES / 2; half > 0; half /= 2)
        for (int j = 0; j < half; j++) {
            TWO_SUM(s[j], s[j + half], error[j]);
            c[j] += c[j + half] + error[j];
            a[j] += a[j + half] + fabs(error[j]);
        }
    Parts sum = {s[0], c[0], a[0]};
    for (ptrdiff_t k = blocks * LANES; k < n; k++) {
        const double p = x[k] * y[k];
        TWO_SUM(sum.s, p, error[0]);
        sum.c += error[0];
        sum.a += fabs(error[0]);
    }
    return sum;
}

Parts long_sum(const double *x, const double *y, ptrdiff_t n)
{
    return add_in_lanes(x, y, n);
}

/* One more term of a sum s with the errors in c, whose own errors are added to d */
#define ADD_TWICE(s, c, d, a, term, error)                                                 \
    do {                                                                               \
        TWO_SUM(s, term, error);                                                       \
        TWO_SUM(c, error, error);                                                      \
        (d) += (error);                                                                \
        (a) += fabs(error);                                                            \
    } while (0)

static ALWAYS_INLINE Parts add_twice(const double *restrict x, ptrdiff_t step,
                                     const double *restrict y, ptrdiff_t n)
{
    double sum[4][LANES], error[LANES];
    const ptrdiff_t blocks = n < 2 * LANES ? 0 : n / LANES;
    {   /* The sums of the loop are variables of their own: a compiler keeps them in registers. */
        double s[LANES], c[LANES], d[LANES], a[LANES];
        for (int j = 0; j < LANES; j++)
            s[j] = c[j] = d[j] = a[j] = 0.0;
        for (ptrdiff_t k = 0; k < blocks; k++)
            for (int j = 0; j < LANES; j++) {
                const double p = x[(k * LANES + j) * step] * y[k * LANES + j];
                ADD_TWICE(s[j], c[j], d[j], a[j], p, error[j]);
            }
        for (int j = 0; j < LANES; j++) {
            sum[0][j] = s[j];
            sum[1][j] = c[j];
            sum[2][j] = d[j];
            sum[3][j] = a[j];
        }
    }
    double *s = sum[0], *c = sum[1], *d = sum[2], *a = sum[3];
    for (int half = blocks > 0 ? LANES / 2 : 0; half > 0; half /= 2)
        for (int j = 0; j < half; j++) {
            ADD_TWICE(s[j], c[j], d[j], a[j], s[j + half], error[j]);
            TWO_SUM(c[j], c[j + half], error[j]);
            d[j] += d[j + half] + error[j];
            a[j] += a[j + half] + fabs(error[j]);
        }
    for (ptrdiff_t k = blocks * LANES; k < n; k++) {
        const double p = x[k * step] * y[k];
        ADD_TWICE(s[0], c[0], d[0], a[0], p, error[0]);
    }
    double rest;
    TWO_SUM(s[0], c[0], rest);
    return (Parts){s[0], d[0] + rest, a[0] + fabs(rest)};
}

FOR_THIS_PROCESSOR
static Parts add_twice_in_order(const double *x, const double *y, ptrdiff_t n)
{
    return add_twice(x, 1, y, n);
}

int sum_with_more_digits(const double *x, ptrdiff_t step, const double *y, ptrdiff_t n,
                         double *value)
{
    const Parts sum = step == 1 ? add_twice_in_order(x, y, n) : add_twice(x, step, y, n);
    return settled(sum.s, sum.c, sum.a, (double)n + 2 * LANES, value);
}

/* For a few terms the last way takes less time than an attempt with twice the digits. */
int exact_sum(const double *x, ptrdiff_t step, const double *y, ptrdiff_t n, double *value)
{
    return (n >= 2 * LANES && sum_with_more_digits(x, step, y, n, value)) ||
           sum_of_parts(x, step, y, n, value);
}

int sum_of_parts(const double *x, ptrdiff_t step, const double *y, ptrdiff_t n, double *value)
{
    double few[32], *partials = few;
    ptrdiff_t count = 0, room = 32;
    for (ptrdiff_t k = 0; k < n; k++) {
        double v = x[k * step] * y[k];
        ptrdiff_t kept = 0;
        for (ptrdiff_t j = 0; j < count; j++) {
            double w = partials[j];
            if (fabs(v) < fabs(w)) {
                const double swap = v;
                v = w;
                w = swap;
            }
            const double high = v + w;
            const double low = w - (high - v);
            if (low != 0.0)
                partials[kept++] = low;
            v = high;
        }
        count = kept;
        if (v == 0.0)
            continue;
        if (count == room) {
            double *more = malloc(sizeof(double) * (size_t)room * 2);
            if (more == NULL) {
                if (partials != few)
                    free(partials);
                return 0;
            }
            memcpy(more, partials, sizeof(double) * (size_t)room);
            if (partials != few)
                free(partials);
            partials = more;
            room *= 2;
        }
        partials[count++] = v;
    }
    double high = 0.0;
    if (count > 0) {
        double low = 0.0;
        high = partials[--count];
        while (count > 0) {
            const double v = high, w = partials[--count];
            high = v + w;
            low = w - (high - v);
            if (low != 0.0)
                break;
        }
        /* A tie is decided by the sign of what is left. */
        if (count > 0 && ((low < 0.0 && partials[count - 1] < 0.0) ||
                          (low > 0.0 && partials[count - 1] > 0.0))) {
            const double twice = low * 2.0, up = high + twice;
            if (twice == up - high)
                high = up;
        }
    }
    if (partials != few)
        free(partials);
    *value = high;
    return 1;
}

FOR_THIS_PROCESSOR
static int add_columns(const double *restrict rows, ptrdiff_t wide, ptrdiff_t count,
                       ptrdiff_t begin, ptrdiff_t end, const double *restrict weights,
                       double *restrict sums)
{
    for (ptrdiff_t first = begin / LANES * LANES; first < end; first += LANES) {
        double s[LANES], c[LANES], a[LANES];
        for (int l = 0; l < LANES; l++)
            s[l] = c[l] = a[l] = 0.0;
        for (ptrdiff_t i = 0; i < count; i++) {
            const double *line = rows + i * wide + first;
            for (int l = 0; l < LANES; l++) {
                const double p = weights[i] * line[l];
                double error;
                TWO_SUM(s[l], p, error);
                c[l] += error;
                a[l] += fabs(error);
            }
        }
        for (int l = 0; l < LANES; l++)
            if (!settled(s[l], c[l], a[l], (double)count, sums + first + l) &&
                !exact_sum(rows + first + l, wide, weights, count, sums + first + l))
                return 0;
    }
    return 1;
}

int sums_of_columns(const double *rows, ptrdiff_t wide, ptrdiff_t count, ptrdiff_t begin,
                    ptrdiff_t end, const double *weights, double *sums)
{
    return add_columns(rows, wide, count, begin, end, weights, sums);
}

/* -- Lengths of vectors ------------------------------------------------------------------------ */

/* The largest size of a number; nan is passed over, as in Python */
FOR_THIS_PROCESSOR
static double largest_in_lanes(const double *x, ptrdiff_t size)
{
    double lane[LANES] = {0.0}, largest = 0.0;
    for (ptrdiff_t k = 0; k < size / LANES; k++)
        for (int l = 0; l < LANES; l++) {
            const double v = fabs(x[k * LANES + l]);
            lane[l] = v > lane[l] ? v : lane[l];
        }
    for (int l = 0; l < LANES; l++)
        largest = lane[l] > largest ? lane[l] : largest;
    return largest;
}

static inline double largest_size(const double *x, ptrdiff_t step, ptrdiff_t size)
{
    const ptrdiff_t done = step == 1 && size >= 2 * LANES ? size / LANES * LANES : 0;
    double largest = done > 0 ? largest_in_lanes(x, size) : 0.0;
    for (ptrdiff_t k = done; k < size; k++)
        if (fabs(x[k * step]) > largest)
            largest = fabs(x[k * step]);
    return largest;
}

static ALWAYS_INLINE int length_in_lanes(const double *x, ptrdiff_t step, ptrdiff_t size,
                                         double scale, double *value)
{
    double sums[3][LANES];
    const ptrdiff_t blocks = size / LANES, left = size - blocks * LANES;
#define ADD_SQUARE(l, number)                                                              \
    do {                                                                               \
        const double v_ = (number) * scale, p_ = v_ * v_, t_ = s[l] + p_;                  \
        e[l] += fma(v_, v_, -p_);                                                      \
        c[l] += (s[l] - t_) + p_;                                                      \
        s[l] = t_;                                                                     \
    } while (0)
    {   /* Variables of the loop alone: a compiler keeps them in registers. */
        double s[LANES], c[LANES], e[LANES];
        for (int l = 0; l < LANES; l++) {
            s[l] = 1.0;
            c[l] = e[l] = 0.0;
        }
        for (ptrdiff_t k = 0; k < blocks; k++)
            for (int l = 0; l < LANES; l++)
                ADD_SQUARE(l, x[(k * LANES + l) * step]);
        for (int l = 0; l < LANES; l++) {
            sums[0][l] = s[l];
            sums[1][l] = c[l];
            sums[2][l] = e[l];
        }
    }
    double *s = sums[0], *c = sums[1], *e = sums[2];
    for (int l = 0; l < left; l++)
        ADD_SQUARE(l, x[(blocks * LANES + l) * step]);
#undef ADD_SQUARE
    double total = s[0], rest = c[0] + e[0];
    for (int l = 1; l < LANES; l++) {
        double error;
        TWO_SUM(total, s[l], error);
        rest += (c[l] + e[l]) + error;
    }
    total -= LANES;
    const double h = sqrt(total + rest), p = h * h;
    const double missing = ((total - p) - fma(h, h, -p)) + rest;
    return certain(h, missing / (2.0 * h), length_bound((double)size) * h, value);
}

WITH_FMA
int quick_length(const double *x, ptrdiff_t step, ptrdiff_t size, double scale, double *value)
{
    return step == 1 ? length_in_lanes(x, 1, size, scale, value)
                     : length_in_lanes(x, step, size, scale, value);
}

WITH_FMA
int rests_are_exact(unsigned long long state)
{
    int fine = 1;
    for (int k = 0; k < 64; k++) {
        double pair[2];
        for (int i = 0; i < 2; i++) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            pair[i] = 1.0 + (double)(state >> 12) * 0x1p-52;
        }
        const double a = pair[0], b = pair[1], p = a * b;
        fine &= fma(a, b, -p) == rest_by_halves(p, a, b);
    }
    return fine;
}

/* One term of the sum, and the error of the addition */
#define ADD_TERM(term, rest)                                                               \
    do {                                                                               \
        const double p_ = (term), old_ = total;                                        \
        total = old_ + p_;                                                             \
        (rest) += (old_ - total) + p_;                                                 \
    } while (0)

/* The algorithm of Python 3.11: every number is split into two halves */
static double length_with_halves(const double *x, ptrdiff_t step, ptrdiff_t size, double scale)
{
    const double splitter = 134217729.0;
    double total = 1.0, first = 0.0, second = 0.0, third = 0.0;
    for (ptrdiff_t k = 0; k < size; k++) {
        const double v = fabs(x[k * step]) * scale, t = v * splitter;
        const double high = t - (t - v), low = v - high;
        ADD_TERM(high * high, first);
        ADD_TERM(2.0 * high * low, second);
        third += low * low;
    }
    const double h = sqrt(total - 1.0 + (first + second + third));
    const double t = h * splitter, high = t - (t - h), low = h - high;
    ADD_TERM(-high * high, first);
    ADD_TERM(-2.0 * high * low, second);
    ADD_TERM(-low * low, third);
    const double rest = total - 1.0 + (first + second + third);
    return h + rest / (2.0 * h);
}

/* The algorithm of Python 3.12 and later: the error of a square comes from fma */
static ALWAYS_INLINE double length_with_fma(const double *x, ptrdiff_t step, ptrdiff_t size, double scale)
{
    double total = 1.0, first = 0.0, second = 0.0;
    for (ptrdiff_t k = 0; k < size; k++) {
        const double v = fabs(x[k * step]) * scale, p = v * v;
        ADD_TERM(p, second);
        first += fma(v, v, -p);
    }
    const double h = sqrt(total - 1.0 + (first + second)), p = -h * h;
    ADD_TERM(p, second);
    first += fma(-h, h, -p);
    const double rest = total - 1.0 + (first + second);
    return h + rest / (2.0 * h);
}
#undef ADD_TERM

WITH_FMA
static double form_length(const double *x, ptrdiff_t step, ptrdiff_t size, int halves)
{
    const double largest = largest_size(x, step, size);
    unsigned long long bits;
    double scale, value;
    if (largest == 0.0 || size <= 1 || largest > DBL_MAX)
        return largest;
    if (largest <= LEAST_LENGTH || largest >= 0x1p1022)
        return -1.0;
    /* The power of two that brings the largest number into [0.5, 1). It has the exponent zero
     * for numbers from 2^1022 on, and would not be a normal number. */
    memcpy(&bits, &largest, sizeof bits);
    bits = (2045ULL - (bits >> 52)) << 52;
    memcpy(&scale, &bits, sizeof scale);
    if (size < 2 * LANES || size > MOST_TERMS || !quick_length(x, step, size, scale, &value))
        value = halves ? length_with_halves(x, step, size, scale)
                       : length_with_fma(x, step, size, scale);
    return value / scale;
}

double length_as_python(const double *x, ptrdiff_t step, ptrdiff_t size, int halves)
{
    return form_length(x, step, size, halves);
}

double slow_length(const double *x, ptrdiff_t step, ptrdiff_t size, double scale, int halves)
{
    return halves ? length_with_halves(x, step, size, scale)
                  : length_with_fma(x, step, size, scale);
}
