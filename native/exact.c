/* Long sums of rounded products, rounded once; see exact.h. */
#include "exact.h"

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

/* The exact sum of x[i * step] * y[i], rounded once; 0 if there is no memory. */
int exact_sum(const double *x, ptrdiff_t step, const double *y, ptrdiff_t n,
                     double *value)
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
