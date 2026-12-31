/* Incomplete gamma and beta functions, with the bits of the Python functions in
 * uncertis.stats.distributions._special. That module has the references and the errors.
 *
 * Every function returns 1 with the value, or 0 where Python has to do it: arguments
 * outside of the domain, numbers near the end of the range, the expansions for very large
 * shapes, and series that do not converge. */
#ifndef UNCERTIS_SPECIAL_H
#define UNCERTIS_SPECIAL_H

#include "twofold.h"

/* A shape a and what depends on it alone: log(a) / 2 - sigma(a) */
typedef struct {
    double a;
    Twofold fixed;
} GammaShape;

/* Two shapes, their sum and what depends on them alone */
typedef struct {
    double a, b;
    Twofold total, fixed;
} BetaShapes;

int gamma_shape(double a, GammaShape *shape);
int beta_shapes(double a, double b, BetaShapes *shapes);

/* P(a, x), or Q(a, x) = 1 - P(a, x) */
int incomplete_gamma(const GammaShape *shape, double x, int upper, double *value);
/* I_x(a, b) for y = 1 - x */
int incomplete_beta(const BetaShapes *shapes, double x, double y, double *value);

/* max(0.0, min(1.0, value)), also for a missing number */
static inline double clamped(double value)
{
    const double below = value < 1.0 ? value : 1.0;
    return below > 0.0 ? below : 0.0;
}

#endif
