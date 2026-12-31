/* Laws of probability in compiled code: tails and quantiles with the bits of the classes in
 * uncertis.stats.distributions */
#ifndef UNCERTIS_LAWS_H
#define UNCERTIS_LAWS_H

#include "special.h"
#include "twister.h"

/* The order is that of LAWS in uncertis.stats.distributions._compiled_laws. */
enum family {
    NORMAL, LOG_NORMAL, UNIFORM, EXPONENTIAL, WEIBULL, GUMBEL_MAX, GUMBEL_MIN, TRIANGULAR,
    LOGISTIC, LAPLACE, CAUCHY, PARETO, RAYLEIGH, EXTREME_VALUE, EXCESS, TRUNCATED_NORMAL,
    GAMMA, BETA, STUDENT, FISHER, PERT, FAMILIES
};

#define PARAMETERS 7

/* A law with what depends on its parameters alone. The lower tail of a beta law needs the
 * shapes in one order and the upper tail in the other one; they are prepared when they are
 * asked for the first time, so a law belongs to one thread. */
typedef struct {
    enum family family;
    double p[PARAMETERS];
    GammaShape gamma;
    BetaShapes beta[2];
    int ready[2];
    int placed; /* the quantile is shift + scale * the one of the family */
    double shift, scale;
} Law;

double normal_quantile(double p, double mu, double sigma);
Twofold standardized(double x, double mu, double sigma);
double normal_upper(Twofold z);

/* A law from the number of its family and a tuple of floats; 0 if it is none */
int load_law(PyObject *family, PyObject *parameters, Law *law);
/* 0 if there is no such family */
int make_law(Law *law, int family, const double *parameters);
/* P(X <= x), or P(X > x). 0 where Python has to look, as in all functions below */
int law_tail(Law *law, double x, int upper, double *value);
/* The x with P(X <= x) = p, or with P(X > x) = p, for 0 < p < 1 */
int law_quantile(Law *law, double p, int upper, double *x);
/* The next draw, as the method sample of the class forms it */
int law_draw(Law *law, Twister *twister, double *x);

#endif
