/* Masses of the binomial law, with the bits of uncertis.stats.distributions._saddle.
 * That module has the method of Loader (2000) and its references. */
#include "exact.h"
#include "twofold.h"

/* Python adds up to 257 masses. */
#define MOST_COUNTS 4096

static double stirling_error(int n)
{
    static const double table[7] = {
        0.0810614667953272582, 0.0413406959554092941, 0.0276779256849983391,
        0.0207906721037650931, 0.0166446911898211922, 0.0138761288230707480,
        0.0118967099458917701,
    };
    if (n < 8)
        return table[n - 1];
    const double inverse = 1.0 / (double)n, square = inverse * inverse;
    const double last = 691.0 / 360360.0 -
                        square * (1.0 / 156.0 - square * 3617.0 / 122400.0);
    const double inner =
        1.0 / 1260.0 -
        square * (1.0 / 1680.0 - square * (1.0 / 1188.0 - square * last));
    return inverse * (1.0 / 12.0 - square * (1.0 / 360.0 - square * inner));
}

/* x log(x / m) + m - x for gap = x - m, without cancellation near x = m */
static double deviance(double x, double m, double gap)
{
    const double v = gap / (x + m);
    if (fabs(v) < 0.25) {
        const double square = v * v;
        double power = v * square, series = 0.0;
        for (int k = 0; k < 40; k++) {
            const double term = power / (double)(2 * k + 3);
            series += term;
            if (fabs(term) < 1e-18 * fabs(series))
                break;
            power *= square;
        }
        return gap * v + 2.0 * x * series;
    }
    const double ratio = x / m;
    const double logarithm = ratio == 0.0 || ratio == Py_HUGE_VAL
                                 ? library_log(x) - library_log(m)
                                 : library_log(ratio);
    return x * logarithm - gap;
}

/* The logarithm of the mass at k of n trials with the probability p; 0 without memory */
static int log_mass(int k, int n, double p, double *value)
{
    const double q = 1.0 - p, trials = (double)n, x = (double)k, y = (double)(n - k);
    if (k == 0) {
        *value = trials * (q <= 0.5 ? library_log(q) : library_log1p(-p));
        return 1;
    }
    if (k == n) {
        *value = trials * (p <= 0.5 ? library_log(p) : library_log1p(-q));
        return 1;
    }
    /* x - n p and n (1 - p), each rounded once */
    static const double three[3] = {1.0, 1.0, 1.0}, six[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const Twofold mean = product_of(trials, p);
    const double gap_terms[3] = {x, -mean.head, -mean.tail};
    const double rest_terms[3] = {trials, -mean.head, -mean.tail};
    double gap, rest;
    if (!dot_rounded_once(gap_terms, three, 3, &gap) ||
        !dot_rounded_once(rest_terms, three, 3, &rest))
        return 0;
    const double terms[6] = {
        stirling_error(n),
        -stirling_error(k),
        -stirling_error(n - k),
        -deviance(x, mean.head, gap),
        -deviance(y, rest, -gap),
        0.5 * (library_log(trials / x / y) - 0x1.d67f1c864beb4p+0),
    };
    return dot_rounded_once(terms, six, 6, value);
}

/* (trials, p, first, last): the sum of the masses, rounded once */
static PyObject *run_binomial_sum(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double p, mass[MOST_COUNTS + 1], one[MOST_COUNTS + 1], value;
    long given[3];
    if (names != NULL || count != 4 || !load_number(args[1], &p))
        return NULL;
    for (int k = 0; k < 3; k++) {
        PyObject *item = args[k == 0 ? 0 : k + 1];
        given[k] = PyLong_CheckExact(item) ? PyLong_AsLong(item) : -1;
        if (given[k] < 0) {
            PyErr_Clear();
            return NULL;
        }
    }
    const long trials = given[0], first = given[1], last = given[2];
    if (trials < 1 || trials > MOST_COUNTS || last > trials || first > last ||
        !(p > 1e-200 && p < 1.0))
        return NULL;
    const Py_ssize_t size = last - first + 1;
    for (Py_ssize_t k = 0; k < size; k++) {
        double logarithm;
        if (!log_mass((int)(first + k), (int)trials, p, &logarithm))
            return NULL;
        mass[k] = library_exp(logarithm);
        one[k] = 1.0;
    }
    return dot_rounded_once(mass, one, size, &value) ? PyFloat_FromDouble(value) : NULL;
}

const KernelEntry count_kernels[] = {
    {"binomial_sum", run_binomial_sum},
    {NULL, NULL},
};
