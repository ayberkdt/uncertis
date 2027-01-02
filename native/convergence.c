/* How well have Markov chains mixed? The loops of the diagnostics in
 * uncertis.stats.inference.mcmc.core: normal scores of ranks, the potential scale reduction,
 * and the effective sample size from the products of a chain with itself. */

#include "ranks.h"
#include "sums.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))

/* -- Chains ------------------------------------------------------------------------------- */

#define TOGETHER 8

/* The sums over i of x[i] * x[i + lag + l] for eight lags at once, each as the built-in sum
 * of Python forms it. Behind the ``size`` numbers there are as many zeros as lags: they make
 * the sums equally long and change none of them. */
FOR_THIS_PROCESSOR
static void lagged(const double *restrict x, Py_ssize_t size, Py_ssize_t lag,
                   double *restrict found)
{
    double total[TOGETHER], rest[TOGETHER];
    for (int l = 0; l < TOGETHER; l++) {
        total[l] = 0.0;
        rest[l] = 0.0;
    }
    for (Py_ssize_t i = 0; i < size - lag; i++) {
        const double first = x[i], *others = x + i + lag;
        for (int l = 0; l < TOGETHER; l++)
            PLUS_TERM(total[l], rest[l], first * others[l]);
    }
    for (int l = 0; l < TOGETHER; l++)
        found[l] = WITH_REST(total[l], rest[l]);
}

/* Chains of equal length, each with some zeros behind it, and room for the work on them */
typedef struct {
    Py_ssize_t many, size, wide; /* chains, numbers in each, and places for each */
    double *x, *offsets, *sums, *ones, *found;
} Chains;

/* Read the chains; 0 if Python has to look at them. The caller frees ``x``. */
static int load_chains(PyObject *object, Py_ssize_t fewest, Chains *chains)
{
    const Py_ssize_t many = length_of(object);
    chains->x = NULL;
    if (many < 1 || many > MOST_TERMS)
        return 0;
    PyObject *const *lines = items_of(object);
    const Py_ssize_t size = length_of(lines[0]), wide = size + TOGETHER;
    if (size < fewest || size > MOST_TERMS || size > PY_SSIZE_T_MAX / 64 / many)
        return 0;
    const Py_ssize_t ones = many > size ? many : size;
    double *x = doubles(many * wide + (1 + TOGETHER) * many + ones + size);
    if (x == NULL)
        return 0;
    *chains = (Chains){many, size, wide, x, .offsets = x + many * wide};
    chains->sums = chains->offsets + many;
    chains->ones = chains->sums + TOGETHER * many;
    chains->found = chains->ones + ones;
    for (Py_ssize_t k = 0; k < ones; k++)
        chains->ones[k] = 1.0;
    for (Py_ssize_t c = 0; c < many; c++) {
        if (!load_vector(lines[c], size, x + c * wide, 1))
            return 0;
        for (Py_ssize_t k = size; k < wide; k++)
            x[c * wide + k] = 0.0;
    }
    return 1;
}

/* _standardized: divide the chains by a power of two near the largest number, subtract from
 * each its mean, and form the distances of the means from their mean. */
static int standardize(Chains *chains)
{
    const Py_ssize_t many = chains->many, size = chains->size;
    double largest = 0.0, grand;
    int shift = 0;
    for (Py_ssize_t c = 0; c < many; c++)
        for (Py_ssize_t k = 0; k < size; k++) {
            const double value = fabs(chains->x[c * chains->wide + k]);
            largest = value > largest ? value : largest;
        }
    if (largest > 0.0)
        frexp(largest, &shift);
    if (abs(shift) > 1000)
        return 0;
    const double factor = ldexp(1.0, -shift);
    for (Py_ssize_t c = 0; c < many; c++) {
        double *chain = chains->x + c * chains->wide, sum;
        for (Py_ssize_t k = 0; k < size; k++)
            chain[k] = chain[k] * factor;
        if (!sum_once(chain, chains->ones, size, &sum))
            return 0;
        const double mean = sum / (double)size;
        for (Py_ssize_t k = 0; k < size; k++)
            chain[k] = chain[k] - mean;
        chains->offsets[c] = mean;
    }
    if (!sum_once(chains->offsets, chains->ones, many, &grand))
        return 0;
    grand = grand / (double)many;
    for (Py_ssize_t c = 0; c < many; c++)
        chains->offsets[c] = chains->offsets[c] - grand;
    return 1;
}

/* The sum of the squares of the distances of the means, rounded once */
static int sum_of_squares(const double *x, double *squares, const double *ones, Py_ssize_t n,
                          double *value)
{
    for (Py_ssize_t k = 0; k < n; k++)
        squares[k] = square(x[k]);
    return sum_once(squares, ones, n, value);
}

/* -- Geyer's sequence ------------------------------------------------------------------------ */

/* The autocorrelations up to the lag where Geyer's sequence stops, in ``found``. ``between``:
 * the variance of the means of the chains. 0 if Python has to form them */
static int positive_sequence(const Chains *chains, double between, Py_ssize_t *count)
{
    const Py_ssize_t m = chains->many, n = chains->size;
    double *found = chains->found, *sums = chains->sums;
    double lags[TOGETHER], within = 0.0, pooled = 0.0, work = 0.0;
    const double all = (double)(n * m), size = (double)n;
    Py_ssize_t known = 0, kept = 0;
    int more = 1;
    while (more) {
        /* The pair behind the last one, from the group of lags that has it */
        if (kept == known) {
            if (!go_on(&work, 10.0 * all))
                return 0;
            for (Py_ssize_t c = 0; c < m; c++) {
                double group[TOGETHER];
                lagged(chains->x + c * chains->wide, n, kept, group);
                for (int l = 0; l < TOGETHER; l++) {
                    sums[l * m + c] = group[l];
                    if (!moderate(group[l]))
                        return 0;
                }
            }
            for (int l = 0; l < TOGETHER; l++)
                if (!sum_once(sums + l * m, chains->ones, m, lags + l))
                    return 0;
            known += TOGETHER;
        }
        const double *pair = lags + kept % TOGETHER;
        if (kept == 0) {
            within = pair[0] / all * size / (size - 1.0);
            pooled = within * (size - 1.0) / size + between;
            if (pooled <= 0.0)
                break;
        }
        const double even = kept == 0 ? 1.0 : 1.0 - (within - pair[0] / all) / pooled;
        const double odd = 1.0 - (within - pair[1] / all) / pooled;
        const int stored = kept == 0 || even + odd >= 0.0;
        if (!moderate(even) || !moderate(odd))
            return 0;
        found[kept] = stored || even > 0.0 ? even : 0.0;
        found[kept + 1] = stored ? odd : 0.0;
        more = kept < n - 5 && even + odd > 0.0;
        kept += 2;
    }
    *count = kept;
    return 1;
}

/* (centered, between): the autocorrelations up to the lag where Geyer's sequence stops */
static PyObject *run_positive_sequence(PyObject *const *args, Py_ssize_t count,
                                       PyObject *names)
{
    Chains chains = {0};
    double between;
    Py_ssize_t kept;
    PyObject *result = NULL;
    if (names != NULL || count != 2 || !load_number(args[1], &between))
        return NULL;
    if (load_chains(args[0], 8, &chains) && positive_sequence(&chains, between, &kept))
        result = vector_to_tuple(chains.found, kept);
    PyMem_Free(chains.x);
    return result;
}

/* (chains, smallest time, limit or None): the effective sample size, or the one of the
 * indicators of the numbers up to the limit */
static PyObject *run_geyer_size(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Chains chains = {0};
    double least, limit = 0.0, between = 0.0, truncated;
    Py_ssize_t kept;
    if (names != NULL || count != 3 || !load_number(args[1], &least) ||
        (args[2] != Py_None && !load_number(args[2], &limit)))
        return NULL;
    PyObject *result = NULL;
    int fine = load_chains(args[0], 8, &chains);
    const Py_ssize_t m = chains.many, n = chains.size;
    for (Py_ssize_t c = 0; fine && args[2] != Py_None && c < m; c++)
        for (Py_ssize_t k = 0; k < n; k++) {
            double *value = chains.x + c * chains.wide + k;
            *value = *value <= limit ? 1.0 : 0.0;
        }
    fine = fine && standardize(&chains);
    if (fine && m > 1) {
        fine = sum_of_squares(chains.offsets, chains.sums, chains.ones, m, &between);
        between = between / (double)(m - 1);
    }
    fine = fine && positive_sequence(&chains, between, &kept);
    if (fine && kept > 0) {
        double *rho = chains.found;
        const Py_ssize_t last = kept - 2;
        /* The initial monotone sequence: no pair is larger than the one in front of it. */
        for (Py_ssize_t t = 2; t <= last - 2; t += 2)
            if (rho[t] + rho[t + 1] > rho[t - 2] + rho[t - 1])
                rho[t] = rho[t + 1] = (rho[t - 2] + rho[t - 1]) / 2.0;
        truncated = rho[0];
        if (last > 0)
            fine = sum_once(rho, chains.ones, last, &truncated);
        double time = -1.0 + 2.0 * truncated + rho[last];
        if (least > time)
            time = least;
        if (fine && time != 0.0)
            result = PyFloat_FromDouble((double)(m * n) / time);
    }
    PyMem_Free(chains.x);
    return result;
}

/* -- Scale reduction and normal scores ------------------------------------------------------- */

/* (chains,): the root of the pooled variance over the variance within the chains */
static PyObject *run_scale_reduction(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Chains chains = {0};
    double within = 0.0, between = 0.0;
    if (names != NULL || count != 1)
        return NULL;
    PyObject *result = NULL;
    int fine = load_chains(args[0], 2, &chains) && chains.many > 1 && standardize(&chains);
    const Py_ssize_t m = chains.many, n = chains.size;
    for (Py_ssize_t c = 0; fine && c < m; c++) {
        double sum;
        fine = sum_of_squares(chains.x + c * chains.wide, chains.found, chains.ones, n, &sum);
        chains.sums[c] = sum / (double)(n - 1);
    }
    if (fine && sum_once(chains.sums, chains.ones, m, &within) &&
        sum_of_squares(chains.offsets, chains.sums, chains.ones, m, &between)) {
        const double size = (double)n;
        within = within / (double)m;
        between = size * between / (double)(m - 1);
        if (within != 0.0)
            result = PyFloat_FromDouble(
                sqrt(((size - 1.0) / size * within + between / size) / within));
    }
    PyMem_Free(chains.x);
    return result;
}

/* (chains, scores, centre or None): the scores of the ranks among the numbers of all chains, or
 * among their distances from a centre. The scores belong to the ranks 1, 1.5, 2, ... */
static PyObject *run_normal_scores(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t many = names == NULL && count == 3 ? length_of(args[0]) : -1;
    if (many < 1 || !PyTuple_CheckExact(args[1]))
        return NULL;
    PyObject *const *chains = items_of(args[0]);
    const Py_ssize_t size = length_of(chains[0]);
    double centre = 0.0;
    if (size < 1 || size > PY_SSIZE_T_MAX / 64 / many ||
        PyTuple_GET_SIZE(args[1]) != 2 * many * size - 1 ||
        (args[2] != Py_None && !load_number(args[2], &centre)))
        return NULL;
    double *x = doubles(many * size);
    int fine = x != NULL;
    for (Py_ssize_t c = 0; fine && c < many; c++)
        fine = load_vector(chains[c], size, x + c * size, 0);
    for (Py_ssize_t k = 0; fine && k < many * size; k++) {
        x[k] = args[2] != Py_None ? fabs(x[k] - centre) : x[k];
        fine = isfinite(x[k]);
    }
    fine = fine && average_ranks(x, many * size);
    PyObject *found = fine ? PyTuple_New(many) : NULL;
    for (Py_ssize_t c = 0; found != NULL && c < many; c++) {
        PyObject *line = PyTuple_New(size);
        if (line == NULL) {
            Py_CLEAR(found);
            break;
        }
        for (Py_ssize_t k = 0; k < size; k++) {
            const Py_ssize_t place = (Py_ssize_t)(2.0 * x[c * size + k]) - 2;
            PyTuple_SET_ITEM(line, k, Py_NewRef(PyTuple_GET_ITEM(args[1], place)));
        }
        PyTuple_SET_ITEM(found, c, line);
    }
    PyMem_Free(x);
    return found;
}

const KernelEntry convergence_kernels[] = {
    {"positive_sequence", run_positive_sequence},
    {"geyer_size", run_geyer_size},
    {"scale_reduction", run_scale_reduction},
    {"normal_scores", run_normal_scores},
    {NULL},
};
