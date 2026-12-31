/* The sum of the rounded products x[i] * y[i], rounded once.
 *
 * This is the number that math.fsum(map(operator.mul, x, y)) returns: every product is
 * rounded to a double, the sum of these doubles is formed exactly and rounded to the
 * nearest double, ties to even. The order of the terms has no influence on it, so the
 * terms may be added in several lanes at once.
 *
 * Method. A lane adds its terms with TwoSum, which returns the rounded sum s and the
 * exact error e of every addition (Knuth; Ogita, Rump and Oishi 2005, Algorithm 3.1).
 * The errors are added in plain arithmetic to c and their sizes to a. Then
 *
 *     exact sum = s + (sum of all e),    |c - sum of all e| <= (m - 1) u a / (1 - m u)
 *
 * for m errors, with u = 2^-53. Let r + d = s + c be the exact split of s + c into a
 * double and a rest. The exact sum lies between r + d - b and r + d + b, where b is
 * the bound above with a factor that covers the rounding of all these steps. Rounding
 * is monotone. So if both ends round to r, the exact sum rounds to r, which is the test
 * in settled(). It is the test of Ziv in the form of de Dinechin et al. (2013).
 * EQ-LINALG-EXACT-001 has the proof with all constants; formal/ checks its core in Lean.
 *
 * The test fails for sums that lie almost exactly between two doubles, and for sums
 * whose terms cancel to the last digits. exact_sum() then forms the sum without any
 * error, by the algorithm of Shewchuk (1997) that math.fsum itself uses.
 *
 * Some sums only have to be compared with a limit, such as the inner product of two
 * columns that shall become orthogonal. If 2 (|r| + b) is at most the limit, then so is the
 * size of the rounded sum, however few of its digits are known: dot_unless_small().
 *
 * Assumptions: IEEE binary64, rounding to nearest, no contraction of a * b + c into one
 * operation, no excess precision. The build refuses the last one, the module tests the
 * others when it is loaded. All products are below 2^1000 and there are at most 2^20 terms,
 * or all are below 2^900 and there are at most 2^40, so nothing overflows; products that
 * underflow round as they do in Python, and additions are exact there.
 */
#ifndef UNCERTIS_EXACT_H
#define UNCERTIS_EXACT_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* 16: numbers of half precision are evaluated as such, and all others in their own type. GCC
 * says so for processors that can calculate with half precision. */
#if !defined(FLT_EVAL_METHOD) || (FLT_EVAL_METHOD != 0 && FLT_EVAL_METHOD != 16)
#error "the kernels need expressions of doubles to be evaluated as doubles"
#endif
#if DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024
#error "the kernels need IEEE binary64"
#endif
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__) ||                           \
    defined(__NO_SIGNED_ZEROS__) ||                                                      \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
#error "the kernels need the rules of IEEE 754; build them without -ffast-math and the like"
#endif
/* No fused operations; for the other compilers the option is in setup.py. */
#if defined(_MSC_VER) && defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#define MOST_TERMS ((ptrdiff_t)1 << 20)
#define MOST_SMALL_TERMS ((long long)1 << 40)

/* s, e = the rounded sum of s and p, and its error */
#define TWO_SUM(s, p, e)                                                         \
    do {                                                                               \
        const double t_ = (s) + (p);                                                     \
        const double z_ = t_ - (s);                                                      \
        (e) = ((s) - (t_ - z_)) + ((p) - z_);                                          \
        (s) = t_;                                                                      \
    } while (0)

/* Sums that run side by side. The loops over them are written so that a compiler can use
 * the vector instructions of the processor; nothing else depends on that. */
#define LANES 8

/* Functions with long loops exist twice on x86-64 with the C library of GNU: once for
 * every processor and once for those with AVX2. The system chooses at the first call. The
 * bits do not depend on the choice. */
#if defined(__x86_64__) && defined(__linux__) && defined(__GLIBC__) &&                      \
    !defined(__AVX2__) && !defined(UNCERTIS_ONE_VERSION) && defined(__GNUC__) &&           \
    (!defined(__clang__) || __clang_major__ >= 14)
#define FOR_THIS_PROCESSOR __attribute__((target_clones("avx2", "default")))
#else
#define FOR_THIS_PROCESSOR
#endif

/* The same for functions that use fma: once with the instruction and once with the function
 * of the C library. Both round the exact result once. */
#if defined(__x86_64__) && defined(__linux__) && defined(__GLIBC__) &&                      \
    !defined(__FMA__) && !defined(UNCERTIS_ONE_VERSION) && defined(__GNUC__) &&            \
    (!defined(__clang__) || __clang_major__ >= 14)
#define WITH_FMA __attribute__((target_clones("fma", "default")))
#else
#define WITH_FMA
#endif

/* For a loop that is shared by functions which exist twice: it has to become a part of each
 * of them, or it would be compiled for every processor only. */
#if defined(__GNUC__)
#define ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define ALWAYS_INLINE inline
#endif

/* The bound b above, for the errors whose sizes add up to a. */
static inline double error_bound(double a, double errors)
{
    return (errors + 8.0) * (2.0 * DBL_EPSILON) * a;
}

/* Decide whether s + c is certain to round to the same double as the exact sum. */
static inline int settled(double s, double c, double a, double errors, double *value)
{
    const double r = s + c;
    const double z = r - s;
    const double d = (s - (r - z)) + (c - z);
    const double b = error_bound(a, errors);
    *value = r;
    return (r + (d + b) == r) & (r + (d - b) == r);
}

/* The exact sum of x[i * step] * y[i], rounded once; 0 if there is no memory. */
int exact_sum(const double *x, ptrdiff_t step, const double *y, ptrdiff_t n, double *value);

/* The sum s of n products, the sum c of the errors of the additions and the sum a of
 * their sizes. */
typedef struct {
    double s, c, a;
} Parts;

Parts long_sum(const double *x, const double *y, ptrdiff_t n);

static inline Parts parts_of_sum(const double *x, const double *y, ptrdiff_t n)
{
    Parts sum = {0.0, 0.0, 0.0};
    if (n >= 2 * LANES)
        return long_sum(x, y, n);
    for (ptrdiff_t k = 0; k < n; k++) {
        const double p = x[k] * y[k];
        double error;
        TWO_SUM(sum.s, p, error);
        sum.c += error;
        sum.a += fabs(error);
    }
    return sum;
}

/* The sum of x[i] * y[i], rounded once; 0 if there is no memory. */
static inline int dot_rounded_once(const double *x, const double *y, ptrdiff_t n,
                                   double *value)
{
    const Parts sum = parts_of_sum(x, y, n);
    if (n <= 2) { /* a single addition, so s is the exact sum, rounded once */
        *value = sum.s;
        return 1;
    }
    if (settled(sum.s, sum.c, sum.a, (double)n + 2 * LANES, value))
        return 1;
    return exact_sum(x, 1, y, n, value);
}

/* The same for a sum that is only of interest if it is larger than ``limit``: 2 and no
 * value if the size of the rounded sum is certain to be at most ``limit``. The factor 2
 * covers the roundings of the sum and of the test. */
static inline int dot_unless_small(const double *x, const double *y, ptrdiff_t n,
                                   double limit, double *value)
{
    const Parts sum = parts_of_sum(x, y, n);
    const double errors = (double)n + 2 * LANES;
    if (2.0 * (fabs(sum.s + sum.c) + error_bound(sum.a, errors)) <= limit)
        return 2;
    if (settled(sum.s, sum.c, sum.a, errors, value))
        return 1;
    return exact_sum(x, 1, y, n, value);
}

#endif
