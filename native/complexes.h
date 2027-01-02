/* Complex numbers with the bits of Python's, down to the signs of zeros.
 *
 * Python 3.14 has changed what a float in front of or behind a complex number means, and
 * the sum of complex numbers. ``complex_operations`` in transforms.c is compared with
 * Python when the module is loaded. */
#ifndef UNCERTIS_COMPLEXES_H
#define UNCERTIS_COMPLEXES_H

#include "kernels.h"
#include "exact.h"

typedef struct {
    double re, im;
} Complex;

static inline Complex plus(Complex a, Complex b)
{
    return (Complex){a.re + b.re, a.im + b.im};
}

static inline Complex minus(Complex a, Complex b)
{
    return (Complex){a.re - b.re, a.im - b.im};
}

/* Whether Python fuses the first product of a sum with the addition. Clang compiles it so for
 * processors that have such an operation, GCC does not. x86-64 has none in general. */
#if defined(__x86_64__) || defined(_M_X64)
enum { fused_products = 0 };
#else
extern int fused_products;
#endif

static inline Complex times(Complex a, Complex b)
{
    if (fused_products)
        return (Complex){fma(a.re, b.re, -(a.im * b.im)), fma(a.re, b.im, a.im * b.re)};
    return (Complex){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

/* The built-in sum of complex numbers, term by term. It starts with the integer 0. */
typedef struct {
    Complex total, rest;
} Sum;

#if PY_VERSION_HEX < 0x030E0000
/* A float in front of a complex number counts as one with the imaginary part 0.0. */
static inline Complex scaled(double a, Complex b)
{
    return times((Complex){a, 0.0}, b);
}

/* A float behind it counts in the same way: a * b and a / b; a - b and a / b for a float a */
static inline Complex times_float(Complex a, double b)
{
    return times(a, (Complex){b, 0.0});
}

static inline Complex divided(Complex a, double b)
{
    const double ratio = 0.0 / b, denominator = b + 0.0 * ratio;
    return (Complex){(a.re + a.im * ratio) / denominator, (a.im - a.re * ratio) / denominator};
}

static inline Complex float_minus(double a, Complex b)
{
    return (Complex){a - b.re, 0.0 - b.im};
}

static inline Complex float_over(double a, Complex b)
{
    const Py_complex found = _Py_c_quot((Py_complex){a, 0.0}, (Py_complex){b.re, b.im});
    return (Complex){found.real, found.imag};
}

static inline Sum first_term(Complex first)
{
    return (Sum){{0.0 + first.re, 0.0 + first.im}, {0.0, 0.0}};
}

static inline void next_term(Sum *sum, Complex next)
{
    sum->total = plus(sum->total, next);
}

static inline Complex end_of(const Sum *sum)
{
    return sum->total;
}
#else
/* From Python 3.14 on a float has no imaginary part, and the sum keeps the errors. */
static inline Complex scaled(double a, Complex b)
{
    return (Complex){a * b.re, a * b.im};
}

static inline Complex times_float(Complex a, double b)
{
    return (Complex){a.re * b, a.im * b};
}

static inline Complex divided(Complex a, double b)
{
    return (Complex){a.re / b, a.im / b};
}

static inline Complex float_minus(double a, Complex b)
{
    return (Complex){a - b.re, -b.im};
}

static inline Complex float_over(double a, Complex b)
{
    if (b.re == 0.0 && b.im == 0.0) /* an error in Python */
        return (Complex){Py_NAN, Py_NAN};
    if (fabs(b.re) >= fabs(b.im)) {
        const double ratio = b.im / b.re, denominator = b.re + b.im * ratio;
        return (Complex){a / denominator, -a * ratio / denominator};
    }
    const double ratio = b.re / b.im, denominator = b.re * ratio + b.im;
    return (Complex){a * ratio / denominator, -a / denominator};
}

static inline Sum first_term(Complex first)
{
    return (Sum){{0.0 + first.re, first.im}, {0.0, 0.0}};
}

static inline void next_term(Sum *sum, Complex next)
{
    double error;
    TWO_SUM(sum->total.re, next.re, error);
    sum->rest.re += error;
    TWO_SUM(sum->total.im, next.im, error);
    sum->rest.im += error;
}

/* A correction of 0.0 is not added, because -0.0 would become 0.0. */
static inline Complex end_of(const Sum *sum)
{
    const Complex a = sum->total, b = sum->rest;
    return (Complex){b.re != 0.0 && b.re - b.re == 0.0 ? a.re + b.re : a.re,
                     b.im != 0.0 && b.im - b.im == 0.0 ? a.im + b.im : a.im};
}
#endif

#endif
