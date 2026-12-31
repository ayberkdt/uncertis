/* Powers with the bits of Python's ``**``, which is the function pow of the system.
 *
 * Squares and cubes are the most common ones, and pow takes far longer than a product. The
 * source of the GNU library gives 0.54 units in the last place as the largest error of its
 * pow, from version 2.29 on (sysdeps/ieee754/dbl-64/e_pow.c). There powers.h answers for
 * nine of ten numbers. For the others, and always with another library, pow is called.
 *
 * Decision record: docs/adr/ADR-0713-squares-and-cubes.md */
#include "kernels.h"
#include "powers.h"

#if defined(__GLIBC__) && (defined(__x86_64__) || defined(__aarch64__))
#include <gnu/libc-version.h>
#endif

double (*volatile const library_exp)(double) = exp;
double (*volatile const library_expm1)(double) = expm1;
double (*volatile const library_log)(double) = log;
double (*volatile const library_log1p)(double) = log1p;
double (*volatile const library_sinh)(double) = sinh;
double (*volatile const library_erf)(double) = erf;
double (*volatile const library_tan)(double) = tan;
double (*volatile const library_sin)(double) = sin;
double (*volatile const library_cos)(double) = cos;
double (*volatile const library_erfc)(double) = erfc;
double (*volatile const library_pow)(double, double) = pow;
double (*volatile const library_atan2)(double, double) = atan2;

/* Whether the largest error of pow is known: the version of the library at run time */
static int known_error = 0;

static int is_finite(double value)
{
    return value - value == 0.0;
}

double square(double x)
{
    double value;
    return known_error && certain_power(fabs(x), 0, &value) ? value : library_pow(x, 2.0);
}

int python_power(double base, double exponent, double *value)
{
    const int cube = exponent == 3.0;
    if (known_error && (cube || exponent == 2.0) && certain_power(fabs(base), cube, value)) {
        if (cube && base < 0.0)
            *value = -*value;
        return 1;
    }
    if (exponent == 0.0) {
        *value = 1.0;
        return 1;
    }
    if (!is_finite(base) || !is_finite(exponent))
        return 0;
    const int odd = fmod(fabs(exponent), 2.0) == 1.0;
    if (base == 0.0) { /* an odd power keeps the sign of zero */
        *value = odd ? base : 0.0;
        return exponent > 0.0;
    }
    int negative = 0;
    if (base < 0.0) {
        if (exponent != floor(exponent))
            return 0;
        negative = odd;
        base = -base;
    }
    double found = 1.0;
    if (base != 1.0) {
        found = library_pow(base, exponent);
        /* Underflow and overflow set errno, which Python looks at. */
        if (!(found >= DBL_MIN && found <= DBL_MAX))
            return 0;
    }
    *value = negative ? -found : found;
    return 1;
}

/* Whether squares and cubes are formed without pow; the tests switch it off and on */
static PyObject *quick_powers(PyObject *module, PyObject *wanted)
{
    const int before = known_error, after = PyObject_IsTrue(wanted);
    (void)module;
    if (after < 0)
        return NULL;
    known_error = after;
    return PyBool_FromLong(before);
}

/* power(x, y) and angle(y, x): only to compare the mathematical library with Python's */
static PyObject *power_of(PyObject *module, PyObject *args)
{
    double x, y, value = 0.0;
    (void)module;
    if (!PyArg_ParseTuple(args, "dd", &x, &y))
        return NULL;
    if (!python_power(x, y, &value))
        Py_RETURN_NONE;
    return PyFloat_FromDouble(value);
}

static PyObject *angle_of(PyObject *module, PyObject *args)
{
    double y, x;
    (void)module;
    return PyArg_ParseTuple(args, "dd", &y, &x) ? PyFloat_FromDouble(atan2(y, x)) : NULL;
}

static PyMethodDef power_methods[] = {
    {"power", power_of, METH_VARARGS,
     "power(x, y)\n--\n\nReturn x ** y, or None if Python has to look at it."},
    {"angle", angle_of, METH_VARARGS, "angle(y, x)\n--\n\nReturn atan2(y, x)."},
    {"quick_powers", quick_powers, METH_O,
     "quick_powers(wanted)\n--\n\nForm squares and cubes without the function pow where it "
     "certainly returns the same; return whether it was so before."},
    {NULL},
};

int add_powers(PyObject *module)
{
#if defined(__GLIBC__) && (defined(__x86_64__) || defined(__aarch64__))
    int major = 0, minor = 0;
    if (sscanf(gnu_get_libc_version(), "%d.%d", &major, &minor) == 2)
        known_error = major > 2 || (major == 2 && minor >= 29);
#endif
    return PyModule_AddFunctions(module, power_methods);
}
