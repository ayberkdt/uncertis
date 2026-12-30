/* Products of truncated power series (uncertis.numerics.differential_algebra.series), and the
 * arithmetic of Taylor models (uncertis.numerics.verified._models): a series with an interval for
 * everything that it leaves out.
 *
 * The object with the monomials holds two tables of C integers in bytes: for each monomial a row
 * with the places of its products, and its degree and kind. A table that is not there yet is made
 * by the Python function. */
#include "enclosures.h"
#include "sparse.h"
#include "sums.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))

/* With more monomials the dense sums of a product of few terms cost more than Python needs. */
#define FEW_MONOMIALS 4096
#define UNIT 0x1p-53

/* The kind of a monomial s^a for numbers s from -1 to 1. A variable or its square has a number of
 * its own: FIRST + 2 i and FIRST + 2 i + 1. */
enum kind { CONSTANT, ANY, EVEN, FIRST };

/* The places of the monomials, which increase, and their coefficients */
typedef struct {
    Py_ssize_t count;
    int *place;
    double *value;
} Series;

typedef struct {
    Series series;
    Pair rest;
} Model;

typedef struct {
    PyObject *rows, *natures; /* a list of bytes, and bytes */
    Py_ssize_t size;
    const int *nature; /* the degree and the kind of every monomial */
} Basis;

/* -- Reading -------------------------------------------------------------------------------- */

static void close_basis(Basis *basis)
{
    Py_XDECREF(basis->rows);
    Py_XDECREF(basis->natures);
}

/* 0 if it is something else, also if the table of the kinds is wanted and is not there yet */
static int open_basis(PyObject *object, int wanted, Basis *basis)
{
    memset(basis, 0, sizeof *basis);
    basis->rows = PyObject_GetAttrString(object, "_packed");
    if (basis->rows != NULL && wanted)
        basis->natures = PyObject_GetAttrString(object, "_natures");
    if (PyErr_Occurred()) {
        PyErr_Clear();
        return 0;
    }
    if (!PyList_CheckExact(basis->rows))
        return 0;
    basis->size = PyList_GET_SIZE(basis->rows);
    if (basis->size < 1 || basis->size > MOST_ENTRIES)
        return 0;
    if (!wanted)
        return 1;
    if (!PyBytes_CheckExact(basis->natures) ||
        PyBytes_GET_SIZE(basis->natures) != 2 * basis->size * (Py_ssize_t)sizeof(int))
        return 0;
    basis->nature = (const int *)(const void *)PyBytes_AS_STRING(basis->natures);
    return 1;
}

/* Places that increase and coefficients that are not zero in ``room`` and ``places``; 0 if they are
 * something else */
static int read_series(PyObject *positions, PyObject *values, Py_ssize_t size, double *room,
                       int *places, Series *series)
{
    const Py_ssize_t count = length_of(positions);
    *series = (Series){count, places, room};
    if (count < 0 || count > size || length_of(values) != count ||
        !PyTuple_CheckExact(positions) || !PyTuple_CheckExact(values) ||
        !load_places(positions, count, 0, size, places) || !load_vector(values, count, room, 1))
        return 0;
    for (Py_ssize_t k = 0; k < count; k++)
        if (room[k] == 0.0 || (k > 0 && places[k] <= places[k - 1]))
            return 0;
    return 1;
}

/* (positions, values, lo, hi); the memory begins with ``model->series.value``. */
static int open_model(PyObject *object, Py_ssize_t size, Model *model)
{
    memset(model, 0, sizeof *model);
    if (!PyTuple_CheckExact(object) || PyTuple_GET_SIZE(object) != 4)
        return 0;
    PyObject *const *items = items_of(object);
    const Py_ssize_t count = length_of(items[0]);
    if (count < 0 || count > size || !PyFloat_CheckExact(items[2]) ||
        !PyFloat_CheckExact(items[3]))
        return 0;
    model->rest = (Pair){PyFloat_AS_DOUBLE(items[2]), PyFloat_AS_DOUBLE(items[3])};
    int *places;
    double *room = space(count, count, &places);
    model->series.value = room;
    return room != NULL && read_series(items[0], items[1], size, room, places, &model->series) &&
           model->rest.lo <= model->rest.hi;
}

static void close_model(Model *model)
{
    PyMem_Free(model->series.value);
}

/* -- Series --------------------------------------------------------------------------------- */

/* dense += the products of all terms; 0 if Python has to do it */
static int add_products(const Basis *basis, const Series *small, const Series *large,
                        double *dense)
{
    double work = 0.0;
    for (Py_ssize_t s = 0; s < small->count; s++) {
        const Py_ssize_t i = small->place[s];
        if (i >= PyList_GET_SIZE(basis->rows))
            return 0;
#ifdef Py_GIL_DISABLED
        PyObject *row = PyList_GetItemRef(basis->rows, i);
        if (row == NULL)
            return 0;
#else
        PyObject *row = Py_NewRef(PyList_GET_ITEM(basis->rows, i));
#endif
        int fine = PyBytes_CheckExact(row);
        if (fine) {
            const int *to = (const int *)(const void *)PyBytes_AS_STRING(row);
            const Py_ssize_t length = PyBytes_GET_SIZE(row) / (Py_ssize_t)sizeof(int);
            const double a = small->value[s];
            for (Py_ssize_t t = 0; t < large->count && large->place[t] < length; t++) {
                const int k = to[large->place[t]];
                if (k >= basis->size) {
                    fine = 0;
                    break;
                }
                if (k >= 0) /* else the product is outside of the truncation */
                    dense[k] += a * large->value[t];
            }
        }
        Py_DECREF(row);
        if (!fine || !go_on(&work, (double)large->count))
            return 0;
    }
    return 1;
}

/* The truncated product as one number for each monomial, or NULL. The sums run over the terms of
 * the first operand, and for each of them over those of the second one. */
static double *dense_product(const Basis *basis, const Series *small, const Series *large)
{
    const double work = (double)small->count * (double)large->count;
    if (basis->size > FEW_MONOMIALS && 4.0 * work < (double)basis->size)
        return NULL;
    double *dense = PyMem_Calloc((size_t)basis->size, sizeof(double));
    if (dense == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    if (!add_products(basis, small, large, dense)) {
        PyMem_Free(dense);
        return NULL;
    }
    return dense;
}

/* The tuples of the places and of the coefficients that are not zero */
static int to_tuples(const double *dense, Py_ssize_t size, PyObject **positions, PyObject **values)
{
    Py_ssize_t count = 0;
    for (Py_ssize_t k = 0; k < size; k++)
        count += dense[k] != 0.0;
    *positions = PyTuple_New(count);
    *values = PyTuple_New(count);
    int fine = *positions != NULL && *values != NULL;
    count = 0;
    for (Py_ssize_t k = 0; fine && k < size; k++) {
        if (dense[k] == 0.0)
            continue;
        PyObject *place = PyLong_FromSsize_t(k), *value = PyFloat_FromDouble(dense[k]);
        fine = place != NULL && value != NULL;
        PyTuple_SET_ITEM(*positions, count, place);
        PyTuple_SET_ITEM(*values, count++, value);
    }
    if (!fine) {
        Py_CLEAR(*positions);
        Py_CLEAR(*values);
    }
    return fine;
}

/* (positions, values, positions, values, basis): the places and the coefficients of the product */
static PyObject *run_series_product(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (count != 5 || names != NULL)
        return NULL;
    const Py_ssize_t m = length_of(args[0]), n = length_of(args[2]);
    Basis basis;
    if (!open_basis(args[4], 0, &basis) || m < 0 || n < 0 || m > basis.size || n > basis.size) {
        close_basis(&basis);
        return NULL;
    }
    int *places;
    double *room = space(m + n, m + n, &places), *dense = NULL;
    Series a, b;
    PyObject *result = NULL, *positions, *values;
    if (room != NULL && read_series(args[0], args[1], basis.size, room, places, &a) &&
        read_series(args[2], args[3], basis.size, room + m, places + m, &b))
        dense = dense_product(&basis, &a, &b);
    if (dense != NULL && to_tuples(dense, basis.size, &positions, &values))
        result = Py_BuildValue("(NN)", positions, values);
    PyMem_Free(dense);
    PyMem_Free(room);
    close_basis(&basis);
    return result;
}

/* -- Bounds --------------------------------------------------------------------------------- */

/* An upper bound of the sum of the sizes of ``count`` numbers from their rounded sum */
static double size_from(double total, double rest, Py_ssize_t count)
{
    return WITH_REST(total, rest) * (1.0 + (double)(count + 2) * 2.0 * UNIT);
}

/* The built-in sum */
static double sum_of_numbers(const double *x, Py_ssize_t count)
{
    double total = 0.0, rest = 0.0;
    for (Py_ssize_t k = 0; k < count; k++)
        if (k == 0)
            total = 0.0 + x[k];
        else
            PLUS_TERM(total, rest, x[k]);
    return WITH_REST(total, rest);
}

/* The sizes of the terms of every degree. ``room`` has 3 (order + 1) places, and the result is at
 * its begin. */
static void sizes_of_degrees(const Series *s, const int *nature, Py_ssize_t order, double *room)
{
    double *const total = room, *const rest = total + order + 1, *const count = rest + order + 1;
    memset(room, 0, sizeof(double) * (size_t)(3 * (order + 1)));
    for (Py_ssize_t k = 0; k < s->count; k++) {
        const int degree = nature[2 * s->place[k]];
        const double term = fabs(s->value[k]);
        if (count[degree] == 0.0)
            total[degree] = 0.0 + term;
        else
            PLUS_TERM(total[degree], rest[degree], term);
        count[degree] += 1.0;
    }
    for (Py_ssize_t d = 0; d <= order; d++)
        total[d] = count[d] > 0.0 ? size_from(total[d], rest[d], (Py_ssize_t)count[d]) : 0.0;
}

static inline Pair point(double x)
{
    return (Pair){x, x};
}

static inline Pair around_zero(double radius)
{
    return (Pair){-radius, radius};
}

/* The values of a polynomial for numbers from -1 to 1. 0 if Python has to look */
static int bound_polynomial(const Series *s, const Basis *basis, Pair *found)
{
    Pair total = {0.0, 0.0};
    int largest = -1;
    for (Py_ssize_t k = 0; k < s->count; k++) {
        const int kind = basis->nature[2 * s->place[k] + 1];
        largest = kind > largest ? kind : largest;
    }
    const Py_ssize_t variables = largest < FIRST ? 0 : (largest - FIRST) / 2 + 1;
    double few[32], *pairs = few;
    if (variables > 16 && (pairs = doubles(2 * variables)) == NULL)
        return 0;
    memset(pairs, 0, sizeof(double) * (size_t)(2 * variables));
    for (Py_ssize_t k = 0; k < s->count; k++) {
        const int kind = basis->nature[2 * s->place[k] + 1];
        const double value = s->value[k];
        if (kind >= FIRST)
            pairs[kind - FIRST] = value;
        else if (kind == CONSTANT)
            total = sum(total, point(value));
        else if (kind == EVEN)
            total = sum(total, (Pair){smaller(value, 0.0), larger(value, 0.0)});
        else
            total = sum(total, around_zero(fabs(value)));
    }
    int fine = 1;
    for (Py_ssize_t i = 0; fine && i < variables; i++) {
        const double a = pairs[2 * i], b = pairs[2 * i + 1];
        if (a == 0.0 && b == 0.0)
            continue;
        Pair ends = sum(point(b), around_zero(fabs(a)));
        if (fabs(a) < 2.0 * fabs(b)) {
            /* The vertex -a / (2 b) lies inside; its value is -a^2 / (4 b). */
            Pair vertex = {0.0, 0.0};
            fine = quotient(squared(point(a)), product(point(b), point(4.0)), &vertex);
            ends = (Pair){smaller(ends.lo, -vertex.hi), larger(ends.hi, -vertex.lo)};
        }
        total = sum(total, ends);
    }
    if (pairs != few)
        PyMem_Free(pairs);
    *found = total;
    return fine;
}

/* (positions, values, basis): both bounds */
static PyObject *run_model_bound(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (count != 3 || names != NULL)
        return NULL;
    Basis basis;
    Series s;
    Pair bound;
    int *places;
    double *room = NULL;
    const Py_ssize_t n = length_of(args[0]);
    int fine = open_basis(args[2], 1, &basis) && n >= 0 && n <= basis.size;
    fine = fine && (room = space(n, n, &places)) != NULL &&
           read_series(args[0], args[1], basis.size, room, places, &s) &&
           bound_polynomial(&s, &basis, &bound);
    PyMem_Free(room);
    close_basis(&basis);
    return fine ? Py_BuildValue("(dd)", bound.lo, bound.hi) : NULL;
}

/* -- Models --------------------------------------------------------------------------------- */

static PyObject *model_to_tuple(const double *dense, Py_ssize_t size, Pair rest)
{
    PyObject *positions, *values;
    if (!to_tuples(dense, size, &positions, &values))
        return NULL;
    return Py_BuildValue("(NNdd)", positions, values, rest.lo, rest.hi);
}

/* What the product of two models leaves out: terms above the order, rounding errors, and the
 * products with both remainders. 0 if Python has to look */
static int rest_of_product(const Basis *basis, const Model *a, const Model *b, Pair *found)
{
    const Py_ssize_t order = basis->nature[2 * (basis->size - 1)];
    double few[96], *room = few;
    if (order + 1 > 16 && (room = doubles(6 * (order + 1))) == NULL)
        return 0;
    double *const left = room, *const right = room + 3 * (order + 1), beyond = 0.0;
    sizes_of_degrees(&a->series, basis->nature, order, left);
    sizes_of_degrees(&b->series, basis->nature, order, right);
    for (Py_ssize_t i = 0; i <= order; i++)
        if (left[i] != 0.0) {
            const Py_ssize_t from = order - i + 1;
            beyond += left[i] * sum_of_numbers(right + from, order + 1 - from);
        }
    const Py_ssize_t least = a->series.count < b->series.count ? a->series.count : b->series.count;
    const double rounding = 2.0 * (double)(least + 2) * UNIT * sum_of_numbers(left, order + 1) *
                            sum_of_numbers(right, order + 1);
    const double slack = 1.0 + (4.0 * (double)order + 64.0) * UNIT;
    Pair rest = around_zero((beyond + rounding) * slack + 1e-300), bound;
    if (room != few)
        PyMem_Free(room);
    if (b->rest.hi != 0.0 || b->rest.lo != 0.0) {
        if (!bound_polynomial(&a->series, basis, &bound))
            return 0;
        rest = sum(rest, product(bound, b->rest));
    }
    if (a->rest.hi != 0.0 || a->rest.lo != 0.0) {
        if (!bound_polynomial(&b->series, basis, &bound))
            return 0;
        rest = sum(rest, product(bound, a->rest));
        rest = sum(rest, product(a->rest, b->rest));
    }
    *found = rest;
    return 1;
}

/* (left, right, basis) */
static PyObject *run_model_product(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (count != 3 || names != NULL)
        return NULL;
    Basis basis;
    Model a = {{0}}, b = {{0}};
    Pair rest;
    double *dense = NULL;
    PyObject *result = NULL;
    if (open_basis(args[2], 1, &basis) && open_model(args[0], basis.size, &a) &&
        open_model(args[1], basis.size, &b)) {
        const int turned = a.series.count > b.series.count;
        dense = turned ? dense_product(&basis, &b.series, &a.series)
                       : dense_product(&basis, &a.series, &b.series);
    }
    if (dense != NULL && rest_of_product(&basis, &a, &b, &rest))
        result = model_to_tuple(dense, basis.size, rest);
    PyMem_Free(dense);
    close_model(&a);
    close_model(&b);
    close_basis(&basis);
    return result;
}

/* (left, right, sign): the models left + sign right */
static PyObject *run_model_sum(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double sign, *room = NULL;
    Model a = {{0}}, b = {{0}};
    PyObject *result = NULL;
    if (count != 3 || names != NULL || !load_number(args[2], &sign) || fabs(sign) != 1.0)
        return NULL;
    /* A place is only compared with those of the other model. */
    if (open_model(args[0], MOST_ENTRIES, &a) && open_model(args[1], MOST_ENTRIES, &b)) {
        const Py_ssize_t most = a.series.count + b.series.count;
        int *places;
        room = space(most, most, &places);
        Py_ssize_t i = 0, j = 0, made = 0;
        double total = 0.0, rest = 0.0;
        while (room != NULL && (i < a.series.count || j < b.series.count)) {
            const int p = i < a.series.count ? a.series.place[i] : INT_MAX;
            const int q = j < b.series.count ? b.series.place[j] : INT_MAX;
            double value = p <= q ? a.series.value[i++] : 0.0;
            if (q <= p)
                value += sign * b.series.value[j++];
            if (value == 0.0)
                continue;
            if (made == 0)
                total = 0.0 + fabs(value);
            else
                PLUS_TERM(total, rest, fabs(value));
            places[made] = p < q ? p : q;
            room[made++] = value;
        }
        if (room != NULL) {
            const double lost = UNIT * size_from(total, rest, made);
            Pair left = sum(a.rest, product(b.rest, point(sign)));
            left = sum(left, around_zero(lost * (1.0 + 4.0 * UNIT)));
            PyObject *positions = places_to_tuple(places, made);
            PyObject *values = positions == NULL ? NULL : vector_to_tuple(room, made);
            if (values == NULL)
                Py_XDECREF(positions);
            else
                result = Py_BuildValue("(NNdd)", positions, values, left.lo, left.hi);
        }
    }
    PyMem_Free(room);
    close_model(&a);
    close_model(&b);
    return result;
}

/* The number in the middle of a finite interval that the Python property gives */
static inline double middle_of(Pair x)
{
    return smaller(larger(0.5 * x.lo + 0.5 * x.hi, x.lo), x.hi);
}

/* The model with the values in ``s``, of which those that are zero are left out. ``same`` are the
 * places as a tuple if none is zero. */
static PyObject *model_from(const Series *s, PyObject *same, Pair rest)
{
    Py_ssize_t left = 0;
    for (Py_ssize_t k = 0; k < s->count; k++)
        if (s->value[k] != 0.0) {
            s->place[left] = s->place[k];
            s->value[left++] = s->value[k];
        }
    PyObject *positions = left == s->count && PyTuple_CheckExact(same)
                              ? Py_NewRef(same)
                              : places_to_tuple(s->place, left);
    PyObject *values = positions == NULL ? NULL : vector_to_tuple(s->value, left);
    if (values == NULL) {
        Py_XDECREF(positions);
        return NULL;
    }
    return Py_BuildValue("(NNdd)", positions, values, rest.lo, rest.hi);
}

/* (model, lo, hi, basis) */
static PyObject *run_model_scaled(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Basis basis;
    Model m = {{0}};
    Pair by, bound;
    double few[48], *room = few;
    PyObject *result = NULL;
    if (count != 4 || names != NULL || !load_number(args[1], &by.lo) ||
        !load_number(args[2], &by.hi) || by.lo > by.hi)
        return NULL;
    int fine = open_basis(args[3], 1, &basis) && open_model(args[0], basis.size, &m);
    if (fine) {
        const Py_ssize_t order = basis.nature[2 * (basis.size - 1)];
        const double middle = middle_of(by);
        Pair rest = product(m.rest, by);
        if (middle != 0.0 && fabs(middle) != 1.0) {
            if (order + 1 > 16 && (room = doubles(3 * (order + 1))) == NULL)
                fine = 0;
            else {
                sizes_of_degrees(&m.series, basis.nature, order, room);
                const double size = sum_of_numbers(room, order + 1);
                rest = sum(rest, around_zero(size * fabs(middle) * UNIT * 1.000001 + 1e-300));
            }
        }
        if (fine && by.lo < by.hi) {
            fine = bound_polynomial(&m.series, &basis, &bound);
            rest = sum(rest, product(bound, difference(by, point(middle))));
        }
        for (Py_ssize_t k = 0; fine && k < m.series.count; k++)
            m.series.value[k] *= middle;
        if (fine)
            result = model_from(&m.series, items_of(args[0])[0], rest);
        if (room != few)
            PyMem_Free(room);
    }
    close_model(&m);
    close_basis(&basis);
    return result;
}

/* (model, lo, hi, sign): the model plus or minus an interval */
static PyObject *run_model_shifted(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Pair by;
    double sign;
    Model m = {{0}};
    PyObject *result = NULL;
    if (count != 4 || names != NULL || !load_number(args[1], &by.lo) ||
        !load_number(args[2], &by.hi) || by.lo > by.hi || !load_number(args[3], &sign) ||
        fabs(sign) != 1.0 || !open_model(args[0], MOST_ENTRIES, &m)) {
        close_model(&m);
        return NULL;
    }
    Series *const s = &m.series;
    const int begins = s->count > 0 && s->place[0] == 0;
    const double before = begins ? s->value[0] : 0.0, middle = middle_of(by);
    const Pair shifted = sum(point(before), product(point(middle), point(sign)));
    const double change = middle_of(shifted) - before, constant = before + change;
    const Pair left = sum(difference(shifted, point(constant)),
                          product(difference(by, point(middle)), point(sign)));
    const Pair rest = sum(m.rest, left);
    if (change == 0.0 || begins) {
        if (change != 0.0)
            s->value[0] = constant;
        result = model_from(s, items_of(args[0])[0], rest);
    } else if (constant != 0.0) {
        int *places;
        double *room = space(s->count + 1, s->count + 1, &places);
        if (room != NULL) {
            memcpy(room + 1, s->value, sizeof(double) * (size_t)s->count);
            memcpy(places + 1, s->place, sizeof(int) * (size_t)s->count);
            room[0] = constant;
            places[0] = 0;
            result = model_from(&(Series){s->count + 1, places, room}, Py_None, rest);
        }
        PyMem_Free(room);
    } else
        result = model_from(s, items_of(args[0])[0], rest);
    close_model(&m);
    return result;
}

const KernelEntry taylor_kernels[] = {
    {"series_product", run_series_product},
    {"model_bound", run_model_bound},
    {"model_product", run_model_product, 2},
    {"model_sum", run_model_sum, 2},
    {"model_scaled", run_model_scaled, 2},
    {"model_shifted", run_model_shifted, 2},
    {NULL, NULL},
};
