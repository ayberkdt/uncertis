/* Distances between the points of a sample, and sums over the pairs of a permuted sample, for
 * tests of independence and of equal laws.
 *
 * A term of these sums is a number of a matrix whose rows and columns are in the order of a permutation.
 * Eight permutations advance at the same time. Every sum adds its terms in the order of
 * Python, because its last digit may depend on that. */
#include "kernels.h"
#include "products.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))
#include "sums.h"

#define EACH for (int l = 0; l < LANES; l++)

/* The indices of LANES permutations side by side: the k-th of lane l is at k * LANES + l. A
 * lane without a permutation repeats the first one. */
typedef struct {
    Py_ssize_t count, size; /* permutations, and indices in each of them */
    int32_t *place;         /* count, rounded up to LANES, times size */
} Orders;

/* Read a tuple of rows with indices from 0 to below ``limit``. 0 if it is something else, or
 * with an exception if there is no memory. */
static int load_orders(PyObject *object, Py_ssize_t limit, Orders *orders)
{
    const Py_ssize_t count = length_of(object);
    orders->place = NULL;
    if (count < 1 || limit > INT32_MAX)
        return 0;
    PyObject *const *rows = items_of(object);
    const Py_ssize_t size = length_of(rows[0]), groups = (count + LANES - 1) / LANES;
    if (size < 0 || (size > 0 && groups > PY_SSIZE_T_MAX / 64 / LANES / size))
        return 0;
    orders->count = count;
    orders->size = size;
    orders->place = PyMem_Malloc(sizeof(int32_t) * (size_t)(groups * LANES * size + 1));
    if (orders->place == NULL) {
        PyErr_NoMemory();
        return 0;
    }
    for (Py_ssize_t k = 0; k < groups * LANES; k++) {
        PyObject *row = rows[k < count ? k : k / LANES * LANES];
        if (length_of(row) != size)
            return 0;
        int32_t *place = orders->place + k / LANES * LANES * size + k % LANES;
        PyObject *const *items = items_of(row);
        for (Py_ssize_t i = 0; i < size; i++) {
            Py_ssize_t index;
            if (!load_count(items[i], &index) || index >= limit)
                return 0;
            place[i * LANES] = (int32_t)index;
        }
    }
    return 1;
}

/* -- Distances --------------------------------------------------------------------------- */

/* The distances of point k from the points behind it. 0 for a number that is not moderate, or
 * without memory */
static int distances_from(const double *x, Py_ssize_t n, Py_ssize_t d, Py_ssize_t k,
                          const double *ones, double *room, double *table)
{
    const double *own = x + k * d;
    for (Py_ssize_t other = k + 1; other < n; other++) {
        const double *point = x + other * d;
        double value = 0.0;
        if (d == 1)
            value = fabs(own[0] - point[0]);
        else {
            int fine = 1;
            for (Py_ssize_t i = 0; i < d; i++) {
                room[i] = square(own[i] - point[i]);
                fine &= moderate(room[i]);
            }
            if (!fine || !dot_rounded_once(room, ones, d, &value))
                return 0;
            value = sqrt(value);
        }
        table[k * n + other] = table[other * n + k] = value;
    }
    return 1;
}

/* (points,): the distances between all points as rows */
static PyObject *run_distance_table(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table x;
    if (count != 1 || names != NULL || !load_table(args[0], &x, 1))
        return NULL;
    const Py_ssize_t n = x.rows, d = x.columns;
    PyObject *result = NULL;
    double *table = d < 1 || d > MOST_TERMS || n > PY_SSIZE_T_MAX / 64 / n - 2 * d
                        ? NULL
                        : doubles(n * n + 2 * d);
    if (table != NULL) {
        double *room = table + n * n, *ones = room + d, work = 0.0;
        int fine = 1;
        for (Py_ssize_t i = 0; i < d; i++)
            ones[i] = 1.0;
        for (Py_ssize_t k = 0; fine && k < n; k++) {
            table[k * n + k] = 0.0;
            fine = distances_from(x.at, n, d, k, ones, room, table) &&
                   go_on(&work, 20.0 * (double)d * (double)(n - k));
        }
        if (fine)
            result = table_to_tuple(table, n, n);
    }
    PyMem_Free(table);
    PyMem_Free(x.at);
    return result;
}

/* -- Sums over the pairs of a part of the sample ----------------------------------------- */

FOR_THIS_PROCESSOR
static void add_pairs(const double *a, Py_ssize_t n, const int32_t *place, Py_ssize_t size,
                      double *found)
{
    double total[LANES] = {0.0};
    for (Py_ssize_t p = 0; p < size; p++) {
        const double *row[LANES];
        EACH row[l] = a + place[p * LANES + l] * n;
        for (Py_ssize_t q = p + 1; q < size; q++) {
            const int32_t *at = place + q * LANES;
            EACH total[l] += row[l][at[l]];
        }
    }
    EACH found[l] = total[l];
}

/* (matrix, rows): for every row of indices the sum of matrix[i][j] over its pairs, i in front
 * of j */
static PyObject *run_pair_sums(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a;
    Orders orders;
    if (count != 2 || names != NULL || !load_table(args[0], &a, 1))
        return NULL;
    PyObject *result = NULL;
    double *found = NULL, work = 0.0;
    if (load_orders(args[1], a.rows < a.columns ? a.rows : a.columns, &orders) &&
        (found = doubles(orders.count + LANES)) != NULL) {
        const double size = (double)orders.size;
        int fine = 1;
        for (Py_ssize_t k = 0; fine && k < orders.count; k += LANES) {
            add_pairs(a.at, a.columns, orders.place + k * orders.size, orders.size, found + k);
            fine = go_on(&work, 4.0 * size * size);
        }
        for (Py_ssize_t k = 0; fine && k < orders.count; k++)
            fine = moderate(found[k]);
        if (fine)
            result = vector_to_tuple(found, orders.count);
    }
    PyMem_Free(found);
    PyMem_Free(orders.place);
    PyMem_Free(a.at);
    return result;
}

/* -- Inner products of a matrix with a permuted one -------------------------------------- */

FOR_THIS_PROCESSOR
static void add_products(const double *a, const double *b, Py_ssize_t n, const int32_t *place,
                         double *found)
{
    double total[LANES] = {0.0};
    for (Py_ssize_t k = 0; k < n; k++) {
        const double *row[LANES];
        double sum[LANES] = {0.0}, rest[LANES] = {0.0};
        EACH row[l] = b + place[k * LANES + l] * n;
        for (Py_ssize_t i = 0; i < n; i++) {
            const int32_t *at = place + i * LANES;
            const double u = a[k * n + i];
            double term[LANES];
            EACH term[l] = u * row[l][at[l]];
            EACH PLUS_TERM(sum[l], rest[l], term[l]);
        }
        EACH total[l] += WITH_REST(sum[l], rest[l]);
    }
    EACH found[l] = total[l];
}

/* (a, b, orders): for every permutation p the sum over k of sum(a[k][i] * b[p[k]][p[i]]) */
static PyObject *run_permuted_products(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table a, b = {0, 0, NULL};
    Orders orders = {0, 0, NULL};
    if (count != 3 || names != NULL || !load_table(args[0], &a, 1))
        return NULL;
    PyObject *result = NULL;
    double *found = NULL, work = 0.0;
    const Py_ssize_t n = a.rows;
    if (a.columns == n && load_table(args[1], &b, 1) && b.rows == n && b.columns == n &&
        load_orders(args[2], n, &orders) && orders.size == n &&
        (found = doubles(orders.count + LANES)) != NULL) {
        int fine = 1;
        for (Py_ssize_t k = 0; fine && k < orders.count; k += LANES) {
            add_products(a.at, b.at, n, orders.place + k * n, found + k);
            fine = go_on(&work, 20.0 * (double)n * (double)n);
        }
        for (Py_ssize_t k = 0; fine && k < orders.count; k++)
            fine = isfinite(found[k]);
        if (fine)
            result = vector_to_tuple(found, orders.count);
    }
    PyMem_Free(found);
    PyMem_Free(orders.place);
    PyMem_Free(b.at);
    PyMem_Free(a.at);
    return result;
}

/* -- Inner products of Gram matrices, from the entries above the diagonal ---------------- */

/* Rows of doubles in arrays that belong to Python */
typedef struct {
    Py_buffer *view;
    Py_ssize_t made;
} Rows;

/* Look at ``count`` arrays; the first has ``size`` numbers and each other one ``less`` fewer
 * than the one before. */
static int view_rows(PyObject *object, Py_ssize_t count, Py_ssize_t size, int less, Rows *rows)
{
    if (length_of(object) != count)
        return 0;
    PyObject *const *items = items_of(object);
    for (Py_ssize_t k = 0; k < count; k++, rows->made++)
        if (!view_row(items[k], size - k * less, rows->view + rows->made))
            return 0;
    return 1;
}

static void release_rows(Rows *rows)
{
    while (rows->made > 0)
        PyBuffer_Release(rows->view + --rows->made);
    PyMem_Free(rows->view);
}

/* Row ``from`` of the permuted matrix behind its diagonal: y[c * LANES + l] */
FOR_THIS_PROCESSOR
static void permuted_row(const Py_buffer *full, const int32_t *place, Py_ssize_t from,
                         Py_ssize_t n, double *y)
{
    const double *row[LANES];
    EACH row[l] = full[place[from * LANES + l]].buf;
    for (Py_ssize_t c = from + 1; c < n; c++, y += LANES) {
        const int32_t *at = place + c * LANES;
        EACH y[l] = row[l][at[l]];
    }
}

/* The sums of x[c] * y[c * LANES + l] over c for every lane: value[l * step] */
WITH_FMA
static int add_in_lanes(const double *x, const double *y, Py_ssize_t size, double *value,
                        Py_ssize_t step)
{
    double first[LANES] = {0.0}, second[LANES] = {0.0}, third[LANES] = {0.0};
    for (Py_ssize_t c = 0; c < size; c++) {
        const double u = x[c], *v = y + c * LANES;
        EACH ADD_PRODUCT(first[l], second[l], third[l], u, v[l]);
    }
    EACH {
        if (END_SUM(first[l], second[l], third[l], size, value + l * step))
            continue;
        if (!exact_sum(y + l, LANES, x, size, value + l * step))
            return 0;
    }
    return 1;
}

/* (uppers, full, orders): for every permutation p and every matrix of ``uppers`` the number
 * 2 fsum(sumprod(upper[a], row a of the permuted matrix behind the diagonal)) + n */
static PyObject *run_permuted_inners(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (count != 3 || names != NULL)
        return NULL;
    const Py_ssize_t grams = length_of(args[0]), n = length_of(args[1]);
    if (grams < 1 || n < 2 || n > MOST_TERMS || grams > MOST_TERMS)
        return NULL;
    Orders orders = {0, 0, NULL};
    Rows rows = {PyMem_Malloc(sizeof(Py_buffer) * (size_t)(n + grams * (n - 1))), 0};
    if (rows.view == NULL)
        return PyErr_NoMemory();
    PyObject *result = NULL;
    double *found = NULL, *room = NULL, work = 0.0;
    int fine = view_rows(args[1], n, n, 0, &rows);
    for (Py_ssize_t g = 0; fine && g < grams; g++)
        fine = view_rows(items_of(args[0])[g], n - 1, n - 1, 1, &rows);
    fine = fine && load_orders(args[2], n, &orders) && orders.size == n &&
           (found = doubles((orders.count + LANES) * grams)) != NULL &&
           (room = doubles(n * LANES + n + n * LANES * grams)) != NULL;
    double *ones = fine ? room + n * LANES : NULL, *parts = fine ? ones + n : NULL;
    for (Py_ssize_t a = 0; fine && a < n; a++)
        ones[a] = 1.0;
    for (Py_ssize_t k = 0; fine && k < orders.count; k += LANES) {
        for (Py_ssize_t a = 0; fine && a < n - 1; a++) {
            permuted_row(rows.view, orders.place + k * n, a, n, room);
            for (Py_ssize_t g = 0; fine && g < grams; g++)
                fine = add_in_lanes(rows.view[n + g * (n - 1) + a].buf, room, n - 1 - a,
                                    parts + (g * LANES) * n + a, n);
            fine = fine && go_on(&work, 25.0 * LANES * (double)grams * (double)(n - a));
        }
        for (Py_ssize_t at = 0; fine && at < grams * LANES; at++) {
            double *own = parts + at * n, pairs = 0.0;
            for (Py_ssize_t a = 0; fine && a < n - 1; a++)
                fine = moderate(own[a]);
            fine = fine && dot_rounded_once(own, ones, n - 1, &pairs);
            found[(k + at % LANES) * grams + at / LANES] =
                2.0 * pairs + (double)(n - 1) + 1.0;
        }
    }
    if (fine)
        result = table_to_tuple(found, orders.count, grams);
    PyMem_Free(room);
    PyMem_Free(found);
    PyMem_Free(orders.place);
    release_rows(&rows);
    return result;
}

const KernelEntry pair_kernels[] = {
    {"distance_table", run_distance_table, 2},
    {"pair_sums", run_pair_sums, 2},
    {"permuted_products", run_permuted_products, 2},
    {"permuted_inners", run_permuted_inners, 2},
    {NULL, NULL},
};
