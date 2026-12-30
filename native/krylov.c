/* Loops of iterative methods for linear systems, with the bits of uncertis.numerics.linalg.krylov,
 * .gmres and .incomplete_factorization.
 *
 * The matrix and the preconditioner are read once, and the vectors stay here until the loop ends.
 * Sums over the entries of a sparse matrix are formed one term after the other, inner products are
 * rounded once (exact.h). If a number leaves the range the kernels step aside. */
#include "exact.h"
#include "sparse.h"

/* The largest basis of a cycle: 1 GB */
#define MOST_IN_BASIS 0x1p27

/* -- Operators ------------------------------------------------------------------------------ */

/* The kinds of uncertis.numerics.linalg.operators.Parts */
enum kind { ROWS, COLUMNS, CHOLESKY, LU, DIAGONAL, FULL, KINDS };
static const char *const names_of_kinds[KINDS] = {"rows", "columns", "cholesky",
                                                  "lu",   "diagonal", "dense"};

typedef struct {
    enum kind kind;
    Py_ssize_t rows, columns;
    double *value, *diagonal; /* ``value`` is the block of memory for all of it */
    int *pointer, *index, *middle;
} Operator;

/* Whether the places of a factor stand where the loops below expect them */
static int factor_fits(const Operator *op)
{
    int fine = 1;
    for (Py_ssize_t i = 0; fine && i < op->rows; i++) {
        const int first = op->pointer[i], end = op->pointer[i + 1];
        const int stop = op->kind == LU ? op->middle[i] : end;
        fine = stop >= first && stop <= end;
        for (int p = first; fine && p < stop; p++)
            fine = op->index[p] < i;
        if (op->kind == LU) {
            fine = fine && stop < end && op->index[stop] == i && op->value[stop] != 0.0;
            for (int p = stop + 1; fine && p < end; p++)
                fine = op->index[p] > i;
        } else
            fine = fine && op->diagonal[i] != 0.0;
    }
    return fine;
}

/* Read the arrays of an operator into its fields; 0 if Python has to look at them. The memory
 * belongs to ``op->value`` in every case. */
static int load_arrays(Operator *op, PyObject *pointer, PyObject *index, PyObject *value,
                       PyObject *last)
{
    const Py_ssize_t slices = op->kind == COLUMNS ? op->columns : op->rows;
    const int sparse = op->kind <= LU, full = op->kind == FULL;
    const Py_ssize_t entries = sparse ? count_of(value) : full ? op->rows * op->columns : 0;
    if (entries < 0 || entries > MOST_ENTRIES)
        return 0;
    int *room;
    op->value = space(entries + slices, 2 * slices + 1 + entries, &room);
    if (op->value == NULL)
        return 0;
    op->diagonal = op->value + entries;
    op->pointer = room;
    op->middle = room + slices + 1;
    op->index = op->middle + slices;
    if (full) {
        int fine = length_of(last) == op->rows;
        for (Py_ssize_t i = 0; fine && i < op->rows; i++)
            fine = load_vector(items_of(last)[i], op->columns, op->value + i * op->columns, 1);
        return fine;
    }
    if (sparse && !(load_pointers(pointer, slices, entries, op->pointer) &&
                    load_places(index, entries, 0, op->kind == COLUMNS ? op->rows : op->columns,
                                op->index) &&
                    load_vector(value, entries, op->value, 1)))
        return 0;
    if (op->kind == LU)
        return load_places(last, slices, 0, entries, op->middle) && factor_fits(op);
    if (op->kind == CHOLESKY)
        return load_vector(last, slices, op->diagonal, 1) && factor_fits(op);
    int fine = op->kind != DIAGONAL || load_vector(last, slices, op->diagonal, 1);
    for (Py_ssize_t i = 0; fine && op->kind == DIAGONAL && i < slices; i++)
        fine = op->diagonal[i] != 0.0;
    return fine;
}

/* Read (kind, rows, columns, pointers, places, values, diagonal or rows) */
static int load_operator(PyObject *parts, Operator *op)
{
    op->value = NULL;
    if (length_of(parts) != 7)
        return 0;
    PyObject *const *items = items_of(parts);
    int kind = 0;
    if (!PyUnicode_CheckExact(items[0]) || !load_count(items[1], &op->rows) ||
        !load_count(items[2], &op->columns) || op->rows > MOST_TERMS || op->columns > MOST_TERMS)
        return 0;
    while (kind < KINDS && PyUnicode_CompareWithASCIIString(items[0], names_of_kinds[kind]) != 0)
        kind++;
    if (kind == KINDS || (kind != ROWS && kind != COLUMNS && kind != FULL &&
                          op->rows != op->columns))
        return 0;
    op->kind = (enum kind)kind;
    return load_arrays(op, items[3], items[4], items[5], items[6]);
}

/* Solve L y = x and L' z = y, with the row i of L beside the diagonal in the slice i. */
static void solve_cholesky(const Operator *op, const double *x, double *y)
{
    const Py_ssize_t n = op->rows;
    for (Py_ssize_t i = 0; i < n; i++) {
        double s = x[i];
        for (int p = op->pointer[i]; p < op->pointer[i + 1]; p++)
            s -= op->value[p] * y[op->index[p]];
        y[i] = s / op->diagonal[i];
    }
    for (Py_ssize_t i = n - 1; i >= 0; i--) {
        const double s = y[i] / op->diagonal[i];
        y[i] = s;
        for (int p = op->pointer[i]; p < op->pointer[i + 1]; p++)
            y[op->index[p]] -= op->value[p] * s;
    }
}

static void solve_lu(const Operator *op, const double *x, double *y)
{
    const Py_ssize_t n = op->rows;
    for (Py_ssize_t i = 0; i < n; i++) {
        double s = x[i];
        for (int p = op->pointer[i]; p < op->middle[i]; p++)
            s -= op->value[p] * y[op->index[p]];
        y[i] = s;
    }
    for (Py_ssize_t i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int p = op->middle[i] + 1; p < op->pointer[i + 1]; p++)
            s -= op->value[p] * y[op->index[p]];
        y[i] = s / op->value[op->middle[i]];
    }
}

/* Whether all numbers may go on into products */
FOR_THIS_PROCESSOR
static int all_moderate(const double *x, Py_ssize_t n)
{
    int fine = 1;
    for (Py_ssize_t i = 0; i < n; i++)
        fine &= fabs(x[i]) < LARGEST;
    return fine;
}

/* y = A x; 0 if a number leaves the range */
static int apply(const Operator *op, const double *x, double *y)
{
    if (op->kind == ROWS)
        for (Py_ssize_t i = 0; i < op->rows; i++) {
            double total = 0.0;
            for (int p = op->pointer[i]; p < op->pointer[i + 1]; p++)
                total += op->value[p] * x[op->index[p]];
            y[i] = total;
        }
    else if (op->kind == COLUMNS) {
        for (Py_ssize_t i = 0; i < op->rows; i++)
            y[i] = 0.0;
        for (Py_ssize_t j = 0; j < op->columns; j++)
            for (int p = op->pointer[j]; p < op->pointer[j + 1]; p++)
                y[op->index[p]] += op->value[p] * x[j];
    } else if (op->kind == CHOLESKY)
        solve_cholesky(op, x, y);
    else if (op->kind == LU)
        solve_lu(op, x, y);
    else if (op->kind == DIAGONAL)
        for (Py_ssize_t i = 0; i < op->rows; i++)
            y[i] = x[i] / op->diagonal[i];
    else
        for (Py_ssize_t i = 0; i < op->rows; i++)
            if (!dot_rounded_once(op->value + i * op->columns, x, op->columns, y + i))
                return 0;
    return all_moderate(y, op->rows);
}

/* How much work one product is */
static double work_of(const Operator *op)
{
    if (op->kind == FULL)
        return 2.0 * (double)op->rows * (double)op->columns;
    const Py_ssize_t slices = op->kind == COLUMNS ? op->columns : op->rows;
    return (double)op->rows + (op->kind <= LU ? 2.0 * op->pointer[slices] : 0.0);
}

/* -- Vectors ---------------------------------------------------------------------------------- */

/* to = share x + y; the last may be ``to`` */
FOR_THIS_PROCESSOR
static void add_scaled(double *to, double share, const double *x, const double *y, Py_ssize_t n)
{
    for (Py_ssize_t i = 0; i < n; i++)
        to[i] = share * x[i] + y[i];
}

/* (share, x, y): share x + y */
static PyObject *run_axpy(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double share;
    if (names != NULL || count != 3 || !load_number(args[0], &share))
        return NULL;
    const Py_ssize_t n = length_of(args[1]);
    if (n < 0 || length_of(args[2]) != n)
        return NULL;
    double *x = doubles(2 * n);
    if (x == NULL)
        return NULL;
    PyObject *result = NULL;
    if (load_vector(args[1], n, x, 0) && load_vector(args[2], n, x + n, 0)) {
        add_scaled(x, share, x, x + n, n);
        result = vector_to_list(x, n);
    }
    PyMem_Free(x);
    return result;
}

/* Add a number to a list of Python; 0 with an exception */
static int append(PyObject *list, double value)
{
    PyObject *number = PyFloat_FromDouble(value);
    const int fine = number != NULL && PyList_Append(list, number) == 0;
    Py_XDECREF(number);
    return fine;
}

/* Two operators for a loop: ((parts, parts), (operator, preconditioner)). ``*by`` is NULL if there
 * is no preconditioner. 0 if Python has to run the loop */
static int load_pair(PyObject *parts, PyObject *operators, Operator *a, Operator *b,
                     Operator **by)
{
    a->value = b->value = NULL;
    if (length_of(parts) != 2 || length_of(operators) != 2)
        return 0;
    PyObject *const *items = items_of(parts);
    const int alone = items_of(operators)[1] == Py_None;
    if (items[0] == Py_None || (!alone && items[1] == Py_None))
        return 0;
    *by = alone ? NULL : b;
    return load_operator(items[0], a) && (alone || load_operator(items[1], b)) &&
           a->rows == a->columns && (alone || b->rows == a->rows);
}

/* -- Conjugate gradients ------------------------------------------------------------------------ */

/* ((x, r, p), gamma, target, limit, parts, operators): _conjugate_steps */
static PyObject *run_conjugate(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Operator a, b, *by;
    double gamma, target, value = 0.0, work = 0.0;
    Py_ssize_t limit;
    if (names != NULL || count != 6 || length_of(args[0]) != 3 ||
        !load_number(args[1], &gamma) || !load_number(args[2], &target) ||
        !load_count(args[3], &limit))
        return NULL;
    PyObject *const *vectors = items_of(args[0]);
    int fine = load_pair(args[4], args[5], &a, &b, &by);
    const Py_ssize_t n = fine ? a.rows : 0;
    double *x = fine ? doubles(5 * n) : NULL, *r = x + n, *p = r + n, *q = p + n, *z = q + n;
    PyObject *norms = x == NULL ? NULL : PyList_New(0), *result = NULL;
    const char *stop = "limit";
    int begun = vectors[2] != Py_None;
    fine = norms != NULL && load_vector(vectors[0], n, x, 1) && load_vector(vectors[1], n, r, 1) &&
           (!begun || load_vector(vectors[2], n, p, 1));
    double size = fine && by == NULL ? python_length(r, n) : 0.0;
    fine = fine && size >= 0.0;
    for (Py_ssize_t k = 0; fine && k < limit; k++) {
        const double *way = by == NULL ? r : z;
        double fresh = size * size, curvature;
        fine = go_on(&work, work_of(&a) + (by == NULL ? 0.0 : work_of(by)) + 12.0 * (double)n);
        if (by != NULL) {
            fine = fine && apply(by, r, z) && dot_rounded_once(r, z, n, &fresh);
            if (fine && !(fresh > 0.0)) {
                stop = "preconditioner";
                value = fresh;
                break;
            }
        }
        if (!fine || (begun && gamma == 0.0)) {
            fine = 0;
            break;
        }
        if (begun)
            add_scaled(p, fresh / gamma, p, way, n);
        else
            memcpy(p, way, sizeof(double) * (size_t)n);
        begun = 1;
        gamma = fresh;
        fine = all_moderate(p, n) && apply(&a, p, q) && dot_rounded_once(p, q, n, &curvature);
        if (!fine)
            break;
        if (curvature <= 0.0) {
            stop = "curvature";
            value = curvature;
            break;
        }
        const double share = gamma / curvature;
        add_scaled(x, share, p, x, n);
        add_scaled(r, -share, q, r, n);
        size = all_moderate(x, n) && all_moderate(r, n) ? python_length(r, n) : -1.0;
        fine = size >= 0.0 && append(norms, size);
        if (fine && size <= target) {
            stop = "target";
            break;
        }
    }
    if (fine) {
        const int ended = stop[0] == 'c' || stop[0] == 'p';
        PyObject *last = ended ? PyFloat_FromDouble(value) : Py_NewRef(Py_None);
        PyObject *one = vector_to_list(x, n), *two = vector_to_list(r, n);
        PyObject *three = vector_to_list(p, begun ? n : 0);
        if (last != NULL && one != NULL && two != NULL && three != NULL)
            result = Py_BuildValue("(OOOdOsO)", one, two, three, gamma, norms, stop, last);
        Py_XDECREF(last);
        Py_XDECREF(one);
        Py_XDECREF(two);
        Py_XDECREF(three);
    }
    Py_XDECREF(norms);
    PyMem_Free(x);
    PyMem_Free(a.value);
    PyMem_Free(b.value);
    return result;
}

/* -- Steps of Arnoldi ----------------------------------------------------------------------------- */

/* Relative sizes that count as nothing: of a new vector, and of a pivot */
#define NO_VECTOR (16.0 * 0x1p-52)
#define NO_PIVOT (8.0 * 0x1p-52)

typedef struct {
    Py_ssize_t n, wide, length;
    double *basis, *stored;                        /* rows of the vectors */
    double *w, *update, *h, *cosine, *sine, *g, *y; /* the last ones have length + 2 places */
    double *columns;                               /* the triangle, column after column */
    double *left, *right;
    int steps, applied;
    const char *flag;
} Cycle;

/* w <- w - (w'v) v; the product is added to ``*entry`` */
static int without(Cycle *c, const double *v, double *entry, int again)
{
    double share;
    if (!dot_rounded_once(c->w, v, c->n, &share))
        return 0;
    *entry = again ? *entry + share : share;
    add_scaled(c->w, -share, v, c->w, c->n);
    return all_moderate(c->w, c->n);
}

/* The steps; 0 if Python has to do them */
static int arnoldi(Cycle *c, const Operator *a, const Operator *by, int flexible, int twice,
                   double target, PyObject *estimates)
{
    const Py_ssize_t n = c->n, room = c->length + 2;
    double *h = c->h, work = 0.0;
    c->flag = "estimate";
    for (int j = 0; j < c->length; j++) {
        const double *v = c->basis + j * c->wide, *z = v;
        const double vectors = 6.0 * (double)n * (double)(j + 3) * (twice ? 2.0 : 1.0);
        if (!go_on(&work, work_of(a) + (by == NULL ? 0.0 : work_of(by)) + vectors))
            return 0;
        if (by != NULL) {
            double *into = flexible ? c->stored + j * c->wide : c->update;
            if (!apply(by, v, into))
                return 0;
            z = into;
        }
        if (!apply(a, z, c->w))
            return 0;
        c->applied++;
        const double scale = python_length(c->w, n);
        if (scale < 0.0)
            return 0;
        for (int again = 0; again <= twice; again++)
            for (int i = 0; i <= j; i++)
                if (!without(c, c->basis + i * c->wide, h + i, again))
                    return 0;
        const double next = python_length(c->w, n);
        h[j + 1] = next;
        const double whole = next < 0.0 || !all_moderate(h, j + 2) ? -1.0 : python_length(h, j + 2);
        if (whole < 0.0)
            return 0;
        for (int i = 0; i < j; i++) {
            const double upper = h[i], lower = h[i + 1];
            h[i] = c->cosine[i] * upper + c->sine[i] * lower;
            h[i + 1] = -c->sine[i] * upper + c->cosine[i] * lower;
        }
        const double pair[2] = {h[j], h[j + 1]}, radius = python_length(pair, 2);
        if (radius < 0.0)
            return 0;
        if (radius <= NO_PIVOT * whole) {
            c->flag = "singular";
            return 1;
        }
        const double cosine = c->cosine[j] = h[j] / radius, sine = c->sine[j] = h[j + 1] / radius;
        memcpy(c->columns + j * room, h, sizeof(double) * (size_t)j);
        c->columns[j * room + j] = radius;
        c->g[j + 1] = -sine * c->g[j];
        c->g[j] = cosine * c->g[j];
        c->steps = j + 1;
        const double estimate = fabs(c->g[j + 1]);
        if (!append(estimates, estimate))
            return 0;
        if (next <= NO_VECTOR * scale) {
            c->flag = "breakdown";
            return 1;
        }
        if (estimate <= target)
            return 1;
        for (Py_ssize_t i = 0; j + 1 < c->length && i < n; i++)
            c->basis[(j + 1) * c->wide + i] = c->w[i] / next;
    }
    return 1;
}

/* The shares of the vectors in the correction, and the correction; 0 if Python has to do it */
static int corrected(Cycle *c, const Operator *by, int flexible)
{
    const Py_ssize_t room = c->length + 2;
    for (int i = c->steps - 1; i >= 0; i--) {
        double tail;
        int many = 0;
        for (int k = i + 1; k < c->steps; k++, many++) {
            c->left[many] = c->columns[k * room + i];
            c->right[many] = c->y[k];
        }
        if (!dot_rounded_once(c->left, c->right, many, &tail))
            return 0;
        c->y[i] = (c->g[i] - tail) / c->columns[i * room + i];
    }
    const double *vectors = by != NULL && flexible ? c->stored : c->basis;
    double *sums = by != NULL && !flexible ? c->w : c->update;
    if (!all_moderate(c->y, c->steps) ||
        !sums_of_columns(vectors, c->wide, c->steps, 0, c->n, c->y, sums))
        return 0;
    return by == NULL || flexible ? all_moderate(sums, c->n)
                                  : all_moderate(sums, c->n) && apply(by, sums, c->update);
}

/* (residual, beta, target, flexible, reorthogonalize, length, parts, operators): _arnoldi_steps */
static PyObject *run_arnoldi(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Operator a, b, *by;
    double beta, target;
    Cycle c = {.steps = 0};
    if (names != NULL || count != 8 || !load_number(args[1], &beta) ||
        !load_number(args[2], &target) || !PyBool_Check(args[3]) || !PyBool_Check(args[4]) ||
        !load_count(args[5], &c.length) || !(beta > 0.0))
        return NULL;
    const int flexible = args[3] == Py_True;
    int fine = load_pair(args[6], args[7], &a, &b, &by);
    c.n = fine ? a.rows : 0;
    c.wide = (c.n + LANES - 1) / LANES * LANES;
    const Py_ssize_t room = c.length + 2, kept = by != NULL && flexible ? c.length : 0;
    fine = fine && c.length > 0 && c.length <= c.n &&
           (double)(c.length + kept) * (double)c.wide + (double)room * (double)room <
               MOST_IN_BASIS;
    double *block =
        fine ? doubles((c.length + kept + 2) * c.wide + room * room + 7 * room) : NULL;
    PyObject *estimates = block == NULL ? NULL : PyList_New(0), *result = NULL;
    if (estimates != NULL && load_vector(args[0], c.n, block, 1)) {
        c.basis = block;
        c.stored = c.basis + c.length * c.wide;
        c.w = c.stored + kept * c.wide;
        c.update = c.w + c.wide;
        c.columns = c.update + c.wide;
        c.h = c.columns + room * room;
        c.cosine = c.h + room;
        c.sine = c.cosine + room;
        c.g = c.sine + room;
        c.y = c.g + room;
        c.left = c.y + room;
        c.right = c.left + room;
        /* The places behind the vectors take part in sums of eight columns at a time. */
        for (Py_ssize_t k = 0; k < c.length + kept + 2; k++)
            for (Py_ssize_t i = c.n; i < c.wide; i++)
                block[k * c.wide + i] = 0.0;
        for (Py_ssize_t i = 0; i < c.n; i++)
            c.basis[i] = c.basis[i] / beta;
        c.g[0] = beta;
        fine = all_moderate(c.basis, c.n) && moderate(beta) &&
               arnoldi(&c, &a, by, flexible, args[4] == Py_True, target, estimates);
        if (fine && c.steps == 0)
            memset(c.update, 0, sizeof(double) * (size_t)c.n);
        else
            fine = fine && corrected(&c, by, flexible);
        PyObject *update = fine ? vector_to_list(c.update, c.n) : NULL;
        if (update != NULL)
            result = Py_BuildValue("(OisOi)", update, c.steps, c.flag, estimates, c.applied);
        Py_XDECREF(update);
    }
    Py_XDECREF(estimates);
    PyMem_Free(block);
    PyMem_Free(a.value);
    PyMem_Free(b.value);
    return result;
}

/* -- Incomplete factors ------------------------------------------------------------------------------ */

/* (pointers, places, values, diagonal, b): the solution with the factors of one kind */
static PyObject *sweeps(PyObject *const *args, Py_ssize_t count, PyObject *names, enum kind kind)
{
    if (names != NULL || count != 5)
        return NULL;
    const Py_ssize_t n = count_of(args[4]);
    if (n < 0 || n > MOST_TERMS)
        return NULL;
    Operator op = {.kind = kind, .rows = n, .columns = n, .value = NULL};
    double *x = doubles(2 * n);
    PyObject *result = NULL;
    if (x != NULL && load_arrays(&op, args[0], args[1], args[2], args[3]) &&
        load_vector(args[4], n, x, 1) && apply(&op, x, x + n))
        result = vector_to_list(x + n, n);
    PyMem_Free(x);
    PyMem_Free(op.value);
    return result;
}

static PyObject *run_lu_sweeps(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return sweeps(args, count, names, LU);
}

static PyObject *run_cholesky_sweeps(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return sweeps(args, count, names, CHOLESKY);
}

/* The arrays of a matrix with its pattern, and a place for every column */
typedef struct {
    Py_ssize_t n, entries;
    double *value, *diagonal, *known;
    int *pointer, *index, *middle, *place;
} Pattern;

static int load_pattern(Pattern *m, PyObject *pointer, PyObject *index, PyObject *value)
{
    int *room;
    m->entries = count_of(value);
    if (m->n < 0 || m->entries < 0)
        return 0;
    m->value = space(m->entries + 2 * m->n, 3 * m->n + 1 + m->entries, &room);
    if (m->value == NULL)
        return 0;
    m->diagonal = m->value + m->entries;
    m->known = m->diagonal + m->n;
    m->pointer = room;
    m->middle = m->pointer + m->n + 1;
    m->place = m->middle + m->n;
    m->index = m->place + m->n;
    for (Py_ssize_t i = 0; i < m->n; i++)
        m->place[i] = -1;
    return load_pointers(pointer, m->n, m->entries, m->pointer) &&
           load_places(index, m->entries, 0, m->n, m->index) &&
           load_vector(value, m->entries, m->value, 1);
}

/* (pointers, places, values, places of the diagonal, tolerance): _ilu0_values */
static PyObject *run_ilu0(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double tolerance, work = 0.0;
    if (names != NULL || count != 5 || !load_number(args[4], &tolerance))
        return NULL;
    Pattern m = {.n = count_of(args[3]), .value = NULL};
    long long products = 0, divisions = 0, looks = 0;
    int fine = load_pattern(&m, args[0], args[1], args[2]) &&
               load_places(args[3], m.n, 0, m.entries, m.middle);
    for (int i = 0; fine && i < m.n; i++) {
        const int first = m.pointer[i], middle = m.middle[i], end = m.pointer[i + 1];
        const long long before = looks;
        double scale = 0.0;
        fine = middle >= first && middle < end && m.index[middle] == i;
        for (int p = first; fine && p < end; p++) {
            scale = fabs(m.value[p]) > scale ? fabs(m.value[p]) : scale;
            m.place[m.index[p]] = p;
        }
        for (int p = first; fine && p < middle; p++) {
            const int k = m.index[p];
            fine = k < i;
            if (!fine)
                break;
            const double factor = m.value[p] / m.value[m.middle[k]];
            m.value[p] = factor;
            divisions++;
            looks += m.pointer[k + 1] - m.middle[k] - 1;
            for (int q = m.middle[k] + 1; q < m.pointer[k + 1]; q++) {
                const int to = m.place[m.index[q]];
                if (to >= 0) {
                    m.value[to] -= factor * m.value[q];
                    products++;
                }
            }
        }
        /* A small pivot is an error of the function. */
        fine = fine && fabs(m.value[middle]) > tolerance * scale;
        for (int p = first; fine && p < end; p++) {
            fine = moderate(m.value[p]);
            m.place[m.index[p]] = -1;
        }
        fine = fine && go_on(&work, 2.0 * (double)(looks - before) + (double)(end - first));
    }
    PyObject *values = fine ? vector_to_tuple(m.value, m.entries) : NULL;
    PyMem_Free(m.value);
    return values == NULL ? NULL
                          : Py_BuildValue("(NLLL)", values, products, divisions, looks);
}

/* (pointers, places, values, diagonal, alpha, floor): _ic0_values */
static PyObject *run_ic0(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    double alpha, least, work = 0.0, bad = 0.0;
    if (names != NULL || count != 6 || !load_number(args[4], &alpha) ||
        !load_number(args[5], &least))
        return NULL;
    Pattern m = {.n = count_of(args[3]), .value = NULL};
    long long products = 0, divisions = 0, looks = 0;
    int fine = load_pattern(&m, args[0], args[1], args[2]) &&
               load_vector(args[3], m.n, m.diagonal, 1);
    int row = 0, failed = 0;
    for (; fine && row < m.n; row++) {
        const int first = m.pointer[row], end = m.pointer[row + 1];
        const long long before = looks;
        for (int p = first; fine && p < end; p++) {
            const int j = m.index[p];
            fine = j < row;
            if (!fine)
                break;
            double s = m.value[p];
            looks += m.pointer[j + 1] - m.pointer[j];
            for (int q = m.pointer[j]; q < m.pointer[j + 1]; q++)
                if (m.place[m.index[q]] == row) {
                    s -= m.known[m.index[q]] * m.value[q];
                    products++;
                }
            s = s / m.diagonal[j];
            divisions++;
            fine = moderate(s);
            m.value[p] = m.known[j] = s;
            m.place[j] = row;
        }
        if (!fine)
            break;
        const double shifted_entry = m.diagonal[row] * (1.0 + alpha);
        double pivot = shifted_entry;
        for (int p = first; p < end; p++)
            pivot -= m.value[p] * m.value[p];
        products += end - first;
        fine = moderate(pivot) && moderate(shifted_entry);
        if (fine && !(pivot > least * shifted_entry)) {
            failed = 1;
            bad = pivot;
            break;
        }
        fine = fine && pivot >= 0.0 &&
               go_on(&work, 2.0 * (double)(looks - before) + (double)(end - first));
        m.diagonal[row] = fine ? sqrt(pivot) : 0.0;
        fine = fine && m.diagonal[row] != 0.0;
    }
    PyObject *result = NULL;
    if (fine) {
        PyObject *reason = failed ? Py_BuildValue("(id)", row, bad) : Py_NewRef(Py_None);
        PyObject *values = vector_to_tuple(m.value, failed ? 0 : m.entries);
        PyObject *heads = vector_to_tuple(m.diagonal, failed ? 0 : m.n);
        if (reason != NULL && values != NULL && heads != NULL)
            result = Py_BuildValue("(OOO(LLiL))", reason, values, heads, products, divisions, row,
                                   looks);
        Py_XDECREF(reason);
        Py_XDECREF(values);
        Py_XDECREF(heads);
    }
    PyMem_Free(m.value);
    return result;
}

const KernelEntry krylov_kernels[] = {
    {"axpy", run_axpy},
    {"conjugate_steps", run_conjugate, 4},
    {"arnoldi_steps", run_arnoldi, 4},
    {"lu_sweeps", run_lu_sweeps},
    {"cholesky_sweeps", run_cholesky_sweeps},
    {"ilu0_values", run_ilu0},
    {"ic0_values", run_ic0},
    {NULL},
};
