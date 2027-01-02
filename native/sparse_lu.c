/* The loops of uncertis.numerics.linalg.sparse_lu: matching of columns and rows, patterns for the
 * orderings, the factors column by column, and the solution with them.
 *
 * All sums are formed one term after the other, as the Python functions do. Where a number is not
 * finite the kernels step aside. */
#include "sparse.h"

/* -- Structure ------------------------------------------------------------------------------ */

/* (rows, pointers, places, order): the size of a largest matching, and the first position
 * of ``order`` whose column finds no row */
static PyObject *run_matching(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Py_ssize_t rows;
    if (names != NULL || count != 4 || !load_count(args[0], &rows) || rows > MOST_ENTRIES)
        return NULL;
    const Py_ssize_t columns = count_of(args[1]) - 1, entries = count_of(args[2]);
    const Py_ssize_t turns = count_of(args[3]);
    if (columns < 0 || entries < 0 || turns < 0)
        return NULL;
    int *pointer;
    double *room = space(0, columns + 1 + entries + turns + 5 * rows + 4, &pointer), work = 0.0;
    if (room == NULL)
        return NULL;
    int *index = pointer + columns + 1, *order = index + entries, *owner = order + turns;
    /* A path of the search: its columns, the next place in each, and the rows between them. It
     * visits every row once at most, so it has one column more than there are rows. */
    int *visited = owner + rows, *path = visited + rows, *node = path + rows + 1;
    int *next = node + rows + 1, failed = -1;
    long long matched = 0;
    int fine = load_pointers(args[1], columns, entries, pointer) &&
               load_places(args[2], entries, 0, rows, index) &&
               load_places(args[3], turns, 0, columns, order);
    for (Py_ssize_t i = 0; fine && i < rows; i++)
        owner[i] = visited[i] = -1;
    for (int turn = 0; fine && turn < turns; turn++) {
        const int first = order[turn];
        int free = -1, depth = 1, steps = 1, done = 0;
        for (int p = pointer[first]; free < 0 && p < pointer[first + 1]; p++)
            free = owner[index[p]] < 0 ? index[p] : -1;
        if (free >= 0) {
            owner[free] = first;
            matched++;
            continue;
        }
        node[0] = first;
        next[0] = pointer[first];
        while (depth > 0 && !done) {
            const int top = depth - 1, end = pointer[node[top] + 1];
            int p = next[top];
            while (p < end && visited[index[p]] == turn)
                p++;
            steps += p - next[top] + 1;
            next[top] = p + 1;
            if (p == end) {
                depth--;
                continue;
            }
            const int row = path[top] = index[p];
            visited[row] = turn;
            if (owner[row] < 0) {
                for (int k = 0; k <= top; k++)
                    owner[path[k]] = node[k];
                matched++;
                done = 1;
            } else {
                node[depth] = owner[row];
                next[depth++] = pointer[owner[row]];
            }
        }
        if (!done && failed < 0)
            failed = turn;
        fine = go_on(&work, 4.0 * steps);
    }
    PyMem_Free(room);
    return fine ? Py_BuildValue("(Li)", matched, failed) : NULL;
}

static int by_place(const void *a, const void *b)
{
    const int left = *(const int *)a, right = *(const int *)b;
    return (left > right) - (left < right);
}

/* Integers that grow in number */
typedef struct {
    int *at;
    Py_ssize_t size, room;
} Places;

static int more_places(Places *list, Py_ssize_t extra)
{
    if (list->size + extra <= list->room)
        return 1;
    const Py_ssize_t room = 2 * (list->size + extra) + 64;
    int *at = room > MOST_ENTRIES ? NULL : PyMem_Realloc(list->at, sizeof(int) * (size_t)room);
    if (at == NULL)
        return 0;
    list->at = at;
    list->room = room;
    return 1;
}

/* The other compressed form of a pattern: starts[i] ... of the slices that contain i */
static void turned_pattern(const int *pointer, const int *index, Py_ssize_t slices,
                           Py_ssize_t size, int *starts, int *members)
{
    for (Py_ssize_t i = 0; i <= size; i++)
        starts[i] = 0;
    for (int p = 0; p < pointer[slices]; p++)
        starts[index[p] + 1]++;
    for (Py_ssize_t i = 0; i < size; i++)
        starts[i + 1] += starts[i];
    for (Py_ssize_t k = 0; k < slices; k++)
        for (int p = pointer[k]; p < pointer[k + 1]; p++)
            members[starts[index[p]]++] = (int)k;
    for (Py_ssize_t i = size; i > 0; i--)
        starts[i] = starts[i - 1];
    starts[0] = 0;
}

/* Append some places to a list if they are not marked with ``turn``; the new end of the list */
static inline int joined(int *list, int many, const int *from, int size, int *mark, int turn)
{
    for (int k = 0; k < size; k++)
        if (mark[from[k]] != turn) {
            mark[from[k]] = turn;
            list[many++] = from[k];
        }
    return many;
}

/* (pointers, places, across): the pattern of A + A' or of A'A with the diagonal */
static PyObject *run_ordering_pattern(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 3 || !PyBool_Check(args[2]))
        return NULL;
    const int across = args[2] == Py_True;
    const Py_ssize_t size = count_of(args[0]) - 1, entries = count_of(args[1]);
    if (size < 0 || entries < 0)
        return NULL;
    int *pointer;
    double *room = space(0, 4 * size + 3 + 2 * entries, &pointer), work = 0.0;
    if (room == NULL)
        return NULL;
    int *index = pointer + size + 1, *starts = index + entries, *members = starts + size + 1;
    int *mark = members + entries, *ends = mark + size;
    Places list = {NULL, 0, 0};
    int fine = load_pointers(args[0], size, entries, pointer) &&
               load_places(args[1], entries, 0, size, index);
    if (fine)
        turned_pattern(pointer, index, size, size, starts, members);
    for (Py_ssize_t i = 0; fine && i < size; i++)
        mark[i] = -1;
    ends[0] = 0;
    for (int j = 0; fine && j < size; j++) {
        fine = more_places(&list, size);
        if (!fine)
            break;
        int *at = list.at + list.size, many = joined(at, 0, &j, 1, mark, j);
        double steps = 1.0;
        for (int p = pointer[j]; across && p < pointer[j + 1]; p++) {
            const int row = index[p], first = starts[row], length = starts[row + 1] - first;
            many = joined(at, many, members + first, length, mark, j);
            steps += length;
        }
        if (!across) {
            many = joined(at, many, index + pointer[j], pointer[j + 1] - pointer[j], mark, j);
            many = joined(at, many, members + starts[j], starts[j + 1] - starts[j], mark, j);
        }
        qsort(at, (size_t)many, sizeof(int), by_place);
        list.size += many;
        ends[j + 1] = (int)list.size;
        fine = go_on(&work, steps + 8.0 * many);
    }
    PyObject *pointers = fine ? places_to_tuple(ends, size + 1) : NULL;
    PyObject *places = pointers == NULL ? NULL : places_to_tuple(list.at, list.size);
    PyObject *result = places == NULL ? NULL : PyTuple_Pack(2, pointers, places);
    Py_XDECREF(pointers);
    Py_XDECREF(places);
    PyMem_Free(list.at);
    PyMem_Free(room);
    return result;
}

/* -- The factors ------------------------------------------------------------------------------ */

/* Compressed columns that grow */
typedef struct {
    int *pointer, *index;
    double *value;
    Py_ssize_t size, room;
} Columns;

static int more_entries(Columns *into, Py_ssize_t extra)
{
    if (into->size + extra <= into->room)
        return 1;
    const Py_ssize_t room = 2 * (into->size + extra) + 64;
    if (room > MOST_ENTRIES)
        return 0;
    int *index = PyMem_Realloc(into->index, sizeof(int) * (size_t)room);
    if (index == NULL)
        return 0;
    into->index = index;
    double *value = PyMem_Realloc(into->value, sizeof(double) * (size_t)room);
    if (value == NULL)
        return 0;
    into->value = value;
    into->room = room;
    return 1;
}

typedef struct {
    Py_ssize_t size;
    const int *pointer, *index, *order; /* the matrix by columns, and the order of these */
    const double *value;
    double threshold, tolerance;
    int *place, *pivot, *mark, *reach, *stack, *next; /* for every row or position */
    double *work, *diagonal, *largest;
    Columns lower, upper;
    /* results */
    int failed;
    double candidate, growth, most, ratio;
    long long operations, on_diagonal;
} Elimination;

/* Append the rows that are reached from ``start`` to ``e->reach`` in postorder. */
static int reach_from(Elimination *e, int start, int stamp, int found)
{
    int depth = 1;
    e->mark[start] = stamp;
    if (e->place[start] < 0) {
        e->reach[found++] = start;
        return found;
    }
    e->stack[0] = start;
    e->next[0] = e->lower.pointer[e->place[start]];
    while (depth > 0) {
        const int node = e->stack[depth - 1], end = e->lower.pointer[e->place[node] + 1];
        int p = e->next[depth - 1], deeper = 0;
        while (!deeper && p < end) {
            const int child = e->lower.index[p++];
            if (e->mark[child] == stamp)
                continue;
            e->mark[child] = stamp;
            if (e->place[child] < 0)
                e->reach[found++] = child;
            else {
                e->next[depth - 1] = p;
                e->stack[depth] = child;
                e->next[depth++] = e->lower.pointer[e->place[child]];
                deeper = 1;
            }
        }
        if (!deeper) {
            depth--;
            e->reach[found++] = node;
        }
    }
    return found;
}

static inline double larger(double a, double b)
{
    return b > a ? b : a;
}

/* One column after the other. 0 if Python has to do it, or if the user wants to stop */
static int eliminate(Elimination *e)
{
    double done = 0.0;
    long long counted = 0;
    const Py_ssize_t n = e->size;
    for (int j = 0; j < n; j++) {
        const int k = e->order[j];
        double column = 0.0, candidate = 0.0;
        int found = 0;
        if (!go_on(&done, (double)(e->operations - counted) + 20.0) ||
            !more_entries(&e->lower, n) || !more_entries(&e->upper, n))
            return 0;
        counted = e->operations;
        for (int p = e->pointer[k]; p < e->pointer[k + 1]; p++) {
            const int row = e->index[p];
            const double size = fabs(e->value[p]);
            e->work[row] = e->value[p];
            column = larger(column, size);
            if (e->place[row] < 0)
                candidate = larger(candidate, size);
            if (e->mark[row] != j)
                found = reach_from(e, row, j, found);
        }
        for (int m = found - 1; m >= 0; m--) {
            const int c = e->place[e->reach[m]];
            if (c < 0)
                continue;
            const double x = e->work[e->reach[m]];
            const int first = e->lower.pointer[c], end = e->lower.pointer[c + 1];
            for (int p = first; p < end; p++)
                e->work[e->lower.index[p]] -= e->lower.value[p] * x;
            e->operations += 2 * (long long)(end - first);
        }
        double best = -1.0, of_rows = 0.0;
        int chosen = -1;
        for (int m = 0; m < found; m++) {
            const int row = e->reach[m];
            const double size = fabs(e->work[row]);
            if (!isfinite(size))
                return 0;
            e->growth = larger(e->growth, size);
            if (e->place[row] >= 0)
                continue;
            of_rows = larger(of_rows, e->largest[row]);
            if (size > best || (size == best && row < chosen)) {
                best = size;
                chosen = row;
            }
        }
        const double scale = candidate != 0.0 ? candidate : of_rows != 0.0 ? of_rows : column;
        if (chosen < 0 || best <= e->tolerance * scale || best == 0.0) {
            e->failed = j;
            e->candidate = larger(best, 0.0);
            return 1;
        }
        if (e->place[k] < 0 && e->mark[k] == j && e->work[k] != 0.0 &&
            fabs(e->work[k]) >= e->threshold * best)
            chosen = k;
        e->on_diagonal += chosen == k;
        const double pivot = e->work[chosen], ratio = fabs(pivot) / scale;
        e->ratio = ratio < e->ratio ? ratio : e->ratio;
        for (int m = 0; m < found; m++) {
            const int row = e->reach[m], c = e->place[row];
            const double value = e->work[row];
            e->work[row] = 0.0;
            if (c >= 0) {
                if (value != 0.0) {
                    e->upper.index[e->upper.size] = c;
                    e->upper.value[e->upper.size++] = value;
                }
            } else if (row != chosen) {
                const double entry = value / pivot;
                e->operations++;
                if (entry != 0.0) {
                    e->lower.index[e->lower.size] = row;
                    e->lower.value[e->lower.size++] = entry;
                    e->most = larger(e->most, fabs(entry));
                }
            }
        }
        e->place[chosen] = j;
        e->pivot[j] = chosen;
        e->diagonal[j] = pivot;
        e->lower.pointer[j + 1] = (int)e->lower.size;
        e->upper.pointer[j + 1] = (int)e->upper.size;
    }
    return 1;
}

static PyObject *columns_to_tuple(const Columns *from, Py_ssize_t size)
{
    PyObject *pointer = places_to_tuple(from->pointer, size + 1);
    PyObject *index = pointer == NULL ? NULL : places_to_tuple(from->index, from->size);
    PyObject *value = index == NULL ? NULL : vector_to_tuple(from->value, from->size);
    PyObject *made = value == NULL ? NULL : PyTuple_Pack(3, pointer, index, value);
    Py_XDECREF(pointer);
    Py_XDECREF(index);
    Py_XDECREF(value);
    return made;
}

/* What _lu_columns returns, for factors or for a refusal */
static PyObject *elimination_to_tuple(const Elimination *e)
{
    const int done = e->failed < 0;
    const Py_ssize_t n = done ? e->size : 0, made = done ? e->size : e->failed;
    PyObject *parts[6] = {NULL};
    parts[0] = done ? Py_NewRef(Py_None) : Py_BuildValue("(sid)", "numerical", e->failed,
                                                         e->candidate);
    parts[1] = Py_BuildValue("(LdddLL)", e->operations, e->growth, e->most, e->ratio,
                             e->on_diagonal, (long long)made - e->on_diagonal);
    parts[2] = places_to_tuple(e->pivot, n);
    if (done) {
        parts[3] = columns_to_tuple(&e->lower, n);
        parts[4] = columns_to_tuple(&e->upper, n);
    } else {
        parts[3] = Py_BuildValue("(()()())");
        parts[4] = Py_BuildValue("(()()())");
    }
    parts[5] = vector_to_tuple(e->diagonal, n);
    int fine = 1;
    for (int k = 0; k < 6; k++)
        fine = fine && parts[k] != NULL;
    PyObject *result = fine ? PyTuple_Pack(6, parts[0], parts[1], parts[2], parts[3], parts[4],
                                           parts[5])
                            : NULL;
    for (int k = 0; k < 6; k++)
        Py_XDECREF(parts[k]);
    return result;
}

/* (pointers, places, values, order, threshold, tolerance): the factors of a square matrix */
static PyObject *run_lu_columns(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Elimination e = {.failed = -1, .ratio = INFINITY};
    if (names != NULL || count != 6 || !load_number(args[4], &e.threshold) ||
        !load_number(args[5], &e.tolerance))
        return NULL;
    const Py_ssize_t n = count_of(args[3]), entries = count_of(args[2]);
    if (n < 0 || entries < 0)
        return NULL;
    int *room;
    double *numbers = space(entries + 3 * n, 11 * n + 4 + entries, &room);
    if (numbers == NULL)
        return NULL;
    int *pointer = room, *index = pointer + n + 1, *order = index + entries;
    e.size = n;
    e.pointer = pointer;
    e.index = index;
    e.order = order;
    e.value = numbers;
    e.work = numbers + entries;
    e.diagonal = e.work + n;
    e.largest = e.diagonal + n;
    e.place = order + n;
    e.pivot = e.place + n;
    e.mark = e.pivot + n;
    e.reach = e.mark + n;
    e.stack = e.reach + n;
    e.next = e.stack + n;
    e.lower.pointer = e.next + n;
    e.upper.pointer = e.lower.pointer + n + 1;
    PyObject *result = NULL;
    int fine = load_pointers(args[0], n, entries, pointer) &&
               load_places(args[1], entries, 0, n, index) &&
               load_vector(args[2], entries, numbers, 0) && load_places(args[3], n, 0, n, order);
    if (fine) {
        for (Py_ssize_t i = 0; i < n; i++) {
            e.work[i] = e.largest[i] = 0.0;
            e.place[i] = e.mark[i] = -1;
        }
        e.lower.pointer[0] = e.upper.pointer[0] = 0;
        for (Py_ssize_t p = 0; p < entries; p++)
            e.largest[index[p]] = larger(e.largest[index[p]], fabs(numbers[p]));
        /* A column that comes twice would have no row left to choose. */
        for (Py_ssize_t j = 0; fine && j < n; j++) {
            fine = e.place[order[j]] < 0;
            e.place[order[j]] = 0;
        }
        for (Py_ssize_t j = 0; j < n; j++)
            e.place[j] = -1;
    }
    if (fine && eliminate(&e)) {
        for (Py_ssize_t p = 0; e.failed < 0 && p < e.lower.size; p++)
            e.lower.index[p] = e.place[e.lower.index[p]];
        result = elimination_to_tuple(&e);
    }
    PyMem_Free(e.lower.index);
    PyMem_Free(e.lower.value);
    PyMem_Free(e.upper.index);
    PyMem_Free(e.upper.value);
    PyMem_Free(numbers);
    return result;
}

/* -- The solution ------------------------------------------------------------------------------ */

typedef struct {
    int *pointer, *index;
    double *value;
} Factor;

/* The three tuples of a factor; ``pointer`` and ``value`` say where they go. */
static int load_factor(PyObject *object, Py_ssize_t n, Factor *into)
{
    PyObject *const *parts = items_of(object);
    const Py_ssize_t entries = length_of(parts[1]);
    into->index = into->pointer + n + 1;
    return load_pointers(parts[0], n, entries, into->pointer) &&
           load_places(parts[1], entries, 0, n, into->index) &&
           load_vector(parts[2], entries, into->value, 0);
}

/* (L, U, diagonal, b, transposed): the solution of L U x = b, or of U' L' x = b */
static PyObject *run_factors_solved(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 5 || !PyBool_Check(args[4]) || length_of(args[0]) != 3 ||
        length_of(args[1]) != 3)
        return NULL;
    const Py_ssize_t n = count_of(args[3]);
    const Py_ssize_t below = count_of(items_of(args[0])[1]), above = count_of(items_of(args[1])[1]);
    if (n < 0 || below < 0 || above < 0)
        return NULL;
    int *room;
    double *numbers = space(below + above + 2 * n, 2 * n + 2 + below + above, &room);
    if (numbers == NULL)
        return NULL;
    Factor l = {room, NULL, numbers}, u = {room + n + 1 + below, NULL, numbers + below};
    double *diagonal = u.value + above, *z = diagonal + n;
    PyObject *result = NULL;
    int fine = load_factor(args[0], n, &l) && load_factor(args[1], n, &u) &&
               load_vector(args[2], n, diagonal, 0) && load_vector(args[3], n, z, 0);
    for (Py_ssize_t j = 0; fine && j < n; j++)
        fine = diagonal[j] != 0.0;
    if (fine && args[4] == Py_True) {
        for (Py_ssize_t j = 0; j < n; j++) {
            double s = z[j];
            for (int p = u.pointer[j]; p < u.pointer[j + 1]; p++)
                s -= u.value[p] * z[u.index[p]];
            z[j] = s / diagonal[j];
        }
        for (Py_ssize_t j = n - 1; j >= 0; j--) {
            double s = z[j];
            for (int p = l.pointer[j]; p < l.pointer[j + 1]; p++)
                s -= l.value[p] * z[l.index[p]];
            z[j] = s;
        }
    } else if (fine) {
        for (Py_ssize_t j = 0; j < n; j++) {
            const double s = z[j];
            for (int p = l.pointer[j]; p < l.pointer[j + 1]; p++)
                z[l.index[p]] -= l.value[p] * s;
        }
        for (Py_ssize_t j = n - 1; j >= 0; j--) {
            const double s = z[j] / diagonal[j];
            z[j] = s;
            for (int p = u.pointer[j]; p < u.pointer[j + 1]; p++)
                z[u.index[p]] -= u.value[p] * s;
        }
    }
    if (fine)
        result = vector_to_list(z, n);
    PyMem_Free(numbers);
    return result;
}

const KernelEntry sparse_lu_kernels[] = {
    {"matched_columns", run_matching},
    {"ordering_pattern", run_ordering_pattern},
    {"lu_columns", run_lu_columns},
    {"factors_solved", run_factors_solved},
    {NULL},
};
