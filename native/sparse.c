/* Sparse matrices: products, the change between rows and columns, and the factorizations of
 * uncertis.numerics.linalg.sparse_factorization.
 *
 * All sums are formed one term after the other, as the Python functions do. The places come
 * from Python objects, so every one of them is checked before it is used; if one does not
 * fit, the kernel steps aside. */
#include "exact.h"
#include "sparse.h"

#include <stdint.h>

/* -- Products and transposition ----------------------------------------------------------- */

/* (pointer, index, data, vector[, size]): one sum per slice, or the sums over the slices */
static PyObject *product(PyObject *const *args, Py_ssize_t count, PyObject *names, int across)
{
    if (names != NULL || count != (across ? 5 : 4))
        return NULL;
    const Py_ssize_t slices = count_of(args[0]) - 1, entries = count_of(args[2]);
    const Py_ssize_t given = count_of(args[3]);
    const Py_ssize_t size = across ? PyLong_CheckExact(args[4]) ? PyLong_AsSsize_t(args[4]) : -1
                                   : slices;
    if (slices < 0 || entries < 0 || given < 0 || size < 0 || size > MOST_ENTRIES) {
        PyErr_Clear();
        return NULL;
    }
    int *pointer;
    double *data = space(entries + given + size, slices + 1 + entries, &pointer);
    if (data == NULL)
        return NULL;
    double *vector = data + entries, *out = vector + given;
    int *index = pointer + slices + 1;
    PyObject *result = NULL;
    if (load_pointers(args[0], slices, entries, pointer) &&
        load_places(args[1], entries, 0, across ? size : given, index) &&
        load_vector(args[2], entries, data, 0) && load_vector(args[3], given, vector, 0) &&
        (!across || given >= slices)) {
        if (across) {
            for (Py_ssize_t k = 0; k < size; k++)
                out[k] = 0.0;
            for (Py_ssize_t k = 0; k < slices; k++)
                for (int p = pointer[k]; p < pointer[k + 1]; p++)
                    out[index[p]] += data[p] * vector[k];
        } else
            for (Py_ssize_t k = 0; k < slices; k++) {
                double total = 0.0;
                for (int p = pointer[k]; p < pointer[k + 1]; p++)
                    total += data[p] * vector[index[p]];
                out[k] = total;
            }
        result = vector_to_list(out, size);
    }
    PyMem_Free(data);
    return result;
}

static PyObject *run_gather(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return product(args, count, names, 0);
}

static PyObject *run_scatter(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return product(args, count, names, 1);
}

/* A tuple of the same objects in another order: made[to[k]] = items[k]. The items belong to a
 * tuple and not to a list, which could change while memory is taken. */
static PyObject *rearranged(PyObject *const *items, const int *to, Py_ssize_t from_size,
                            Py_ssize_t size)
{
    PyObject *made = PyTuple_New(size);
    if (made != NULL)
        for (Py_ssize_t k = 0; k < from_size; k++)
            if (to[k] >= 0)
                PyTuple_SET_ITEM(made, to[k], Py_NewRef(items[k]));
    return made;
}

/* (indptr, indices, data, major_size, minor_size): the arrays of the other format */
static PyObject *run_flip(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 5 || !PyLong_CheckExact(args[3]) ||
        !PyLong_CheckExact(args[4]))
        return NULL;
    const Py_ssize_t major = PyLong_AsSsize_t(args[3]), minor = PyLong_AsSsize_t(args[4]);
    const Py_ssize_t entries = count_of(args[1]);
    if (major < 0 || minor < 0 || minor > MOST_ENTRIES || entries < 0 ||
        count_of(args[0]) != major + 1 || !PyTuple_CheckExact(args[2]) ||
        length_of(args[2]) != entries) {
        PyErr_Clear();
        return NULL;
    }
    int *pointer, *index, *start, *from, *to;
    double *room = space(0, major + 1 + 3 * entries + minor + 1, &pointer);
    if (room == NULL)
        return NULL;
    index = pointer + major + 1;
    from = index + entries;
    to = from + entries;
    start = to + entries;
    PyObject *starts = NULL, *indices = NULL, *data = NULL, *result = NULL;
    if (load_pointers(args[0], major, entries, pointer) &&
        load_places(args[1], entries, 0, minor, index)) {
        memset(start, 0, sizeof(int) * (size_t)(minor + 1));
        for (Py_ssize_t p = 0; p < entries; p++)
            start[index[p] + 1]++;
        for (Py_ssize_t k = 0; k < minor; k++)
            start[k + 1] += start[k];
        starts = places_to_tuple(start, minor + 1);
        for (Py_ssize_t k = 0; k < major; k++)
            for (int p = pointer[k]; p < pointer[k + 1]; p++) {
                to[p] = start[index[p]]++;
                from[to[p]] = (int)k;
            }
        if (starts != NULL)
            indices = places_to_tuple(from, entries);
        if (indices != NULL)
            data = rearranged(items_of(args[2]), to, entries, entries);
        if (data != NULL)
            result = PyTuple_Pack(3, starts, indices, data);
    }
    Py_XDECREF(starts);
    Py_XDECREF(indices);
    Py_XDECREF(data);
    PyMem_Free(room);
    return result;
}

/* -- Orderings and patterns ---------------------------------------------------------------- */

/* The graph of a symmetric matrix: neighbours of k from start[k] to start[k + 1] - 1 */
typedef struct {
    Py_ssize_t size;
    int *start, *neighbour, *seen, *queue;
} Graph;

/* Search breadth first from ``root``. Return the number of levels, and the node with the least
 * degree (the first of several) in the last one. ``stamp`` marks what was seen. */
static int levels_from(const Graph *graph, int root, int stamp, int *candidate)
{
    int levels = 1, begin = 0, stop = 1, end = 1; /* the last level: from begin to stop - 1 */
    graph->queue[0] = root;
    graph->seen[root] = stamp;
    for (;;) {
        for (int at = begin; at < stop; at++) {
            const int node = graph->queue[at];
            for (int p = graph->start[node]; p < graph->start[node + 1]; p++) {
                const int other = graph->neighbour[p];
                if (graph->seen[other] != stamp) {
                    graph->seen[other] = stamp;
                    graph->queue[end++] = other;
                }
            }
        }
        if (end == stop)
            break;
        begin = stop;
        stop = end;
        levels++;
    }
    int least = INT_MAX;
    *candidate = INT_MAX;
    for (int at = begin; at < stop; at++) {
        const int node = graph->queue[at];
        const int degree = graph->start[node + 1] - graph->start[node];
        if (degree < least || (degree == least && node < *candidate)) {
            least = degree;
            *candidate = node;
        }
    }
    return levels;
}

static int by_size(const void *a, const void *b)
{
    const long long x = *(const long long *)a, y = *(const long long *)b;
    return (x > y) - (x < y);
}

/* (indptr, indices, data): the reverse ordering of Cuthill and McKee */
static PyObject *run_ordering(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 3)
        return NULL;
    const Py_ssize_t size = count_of(args[0]) - 1, entries = count_of(args[1]);
    if (size < 0 || entries < 0)
        return NULL;
    int *room;
    double *data = space(entries + size, 2 * (size + 1) + 2 * entries + 5 * size, &room);
    if (data == NULL)
        return NULL;
    int *pointer = room, *index = pointer + size + 1, *visited = index + entries;
    int *order = visited + size, *place = order + size;
    Graph graph = {.size = size, .start = place + size};
    graph.neighbour = graph.start + size + 1;
    graph.seen = graph.neighbour + entries;
    graph.queue = graph.seen + size;
    long long *fresh = (long long *)(data + entries);
    int fine = load_pointers(args[0], size, entries, pointer) &&
               load_places(args[1], entries, 0, size, index) &&
               load_vector(args[2], entries, data, 0);
    if (fine) {
        int kept = 0;
        for (int k = 0; k < size; k++) {
            graph.start[k] = kept;
            for (int p = pointer[k]; p < pointer[k + 1]; p++) {
                /* A place that is there twice would be numbered twice in Python. */
                fine &= p == pointer[k] || index[p - 1] < index[p];
                if (index[p] != k && data[p] != 0.0)
                    graph.neighbour[kept++] = index[p];
            }
            visited[k] = 0;
            graph.seen[k] = -1;
        }
        graph.start[size] = kept;
    }
    int done = 0, stamp = 0;
    for (int first = 0; fine && first < size; first++) {
        if (visited[first])
            continue;
        /* A node at the edge of the graph: the farthest one, as long as the depth grows */
        int root = first, candidate, next;
        int depth = levels_from(&graph, root, stamp++, &candidate);
        for (;;) {
            const int found = levels_from(&graph, candidate, stamp++, &next);
            if (found <= depth)
                break;
            root = candidate;
            depth = found;
            candidate = next;
        }
        /* Without symmetry the search can end at a node that has its number already. */
        fine = !visited[root];
        if (!fine)
            break;
        visited[root] = 1;
        order[done] = root;
        int end = done + 1;
        for (int at = done; at < end; at++) {
            const int node = order[at];
            int many = 0;
            for (int p = graph.start[node]; p < graph.start[node + 1]; p++) {
                const int other = graph.neighbour[p];
                if (visited[other])
                    continue;
                visited[other] = 1;
                const long long degree = graph.start[other + 1] - graph.start[other];
                fresh[many++] = degree << 32 | other;
            }
            qsort(fresh, (size_t)many, sizeof fresh[0], by_size);
            for (int k = 0; k < many; k++)
                order[end++] = (int)(fresh[k] & 0xffffffffLL);
        }
        done = end;
    }
    fine = fine && done == size; /* or not every node was reached */
    if (fine)
        for (int k = 0; k < size; k++)
            place[k] = order[size - 1 - k];
    PyObject *result = fine ? places_to_tuple(place, size) : NULL;
    PyMem_Free(data);
    return result;
}

/* The neighbours of a node in increasing order */
typedef struct {
    int *at, count, space;
} Neighbours;

/* row = (row or clique) without the node that is eliminated and without itself */
static int join(Neighbours *row, const Neighbours *clique, int node, int itself, int *merged)
{
    int count = 0, i = 0, j = 0;
    while (i < row->count || j < clique->count) {
        const int a = i < row->count ? row->at[i] : INT_MAX;
        const int b = j < clique->count ? clique->at[j] : INT_MAX;
        const int next = a < b ? a : b;
        i += a == next;
        j += b == next;
        merged[count] = next;
        count += next != node && next != itself;
    }
    if (count > row->space) {
        const int space = count + count / 2 + 4;
        int *more = PyMem_Realloc(row->at, sizeof(int) * (size_t)space);
        if (more == NULL) {
            PyErr_NoMemory();
            return 0;
        }
        row->at = more;
        row->space = space;
    }
    memcpy(row->at, merged, sizeof(int) * (size_t)count);
    row->count = count;
    return 1;
}

/* A tree over ``size`` leaves: every node has the smaller number of the two below it. */
static void settle(long long *tree, Py_ssize_t size, Py_ssize_t leaf, long long value)
{
    Py_ssize_t at = size + leaf;
    tree[at] = value;
    for (at /= 2; at > 0; at /= 2)
        tree[at] = tree[2 * at] < tree[2 * at + 1] ? tree[2 * at] : tree[2 * at + 1];
}

/* The number of neighbours and the node in one number */
static inline long long degree_of(int neighbours, Py_ssize_t node)
{
    return (long long)neighbours << 32 | (long long)node;
}

static void start_tree(long long *tree, Py_ssize_t size)
{
    for (Py_ssize_t k = size - 1; k > 0; k--)
        tree[k] = tree[2 * k] < tree[2 * k + 1] ? tree[2 * k] : tree[2 * k + 1];
}

#define WORD 64
/* Up to this size a graph has one bit for every pair of nodes: 8 MB at most. */
#define MOST_NODES_IN_BITS 8192

static inline int bits_in(uint64_t word)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(word);
#else
    word = word - ((word >> 1) & 0x5555555555555555u);
    word = (word & 0x3333333333333333u) + ((word >> 2) & 0x3333333333333333u);
    return (int)((((word + (word >> 4)) & 0x0f0f0f0f0f0f0f0fu) * 0x0101010101010101u) >> 56);
#endif
}

/* Join the neighbours of ``node``, whose row is ``row``. 0 if one of them is gone already */
FOR_THIS_PROCESSOR
static int join_in_bits(uint64_t *bits, Py_ssize_t words, Py_ssize_t size, int node,
                        long long *tree)
{
    const uint64_t *restrict clique = bits + node * words;
    for (Py_ssize_t w = 0; w < words; w++)
        for (uint64_t left = clique[w]; left != 0; left &= left - 1) {
            const Py_ssize_t other = w * WORD + bits_in((left & (0 - left)) - 1);
            uint64_t *restrict row = bits + other * words;
            int neighbours = 0;
            for (Py_ssize_t k = 0; k < words; k++)
                row[k] |= clique[k];
            row[node / WORD] &= ~((uint64_t)1 << (node % WORD));
            row[w] &= ~(left & (0 - left));
            for (Py_ssize_t k = 0; k < words; k++)
                neighbours += bits_in(row[k]);
            if (tree[size + other] == LLONG_MAX)
                return 0;
            settle(tree, size, other, degree_of(neighbours, other));
        }
    return 1;
}

/* The same ordering as below, with one bit for every pair of nodes */
static int order_in_bits(const int *pointer, const int *index, const double *data,
                         Py_ssize_t size, int *order, long long *tree)
{
    const Py_ssize_t words = (size + WORD - 1) / WORD;
    uint64_t *bits = PyMem_Calloc((size_t)(size * words), sizeof(uint64_t));
    double work = 0.0;
    int fine = bits != NULL;
    if (!fine)
        PyErr_NoMemory();
    for (int k = 0; fine && k < size; k++) {
        int neighbours = 0;
        for (int p = pointer[k]; fine && p < pointer[k + 1]; p++) {
            fine = p == pointer[k] || index[p - 1] < index[p];
            if (index[p] != k && data[p] != 0.0) {
                bits[k * words + index[p] / WORD] |= (uint64_t)1 << (index[p] % WORD);
                neighbours++;
            }
        }
        tree[size + k] = degree_of(neighbours, k);
    }
    if (fine)
        start_tree(tree, size);
    for (Py_ssize_t k = 0; fine && k < size; k++) {
        const int node = (int)(tree[1] & 0xffffffffLL);
        const double neighbours = (double)(tree[1] >> 32);
        order[k] = node;
        settle(tree, size, node, LLONG_MAX);
        fine = go_on(&work, neighbours * (double)(words + 20)) &&
               join_in_bits(bits, words, size, node, tree);
    }
    PyMem_Free(bits);
    return fine;
}

/* (indptr, indices, data): the nodes in the order of their elimination. The next one has the
 * fewest neighbours, and among those the lowest number; its neighbours are joined then. */
static PyObject *run_minimum_degree(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 3)
        return NULL;
    const Py_ssize_t size = count_of(args[0]) - 1, entries = count_of(args[1]);
    if (size < 1 || entries < 0)
        return NULL;
    int *room;
    double *data = space(entries + 2 * size, size + 1 + entries + 2 * size, &room), work = 0.0;
    if (data != NULL && size <= MOST_NODES_IN_BITS) {
        int *pointer = room, *index = pointer + size + 1, *order = index + entries;
        const int fine = load_pointers(args[0], size, entries, pointer) &&
                         load_places(args[1], entries, 0, size, index) &&
                         load_vector(args[2], entries, data, 0) &&
                         order_in_bits(pointer, index, data, size, order,
                                       (long long *)(void *)(data + entries));
        PyObject *result = fine ? places_to_tuple(order, size) : NULL;
        PyMem_Free(data);
        return result;
    }
    Neighbours *row = data == NULL ? NULL : PyMem_Calloc((size_t)size, sizeof(Neighbours));
    if (row == NULL) {
        if (data != NULL)
            PyErr_NoMemory();
        PyMem_Free(data);
        return NULL;
    }
    int *pointer = room, *index = pointer + size + 1, *order = index + entries;
    int *merged = order + size;
    long long *tree = (long long *)(void *)(data + entries);
    int fine = load_pointers(args[0], size, entries, pointer) &&
               load_places(args[1], entries, 0, size, index) &&
               load_vector(args[2], entries, data, 0);
    for (int k = 0; fine && k < size; k++) {
        const int most = pointer[k + 1] - pointer[k];
        row[k].at = PyMem_Malloc(sizeof(int) * (size_t)(most + 1));
        row[k].space = most;
        if (row[k].at == NULL) {
            PyErr_NoMemory();
            fine = 0;
        }
        for (int p = pointer[k]; fine && p < pointer[k + 1]; p++) {
            fine = p == pointer[k] || index[p - 1] < index[p];
            if (index[p] != k && data[p] != 0.0)
                row[k].at[row[k].count++] = index[p];
        }
    }
    for (Py_ssize_t k = 0; fine && k < size; k++)
        tree[size + k] = degree_of(row[k].count, k);
    if (fine)
        start_tree(tree, size);
    for (Py_ssize_t k = 0; fine && k < size; k++) {
        const int node = (int)(tree[1] & 0xffffffffLL);
        order[k] = node;
        settle(tree, size, node, LLONG_MAX);
        const Neighbours clique = row[node];
        for (int c = 0; fine && c < clique.count; c++) {
            const int other = clique.at[c];
            fine = go_on(&work, 2.0 * (double)(row[other].count + clique.count)) &&
                   join(row + other, &clique, node, other, merged);
            /* A node that is gone already is no neighbour if the matrix is symmetric. */
            fine = fine && tree[size + other] != LLONG_MAX;
            if (fine)
                settle(tree, size, other, degree_of(row[other].count, other));
        }
        row[node].count = 0;
    }
    PyObject *result = fine ? places_to_tuple(order, size) : NULL;
    for (Py_ssize_t k = 0; k < size; k++)
        PyMem_Free(row[k].at);
    PyMem_Free(row);
    PyMem_Free(data);
    return result;
}

/* (indptr, indices, data, permutation): the upper triangle of the permuted matrix */
static PyObject *run_upper(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 4)
        return NULL;
    const Py_ssize_t size = count_of(args[3]), entries = count_of(args[1]);
    if (size < 0 || entries < 0 || !PyTuple_CheckExact(args[2]) || length_of(args[2]) != entries)
        return NULL;
    int *pointer;
    double *data = space(entries, (size + 1) * 3 + entries * 3, &pointer);
    if (data == NULL)
        return NULL;
    int *position = pointer + size + 1, *start = position + size + 1, *index = start + size + 1;
    int *to = index + entries, *row = to + entries;
    PyObject *starts = NULL, *rows = NULL, *values = NULL, *result = NULL;
    int fine = load_pointers(args[0], size, entries, pointer) &&
               load_places(args[1], entries, 0, size, index) &&
               load_vector(args[2], entries, data, 0) &&
               load_places(args[3], size, 0, size, start);
    if (fine) {
        for (Py_ssize_t k = 0; k < size; k++)
            position[k] = -1;
        for (Py_ssize_t k = 0; k < size; k++)
            position[start[k]] = (int)k;
        for (Py_ssize_t k = 0; k < size; k++)
            fine &= position[k] >= 0;
    }
    if (fine) {
        memset(start, 0, sizeof(int) * (size_t)(size + 1));
        for (int sweep = 0; sweep < 2; sweep++) {
            for (Py_ssize_t major = 0; major < size; major++) {
                const int column = position[major];
                for (int p = pointer[major]; p < pointer[major + 1]; p++) {
                    const int other = position[index[p]];
                    const int used = other <= column && (data[p] != 0.0 || other == column);
                    if (sweep == 0)
                        start[column + 1] += used;
                    else if (used) {
                        to[p] = start[column]++;
                        row[to[p]] = other;
                    } else
                        to[p] = -1;
                }
            }
            if (sweep == 0) {
                for (Py_ssize_t k = 0; k < size; k++)
                    start[k + 1] += start[k];
                starts = places_to_tuple(start, size + 1);
                if (starts == NULL)
                    break;
            }
        }
        /* start[k] is now the end of column k. */
        const Py_ssize_t kept = size > 0 ? start[size] : 0;
        if (starts != NULL)
            rows = places_to_tuple(row, kept);
        if (rows != NULL)
            values = rearranged(items_of(args[2]), to, entries, kept);
        if (values != NULL)
            result = PyTuple_Pack(3, starts, rows, values);
    }
    Py_XDECREF(starts);
    Py_XDECREF(rows);
    Py_XDECREF(values);
    PyMem_Free(data);
    return result;
}

/* (size, up_ptr, up_idx): the parents in the elimination tree */
static PyObject *run_tree(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 3 || !PyLong_CheckExact(args[0]))
        return NULL;
    const Py_ssize_t size = count_of(args[1]) - 1, entries = count_of(args[2]);
    if (size < 0 || entries < 0 || PyLong_AsSsize_t(args[0]) != size) {
        PyErr_Clear();
        return NULL;
    }
    int *pointer;
    double *room = space(0, size + 1 + entries + 2 * size, &pointer);
    if (room == NULL)
        return NULL;
    int *index = pointer + size + 1, *parent = index + entries, *ancestor = parent + size;
    PyObject *result = NULL;
    if (load_pointers(args[1], size, entries, pointer) &&
        load_places(args[2], entries, 0, size, index)) {
        for (int k = 0; k < size; k++) {
            parent[k] = ancestor[k] = -1;
            for (int p = pointer[k]; p < pointer[k + 1]; p++)
                for (int node = index[p]; node != -1 && node < k;) {
                    const int next = ancestor[node];
                    ancestor[node] = k;
                    if (next == -1)
                        parent[node] = k;
                    node = next;
                }
        }
        result = PyList_New(size);
        for (Py_ssize_t k = 0; result != NULL && k < size; k++) {
            PyObject *value = PyLong_FromLong(parent[k]);
            if (value == NULL)
                Py_CLEAR(result);
            else
                PyList_SET_ITEM(result, k, value);
        }
    }
    PyMem_Free(room);
    return result;
}

/* The upper triangle of a matrix by columns and its elimination tree */
typedef struct {
    Py_ssize_t size;
    int *pointer, *index, *parent, *mark, *pattern;
} Tree;

/* The columns of row k of the factor, descendants first, at the end of tree->pattern. Return
 * the first place, or -1 if the tree does not belong to the matrix. */
static int reach(const Tree *tree, int k)
{
    int top = (int)tree->size;
    tree->mark[k] = k;
    for (int p = tree->pointer[k]; p < tree->pointer[k + 1]; p++) {
        int length = 0;
        for (int node = tree->index[p]; node < k && tree->mark[node] != k;
             node = tree->parent[node]) {
            tree->pattern[length++] = node;
            tree->mark[node] = k;
            if (tree->parent[node] <= node || tree->parent[node] > k)
                return -1;
        }
        while (length > 0)
            tree->pattern[--top] = tree->pattern[--length];
    }
    return top;
}

/* Load pointers, places and parents into ``room``, which has 4 size + 1 + entries places. */
static int load_tree(PyObject *pointers, PyObject *indices, PyObject *parents, Py_ssize_t size,
                     Py_ssize_t entries, int *room, Tree *tree)
{
    tree->size = size;
    tree->pointer = room;
    tree->parent = room + size + 1;
    tree->mark = tree->parent + size;
    tree->pattern = tree->mark + size;
    tree->index = tree->pattern + size;
    for (Py_ssize_t k = 0; k < size; k++)
        tree->mark[k] = -1;
    return load_pointers(pointers, size, entries, tree->pointer) &&
           load_places(indices, entries, 0, size, tree->index) &&
           load_places(parents, size, -1, size, tree->parent);
}

/* (up_ptr, up_idx, parent): the pattern of the factor below its diagonal by columns, and the
 * number of entries above the diagonal of the matrix */
static PyObject *run_pattern(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 3)
        return NULL;
    const Py_ssize_t size = count_of(args[2]), entries = count_of(args[1]);
    if (size < 0 || entries < 0)
        return NULL;
    int *room;
    double *block = space(0, 5 * size + 2 + entries, &room);
    if (block == NULL)
        return NULL;
    Tree tree;
    int *start = room + 4 * size + 1 + entries, *row = NULL;
    long long total = 0;
    Py_ssize_t above = 0;
    PyObject *result = NULL;
    int fine = load_tree(args[0], args[1], args[2], size, entries, room, &tree);
    if (fine)
        memset(start, 0, sizeof(int) * (size_t)(size + 1));
    for (int k = 0; fine && k < size; k++) {
        const int top = reach(&tree, k);
        fine = top >= 0 && (total += size - top) <= MOST_ENTRIES;
        for (int at = top; fine && at < size; at++)
            start[tree.pattern[at] + 1]++;
        for (int p = tree.pointer[k]; p < tree.pointer[k + 1]; p++)
            above += tree.index[p] < k;
    }
    if (fine) {
        row = PyMem_Malloc(sizeof(int) * (size_t)(total + 1));
        if (row == NULL)
            PyErr_NoMemory();
    }
    if (row != NULL) {
        PyObject *starts, *rows = NULL;
        for (Py_ssize_t k = 0; k < size; k++) {
            start[k + 1] += start[k];
            tree.mark[k] = -1;
        }
        starts = places_to_tuple(start, size + 1);
        for (int k = 0; k < size; k++)
            for (int at = reach(&tree, k); at < size; at++)
                row[start[tree.pattern[at]]++] = k;
        if (starts != NULL)
            rows = places_to_tuple(row, (Py_ssize_t)total);
        if (rows != NULL)
            result = Py_BuildValue("(OOn)", starts, rows, above);
        Py_XDECREF(starts);
        Py_XDECREF(rows);
        PyMem_Free(row);
    }
    PyMem_Free(block);
    return result;
}

/* -- Factors ----------------------------------------------------------------------------------- */

/* (size, pattern_ptr, pattern_idx): the pattern with the diagonal in front of every column */
static PyObject *run_layout(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 3 || !PyLong_CheckExact(args[0]))
        return NULL;
    const Py_ssize_t size = count_of(args[1]) - 1, entries = count_of(args[2]);
    if (size < 0 || entries < 0 || PyLong_AsSsize_t(args[0]) != size) {
        PyErr_Clear();
        return NULL;
    }
    int *pointer;
    double *room = space(0, size + 1 + entries, &pointer);
    if (room == NULL)
        return NULL;
    int *index = pointer + size + 1;
    PyObject *starts = NULL, *rows = NULL, *result = NULL;
    if (load_pointers(args[1], size, entries, pointer) &&
        load_places(args[2], entries, 0, size, index)) {
        starts = PyList_New(size + 1);
        rows = starts == NULL ? NULL : PyList_New(size + entries);
        int fine = rows != NULL;
        for (Py_ssize_t k = 0; fine && k <= size; k++) {
            PyObject *value = PyLong_FromSsize_t(pointer[k] + k);
            fine = value != NULL;
            if (fine)
                PyList_SET_ITEM(starts, k, value);
        }
        for (Py_ssize_t k = 0, at = 0; fine && k < size; k++)
            for (int p = pointer[k] - 1; fine && p < pointer[k + 1]; p++) {
                PyObject *value = PyLong_FromSsize_t(p < pointer[k] ? k : index[p]);
                fine = value != NULL;
                if (fine)
                    PyList_SET_ITEM(rows, at++, value);
            }
        if (fine)
            result = PyTuple_Pack(2, starts, rows);
    }
    Py_XDECREF(starts);
    Py_XDECREF(rows);
    PyMem_Free(room);
    return result;
}

/* What a factorization works on. For L L' ``diagonal`` is NULL and L has its own diagonal; for
 * L D L' the diagonal of L is one and ``sign`` holds the signs that the pivots must have. */
typedef struct {
    Tree tree;
    int *start, *row, *fill;
    double *upper, *value, *work, *diagonal, *sign;
    double tolerance;
    /* results */
    int failed;
    double pivot, ratio;
    long long operations;
} Factor;

/* One row of the factor after the other. 0 if the places do not fit together or if the user
 * wants to stop. */
static int factorize(Factor *f)
{
    const Tree *tree = &f->tree;
    f->failed = -1;
    f->pivot = 0.0;
    f->ratio = INFINITY;
    f->operations = 0;
    long long counted = 0;
    double done = 0.0;
    for (int k = 0; k < tree->size; k++) {
        if (!go_on(&done, (double)(f->operations - counted)))
            return 0;
        counted = f->operations;
        double entry = 0.0;
        for (int p = tree->pointer[k]; p < tree->pointer[k + 1]; p++)
            if (tree->index[p] == k)
                entry = f->upper[p];
            else
                f->work[tree->index[p]] = f->upper[p];
        double d = entry;
        const int top = reach(tree, k);
        if (top < 0)
            return 0;
        for (int at = top; at < tree->size; at++) {
            const int i = tree->pattern[at], first = f->start[i], end = f->fill[i];
            if (end >= f->start[i + 1])
                return 0;
            /* L L' subtracts multiples of the new entry, L D L' of the entry before the
             * division by the pivot. */
            const double y = f->work[i];
            const double factor = f->diagonal == NULL ? y / f->value[first] : y;
            const double entry_of_row = f->diagonal == NULL ? factor : y / f->diagonal[i];
            f->work[i] = 0.0;
            for (int p = first + 1; p < end; p++)
                f->work[f->row[p]] -= f->value[p] * factor;
            f->operations += 3 + 2 * (long long)(end - first - 1);
            d -= entry_of_row * factor;
            f->value[end] = entry_of_row;
            f->fill[i]++;
        }
        const double size = f->diagonal == NULL ? entry : fabs(entry);
        const double part = f->diagonal == NULL ? d : f->sign[k] * d;
        if (!(d - d == 0.0) || !(part > f->tolerance * size)) {
            f->failed = k;
            f->pivot = d;
            return 1;
        }
        if (f->diagonal == NULL && d < 0.0) /* accepted only with a senseless tolerance */
            return 0;
        if (f->diagonal == NULL || entry != 0.0) {
            const double ratio = fabs(d) / size;
            if (ratio < f->ratio)
                f->ratio = ratio;
        }
        if (f->diagonal != NULL)
            f->diagonal[k] = d;
        else {
            f->value[f->start[k]] = sqrt(d);
            f->operations++;
        }
    }
    return 1;
}

/* (start, row, up_ptr, up_idx, up_val, parent, tolerance): the last pivot if it was refused,
 * the operations, the least ratio and the values. For L D L' the signs come last, and the
 * result ends with the diagonal. */
static PyObject *factorization(PyObject *const *args, Py_ssize_t count, PyObject *names,
                               int with_signs)
{
    if (names != NULL || count != (with_signs ? 8 : 7))
        return NULL;
    const Py_ssize_t size = count_of(args[5]), entries = count_of(args[3]);
    const Py_ssize_t stored = count_of(args[1]);
    double tolerance;
    if (size < 0 || entries < 0 || stored < size || !load_number(args[6], &tolerance))
        return NULL;
    Factor f = {.tolerance = tolerance};
    int *room;
    double *block = space(entries + stored + 3 * size,
                          4 * size + 1 + entries + 2 * size + 1 + stored, &room);
    if (block == NULL)
        return NULL;
    f.upper = block;
    f.value = f.upper + entries;
    f.work = f.value + stored;
    f.diagonal = with_signs ? f.work + size : NULL;
    f.sign = f.work + 2 * size;
    f.start = room + 4 * size + 1 + entries;
    f.fill = f.start + size + 1;
    f.row = f.fill + size;
    int fine = load_tree(args[2], args[3], args[5], size, entries, room, &f.tree) &&
               load_pointers(args[0], size, stored, f.start) &&
               load_places(args[1], stored, 0, size, f.row) &&
               load_vector(args[4], entries, f.upper, 0) &&
               (!with_signs || load_vector(args[7], size, f.sign, 1));
    if (fine) {
        memset(f.value, 0, sizeof(double) * (size_t)(stored + 2 * size));
        /* The first place of a column belongs to the diagonal. */
        for (Py_ssize_t k = 0; fine && k < size; k++) {
            fine = f.start[k] < f.start[k + 1];
            f.fill[k] = f.start[k] + 1;
            if (with_signs && fine)
                f.value[f.start[k]] = 1.0;
        }
    }
    PyObject *result = NULL;
    if (fine)
        UNLOCKED_IF(stored > 50000, fine = factorize(&f));
    if (fine) {
        const int done = f.failed < 0;
        PyObject *values = vector_to_tuple(f.value, done ? stored : 0);
        PyObject *diagonal =
            values == NULL ? NULL : vector_to_tuple(f.diagonal, done && with_signs ? size : 0);
        if (diagonal != NULL)
            result = with_signs ? Py_BuildValue("(idLdOO)", f.failed, f.pivot, f.operations,
                                                f.ratio, values, diagonal)
                                : Py_BuildValue("(idLdO)", f.failed, f.pivot, f.operations,
                                                f.ratio, values);
        Py_XDECREF(values);
        Py_XDECREF(diagonal);
    }
    PyMem_Free(block);
    return result;
}

static PyObject *run_cholesky_values(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return factorization(args, count, names, 0);
}

static PyObject *run_ldl_values(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    return factorization(args, count, names, 1);
}

/* (size, permutation, pointer, index, values, diagonal, rhs): the solution */
static PyObject *run_solve(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    if (names != NULL || count != 7 || !PyLong_CheckExact(args[0]))
        return NULL;
    const Py_ssize_t size = count_of(args[1]), entries = count_of(args[3]);
    const int scaled = args[5] != Py_None;
    if (size < 0 || entries < 0 || PyLong_AsSsize_t(args[0]) != size) {
        PyErr_Clear();
        return NULL;
    }
    int *pointer;
    double *value = space(entries + 4 * size, 2 * size + 1 + entries, &pointer);
    if (value == NULL)
        return NULL;
    int *order = pointer + size + 1, *index = order + size;
    double *given = value + entries, *y = given + size, *diagonal = y + size;
    double *out = diagonal + size;
    int fine = load_places(args[1], size, 0, size, order) &&
               load_pointers(args[2], size, entries, pointer) &&
               load_places(args[3], entries, 0, size, index) &&
               load_vector(args[4], entries, value, 0) &&
               (!scaled || load_vector(args[5], size, diagonal, 0)) &&
               load_vector(args[6], size, given, 0);
    for (Py_ssize_t j = 0; fine && j < size; j++) {
        out[j] = 0.0;
        fine = pointer[j] < pointer[j + 1] && value[pointer[j]] != 0.0 &&
               (!scaled || diagonal[j] != 0.0);
    }
    PyObject *result = NULL;
    if (fine) {
        for (Py_ssize_t k = 0; k < size; k++)
            y[k] = given[order[k]];
        for (Py_ssize_t j = 0; j < size; j++) {
            const int first = pointer[j];
            const double yj = y[j] / value[first];
            y[j] = yj;
            for (int p = first + 1; p < pointer[j + 1]; p++)
                y[index[p]] -= value[p] * yj;
        }
        if (scaled)
            for (Py_ssize_t j = 0; j < size; j++)
                y[j] /= diagonal[j];
        for (Py_ssize_t j = size - 1; j >= 0; j--) {
            const int first = pointer[j];
            double total = y[j];
            for (int p = first + 1; p < pointer[j + 1]; p++)
                total -= value[p] * y[index[p]];
            y[j] = total / value[first];
        }
        for (Py_ssize_t k = 0; k < size; k++)
            out[order[k]] = y[k];
        result = vector_to_list(out, size);
    }
    PyMem_Free(value);
    return result;
}

const KernelEntry sparse_kernels[] = {
    {"sparse_gather", run_gather},
    {"sparse_scatter", run_scatter},
    {"sparse_flip", run_flip},
    {"sparse_ordering", run_ordering},
    {"sparse_minimum_degree", run_minimum_degree},
    {"sparse_upper", run_upper},
    {"sparse_tree", run_tree},
    {"sparse_pattern", run_pattern},
    {"sparse_layout", run_layout},
    {"sparse_cholesky", run_cholesky_values},
    {"sparse_ldl", run_ldl_values},
    {"sparse_solve", run_solve},
    {NULL, NULL},
};
