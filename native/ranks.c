/* The ranks of a sample; see ranks.h */
#include "ranks.h"

typedef struct {
    double value;
    Py_ssize_t place;
} Placed;

/* Sort by the values, equal ones in their order; ``other`` is room for as many entries. The
 * sorted entries are where the result says; NULL if the user wants to stop. */
static Placed *sorted(Placed *given, Placed *other, Py_ssize_t size)
{
    double work = 0.0;
    for (Py_ssize_t start = 0; start < size; start += 16) {
        const Py_ssize_t stop = start + 16 < size ? start + 16 : size;
        for (Py_ssize_t k = start + 1; k < stop; k++) {
            const Placed one = given[k];
            Py_ssize_t j = k;
            for (; j > start && one.value < given[j - 1].value; j--)
                given[j] = given[j - 1];
            given[j] = one;
        }
    }
    for (Py_ssize_t wide = 16; wide < size; wide *= 2) {
        if (!go_on(&work, 3.0 * (double)size))
            return NULL;
        for (Py_ssize_t start = 0; start < size; start += 2 * wide) {
            const Py_ssize_t middle = start + wide < size ? start + wide : size;
            const Py_ssize_t stop = middle + wide < size ? middle + wide : size;
            Py_ssize_t a = start, b = middle, k = start;
            while (a < middle && b < stop) {
                const int second = given[b].value < given[a].value;
                other[k++] = given[second ? b : a];
                a += !second;
                b += second;
            }
            memcpy(other + k, given + a, sizeof(Placed) * (size_t)(middle - a));
            memcpy(other + k + (middle - a), given + b, sizeof(Placed) * (size_t)(stop - b));
        }
        Placed *swap = given;
        given = other;
        other = swap;
    }
    return given;
}

int average_ranks(double *numbers, Py_ssize_t size)
{
    Placed *room = PyMem_Malloc(sizeof(Placed) * (size_t)(2 * size + 1));
    int fine = room != NULL;
    if (!fine)
        PyErr_NoMemory();
    for (Py_ssize_t k = 0; fine && k < size; k++) {
        fine = numbers[k] == numbers[k];
        room[k].value = numbers[k];
        room[k].place = k;
    }
    const Placed *order = fine ? sorted(room, room + size, size) : NULL;
    for (Py_ssize_t start = 0, stop; order != NULL && start < size; start = stop + 1) {
        stop = start;
        while (stop + 1 < size && order[stop + 1].value == order[start].value)
            stop++;
        const double mean = 0.5 * (double)(start + stop) + 1.0;
        for (Py_ssize_t k = start; k <= stop; k++)
            numbers[order[k].place] = mean;
    }
    PyMem_Free(room);
    return order != NULL;
}
