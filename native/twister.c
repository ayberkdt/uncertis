/* Random numbers with the bits of Python (see twister.h) */
#include "twister.h"

#define SHIFT 397

static inline uint32_t mixed(uint32_t high, uint32_t low, uint32_t far)
{
    const uint32_t y = (high & UINT32_C(0x80000000)) | (low & UINT32_C(0x7fffffff));
    return far ^ (y >> 1) ^ ((UINT32_C(0) - (y & 1)) & UINT32_C(0x9908b0df));
}

void turn(Twister *twister)
{
    uint32_t *word = twister->word;
    int k = 0;
    for (; k < WORDS - SHIFT; k++)
        word[k] = mixed(word[k], word[k + 1], word[k + SHIFT]);
    for (; k < WORDS - 1; k++)
        word[k] = mixed(word[k], word[k + 1], word[k + SHIFT - WORDS]);
    word[WORDS - 1] = mixed(word[WORDS - 1], word[0], word[SHIFT - 1]);
    twister->next = 0;
}

int start_twister(Twister *twister, PyObject *seed)
{
    if (!PyLong_CheckExact(seed))
        return 0;
    const unsigned long long given = PyLong_AsUnsignedLongLong(seed);
    if (given == (unsigned long long)-1 && PyErr_Occurred()) {
        PyErr_Clear(); /* negative or too large */
        return 0;
    }
    const uint32_t key[2] = {(uint32_t)given, (uint32_t)(given >> 32)};
    const uint32_t length = key[1] != 0 ? 2 : 1;
    uint32_t *word = twister->word, i, j = 0;
    word[0] = UINT32_C(19650218);
    for (i = 1; i < WORDS; i++)
        word[i] = UINT32_C(1812433253) * (word[i - 1] ^ (word[i - 1] >> 30)) + i;
    i = 1;
    for (int k = 0; k < WORDS; k++) {
        word[i] = (word[i] ^ ((word[i - 1] ^ (word[i - 1] >> 30)) * UINT32_C(1664525))) +
                  key[j] + j;
        if (++i >= WORDS) {
            word[0] = word[WORDS - 1];
            i = 1;
        }
        if (++j >= length)
            j = 0;
    }
    for (int k = 0; k < WORDS - 1; k++) {
        word[i] =
            (word[i] ^ ((word[i - 1] ^ (word[i - 1] >> 30)) * UINT32_C(1566083941))) - i;
        if (++i >= WORDS) {
            word[0] = word[WORDS - 1];
            i = 1;
        }
    }
    word[0] = UINT32_C(0x80000000);
    twister->next = WORDS;
    twister->has_spare = 0;
    twister->spare = 0.0;
    return 1;
}

double standard_gauss(Twister *twister)
{
    if (twister->has_spare) {
        twister->has_spare = 0;
        return twister->spare;
    }
    const double angle = uniform(twister) * (2.0 * 3.141592653589793);
    const double radius = sqrt(-2.0 * library_log(1.0 - uniform(twister)));
    twister->spare = library_sin(angle) * radius;
    twister->has_spare = 1;
    return library_cos(angle) * radius;
}

/* The method of Marsaglia and Tsang (2000) */
double log_gamma_draw(Twister *twister, double shape)
{
    if (shape < 1.0) {
        const double raised = log_gamma_draw(twister, shape + 1.0);
        return raised + library_log(open_unit(twister)) / shape;
    }
    const double d = shape - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        const double x = 0.0 + standard_gauss(twister) * 1.0;
        double v = 1.0 + c * x;
        if (v <= 0.0)
            continue;
        v = v * v * v;
        const double u = open_unit(twister), squared = x * x;
        if (u < 1.0 - 0.0331 * squared * squared ||
            library_log(u) < 0.5 * squared + d * (1.0 - v + library_log(v)))
            return library_log(d * v);
    }
}

#define VERSION 3 /* of the states */

int load_state(Twister *twister, PyObject *state)
{
    if (!PyTuple_CheckExact(state) || PyTuple_GET_SIZE(state) != 3)
        return 0;
    PyObject *words = PyTuple_GET_ITEM(state, 1), *spare = PyTuple_GET_ITEM(state, 2);
    Py_ssize_t version, next = -1;
    int fine = load_count(PyTuple_GET_ITEM(state, 0), &version) && version == VERSION &&
               PyTuple_CheckExact(words) && PyTuple_GET_SIZE(words) == WORDS + 1 &&
               (spare == Py_None || PyFloat_CheckExact(spare));
    for (int k = 0; fine && k <= WORDS; k++) {
        PyObject *item = PyTuple_GET_ITEM(words, k);
        const unsigned long long word =
            PyLong_CheckExact(item) ? PyLong_AsUnsignedLongLong(item) : (unsigned long long)-1;
        fine = word <= (k < WORDS ? UINT32_MAX : WORDS);
        if (k < WORDS)
            twister->word[k] = (uint32_t)word;
        else
            next = (Py_ssize_t)word;
    }
    if (PyErr_Occurred())
        PyErr_Clear(); /* a negative or a very large number */
    twister->next = (int)next;
    twister->has_spare = fine && spare != Py_None;
    twister->spare = twister->has_spare ? PyFloat_AS_DOUBLE(spare) : 0.0;
    return fine;
}

PyObject *made_state(const Twister *twister)
{
    PyObject *words = PyTuple_New(WORDS + 1);
    for (int k = 0; words != NULL && k <= WORDS; k++) {
        PyObject *item = PyLong_FromUnsignedLong(
            k < WORDS ? twister->word[k] : (unsigned long)twister->next);
        if (item == NULL)
            Py_CLEAR(words);
        else
            PyTuple_SET_ITEM(words, k, item);
    }
    if (words == NULL)
        return NULL;
    return twister->has_spare ? Py_BuildValue("iNd", VERSION, words, twister->spare)
                              : Py_BuildValue("iNO", VERSION, words, Py_None);
}

PyObject *with_state(PyObject *found, const Twister *twister)
{
    PyObject *state = found == NULL ? NULL : made_state(twister);
    PyObject *both = state == NULL ? NULL : PyTuple_Pack(2, found, state);
    Py_XDECREF(found);
    Py_XDECREF(state);
    return both;
}
