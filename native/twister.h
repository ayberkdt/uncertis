/* The random numbers of Python: the generator of Matsumoto and Nishimura (1998) with the
 * functions that the class random.Random builds on it.
 *
 * A generator is started from an integer like random.Random(seed), or from the state of a
 * generator of Python, which then gets the state at the end. Every number has the bits that
 * Python would return. When the module is loaded, the numbers of both are compared. */
#ifndef UNCERTIS_TWISTER_H
#define UNCERTIS_TWISTER_H

#include "kernels.h"
#include <stdint.h>

#define WORDS 624

typedef struct {
    uint32_t word[WORDS];
    int next;      /* the word that is used next; WORDS: all are used */
    int has_spare; /* gauss() forms two numbers at a time */
    double spare;
} Twister;

/* Start as random.Random(seed) does; 0 if the seed is not an integer from 0 to 2^64 - 1. */
int start_twister(Twister *twister, PyObject *seed);
/* Take over what random.Random.getstate() returns; 0 if it is something else. */
int load_state(Twister *twister, PyObject *state);
/* What random.Random.setstate() takes, or NULL with an exception */
PyObject *made_state(const Twister *twister);
/* (found, state of the generator); takes over the reference to ``found``, which may be NULL */
PyObject *with_state(PyObject *found, const Twister *twister);
/* Form the next 624 words. */
void turn(Twister *twister);

static inline uint32_t next_word(Twister *twister)
{
    if (twister->next >= WORDS)
        turn(twister);
    uint32_t y = twister->word[twister->next++];
    y ^= y >> 11;
    y ^= (y << 7) & UINT32_C(0x9d2c5680);
    y ^= (y << 15) & UINT32_C(0xefc60000);
    return y ^ (y >> 18);
}

/* random(): from 0 to 1, without 1, in steps of 2^-53 */
static inline double uniform(Twister *twister)
{
    const uint32_t high = next_word(twister) >> 5, low = next_word(twister) >> 6;
    return ((double)high * 67108864.0 + (double)low) * (1.0 / 9007199254740992.0);
}

#define LEAST 0x1p-53

/* A coordinate as open_unit_row returns it: min(max(value, 2^-53), 1 - 2^-53) */
static inline double inside(double value)
{
    const double raised = LEAST > value ? LEAST : value;
    return 1.0 - LEAST < raised ? 1.0 - LEAST : raised;
}

/* The next number that is not zero */
static inline double open_unit(Twister *twister)
{
    double value;
    do
        value = uniform(twister);
    while (!(value > 0.0));
    return value;
}

/* _randbelow(limit) for 1 <= limit <= 2^31 */
static inline uint32_t below(Twister *twister, uint32_t limit)
{
    int unused = 32;
    for (uint32_t left = limit; left != 0; left >>= 1)
        unused--;
    uint32_t value;
    do
        value = next_word(twister) >> unused;
    while (value >= limit);
    return value;
}

/* gauss(0.0, 1.0) before the mean is added */
double standard_gauss(Twister *twister);
/* gauss(mu, sigma) */
static inline double gauss(Twister *twister, double mu, double sigma)
{
    return mu + standard_gauss(twister) * sigma;
}

/* log_standard_gamma_variate(shape) of uncertis.stats.distributions._continuous */
double log_gamma_draw(Twister *twister, double shape);

#endif
