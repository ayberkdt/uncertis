/* A program that tries to refute powers.h. It does not need Python.
 *
 *     cc -O2 -ffp-contract=off -I native native/tests/powers.c -lm -o powers
 *     ./powers [millions of random numbers]
 *
 * It compares squares and cubes with the function pow of the system and measures the largest
 * error of pow, in units in the last place. The rule needs an error below 0.55. The rounded
 * power without a look at its distance has to differ from pow at some numbers; otherwise the
 * comparison would mean nothing. */
#include "powers.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t state = 20261228;

static uint64_t random_bits(void)
{
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Numbers of all moderate sizes, numbers near one, and numbers with few digits */
static double random_number(uint64_t k)
{
    const double fraction = 1.0 + (double)(random_bits() >> 12) * 0x1p-52;
    if (k % 4 == 0)
        return ldexp(fraction, (int)(random_bits() % 598) - 299);
    if (k % 4 == 1)
        return 1.0 + ldexp(fraction - 1.5, -(int)(random_bits() % 40));
    if (k % 4 == 2)
        return (double)(1 + random_bits() % 100000) / (double)(1 + random_bits() % 1000);
    return 8.0 * (fraction - 1.0) + 0x1p-60;
}

int main(int count, char **given)
{
    const uint64_t numbers = (uint64_t)((count > 1 ? atof(given[1]) : 10.0) * 1e6);
    int fine = 1;
    for (int cube = 0; cube < 2; cube++) {
        static volatile double exponent;
        exponent = cube ? 3.0 : 2.0;
        uint64_t certain = 0, wrong = 0, rounded_differs = 0;
        double largest = 0.0;
        for (uint64_t k = 0; k < numbers; k++) {
            const double x = random_number(k), found = pow(x, exponent);
            double value, near, rest, unit;
            if (!rounded_power(x, cube, &near, &rest, &unit))
                continue;
            const double distance = rest / unit;
            if (found != near) {
                /* pow took the neighbour on the side of the exact power. */
                rounded_differs++;
                largest = fmax(largest, 1.0 - distance);
            } else
                largest = fmax(largest, distance);
            if (certain_power(x, cube, &value)) {
                certain++;
                wrong += value != found;
            }
        }
        printf("%s: %.1f %% without pow, %llu of them wrong; the rounded power differs from "
               "pow at %llu numbers; largest error of pow %.4f units\n",
               cube ? "cubes" : "squares", 100.0 * (double)certain / (double)numbers,
               (unsigned long long)wrong, (unsigned long long)rounded_differs, largest);
        fine = fine && wrong == 0 && certain > 0 && largest < 0.55;
    }
    return fine ? 0 : 1;
}
