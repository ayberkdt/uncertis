/* A program that tries to refute exact.h. It does not need Python.
 *
 *     cc -O2 -ffp-contract=off -I native native/tests/verify.c native/exact.c -lm -o verify
 *     ./verify [millions of random sums] [largest number of digits]
 *
 * Part 1 repeats the test of the last digit in number formats with 4 to 6 digits, where all
 * sums of three numbers can be tried. Their exponents spread over more than twice as many
 * binary places as a number has digits, so that sums of errors have to be rounded. The same
 * loop without a bound has to find wrong results; otherwise the search would mean nothing.
 * The rule for sums that are smaller than a limit is tried with the smallest limit for which
 * it holds, and without its bound and its factor 2.
 *
 * Part 2 compares random sums of products with a sum in one long integer. A third of them
 * cancel, lie on a tie or just beside one, or consist of the smallest numbers. */
#include "exact.h"

#include <stdint.h>
#include <stdio.h>

/* -- Part 1: small formats ---------------------------------------------------------------- */

/* Numbers are integers in units of 1/2^GUARD of the smallest positive number. */
#define GUARD 20

/* Round to ``digits`` binary digits, ties to even, and at least to the smallest number. */
static int64_t round_to(int64_t value, int digits)
{
    const uint64_t size = value < 0 ? -(uint64_t)value : (uint64_t)value;
    if (size == 0)
        return 0;
    int drop = 64 - __builtin_clzll(size) - digits;
    if (drop < GUARD)
        drop = GUARD;
    const uint64_t half = (uint64_t)1 << (drop - 1), rest = size & (2 * half - 1);
    uint64_t kept = size >> drop;
    if (rest > half || (rest == half && (kept & 1)))
        kept++;
    kept <<= drop;
    return value < 0 ? -(int64_t)kept : (int64_t)kept;
}

typedef struct {
    long long sums, accepted, wrong, above, above_loose;
} Tally;

/* All ordered sums of three numbers with ``digits`` digits below 2^top smallest numbers. The
 * bound is b = 4 more u a with u = 2^-digits; exact.h uses more = m + 8 for m errors, and the
 * proof needs one more than the number of additions in a row, which is 4 here. */
static Tally all_sums(int digits, int top, int64_t more)
{
    static int64_t number[4096];
    int count = 0;
    Tally tally = {0, 0, 0, 0, 0};
    for (int64_t k = -((int64_t)1 << top) + 1; k < (int64_t)1 << top; k++)
        if (round_to(k << GUARD, digits) == k << GUARD && count < 4096)
            number[count++] = k << GUARD;
    for (int i = 0; i < count; i++)
        for (int j = 0; j < count; j++)
            for (int l = 0; l < count; l++) {
                const int64_t term[3] = {number[i], number[j], number[l]};
                int64_t s = 0, c = 0, a = 0, exact = 0;
                for (int k = 0; k < 3; k++) {
                    const int64_t next = round_to(s + term[k], digits);
                    const int64_t error = s + term[k] - next;
                    s = next;
                    c = round_to(c + error, digits);
                    a = round_to(a + llabs(error), digits);
                    exact += term[k];
                }
                const int64_t r = round_to(s + c, digits), d = s + c - r;
                const int64_t b = round_to((4 * more * a) >> digits, digits);
                const int64_t most = round_to(llabs(r) + b, digits);
                const int64_t size = llabs(round_to(exact, digits));
                tally.sums++;
                tally.above += size > 2 * most;
                tally.above_loose += size > most;
                if (round_to(r + round_to(d + b, digits), digits) == r &&
                    round_to(r + round_to(d - b, digits), digits) == r) {
                    tally.accepted++;
                    tally.wrong += r != round_to(exact, digits);
                }
            }
    return tally;
}

static int small_formats(int most)
{
    int failed = 0;
    for (int digits = 4; digits <= most; digits++) {
        const int top = 2 * digits + 4;
        const Tally used = all_sums(digits, top, 11), least = all_sums(digits, top, 4);
        const Tally none = all_sums(digits, top, 0);
        printf("%d digits, %lld sums: %lld accepted, %lld wrong; with the least bound of the "
               "proof %lld and %lld; without a bound %lld wrong\n",
               digits, used.sums, used.accepted, used.wrong, least.accepted, least.wrong,
               none.wrong);
        printf("    called smaller than a limit: %lld wrong, with the least bound %lld; without "
               "the bound and the factor %lld\n",
               used.above, least.above, none.above_loose);
        failed |= used.wrong != 0 || none.wrong == 0 || (digits >= 5 && least.wrong != 0);
        failed |= used.above != 0 || none.above_loose == 0 || (digits >= 5 && least.above != 0);
    }
    return failed;
}

/* -- Part 2: random sums --------------------------------------------------------------------- */

static uint64_t state = 88172645463325252ULL;

static uint64_t draw(void)
{
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state * 2685821657736338717ULL;
}

static int below(int limit)
{
    return (int)(draw() >> 33) % limit;
}

/* A number with a random mantissa and an exponent from -spread to spread */
static double number_of(int spread)
{
    const double part = (double)(draw() >> 11) * 0x1p-53 + 0.5;
    return ldexp(draw() & 1 ? -part : part, below(2 * spread + 1) - spread);
}

/* The sum of floats as one integer in units of 2^-1074, with 40 digits of 64 bits */
#define DIGITS 40

static void add_to(uint64_t *sum, double value)
{
    int exponent;
    if (value == 0.0)
        return;
    const double part = frexp(fabs(value), &exponent);
    /* value = whole 2^(exponent - 53); numbers below the normal range have zeros at the end */
    uint64_t whole = (uint64_t)ldexp(part, 53);
    int place = exponent - 53 + 1074;
    if (place < 0) {
        whole >>= -place;
        place = 0;
    }
    const int first = place / 64, shift = place % 64;
    const uint64_t low = whole << shift, high = shift ? whole >> (64 - shift) : 0;
    unsigned __int128 carry = 0;
    uint64_t borrow = 0;
    for (int k = first; k < DIGITS; k++) {
        const uint64_t part_of_value = k == first ? low : k == first + 1 ? high : 0;
        if (value > 0.0) {
            carry += (unsigned __int128)sum[k] + part_of_value;
            sum[k] = (uint64_t)carry;
            carry >>= 64;
            if (carry == 0 && k > first)
                break;
        } else {
            const unsigned __int128 taken = (unsigned __int128)part_of_value + borrow;
            borrow = (unsigned __int128)sum[k] < taken;
            sum[k] -= (uint64_t)taken;
            if (borrow == 0 && k > first)
                break;
        }
    }
}

static double nearest(uint64_t *sum)
{
    const int negative = (int)(sum[DIGITS - 1] >> 63);
    if (negative) {
        uint64_t carry = 1;
        for (int k = 0; k < DIGITS; k++) {
            sum[k] = ~sum[k] + carry;
            carry = carry && sum[k] == 0;
        }
    }
    int top = DIGITS * 64 - 1;
    while (top >= 0 && !(sum[top / 64] >> (top % 64) & 1))
        top--;
    if (top < 0)
        return 0.0;
    /* The 53 digits from ``top`` down, the next one, and whether anything follows */
    const int last = top >= 53 ? top - 52 : 0;
    uint64_t whole = 0;
    for (int k = top; k >= last; k--)
        whole = whole << 1 | (sum[k / 64] >> (k % 64) & 1);
    if (last > 0 && (sum[(last - 1) / 64] >> ((last - 1) % 64) & 1)) {
        int more = (int)(whole & 1);
        for (int k = last - 2; !more && k >= 0; k--)
            more = (int)(sum[k / 64] >> (k % 64) & 1);
        whole += (uint64_t)more;
    }
    const double size = ldexp((double)whole, last - 1074);
    return negative ? -size : size;
}

static int make_sum(double *x, double *y)
{
    int n = 1 + below(below(4) ? 40 : 300);
    const int kind = below(12), spread = below(3) * 30;
    for (int k = 0; k < n; k++) {
        x[k] = number_of(spread);
        y[k] = number_of(spread);
    }
    if (kind == 0) { /* everything cancels but one small product */
        for (int k = 0; k < n; k++) {
            x[n + k] = x[k];
            y[n + k] = -y[k];
        }
        n *= 2;
        x[n] = 1.0;
        y[n++] = ldexp(1.0, -below(1000));
    } else if (kind == 1) { /* a tie and a number far below it, or none */
        const int place = below(400) - 200;
        x[0] = x[1] = 1.0;
        y[0] = ldexp(1.0 + 0x1p-52 * below(4), place);
        y[1] = ldexp(draw() & 1 ? 1.0 : -1.0, place - 53);
        x[2] = below(3) - 1;
        y[2] = ldexp(1.0, place - 90 - below(100));
        n = 3;
    } else if (kind == 2) { /* the smallest numbers */
        for (int k = 0; k < n; k++)
            x[k] = ldexp(x[k], -500), y[k] = ldexp(y[k], -520 - below(60));
    } else if (kind == 3) { /* ties in the last addition */
        for (int k = 0; k < n; k++)
            x[k] = below(7) - 3, y[k] = ldexp(1.0, -50 - below(7));
        x[0] = y[0] = 1.0;
    }
    for (int k = n - 1; k > 0; k--) { /* another order */
        const int j = below(k + 1);
        const double v = x[k], w = y[k];
        x[k] = x[j], y[k] = y[j];
        x[j] = v, y[j] = w;
    }
    return n;
}

static int random_sums(long long count)
{
    static double x[1024], y[1024];
    static const double times[6] = {0.0, 1.0 - 0x1p-53, 1.0, 1.99, 2.0, 5.0};
    long long wrong = 0, wrong_slow = 0, slow = 0, small = 0, wrong_small = 0;
    for (long long k = 0; k < count; k++) {
        uint64_t sum[DIGITS] = {0};
        const int n = make_sum(x, y);
        double quick = 0.0, exact = 0.0, ignored;
        for (int j = 0; j < n; j++)
            add_to(sum, x[j] * y[j]);
        const double expected = nearest(sum);
        if (!dot_rounded_once(x, y, n, &quick) || !exact_sum(x, 1, y, n, &exact))
            return 1;
        Parts parts = long_sum(x, y, n);
        slow += !settled(parts.s, parts.c, parts.a, n + 2.0 * LANES, &ignored);
        wrong += memcmp(&quick, &expected, sizeof quick) != 0;
        wrong_slow += memcmp(&exact, &expected, sizeof exact) != 0;
        const double limit = fabs(expected) * times[below(6)];
        const int found = dot_unless_small(x, y, n, limit, &quick);
        small += found == 2;
        wrong_small += found == 2 ? !(fabs(expected) <= limit)
                                  : memcmp(&quick, &expected, sizeof quick) != 0;
    }
    printf("%lld random sums: %lld wrong, %lld wrong without the quick test; "
           "%.1f %% needed the exact sum\n",
           count, wrong, wrong_slow, 100.0 * (double)slow / (double)count);
    printf("compared with a limit: %.1f %% called small, %lld wrong\n",
           100.0 * (double)small / (double)count, wrong_small);
    return wrong != 0 || wrong_slow != 0 || wrong_small != 0;
}

int main(int count, char **arguments)
{
    const double millions = count > 1 ? atof(arguments[1]) : 1.0;
    const int first = small_formats(count > 2 ? atoi(arguments[2]) : 5);
    return first | random_sums((long long)(millions * 1e6));
}
