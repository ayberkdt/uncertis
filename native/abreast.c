/* Recorded functions at many points at the same time.
 *
 * A record is a list of operations without branches: a comparison that comes out in another
 * way ends it. So one operation can be performed for many points before the next one, and
 * the compiler uses the vector instructions of the processor for it. Every point gets the bits
 * of run_record, because the operations of a point do not know the others. A point at which
 * the record does not hold goes on to calculate with the others, but its results are not used.
 *
 * Points around a point, as differences need them, share most of their numbers: x + h e_i
 * changes only what depends on input i. The functions that a record calls take most of its
 * time, and they are called once for all points with the same argument (ADR-0727). */
#include "replay.h"
#include "exact.h"
#include "sums.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))
#define EACH(statement)                                                                \
    do {                                                                               \
        for (int l = 0; l < wide; l++) {                                               \
            statement;                                                                 \
        }                                                                              \
    } while (0)
#define KEEP_IF(condition) EACH(holds[l] &= -(int64_t)(condition))
#define AT(place) (v + (Py_ssize_t)(place) * wide)

static inline int is_finite(double value)
{
    return value - value == 0.0;
}

/* The points at which an operation has an operand of their own */
static uint64_t own_points(const Record *record, const Operation *o, const uint64_t *own)
{
    uint64_t found = own[o->first];
    switch ((enum replayed)o->code) {
    case NEGATIVE:
    case ABSOLUTE:
    case APPLIED: break;
    case SUMMED:
    case SUMMED_IN_TURN:
    case LENGTH: {
        const int *list = record->operand + o->third;
        found = 0;
        for (int k = 0; k < list[0]; k++)
            found |= own[list[1 + k]];
        break;
    }
    case ACCUMULATED: found |= own[o->second] | own[o->third]; break;
    default: found |= own[o->second];
    }
    return found;
}

/* The operations that call functions or need a list, for the points where the record holds.
 * ``mine`` are the points with operands of their own; the others share the result at point 0.
 * It is formed also if the record does not hold there, but not if nobody shares it: then
 * everything that follows from it belongs to single points too. */
static void one_by_one(const Record *record, const Operation *o, double *restrict v, int wide,
                       int count, int64_t *restrict holds, uint64_t mine)
{
    const int *list = record->operand + o->third;
    const double *x = AT(o->first), *y = AT(o->second);
    double *out = AT(o->out);
    const uint64_t others = (~(uint64_t)0 >> (ABREAST - count)) - 1; /* all but point 0 */
    const int shared = !(mine & 1), needless = shared && (mine & others) == others;
    if (needless) {
        out[0] = 0.0;
        holds[0] = 0;
    }
    for (int l = needless; l < count; l++) {
        if (shared && l > 0 && !(mine >> l & 1)) {
            out[l] = out[0];
            continue;
        }
        if (!holds[l] && !(shared && l == 0))
            continue;
        double value = 0.0;
        int fine = 1;
        if (o->code == APPLIED) {
            value = python_function(o->third, x[l]);
            fine = is_finite(x[l]) && is_finite(value);
        } else if (o->code == POWERED) {
            fine = python_power(x[l], y[l], &value);
        } else if (o->code == REMAINDER) {
            fine = python_remainder(x[l], y[l], &value);
        } else if (o->code == FLOORED) {
            fine = python_floor_division(x[l], y[l], &value);
        } else if (o->code == DIRECTION) {
            fine = is_finite(x[l]) && is_finite(y[l]);
            value = fine ? library_atan2(x[l], y[l]) : 0.0;
        } else { /* LENGTH */
            double few[8];
            fine = list[0] <= 8;
            for (int k = 0; fine && k < list[0]; k++) {
                few[k] = AT(list[1 + k])[l];
                fine = is_finite(few[k]);
            }
            value = fine ? python_length(few, list[0]) : -1.0;
            fine = value >= 0.0 && value <= DBL_MAX;
        }
        if (fine)
            out[l] = value;
        else {
            holds[l] = 0;
            for (int k = 1; shared && l == 0 && k < count; k++)
                holds[k] = mine >> k & 1 ? holds[k] : 0;
        }
    }
}

/* The sum of some numbers for each point, as math.fsum forms it */
static ALWAYS_INLINE void summed(const int *list, const double *restrict v, const int wide,
                                 double *restrict found, int count, int64_t *restrict holds)
{
    double s[ABREAST] = {0.0}, c[ABREAST] = {0.0}, a[ABREAST] = {0.0};
    int64_t fine[ABREAST];
    EACH(fine[l] = -1);
    for (int k = 0; k < list[0]; k++) {
        const double *restrict x = AT(list[1 + k]);
        EACH(double error; TWO_SUM(s[l], x[l], error); c[l] += error; a[l] += fabs(error);
             fine[l] &= -(int64_t)(moderate(x[l]) != 0));
    }
    for (int l = 0; l < count; l++) {
        if (!holds[l])
            continue;
        if (fine[l] && (list[0] <= 2 || settled(s[l], c[l], a[l], (double)list[0], found + l))) {
            if (list[0] <= 2)
                found[l] = s[l];
            continue;
        }
        /* The numbers of this point stand in a row for the exact sum. */
        double few[64], *row = list[0] <= 64 ? few : malloc(sizeof(double) * (size_t)list[0]);
        int in_turn[64], *places = in_turn;
        if (row != NULL && list[0] > 64)
            places = malloc(sizeof(int) * (size_t)list[0]);
        int done = row != NULL && places != NULL;
        for (int k = 0; done && k < list[0]; k++) {
            row[k] = AT(list[1 + k])[l];
            places[k] = k;
        }
        holds[l] = done && sum_at(row, places, list[0], found + l) ? holds[l] : 0;
        if (places != in_turn)
            free(places);
        if (row != few)
            free(row);
    }
}

/* The built-in sum for each point; the first number is its start. */
static ALWAYS_INLINE void summed_in_turn(const int *list, const double *restrict v,
                                         const int wide, double *restrict found)
{
    double total[ABREAST], rest[ABREAST] = {0.0};
    const double *restrict start = AT(list[1]);
    EACH(total[l] = start[l]);
    for (int k = 1; k < list[0]; k++) {
        const double *restrict x = AT(list[1 + k]);
        EACH(PLUS_TERM(total[l], rest[l], x[l]));
    }
    EACH(found[l] = WITH_REST(total[l], rest[l]));
}

static int some_hold(const int64_t *holds, int count)
{
    int found = 0;
    for (int l = 0; l < count; l++)
        found += holds[l] != 0;
    return found;
}

static ALWAYS_INLINE int run_lanes(const Record *record, double *restrict v, const int wide,
                                   int count, int64_t *restrict holds, uint64_t *own)
{
    const Operation *o = record->operation, *end = o + record->operations;
    uint64_t mine = ~(uint64_t)0;
    for (; o < end; o++) {
        if (own != NULL && o->code < IF_LESS)
            mine = own_points(record, o, own);
        /* The result may take the place of an operand. */
        const double *x = AT(o->first), *y = AT(o->second);
        double *out = AT(o->out);
        switch ((enum replayed)o->code) {
        case PLUS: EACH(out[l] = x[l] + y[l]); break;
        case MINUS: EACH(out[l] = x[l] - y[l]); break;
        case TIMES: EACH(out[l] = x[l] * y[l]); break;
        case OVER:
            KEEP_IF(y[l] != 0.0);
            EACH(out[l] = x[l] / (y[l] != 0.0 ? y[l] : 1.0));
            break;
        case NEGATIVE: EACH(out[l] = -x[l]); break;
        case ABSOLUTE: EACH(out[l] = fabs(x[l])); break;
        case ACCUMULATED: {
            const double *z = AT(o->third);
            EACH(out[l] = y[l] == 0.0 ? x[l] : x[l] + y[l] * z[l]);
            break;
        }
        case SUMMED: {
            double found[ABREAST] = {0.0};
            summed(record->operand + o->third, v, wide, found, count, holds);
            memcpy(out, found, sizeof(double) * (size_t)wide);
            break;
        }
        case SUMMED_IN_TURN: {
            double found[ABREAST];
            summed_in_turn(record->operand + o->third, v, wide, found);
            memcpy(out, found, sizeof(double) * (size_t)wide);
            break;
        }
        case POWERED:
        case APPLIED:
        case DIRECTION:
        case REMAINDER:
        case FLOORED:
        case LENGTH: one_by_one(record, o, v, wide, count, holds, mine); break;
        case IF_LESS: KEEP_IF(x[l] < y[l]); break;
        case IF_NOT_LESS: KEEP_IF(!(x[l] < y[l])); break;
        case IF_AT_MOST: KEEP_IF(x[l] <= y[l]); break;
        case IF_NOT_AT_MOST: KEEP_IF(!(x[l] <= y[l])); break;
        case IF_EQUAL: KEEP_IF(x[l] == y[l]); break;
        case IF_NOT_EQUAL: KEEP_IF(!(x[l] == y[l])); break;
        case IF_FINITE: KEEP_IF(is_finite(x[l])); break;
        case IF_NOT_FINITE: KEEP_IF(!is_finite(x[l])); break;
        case IF_MISSING: KEEP_IF(x[l] != x[l]); break;
        case IF_NOT_MISSING: KEEP_IF(x[l] == x[l]); break;
        case IF_INFINITE: KEEP_IF(x[l] == x[l] && !is_finite(x[l])); break;
        case IF_NOT_INFINITE: KEEP_IF(x[l] != x[l] || is_finite(x[l])); break;
        default: return 0;
        }
        if ((o->code >= IF_LESS || o->code == OVER || o->code == POWERED ||
             o->code == APPLIED) &&
            !some_hold(holds, count))
            return 0;
        if (own != NULL && o->code < IF_LESS)
            own[o->out] = mine;
    }
    return some_hold(holds, count);
}

/* So many numbers stand in a row for ``count`` points. The loops exist once for each length,
 * which the compiler has to know. */
#define FEW 16
static inline int lanes_for(int count)
{
    return count <= FEW ? FEW : ABREAST;
}

/* Run a record without calls at up to ABREAST points; number k of point l is v[k * wide + l].
 * ``holds`` is -1 for the points that are wanted, and becomes 0 where the record does not
 * hold. The number of points where it holds.
 *
 * ``own`` is NULL, or tells for points around the one with the number 0 which of them have a
 * number k that differs from that of point 0: bit l of own[k]. At the start it is needed for
 * inputs and constants. A function is then called for these points only, and all others get
 * the result at point 0. */
FOR_THIS_PROCESSOR
static int run_abreast(const Record *record, double *restrict v, int count,
                       int64_t *restrict holds, uint64_t *own)
{
    return lanes_for(count) == FEW ? run_lanes(record, v, FEW, count, holds, own)
                                   : run_lanes(record, v, ABREAST, count, holds, own);
}

int run_differences(const Record *record, const double *x, const double *h, Py_ssize_t first,
                    double *rows, double *room, uint64_t *own)
{
    const Py_ssize_t n = record->inputs;
    const int pairs = n - first < PAIRS ? (int)(n - first) : PAIRS, count = 1 + 2 * pairs;
    const int wide = lanes_for(count);
    double *v = room;
    int64_t holds[ABREAST];
    EACH(holds[l] = l < count ? -1 : 0);
    for (Py_ssize_t i = 0; i < n; i++) {
        EACH(AT(i)[l] = x[i]);
        own[i] = 0;
    }
    for (int p = 0; p < pairs; p++) {
        const Py_ssize_t i = first + p;
        AT(i)[1 + 2 * p] = x[i] + h[i];
        AT(i)[2 + 2 * p] = x[i] - h[i];
        own[i] = (uint64_t)3 << (1 + 2 * p);
    }
    for (Py_ssize_t k = 0; k < record->constants; k++) {
        EACH(AT(n + k)[l] = record->constant[k]);
        own[n + k] = 0;
    }
    run_abreast(record, v, count, holds, own);
    for (int l = 1; l < count; l++)
        if (!holds[l])
            return 0;
    for (Py_ssize_t j = 0; j < record->outputs; j++) {
        const double *found = AT(record->output[j]);
        for (int p = 0; p < pairs; p++) {
            const double upper = found[1 + 2 * p], lower = found[2 + 2 * p];
            if (!is_finite(upper) || !is_finite(lower))
                return 0;
            rows[j * n + first + p] = (upper - lower) / (2.0 * h[first + p]);
        }
    }
    return 1;
}

Py_ssize_t room_for(PyObject *records)
{
    Py_ssize_t places = 1;
    for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(records); k++) {
        const Record *record = (const Record *)PyTuple_GET_ITEM(records, k);
        if (record->places > places)
            places = record->places;
    }
    return places * ABREAST;
}

Py_ssize_t run_columns(PyObject *records, const double *x, Py_ssize_t size, Py_ssize_t apart,
                       double *found, double *room)
{
    double *v = room;
    Py_ssize_t front = 0; /* the record that held at most points of the last block */
    for (Py_ssize_t start = 0; start < size; start += ABREAST) {
        const int count = size - start < ABREAST ? (int)(size - start) : ABREAST;
        const int wide = lanes_for(count);
        int64_t open[ABREAST], holds[ABREAST];
        int left = count, most = 0;
        Py_ssize_t best = front;
        EACH(open[l] = l < count ? -1 : 0);
        for (Py_ssize_t r = 0; left > 0 && r < PyTuple_GET_SIZE(records); r++) {
            const Py_ssize_t which = r == 0 ? front : r - (r <= front);
            const Record *record = (const Record *)PyTuple_GET_ITEM(records, which);
            for (Py_ssize_t i = 0; i < record->inputs; i++)
                EACH(AT(i)[l] = x[i * apart + start + (l < count ? l : 0)]);
            for (Py_ssize_t k = 0; k < record->constants; k++)
                EACH(AT(record->inputs + k)[l] = record->constant[k]);
            memcpy(holds, open, sizeof holds);
            const int held = run_abreast(record, v, count, holds, NULL);
            if (held == 0)
                continue;
            for (Py_ssize_t j = 0; j < record->outputs; j++)
                for (int l = 0; l < count; l++)
                    if (holds[l])
                        found[j * apart + start + l] = AT(record->output[j])[l];
            EACH(open[l] &= ~holds[l]);
            left -= held;
            if (held > most) {
                most = held;
                best = which;
            }
        }
        if (left > 0) {
            int l = 0;
            while (!open[l])
                l++;
            return start + l;
        }
        front = best;
    }
    return size;
}
