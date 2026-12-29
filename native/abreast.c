/* Recorded functions at many points at the same time.
 *
 * A record is a list of operations without branches: a comparison that comes out in another
 * way ends it. So one operation can be performed for many points before the next one, and
 * the compiler uses the vector instructions of the processor for it. Every point gets the bits
 * of run_record, because the operations of a point do not know the others. A point at which
 * the record does not hold goes on to calculate with the others, but its results are not used. */
#include "replay.h"
#include "exact.h"
#include "sums.h"

#define Real double
#define CHOOSE(condition, yes, no) ((condition) ? (yes) : (no))
#define EACH(statement)                                                                \
    do {                                                                               \
        for (int l = 0; l < ABREAST; l++) {                                            \
            statement;                                                                 \
        }                                                                              \
    } while (0)
#define KEEP_IF(condition) EACH(holds[l] &= -(int64_t)(condition))

static inline int is_finite(double value)
{
    return value - value == 0.0;
}

/* The operations that call functions or need a list, for the points where the record holds */
static void one_by_one(const Record *record, const Operation *o,
                       double (*restrict v)[ABREAST], int count, int64_t *restrict holds)
{
    const int *list = record->operand + o->third;
    for (int l = 0; l < count; l++) {
        if (!holds[l])
            continue;
        double value = 0.0;
        int fine = 1;
        if (o->code == APPLIED) {
            const double x = v[o->first][l];
            value = python_function(o->third, x);
            fine = is_finite(x) && is_finite(value);
        } else if (o->code == POWERED) {
            fine = python_power(v[o->first][l], v[o->second][l], &value);
        } else if (o->code == REMAINDER) {
            fine = python_remainder(v[o->first][l], v[o->second][l], &value);
        } else if (o->code == FLOORED) {
            fine = python_floor_division(v[o->first][l], v[o->second][l], &value);
        } else if (o->code == DIRECTION) {
            fine = is_finite(v[o->first][l]) && is_finite(v[o->second][l]);
            value = fine ? library_atan2(v[o->first][l], v[o->second][l]) : 0.0;
        } else { /* LENGTH */
            double few[8];
            fine = list[0] <= 8;
            for (int k = 0; fine && k < list[0]; k++) {
                few[k] = v[list[1 + k]][l];
                fine = is_finite(few[k]);
            }
            value = fine ? python_length(few, list[0]) : -1.0;
            fine = value >= 0.0 && value <= DBL_MAX;
        }
        if (fine)
            v[o->out][l] = value;
        else
            holds[l] = 0;
    }
}

/* The sum of some numbers for each point, as math.fsum forms it */
FOR_THIS_PROCESSOR
static void summed(const int *list, const double (*restrict v)[ABREAST],
                   double *restrict found, int count, int64_t *restrict holds)
{
    double s[ABREAST] = {0.0}, c[ABREAST] = {0.0}, a[ABREAST] = {0.0};
    int64_t fine[ABREAST];
    EACH(fine[l] = -1);
    for (int k = 0; k < list[0]; k++) {
        const double *restrict x = v[list[1 + k]];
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
            row[k] = v[list[1 + k]][l];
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
FOR_THIS_PROCESSOR
static void summed_in_turn(const int *list, const double (*restrict v)[ABREAST],
                           double *restrict found)
{
    double total[ABREAST], rest[ABREAST] = {0.0};
    const double *restrict start = v[list[1]];
    EACH(total[l] = start[l]);
    for (int k = 1; k < list[0]; k++) {
        const double *restrict x = v[list[1 + k]];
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

FOR_THIS_PROCESSOR
int run_abreast(const Record *record, double (*restrict v)[ABREAST], int count,
                int64_t *restrict holds)
{
    const Operation *o = record->operation, *end = o + record->operations;
    for (; o < end; o++) {
        /* The result may take the place of an operand. */
        const double *x = v[o->first], *y = v[o->second];
        double *out = v[o->out];
        switch ((enum replayed)o->code) {
        case PLUS: EACH(out[l] = x[l] + y[l]); break;
        case MINUS: EACH(out[l] = x[l] - y[l]); break;
        case TIMES: EACH(out[l] = x[l] * y[l]); break;
        case OVER:
            KEEP_IF(y[l] != 0.0);
            EACH(out[l] = x[l] / y[l]);
            break;
        case NEGATIVE: EACH(out[l] = -x[l]); break;
        case ABSOLUTE: EACH(out[l] = fabs(x[l])); break;
        case ACCUMULATED: {
            const double *z = v[o->third];
            EACH(out[l] = y[l] == 0.0 ? x[l] : x[l] + y[l] * z[l]);
            break;
        }
        case SUMMED: {
            double found[ABREAST] = {0.0};
            summed(record->operand + o->third, (const double(*)[ABREAST])v, found, count, holds);
            memcpy(out, found, sizeof found);
            break;
        }
        case SUMMED_IN_TURN: {
            double found[ABREAST];
            summed_in_turn(record->operand + o->third, (const double(*)[ABREAST])v, found);
            memcpy(out, found, sizeof found);
            break;
        }
        case POWERED:
        case APPLIED:
        case DIRECTION:
        case REMAINDER:
        case FLOORED:
        case LENGTH: one_by_one(record, o, v, count, holds); break;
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
    }
    return some_hold(holds, count);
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

Py_ssize_t run_columns(PyObject *records, const double *x, Py_ssize_t size, Py_ssize_t wide,
                       double *found, double *room)
{
    double(*v)[ABREAST] = (double(*)[ABREAST])room;
    Py_ssize_t front = 0; /* the record that held at most points of the last block */
    for (Py_ssize_t start = 0; start < size; start += ABREAST) {
        const int count = size - start < ABREAST ? (int)(size - start) : ABREAST;
        int64_t open[ABREAST], holds[ABREAST];
        int left = count, most = 0;
        Py_ssize_t best = front;
        EACH(open[l] = l < count ? -1 : 0);
        for (Py_ssize_t r = 0; left > 0 && r < PyTuple_GET_SIZE(records); r++) {
            const Py_ssize_t which = r == 0 ? front : r - (r <= front);
            const Record *record = (const Record *)PyTuple_GET_ITEM(records, which);
            for (Py_ssize_t i = 0; i < record->inputs; i++)
                for (int l = 0; l < ABREAST; l++)
                    v[i][l] = x[i * wide + start + (l < count ? l : 0)];
            for (Py_ssize_t k = 0; k < record->constants; k++)
                EACH(v[record->inputs + k][l] = record->constant[k]);
            memcpy(holds, open, sizeof holds);
            const int held = run_abreast(record, v, count, holds);
            if (held == 0)
                continue;
            for (Py_ssize_t j = 0; j < record->outputs; j++)
                for (int l = 0; l < count; l++)
                    if (holds[l])
                        found[j * wide + start + l] = v[record->output[j]][l];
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
