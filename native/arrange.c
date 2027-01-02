/* The operations of a record in another order, so that equal ones stand together.
 *
 * A loop over one kind of operation needs no decision for every operation, and the processor
 * can start the next ones before the first is ready. A function that goes through data does
 * the same for every datum, so its record consists of a few long runs then. An operation
 * still follows those that form its operands. That is all that matters for the results.
 *
 * Every result gets a place of its own, one after the other. Calls of Python functions and of
 * other records stay behind everything that stood in front of them, and what a comparison
 * needs comes first, so that a record that does not hold is given up early. */

#include "replay.h"

/* So many operations are looked at together. The results that wait for others stay in the
 * nearest memory then. */
#define WINDOW 4096
#define FUNCTIONS_APART 64
#define KINDS (REPLAYED + FUNCTIONS_APART)

typedef struct {
    int first[WINDOW + 1]; /* where the list of its readers begins */
    int fill[WINDOW];
    int waits[WINDOW]; /* for so many operands of this window; -1: it has its turn */
    int next[WINDOW];  /* among the operations of its kind that are ready */
    int kind[WINDOW];
    int order[WINDOW];
    int start[WINDOW + 1]; /* of its operands in ``read`` */
    int id[WINDOW];        /* of its first result */
    char wanted[WINDOW];   /* whether a comparison needs it */
    int head[KINDS], tail[KINDS], ready[KINDS];
} Desk;

static int has_a_list(const Operation *o)
{
    return o->code >= SUMMED && o->code <= STEP_INSIDE;
}

static int stays(const Operation *o)
{
    return o->code == CALLED_FUNCTION || o->code == STEP_INSIDE;
}

/* The list of an operation begins with its length, for some with the number of what is called
 * as well. */
static int before_the_list(const Operation *o)
{
    return stays(o) ? 2 : 1;
}

static int operands_of(const Record *record, const Operation *o)
{
    return has_a_list(o) ? record->operand[o->third] : o->code == ACCUMULATED ? 3 : 2;
}

static int operand_at(const Record *record, const Operation *o, int k)
{
    if (has_a_list(o))
        return record->operand[o->third + before_the_list(o) + k];
    return k == 0 ? o->first : k == 1 ? o->second : o->third;
}

static int results_from(const Record *record, const Operation *o)
{
    if (o->code != STEP_INSIDE)
        return o->code < IF_LESS;
    PyObject *called = PyTuple_GET_ITEM(record->called, record->operand[o->third + 1]);
    return (int)((Paths *)called)->outputs;
}

static void make_ready(Desk *desk, int k)
{
    const int kind = desk->kind[k];
    if (desk->head[kind] < 0)
        desk->head[kind] = k;
    else
        desk->next[desk->tail[kind]] = k;
    desk->tail[kind] = k;
    desk->next[k] = -1;
    desk->ready[kind]++;
}

/* A comparison that is ready, or else the kind with the most operations that are; -1 if there
 * are none */
static int next_kind(const Desk *desk)
{
    int best = -1, most = 0;
    for (int kind = IF_LESS; kind < REPLAYED; kind++)
        if (desk->ready[kind] > 0)
            return kind;
    for (int kind = 0; kind < KINDS; kind++)
        if (desk->ready[kind] > most) {
            most = desk->ready[kind];
            best = kind;
        }
    return best;
}

/* The turns of ``count`` operations, none of which stays. ``read``: for every operand the
 * operation of the window that forms it, or -1. ``reader`` is room for as many numbers. */
static void order_window(Desk *desk, int count, const int *read, int *reader)
{
    memset(desk->first, 0, sizeof(int) * (size_t)(count + 1));
    memset(desk->wanted, 0, (size_t)count);
    for (int k = 0; k < count; k++) {
        desk->waits[k] = 0;
        for (int i = desk->start[k]; i < desk->start[k + 1]; i++)
            if (read[i] >= 0) {
                desk->waits[k]++;
                desk->first[read[i] + 1]++;
            }
    }
    for (int k = 0; k < count; k++) {
        desk->first[k + 1] += desk->first[k];
        desk->fill[k] = desk->first[k];
    }
    for (int k = 0; k < count; k++)
        for (int i = desk->start[k]; i < desk->start[k + 1]; i++)
            if (read[i] >= 0)
                reader[desk->fill[read[i]]++] = k;
    for (int k = count - 1; k >= 0; k--) {
        if (desk->kind[k] >= IF_LESS && desk->kind[k] < REPLAYED)
            desk->wanted[k] = 1;
        for (int i = desk->start[k]; desk->wanted[k] && i < desk->start[k + 1]; i++)
            if (read[i] >= 0)
                desk->wanted[read[i]] = 1;
    }
    int done = 0;
    for (int part = 1; part >= 0; part--) { /* what the comparisons need comes first */
        memset(desk->head, -1, sizeof desk->head);
        memset(desk->ready, 0, sizeof desk->ready);
        for (int k = 0; k < count; k++)
            if (desk->waits[k] == 0 && desk->wanted[k] == part)
                make_ready(desk, k);
        for (int kind = next_kind(desk); kind >= 0; kind = next_kind(desk))
            while (desk->head[kind] >= 0) {
                const int k = desk->head[kind];
                desk->head[kind] = desk->next[k];
                desk->ready[kind]--;
                desk->waits[k] = -1;
                desk->order[done++] = k;
                for (int i = desk->first[k]; i < desk->first[k + 1]; i++) {
                    const int other = reader[i];
                    if (--desk->waits[other] == 0 && desk->wanted[other] == part)
                        make_ready(desk, other);
                }
            }
    }
}

/* Where the numbers of a record are in the new order */
typedef struct {
    int *now;   /* for every old place the number of the result that is there */
    int *place; /* for every result its new place */
    int *maker; /* and the operation of the window that forms it, or -1 */
    int results, places, listed;
} Moves;

/* Write the operations of a window down in their new order. */
static void write_window(Record *record, const Operation *old, int count, const Desk *desk,
                         const int *ids, Moves *moves)
{
    for (int turn = 0; turn < count; turn++) {
        const int k = desk->order[turn];
        const Operation *o = old + k;
        const int *id = ids + desk->start[k], needs = desk->start[k + 1] - desk->start[k];
        Operation *into = record->arranged + (old - record->operation) + turn;
        *into = *o;
        if (has_a_list(o)) {
            const int before = before_the_list(o);
            into->third = moves->listed;
            for (int i = 0; i < before; i++)
                record->listed[moves->listed++] = record->operand[o->third + i];
            for (int i = 0; i < needs; i++)
                record->listed[moves->listed++] = moves->place[id[i]];
            into->first = into->second = 0;
        } else {
            into->first = moves->place[id[0]];
            into->second = moves->place[id[1]];
            if (needs == 3)
                into->third = moves->place[id[2]];
        }
        const int results = results_from(record, o);
        into->out = results > 0 ? moves->places : 0;
        for (int i = 0; i < results; i++)
            moves->place[desk->id[k] + i] = moves->places++;
        Run *run = record->run + record->runs - 1;
        if (record->runs == 0 || run->code != o->code) {
            run++;
            record->runs++;
            run->code = o->code;
        }
        run->stop = (int)(into - record->arranged) + 1;
    }
}

/* Whether an operation has a window of its own. A function must not be called in front of a
 * comparison that stood before it: it may have no result there. */
static int is_apart(const Operation *o)
{
    return stays(o);
}

/* Go through the record window by window. 0 if a place is read before it is written. */
static int go_through(Record *record, Desk *desk, Moves *moves, int *ids, int *read, int *reader,
                      Py_ssize_t most)
{
    const Operation *all = record->operation;
    for (Py_ssize_t start = 0; start < record->operations;) {
        int count = 0, operands = 0;
        while (start + count < record->operations && count < WINDOW) {
            const Operation *o = all + start + count;
            const int needs = operands_of(record, o), results = results_from(record, o);
            if (count > 0 && (is_apart(o) || operands + needs > most))
                break;
            desk->start[count] = operands;
            desk->kind[count] =
                o->code == APPLIED ? REPLAYED + o->third % FUNCTIONS_APART : o->code;
            for (int i = 0; i < needs; i++) {
                const int id = moves->now[operand_at(record, o, i)];
                if (id < 0)
                    return 0;
                ids[operands] = id;
                read[operands++] = moves->maker[id];
            }
            desk->id[count] = moves->results;
            for (int i = 0; i < results; i++) {
                moves->now[o->out + i] = moves->results;
                moves->maker[moves->results++] = count;
            }
            count++;
            if (is_apart(o))
                break;
        }
        desk->start[count] = operands;
        order_window(desk, count, read, reader);
        write_window(record, all + start, count, desk, ids, moves);
        for (int k = 0; k < count; k++)
            for (int i = 0; i < results_from(record, all + start + k); i++)
                moves->maker[desk->id[k] + i] = -1;
        start += count;
    }
    return 1;
}

int arrange(Record *record)
{
    const Py_ssize_t fixed = record->inputs + record->constants;
    Py_ssize_t results = fixed, most = 3 * WINDOW;
    for (Py_ssize_t k = 0; k < record->operations; k++) {
        const int needs = operands_of(record, record->operation + k);
        results += results_from(record, record->operation + k);
        most = needs > most ? needs : most;
    }
    if (results >= INT_MAX || record->operations >= INT_MAX)
        return 0;
    const size_t integer = sizeof(int), many = (size_t)record->operations + 1;
    record->arranged = PyMem_Malloc(sizeof(Operation) * many);
    record->run = PyMem_Malloc(sizeof(Run) * many);
    record->listed = PyMem_Malloc(integer * (size_t)(record->operands + 1));
    record->found = PyMem_Malloc(integer * (size_t)record->outputs);
    Desk *desk = PyMem_Malloc(sizeof(Desk));
    Moves moves = {.now = PyMem_Malloc(integer * (size_t)record->places),
                   .place = PyMem_Malloc(integer * (size_t)(results + 1)),
                   .maker = PyMem_Malloc(integer * (size_t)(results + 1)),
                   .results = (int)fixed,
                   .places = (int)fixed};
    int *room = PyMem_Malloc(3 * integer * (size_t)most);
    int fine = record->arranged != NULL && record->run != NULL && record->listed != NULL &&
               record->found != NULL && desk != NULL && moves.now != NULL &&
               moves.place != NULL && moves.maker != NULL && room != NULL;
    if (!fine)
        PyErr_NoMemory();
    for (Py_ssize_t k = 0; fine && k < record->places; k++)
        moves.now[k] = k < fixed ? (int)k : -1;
    for (Py_ssize_t k = 0; fine && k < results; k++) {
        moves.place[k] = k < fixed ? (int)k : -1;
        moves.maker[k] = -1;
    }
    record->runs = 0;
    fine = fine && go_through(record, desk, &moves, room, room + most, room + 2 * most, most);
    for (Py_ssize_t k = 0; fine && k < record->outputs; k++) {
        const int id = moves.now[record->output[k]];
        fine = id >= 0;
        record->found[k] = fine ? moves.place[id] : 0;
    }
    record->room = moves.places;
    PyMem_Free(desk);
    PyMem_Free(moves.now);
    PyMem_Free(moves.place);
    PyMem_Free(moves.maker);
    PyMem_Free(room);
    return fine;
}
