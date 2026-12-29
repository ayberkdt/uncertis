/* Points of the unit cube, rows of random numbers and the proposals of Markov chains, with
 * the bits of uncertis.core._draws, uncertis.uq.sampling.designs and
 * uncertis.engineering.reliability._levels.
 *
 * Kernels that draw get the state of a generator of Python as their first argument, and return
 * the state at the end behind their result. The last two arguments of most of them are the
 * numbers of rows and of columns. */
#include "twister.h"

#define MOST_COLUMNS 10000
#define MOST_NUMBERS ((Py_ssize_t)1 << 40)
#define LEAST 0x1p-53

/* A coordinate as open_unit_row returns it: min(max(value, 2^-53), 1 - 2^-53) */
static inline double inside(double value)
{
    const double raised = LEAST > value ? LEAST : value;
    return 1.0 - LEAST < raised ? 1.0 - LEAST : raised;
}

/* The numbers of rows and columns of a table */
static int load_shape(PyObject *const *sizes, Table *table)
{
    table->at = NULL;
    return load_count(sizes[0], &table->rows) && load_count(sizes[1], &table->columns) &&
           table->columns >= 1 && table->columns <= MOST_COLUMNS &&
           table->rows <= MOST_NUMBERS / table->columns;
}

/* (found, state of the generator); takes over the reference to ``found`` */
static PyObject *with_state(PyObject *found, const Twister *twister)
{
    PyObject *state = found == NULL ? NULL : made_state(twister);
    PyObject *both = state == NULL ? NULL : PyTuple_Pack(2, found, state);
    Py_XDECREF(found);
    Py_XDECREF(state);
    return both;
}

/* Put the next row into a tuple. 0 with an exception if there is no memory or if the user
 * wants to stop. */
static int put_row(PyObject *found, Py_ssize_t k, const double *row, Py_ssize_t columns,
                   double *work, double more)
{
    PyObject *made = go_on(work, more) ? vector_to_tuple(row, columns) : NULL;
    if (made == NULL)
        return 0;
    PyTuple_SET_ITEM(found, k, made);
    return 1;
}

/* (state, rows, columns): rows of random() inside of the interval */
static PyObject *run_uniform_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table table;
    Twister twister;
    if (names != NULL || count != 3 || !load_shape(args + 1, &table) ||
        !load_state(&twister, args[0]))
        return NULL;
    double *row = doubles(table.columns), work = 0.0;
    PyObject *found = row == NULL ? NULL : PyTuple_New(table.rows);
    for (Py_ssize_t k = 0; found != NULL && k < table.rows; k++) {
        for (Py_ssize_t i = 0; i < table.columns; i++)
            row[i] = inside(uniform(&twister));
        if (!put_row(found, k, row, table.columns, &work, 5.0 * (double)table.columns))
            Py_CLEAR(found);
    }
    PyMem_Free(row);
    return with_state(found, &twister);
}

/* (state, centre, rows, columns): rows of gauss(0.0, 1.0), with a centre added if it is not
 * None */
static PyObject *run_normal_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table table;
    Twister twister;
    if (names != NULL || count != 4 || !load_shape(args + 2, &table) ||
        !load_state(&twister, args[0]))
        return NULL;
    double *row = doubles(2 * table.columns), work = 0.0;
    if (row == NULL)
        return NULL;
    double *centre = row + table.columns;
    const int shifts = args[1] != Py_None;
    PyObject *found = NULL;
    if (!shifts || load_vector(args[1], table.columns, centre, 0))
        found = PyTuple_New(table.rows);
    for (Py_ssize_t k = 0; found != NULL && k < table.rows; k++) {
        for (Py_ssize_t i = 0; i < table.columns; i++) {
            row[i] = gauss(&twister, 0.0, 1.0);
            if (shifts)
                row[i] += centre[i];
        }
        if (!put_row(found, k, row, table.columns, &work, 20.0 * (double)table.columns))
            Py_CLEAR(found);
    }
    PyMem_Free(row);
    return with_state(found, &twister);
}

/* (state, rows, columns): gauss(0.0, 1.0) and random() in turns, as rows of the first and
 * rows of the second */
static PyObject *run_paired_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table table;
    Twister twister;
    if (names != NULL || count != 3 || !load_shape(args + 1, &table) ||
        !load_state(&twister, args[0]))
        return NULL;
    double *row = doubles(2 * table.columns), work = 0.0;
    PyObject *normal = row == NULL ? NULL : PyTuple_New(table.rows);
    PyObject *other = normal == NULL ? NULL : PyTuple_New(table.rows);
    int fine = other != NULL;
    for (Py_ssize_t k = 0; fine && k < table.rows; k++) {
        for (Py_ssize_t i = 0; i < table.columns; i++) {
            row[i] = gauss(&twister, 0.0, 1.0);
            row[table.columns + i] = uniform(&twister);
        }
        fine = put_row(normal, k, row, table.columns, &work, 25.0 * (double)table.columns) &&
               put_row(other, k, row + table.columns, table.columns, &work, 0.0);
    }
    PyMem_Free(row);
    PyObject *found = fine ? PyTuple_Pack(2, normal, other) : NULL;
    Py_XDECREF(normal);
    Py_XDECREF(other);
    return with_state(found, &twister);
}

/* Rows of a table that is stored column after column; ``row`` is room for one of them. */
static PyObject *rows_of_columns(const double *column, double *row, Py_ssize_t size,
                                 Py_ssize_t dimension, double *work)
{
    PyObject *found = PyTuple_New(size);
    for (Py_ssize_t k = 0; found != NULL && k < size; k++) {
        for (Py_ssize_t i = 0; i < dimension; i++)
            row[i] = column[i * size + k];
        if (!put_row(found, k, row, dimension, work, 5.0 * (double)dimension))
            Py_CLEAR(found);
    }
    return found;
}

/* (state, centered, points, dimension): a Latin hypercube */
static PyObject *run_latin_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Table table;
    Twister twister;
    if (names != NULL || count != 4 || !PyBool_Check(args[1]) ||
        !load_shape(args + 2, &table) || table.rows < 1 || table.rows > INT32_MAX ||
        !load_state(&twister, args[0]))
        return NULL;
    const Py_ssize_t size = table.rows, dimension = table.columns;
    double *column = doubles((size + 1) * dimension), work = 0.0;
    uint32_t *stratum = PyMem_Malloc(sizeof(*stratum) * (size_t)size);
    int fine = column != NULL && stratum != NULL;
    for (Py_ssize_t i = 0; fine && i < dimension; i++) {
        for (Py_ssize_t k = 0; k < size; k++)
            stratum[k] = (uint32_t)k;
        for (Py_ssize_t k = size - 1; k > 0; k--) { /* shuffle() */
            const uint32_t j = below(&twister, (uint32_t)k + 1), kept = stratum[k];
            stratum[k] = stratum[j];
            stratum[j] = kept;
        }
        for (Py_ssize_t k = 0; k < size; k++) {
            const double within = args[1] == Py_True ? 0.5 : uniform(&twister);
            column[i * size + k] = inside(((double)stratum[k] + within) / (double)size);
        }
        fine = go_on(&work, 30.0 * (double)size);
    }
    PyObject *found =
        fine ? rows_of_columns(column, column + size * dimension, size, dimension, &work) : NULL;
    PyMem_Free(stratum);
    PyMem_Free(column);
    return with_state(found, &twister);
}

#define DIGITS 52 /* of a coordinate of a net in base two */
#define UNITS 0x1p-52

/* An integer below 2^DIGITS */
static int as_digits(PyObject *object, uint64_t *digits)
{
    if (!PyLong_CheckExact(object))
        return 0;
    const unsigned long long value = PyLong_AsUnsignedLongLong(object);
    if (value == (unsigned long long)-1 && PyErr_Occurred())
        PyErr_Clear();
    *digits = value;
    return value < (UINT64_C(1) << DIGITS);
}

/* A digital net in base two in the order of the Gray code */
typedef struct {
    Py_ssize_t dimension, skip, size;
    uint64_t *direction; /* one integer for each digit and axis */
    uint64_t *state;     /* the point that comes next */
} Net;

/* Read the directions and go to the first point that is wanted. The digits of its number
 * tell which directions it consists of. */
static int load_net(Net *net, PyObject *directions, PyObject *skip, PyObject *size)
{
    net->dimension = length_of(directions);
    net->direction = NULL;
    if (net->dimension < 1 || !load_count(skip, &net->skip) || !load_count(size, &net->size) ||
        (uint64_t)net->skip + (uint64_t)net->size >= (UINT64_C(1) << DIGITS))
        return 0;
    net->direction = PyMem_Calloc((size_t)net->dimension * (DIGITS + 1), sizeof(uint64_t));
    if (net->direction == NULL)
        return 0;
    net->state = net->direction + net->dimension * DIGITS;
    const uint64_t code = (uint64_t)net->skip ^ (uint64_t)net->skip >> 1;
    for (Py_ssize_t i = 0; i < net->dimension; i++) {
        PyObject *line = items_of(directions)[i];
        if (length_of(line) != DIGITS)
            return 0;
        for (int bit = 0; bit < DIGITS; bit++) {
            uint64_t *place = net->direction + bit * net->dimension + i;
            if (!as_digits(items_of(line)[bit], place))
                return 0;
            if (code >> bit & 1)
                net->state[i] ^= *place;
        }
    }
    return 1;
}

/* From the point number ``k`` to the next one: a single digit of its number changes */
static const uint64_t *next_directions(const Net *net, Py_ssize_t k)
{
    int changed = 0;
    for (uint64_t next = (uint64_t)k + 1; !(next & 1); next >>= 1)
        changed++;
    return net->direction + changed * net->dimension;
}

/* (directions, shifts, centre, skip, size): points of a net, each coordinate with some of
 * its digits turned; ``centre`` is added to all of them */
static PyObject *run_digital_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Net net;
    uint64_t centre;
    if (names != NULL || count != 5 || !as_digits(args[2], &centre) ||
        length_of(args[1]) != length_of(args[0]))
        return NULL;
    int fine = load_net(&net, args[0], args[3], args[4]);
    const Py_ssize_t dimension = net.dimension;
    double *row = fine ? doubles(dimension) : NULL, work = 0.0;
    uint64_t *shift = fine ? PyMem_Malloc(sizeof(*shift) * (size_t)dimension) : NULL;
    fine = row != NULL && shift != NULL;
    for (Py_ssize_t i = 0; fine && i < dimension; i++)
        fine = as_digits(items_of(args[1])[i], shift + i);
    PyObject *found = fine ? PyTuple_New(net.size) : NULL;
    for (Py_ssize_t k = 0; found != NULL && k < net.size; k++) {
        const uint64_t *change = next_directions(&net, net.skip + k);
        for (Py_ssize_t i = 0; i < dimension; i++) {
            row[i] = inside((double)((net.state[i] ^ shift[i]) + centre) * UNITS);
            net.state[i] ^= change[i];
        }
        if (!put_row(found, k, row, dimension, &work, 5.0 * (double)dimension))
            Py_CLEAR(found);
    }
    PyMem_Free(row);
    PyMem_Free(shift);
    PyMem_Free(net.direction);
    return found;
}

/* getrandbits(k) for k <= 64 */
static uint64_t random_bits(Twister *twister, int k)
{
    if (k <= 32)
        return k == 0 ? 0 : next_word(twister) >> (32 - k);
    const uint64_t low = next_word(twister);
    return low | (uint64_t)(next_word(twister) >> (64 - k)) << 32;
}

/* A coordinate with the scrambling of Owen: each of its first digits is turned or not by a
 * random digit that belongs to the digits before it, and the others are random. The random
 * digits that belong to k digits begin at 2^k - 1; 0: not drawn yet, else 1 more. */
static uint64_t scrambled(Twister *twister, unsigned char *turned, uint64_t value, int digits)
{
    uint64_t result = 0;
    value >>= DIGITS - digits;
    for (int k = 0; k < digits; k++) {
        unsigned char *node = turned + ((size_t)1 << k) - 1 + (size_t)(value >> (digits - k));
        if (*node == 0)
            *node = (unsigned char)(1 + random_bits(twister, 1));
        result = result << 1 | ((value >> (digits - 1 - k) & 1) ^ (*node - 1u));
    }
    return result << (DIGITS - digits) | random_bits(twister, DIGITS - digits);
}

/* (state, directions, digits, skip, size): points of a net with this scrambling. The
 * generator serves one axis after the other. */
static PyObject *run_owen_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    Net net;
    Py_ssize_t digits;
    Twister twister;
    if (names != NULL || count != 5 || !load_count(args[2], &digits) || digits < 1 ||
        digits > 26 || !load_state(&twister, args[0]))
        return NULL;
    int fine = load_net(&net, args[1], args[3], args[4]);
    const Py_ssize_t dimension = net.dimension, size = net.size;
    double *column = fine ? doubles((size + 1) * dimension) : NULL, work = 0.0;
    unsigned char *turned = column != NULL ? PyMem_Malloc((size_t)1 << digits) : NULL;
    fine = turned != NULL;
    for (Py_ssize_t i = 0; fine && i < dimension; i++) {
        uint64_t value = net.state[i];
        memset(turned, 0, (size_t)1 << digits);
        for (Py_ssize_t k = 0; k < size; k++) {
            const uint64_t digit = scrambled(&twister, turned, value, (int)digits);
            column[i * size + k] = inside((double)digit * UNITS);
            value ^= next_directions(&net, net.skip + k)[i];
        }
        fine = go_on(&work, 5.0 * (double)digits * (double)size);
    }
    PyObject *found =
        fine ? rows_of_columns(column, column + size * dimension, size, dimension, &work) : NULL;
    PyMem_Free(turned);
    PyMem_Free(column);
    PyMem_Free(net.direction);
    return with_state(found, &twister);
}

/* One axis of a Halton sequence */
typedef struct {
    Py_ssize_t base, digits; /* how many digits are permuted; 0: no scrambling */
    double step, shift;      /* the width below the last digit, and what is added modulo 1 */
    uint32_t *turned;        /* one permutation of the digits after the other */
} Axis;

/* The permutations of an axis, or None */
static int load_permutations(Axis *axis, PyObject *table)
{
    if (table == Py_None)
        return 1;
    axis->digits = length_of(table);
    if (axis->digits < 1 || axis->digits > 64)
        return 0;
    axis->turned = PyMem_Malloc(sizeof(uint32_t) * (size_t)(axis->digits * axis->base));
    for (Py_ssize_t k = 0; axis->turned != NULL && k < axis->digits; k++) {
        PyObject *line = items_of(table)[k];
        if (length_of(line) != axis->base)
            return 0;
        for (Py_ssize_t j = 0; j < axis->base; j++) {
            Py_ssize_t digit;
            if (!load_count(items_of(line)[j], &digit) || digit >= axis->base)
                return 0;
            axis->turned[k * axis->base + j] = (uint32_t)digit;
        }
    }
    return axis->turned != NULL;
}

/* The digits of a number in reverse order behind the point, permuted if there is a table */
static double reversed_digits(const Axis *axis, uint64_t value)
{
    const uint64_t base = (uint64_t)axis->base;
    double result = 0.0, factor = 1.0 / (double)base;
    for (Py_ssize_t k = 0; axis->digits > 0 ? k < axis->digits : value > 0; k++) {
        uint64_t digit = value % base;
        value /= base;
        if (axis->digits > 0)
            digit = axis->turned[k * axis->base + (Py_ssize_t)digit];
        result += (double)digit * factor;
        factor /= (double)base;
    }
    return result;
}

/* (state, bases, tables, steps, shifts, skip, size): points of a Halton sequence. Only axes
 * with a table draw a number for each point; if there is none, the state may be None. */
static PyObject *run_halton_rows(PyObject *const *args, Py_ssize_t count, PyObject *names)
{
    const Py_ssize_t dimension = names == NULL && count == 7 ? length_of(args[1]) : -1;
    Py_ssize_t skip, size;
    Twister twister;
    if (dimension < 1 || length_of(args[2]) != dimension || !load_count(args[5], &skip) ||
        !load_count(args[6], &size) || size > MOST_NUMBERS || skip > MOST_NUMBERS)
        return NULL;
    double *row = doubles(3 * dimension), work = 0.0;
    if (row == NULL)
        return NULL;
    double *steps = row + dimension, *shifts = steps + dimension;
    Axis *axis = PyMem_Calloc((size_t)dimension, sizeof(*axis));
    int fine = axis != NULL && load_vector(args[3], dimension, steps, 1) &&
               load_vector(args[4], dimension, shifts, 1);
    int draws = 0;
    for (Py_ssize_t i = 0; fine && i < dimension; i++) {
        axis[i].step = steps[i];
        axis[i].shift = shifts[i];
        fine = load_count(items_of(args[1])[i], &axis[i].base) && axis[i].base >= 2 &&
               axis[i].base <= 100000 && load_permutations(axis + i, items_of(args[2])[i]);
        draws |= axis[i].digits > 0;
    }
    if (args[0] == Py_None)
        fine = fine && !draws;
    else
        fine = fine && load_state(&twister, args[0]);
    PyObject *found = fine ? PyTuple_New(size) : NULL;
    for (Py_ssize_t k = 0; found != NULL && k < size; k++) {
        for (Py_ssize_t i = 0; i < dimension; i++) {
            double value = reversed_digits(axis + i, (uint64_t)(skip + k));
            if (axis[i].digits > 0)
                value += uniform(&twister) * axis[i].step;
            value += axis[i].shift;
            row[i] = inside(value - floor(value)); /* value % 1.0: both are exact */
        }
        if (!put_row(found, k, row, dimension, &work, 100.0 * (double)dimension))
            Py_CLEAR(found);
    }
    for (Py_ssize_t i = 0; axis != NULL && i < dimension; i++)
        PyMem_Free(axis[i].turned);
    PyMem_Free(axis);
    PyMem_Free(row);
    if (args[0] != Py_None)
        return with_state(found, &twister);
    PyObject *both = found == NULL ? NULL : PyTuple_Pack(2, found, Py_None);
    Py_XDECREF(found);
    return both;
}

/* (states, normal, correlations, spreads): rho x + sigma z for each coordinate, where the
 * rows of ``normal`` belong to the states */
static PyObject *run_conditional_moves(PyObject *const *args, Py_ssize_t count,
                                       PyObject *names)
{
    Table states, normal;
    if (names != NULL || count != 4 || !load_table(args[0], &states, 1))
        return NULL;
    const Py_ssize_t columns = states.columns;
    double *rho = doubles(3 * columns), work = 0.0;
    if (rho == NULL) {
        PyMem_Free(states.at);
        return NULL;
    }
    double *sigma = rho + columns, *row = sigma + columns;
    int fine = load_vector(args[2], columns, rho, 1) &&
               load_vector(args[3], columns, sigma, 1) && load_table(args[1], &normal, 1);
    PyObject *found = NULL;
    if (fine && normal.rows == states.rows && normal.columns == columns)
        found = PyTuple_New(states.rows);
    for (Py_ssize_t k = 0; found != NULL && k < states.rows; k++) {
        const double *x = states.at + k * columns, *z = normal.at + k * columns;
        for (Py_ssize_t i = 0; i < columns; i++)
            row[i] = rho[i] * x[i] + sigma[i] * z[i];
        if (!put_row(found, k, row, columns, &work, 5.0 * (double)columns))
            Py_CLEAR(found);
    }
    if (fine)
        PyMem_Free(normal.at);
    PyMem_Free(rho);
    PyMem_Free(states.at);
    return found;
}

/* (states, normal, chances, spread): x + spread z for each coordinate where the chance is
 * below the quotient of the normal densities, and x elsewhere */
static PyObject *run_metropolis_moves(PyObject *const *args, Py_ssize_t count,
                                      PyObject *names)
{
    Table table[3] = {{0}};
    double spread, work = 0.0;
    int fine = names == NULL && count == 4 && load_number(args[3], &spread);
    for (int t = 0; fine && t < 3; t++)
        fine = load_table(args[t], table + t, 1) && table[t].rows == table[0].rows &&
               table[t].columns == table[0].columns;
    const Py_ssize_t columns = table[0].columns;
    double *row = fine ? doubles(columns) : NULL;
    PyObject *found = row != NULL ? PyTuple_New(table[0].rows) : NULL;
    for (Py_ssize_t k = 0; found != NULL && k < table[0].rows; k++) {
        const double *x = table[0].at + k * columns, *z = table[1].at + k * columns;
        const double *chance = table[2].at + k * columns;
        int bounded = 1;
        for (Py_ssize_t i = 0; i < columns; i++) {
            const double trial = x[i] + spread * z[i];
            const double exponent = 0.5 * (x[i] * x[i] - trial * trial);
            bounded &= exponent < 709.0; /* otherwise math.exp may raise an error */
            row[i] = chance[i] < library_exp(exponent) ? trial : x[i];
        }
        if (!bounded || !put_row(found, k, row, columns, &work, 20.0 * (double)columns))
            Py_CLEAR(found);
    }
    PyMem_Free(row);
    for (int t = 0; t < 3; t++)
        PyMem_Free(table[t].at);
    return found;
}

const KernelEntry design_kernels[] = {
    {"uniform_rows", run_uniform_rows, 2},
    {"normal_rows", run_normal_rows, 2},
    {"paired_rows", run_paired_rows, 2},
    {"latin_rows", run_latin_rows, 2},
    {"digital_rows", run_digital_rows, 2},
    {"owen_rows", run_owen_rows, 2},
    {"halton_rows", run_halton_rows, 3},
    {"conditional_moves", run_conditional_moves, 2},
    {"metropolis_moves", run_metropolis_moves, 2},
    {NULL, NULL},
};
