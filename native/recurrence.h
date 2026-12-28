/* The recurrences of Taylor coefficients for one solution, or for several at the same time.
 *
 * programs.c and flow.c include this file. Before that they say what these names mean:
 *
 *     Real             a number, or a vector with one number for every solution
 *     Truth            the result of a comparison of two of them
 *     CHOOSE(t, a, b)  a where t holds, else b
 *     NAME(name)       the name of a function in this version
 *
 * The operations and their order are the same in all versions, so every solution has the
 * bits that it would have alone. They are those of uncertis.numerics.autodiff.recurrences. */

/* A sum as the built-in sum forms it: from Python 3.12 on it keeps the errors. */
#if PY_VERSION_HEX >= 0x030C0000
#define PLUS_TERM(total, rest, term)                                                   \
    do {                                                                               \
        const Real p_ = (term), t_ = (total) + p_, z_ = t_ - (total);                  \
        (rest) += ((total) - (t_ - z_)) + (p_ - z_);                                   \
        (total) = t_;                                                                  \
    } while (0)
#define WITH_REST(total, rest)                                                         \
    CHOOSE(((rest) != 0.0) & ((rest) - (rest) == 0.0), (total) + (rest), (total))
#else
#define PLUS_TERM(total, rest, term) ((void)(rest), (total) += (term))
#define WITH_REST(total, rest) (total)
#endif

/* sum(map(mul, u, reversed(v))) for n >= 1 terms, where ``v`` points at the last one. The
 * built-in sum starts with the integer 0. */
static ALWAYS_INLINE Real NAME(sum_against)(const Real *u, const Real *v, Py_ssize_t n)
{
    Real total = 0.0 + u[0] * v[0], rest = {0.0};
    for (Py_ssize_t k = 1; k < n; k++)
        PLUS_TERM(total, rest, u[k] * v[-k]);
    return WITH_REST(total, rest);
}

/* The same if v is a number with zeros behind it */
static ALWAYS_INLINE Real NAME(sum_against_number)(const Real *u, Real v, Py_ssize_t n)
{
    Real total = 0.0 + (n == 1 ? u[0] * v : u[0] * 0.0), rest = {0.0};
    for (Py_ssize_t k = 1; k < n; k++)
        PLUS_TERM(total, rest, k == n - 1 ? u[k] * v : u[k] * 0.0);
    return WITH_REST(total, rest);
}

/* The coefficient k >= 1 of one operation. s holds the coefficients of all places, with
 * ``wide`` numbers for each. A place of a change holds k u_k at k - 1. ``lost`` tells where
 * Python has to look, because something is divided by zero. */
static ALWAYS_INLINE void NAME(extend)(const Step *step, Real *s, Py_ssize_t wide,
                                       Py_ssize_t k, const char *moving, Truth *lost)
{
    Real *w = s + step->out * wide;
    const Real *u = s + step->first * wide, *v = s + step->second * wide;
    const Real *x = s + step->third * wide, *y = s + step->fourth * wide;
    const double order = (double)k;
    switch ((enum operation)step->code) {
    case COPY: w[k] = u[k]; break;
    case ADD:
        w[k] = step->fixed == 1 ? v[k] : step->fixed == 2 ? u[k] : u[k] + v[k];
        break;
    case SUBTRACT:
        w[k] = step->fixed == 1 ? -v[k] : step->fixed == 2 ? u[k] : u[k] - v[k];
        break;
    case MULTIPLY:
        w[k] = step->fixed == 1   ? u[0] * v[k]
               : step->fixed == 2 ? u[k] * v[0]
                                  : NAME(sum_against)(u, v + k, k + 1);
        break;
    case DIVIDE:
        if (step->fixed == 2)
            w[k] = u[k] / v[0];
        else if (step->fixed == 1)
            w[k] = -(NAME(sum_against)(v + 1, w + k - 1, k) / v[0]);
        else
            w[k] = (u[k] - NAME(sum_against)(v + 1, w + k - 1, k)) / v[0];
        *lost |= v[0] == 0.0;
        break;
    case NEGATE: w[k] = -u[k]; break;
    case SQUARE:
        if (k == 1)
            w[1] = 2.0 * (u[0] * u[1]);
        else if (k % 2)
            w[k] = 2.0 * NAME(sum_against)(u, u + k, (k + 1) / 2) + 0.0;
        else
            w[k] = 2.0 * NAME(sum_against)(u, u + k, (k + 1) / 2) + u[k / 2] * u[k / 2];
        break;
    case SIZE:
        w[k] = CHOOSE(u[0] > 0.0, u[k], -u[k]);
        *lost |= (u[0] == 0.0) | (u[0] != u[0]);
        break;
    case SIGN: w[k] = 0.0 * u[k]; break;
    case CHANGE: w[k - 1] = order * u[k]; break;
    case ROOT:
        w[k] = k == 1 ? (u[1] - 0.0) / (2.0 * w[0])
                      : (u[k] - NAME(sum_against)(w + 1, w + k - 1, k - 1)) / (2.0 * w[0]);
        *lost |= w[0] == 0.0;
        break;
    case LOGARITHM: /* x: the change of the logarithm itself */
        w[k] = k == 1 ? (u[1] - 0.0) / u[0]
                      : (u[k] - NAME(sum_against)(x, u + k - 1, k - 1) / order) / u[0];
        *lost |= u[0] == 0.0;
        break;
    case EXPONENTIAL: /* x: the change of the argument */
        w[k] = NAME(sum_against)(x, w + k - 1, k) / order;
        break;
    case POWER: { /* x: the change of the argument, y: of the power itself */
        const Real first = step->number * NAME(sum_against)(x, w + k - 1, k);
        w[k] = (k == 1 ? first - 0.0 : first - NAME(sum_against)(y, u + k - 1, k - 1)) /
               (order * u[0]);
        *lost |= u[0] == 0.0;
        break;
    }
    case COMPOSED: /* v: the slope, x: the change of the argument */
        w[k] = step->fixed == 2 ? v[0] * u[k] : NAME(sum_against)(x, v + k - 1, k) / order;
        break;
    case ANGLE: { /* (u, x) and (v, y): pairs of a change and a slope; fixed: missing */
        const Real *changes[2] = {u, v}, *slopes[2] = {x, y};
        const int places[2] = {step->third, step->fourth};
        Real total = {0.0}, rest = {0.0};
        int parts = 0;
        for (int j = 0; j < 2; j++) {
            if (step->fixed & (1 << j))
                continue;
            const Real part = moving[places[j]]
                                  ? NAME(sum_against)(changes[j], slopes[j] + k - 1, k)
                                  : NAME(sum_against_number)(changes[j], slopes[j][0], k);
            if (parts++ == 0)
                total = 0.0 + part;
            else
                PLUS_TERM(total, rest, part);
        }
        w[k] = WITH_REST(total, rest) / order;
        break;
    }
    default: *lost |= 1; break;
    }
}

/* The coefficients 1 ... order of all places. The coefficient k of a slope divided by
 * k + 1 is the coefficient k + 1 of the state. */
static ALWAYS_INLINE void NAME(grow)(const Series *self, Real *s, Py_ssize_t order,
                                     Truth *lost)
{
    const Py_ssize_t wide = order + 1;
    if (self->states < 1)
        return;
    const Real nothing = 0.0 * s[self->state[0] * wide], zero = {0.0};
    for (Py_ssize_t k = 0; k < order; k++) {
        if (k > 0)
            for (Py_ssize_t j = 0; j < self->steps; j++)
                NAME(extend)(self->step + j, s, wide, k, self->moving, lost);
        for (Py_ssize_t j = 0; j < self->states; j++) {
            const int slope = self->slope[j];
            /* An operation on constants alone has no coefficient above zero. */
            s[self->state[j] * wide + k + 1] =
                k == 0 || self->moving[slope] ? s[slope * wide + k] / (double)(k + 1)
                                              : nothing;
        }
        if (self->clock >= 0) /* the time itself: t, 1, 0, 0, ... */
            s[self->clock * wide + k + 1] = zero + (k == 0 ? 1.0 : 0.0);
    }
}

#undef PLUS_TERM
#undef WITH_REST
