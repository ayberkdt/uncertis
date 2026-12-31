"""Bounds of reduced models that hold with rounding errors (ADR-0749).

The references are responses and variances in rational arithmetic, so they have no
rounding errors of their own.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction
from operator import mul

from uncertis.dynamics.reduction import (
    LinearSystem,
    balanced_truncation,
    memory_states,
    with_memory,
)
from uncertis.dynamics.reduction.balancing import _Balanced, _leading
from uncertis.numerics.linalg import solve_continuous_lyapunov
from uncertis.numerics.matrix_equations import StableForm, lyapunov_factor
from uncertis.numerics.matrix_equations._rounding import Motion
from uncertis.numerics.matrix_equations.columns import corrected_solutions

UNIT = 2.0**-53
Rows = list[list[Fraction]]


def rational(rows: object) -> Rows:
    """Return a plain matrix with its exact entries."""
    assert isinstance(rows, Sequence)
    return [[Fraction(v) for v in row] for row in rows]


def solution(rows: Rows, goals: Rows) -> Rows:
    """Solve linear equations for all columns of the right-hand side."""
    n = len(rows)
    work = [[*row, *goal] for row, goal in zip(rows, goals, strict=True)]
    for k in range(n):
        p = next(i for i in range(k, n) if work[i][k])
        work[k], work[p] = work[p], work[k]
        head = work[k][k]
        work[k] = [v / head for v in work[k]]
        for i in range(n):
            share = work[i][k]
            if i != k and share:
                work[i] = [x - share * y for x, y in zip(work[i], work[k], strict=True)]
    return [row[n:] for row in work]


def response(system: LinearSystem, w: float) -> tuple[Fraction, Fraction]:
    """Return both parts of ``G(i w)`` for one input and one output."""
    n = system.size
    one = [[float(i == j) for j in range(n)] for i in range(n)]
    minus = [[-v for v in row] for row in rational(system.state)]
    mass = [[Fraction(w) * v for v in r] for r in rational(system.mass or one)]
    # ``(i w M - A) (x + i y) = b``.
    rows = [[*p, *(-v for v in q)] for p, q in zip(minus, mass, strict=True)]
    rows += [[*q, *p] for p, q in zip(minus, mass, strict=True)]
    found = solution(rows, [*rational(system.inputs), *([[Fraction(0)]] * n)])
    c, x = rational(system.outputs)[0], [v for (v,) in found]
    direct = Fraction(system.feedthrough[0][0]) if system.feedthrough else Fraction(0)
    return (
        sum((u * v for u, v in zip(c, x[:n], strict=True)), direct),
        sum((u * v for u, v in zip(c, x[n:], strict=True)), Fraction(0)),
    )


def variance(system: LinearSystem) -> Fraction:
    """Return the variance of the only output for white noise."""
    b, c = rational(system.inputs), rational(system.outputs)[0]
    noise = [[p * q for (q,) in b] for (p,) in b]
    found = rational(
        solve_continuous_lyapunov(rational(system.state), noise, exact=True)
    )
    moved = [sum(v * u for v, u in zip(row, c, strict=True)) for row in found]
    return sum((u * v for u, v in zip(c, moved, strict=True)), Fraction(0))


def difference(full: LinearSystem, small: LinearSystem) -> LinearSystem:
    """Return the system whose output is the difference of two outputs."""
    a, b = rational(full.state), rational(small.state)
    return LinearSystem(
        [[*row, *([0.0] * len(b))] for row in a]
        + [[*([0.0] * len(a)), *row] for row in b],
        [*full.inputs, *small.inputs],
        [[*full.outputs[0], *(-v for v in small.outputs[0])]],
    )


def product(a: Rows, b: Rows) -> Rows:
    """Return the exact product of two matrices."""
    columns = [*zip(*b, strict=True)]
    return [
        [sum((x * y for x, y in zip(r, c, strict=True)), Fraction(0)) for c in columns]
        for r in a
    ]


def eliminated(whole: Rows, keep: int, count: int) -> Rows:
    """Return ``[A, B; C, D]`` if some states follow the others at once.

    ``whole`` has the rows and columns of the states before those of the outputs and
    inputs.
    """
    late = range(keep, count)
    stay = [k for k in range(len(whole)) if k not in late]
    into = [k for k in range(len(whole[0])) if k not in late]
    if not late:
        return whole
    parts = solution(
        [[whole[i][j] for j in late] for i in late],
        [[whole[i][j] for j in into] for i in late],
    )
    return [
        [
            whole[i][j] - sum(whole[i][m] * parts[k][p] for k, m in enumerate(late))
            for p, j in enumerate(into)
        ]
        for i in stay
    ]


def turned(rows: list[list[float]], k: int, back: bool) -> None:
    """Turn two rows of a matrix, and two of its columns the other way round."""
    if back:
        for row in rows:
            x, y = row[k : k + 2]
            row[k : k + 2] = 0.6 * x - 0.8 * y, 0.8 * x + 0.6 * y
    one, two = rows[k], rows[k + 1]
    rows[k] = [0.6 * x - 0.8 * y for x, y in zip(one, two, strict=True)]
    rows[k + 1] = [0.8 * x + 0.6 * y for x, y in zip(one, two, strict=True)]


def far_apart(stream: random.Random, most: int = 4) -> LinearSystem:
    """Return a system whose rates and sizes differ by many powers of ten."""
    n = stream.randint(2, most)
    rates = [10.0 ** stream.uniform(-4, 4) for _ in range(n)]
    a = [[-rates[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
    b, c = (
        [stream.gauss(0.0, 1.0) * 10.0 ** stream.uniform(-6, 0) for _ in range(n)]
        for _ in range(2)
    )
    kind = stream.randrange(3)
    if kind == 0:  # States that push others and get nothing back.
        for i in range(n):
            for j in range(i + 1, n):
                a[i][j] = stream.gauss(0.0, 1.0) * 10.0 ** stream.uniform(-2, 4)
    if kind == 1:  # The numbers of slow and of fast states are mixed.
        for k in range(n - 1):
            turned(a, k, True)
    return LinearSystem(a, [[v] for v in b], [c])


class Models(unittest.TestCase):
    """Errors, deviations and units of models."""

    def test_errors_are_below_their_bounds(self) -> None:
        """Also those of models with all states, which are rounding errors."""
        stream = random.Random(1)
        beyond = 0
        for trial in range(60):
            system = far_apart(stream)
            order, steady = stream.randint(1, system.size), stream.random() < 0.5
            try:
                found = balanced_truncation(system, order=order, steady=steady)
            except ValueError as error:
                self.assertRegex(str(error), "states matter")
                continue
            self.assertTrue(found.proved)
            rates = [abs(system.state[k][k]) for k in range(system.size)]  # type: ignore[index]
            errors = []
            for w in (0.0, *rates):
                pairs = zip(response(system, w), response(found.model, w), strict=True)
                errors.append(math.hypot(*(float(x - y) for x, y in pairs)))
            with self.subTest(trial=trial):
                self.assertLessEqual(max(errors), found.error)
            # The bound of the theorem alone, with the errors of the singular values.
            values = found.singular_values
            slack = 64.0 * system.size * UNIT * values[0]
            beyond += max(errors) > 2.0 * math.fsum(values[order:]) + slack
        self.assertGreater(beyond, 0)

    def test_changes_of_the_balanced_states(self) -> None:
        """The bound contains what errors of all columns of both bases change."""
        closest = {False: 0.0, True: 0.0}
        # In the last ones the states that follow the others move most.
        for trial in (*range(40), 98, 886, 964):
            stream = random.Random(trial)
            system, steady = far_apart(stream), trial % 2 == 1 or trial > 40
            assert isinstance(system.state, tuple)
            form = StableForm(system.state)
            states = _Balanced(system, form)
            keep = stream.randint(1, max(states.useful - steady, 1))
            found = states.cut(keep, steady)
            lost = found.error - states.bound(keep)
            count, move = states.useful if steady else keep, states.motion
            whole = states.cut(count, False)
            into = [move.unit * v for v in move.outside(move.deviations)]
            out = move.outside(move.turned(move.weights))
            columns = [
                [
                    Fraction(v)
                    + stream.choice((-1, 1)) * Fraction(e * u / math.sqrt(s))
                    for v, e, u in zip(c, into, form.units, strict=True)
                ]
                for c, s in zip(whole.lift, whole.singular_values, strict=False)
            ]
            rows = [
                [
                    Fraction(v)
                    + stream.choice((-1, 1)) * Fraction(e / u / math.sqrt(s))
                    for v, e, u in zip(c, out, form.units, strict=True)
                ]
                for c, s in zip(whole.restriction, whole.singular_values, strict=False)
            ]
            lift = [*map(list, zip(*columns, strict=True))]
            moved = product(rational(system.state), lift)
            table = [
                [*p, *q]
                for p, q in zip(
                    product(rows, moved),
                    product(rows, rational(system.inputs)),
                    strict=True,
                )
            ]
            table.append([*product(rational(system.outputs), lift)[0], Fraction(0)])
            table = eliminated(table, keep, count)
            near = LinearSystem(
                [r[:keep] for r in table[:keep]],
                [r[keep:] for r in table[:keep]],
                [table[keep][:keep]],
                [table[keep][keep:]],
            )
            for w in (0.0, 1e-3, 1.0, 1e3):
                pairs = zip(response(found.model, w), response(near, w), strict=True)
                change = math.hypot(*(float(x - y) for x, y in pairs))
                with self.subTest(trial=trial, w=w):
                    self.assertLessEqual(change, lost)
                closest[steady] = max(closest[steady], change / lost)
        self.assertGreater(min(closest.values()), 0.01)

    def test_products_have_all_digits(self) -> None:
        """Numbers of ``1e6`` in ``F T`` cancel for the slow states of a rod."""
        n = 12
        a = [
            [-2e6 if i == j else 1e6 * (abs(i - j) == 1) for j in range(n)]
            for i in range(n)
        ]
        system = LinearSystem(
            a, [[float(i < 2)] for i in range(n)], [[float(i > 9) for i in range(n)]]
        )
        found = balanced_truncation(system, order=3)
        lift = [*map(list, zip(*rational(found.lift), strict=True))]
        moved = product(rational(a), lift)
        exact = product(rational(found.restriction), moved)
        for i, row in enumerate(rational(found.model.state)):
            for j, value in enumerate(row):
                parts = zip(found.restriction[i], moved, strict=True)
                room = 2.0 * UNIT * math.fsum(abs(x * float(r[j])) for x, r in parts)
                self.assertLessEqual(float(abs(value - exact[i][j])), room)

    def test_deviations_are_between_their_bounds(self) -> None:
        """Those of the system, and that of the difference to the model."""
        stream = random.Random(2)
        # The simple bound for the rounding errors of a sum is too small for the last
        # ones.
        seeds = [stream.randrange(10**6) for _ in range(20)]
        for trial in (*seeds, 1425, 1131, 240, 719, 88, 679):
            stream = random.Random(trial)
            system = far_apart(stream, 3)
            order = stream.randint(1, 2)
            exact = math.sqrt(variance(system))
            ((low, high),) = system.noise_deviation()
            with self.subTest(trial=trial):
                self.assertLessEqual(low, exact * (1.0 + 2.0 * UNIT))
                self.assertGreaterEqual(high, exact * (1.0 - 2.0 * UNIT))
                try:
                    found = balanced_truncation(system, order=order)
                except ValueError:
                    continue
                assert found.noise_error is not None
                exact = math.sqrt(variance(difference(system, found.model)))
                self.assertLessEqual(exact, found.noise_error[0])

    def test_units_do_not_matter(self) -> None:
        """Metres and nanometres give the same singular values, models and bounds."""
        stream = random.Random(3)
        for trial in range(20):
            plain = far_apart(stream)
            assert isinstance(plain.state, tuple)
            sizes = [10.0 ** stream.randint(-9, 9) for _ in range(plain.size)]
            into, out = ([v for (v,) in plain.inputs], plain.outputs[0])
            if trial % 2:  # Numbers of the same size in the other units.
                into = [v / u for v, u in zip(into, sizes, strict=True)]
            plain = LinearSystem(plain.state, [[v] for v in into], [out])
            system = LinearSystem(
                [
                    [v * u / w for v, w in zip(row, sizes, strict=True)]
                    for row, u in zip(plain.state, sizes, strict=True)
                ],
                [[v * u] for v, u in zip(into, sizes, strict=True)],
                [[v / u for v, u in zip(out, sizes, strict=True)]],
            )
            one, two = (balanced_truncation(x, order=1) for x in (plain, system))
            for x, y in zip(one.singular_values, two.singular_values, strict=True):
                if x > 1e-9 * one.singular_values[0]:
                    self.assertAlmostEqual(y / x, 1.0, delta=1e-5)
            with self.subTest(trial=trial):
                self.assertAlmostEqual(two.error / one.error, 1.0, delta=1e-5)
            # The factor of the covariance has small errors in every unit.
            f, g = (lyapunov_factor(x.state, x.inputs) for x in (plain, system))  # type: ignore[arg-type]
            for p, q, u in zip(f, g, sizes, strict=True):
                length = math.hypot(*p)
                for x, y in zip(p, q, strict=True):
                    self.assertAlmostEqual(x / length, y / u / length, delta=1e-5)

    def test_a_mass_matrix_that_is_nearly_singular(self) -> None:
        """Matrices of Hilbert have a condition of 15,000 and 477,000."""
        for n in (4, 5):
            mass = [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]
            a = [[-float(i + 1) if i == j else 0.1 for j in range(n)] for i in range(n)]
            for i in range(n):
                for j in range(i):
                    a[i][j] = a[j][i]
            system = LinearSystem(
                a, [[1.0]] * n, [[float(i + 1) for i in range(n)]], None, mass
            )
            for order in (1, 2, n):
                found = balanced_truncation(system, order=order)
                for w in (0.0, 1.0, 30.0, 1e4):
                    pairs = zip(
                        response(system, w), response(found.model, w), strict=True
                    )
                    error = math.hypot(*(float(x - y) for x, y in pairs))
                    self.assertLessEqual(error, found.error)
                # ``S' M T = 1``.
                for i, test in enumerate(found.restriction):
                    for j, mode in enumerate(found.lift):
                        value = sum(
                            Fraction(test[k]) * Fraction(mass[k][m]) * Fraction(mode[m])
                            for k in range(n)
                            for m in range(n)
                        )
                        self.assertAlmostEqual(float(value), float(i == j), delta=1e-8)
            self.assertLess(found.error, 1e-7)

    def test_fast_and_slow_memories(self) -> None:
        """Rates from ``1e-3`` to ``1e5`` in one system leave the bounds small."""
        base = LinearSystem([[0.0, 1.0], [-4.0, 0.0]], [[0.0], [1.0]], [[1.0, 0.0]])
        memory = memory_states(0.5, (1e-3, 1e4), 1e-5)
        full = with_memory(base, memory, [[0.0], [-0.6]], [[0.0, 1.0]])
        found = balanced_truncation(full, tolerance=1e-5)
        self.assertLessEqual(found.error, 1e-5)
        least = 2.0 * math.fsum(found.singular_values[found.order :])
        self.assertLess(found.error - least, 1e-6)

    def test_rounding_errors_that_could_make_a_system_unstable(self) -> None:
        """There is no bound then, and nothing is called proved."""
        a = [[-100.0, 0.0], [0.0, -1e-13]]
        turned(a, 0, True)
        system = LinearSystem(a, [[1.0], [2.0]], [[1.0, 1.0]])
        found = balanced_truncation(system, order=1)
        self.assertFalse(found.proved)
        self.assertIsNone(found.noise_error)
        self.assertEqual(system.noise_deviation(), ((0.0, math.inf),))
        with self.assertRaisesRegex(ValueError, "cannot be reached"):
            balanced_truncation(system, tolerance=1e30)

    def test_a_space_that_is_complete(self) -> None:
        """What is left of these columns lies in the space of the others."""
        rates = [[2067.7055725922773, -186.8141406971311, -64.00533862667602]]
        rates += [[51.6169491331091, -4.400417775678461, -2.3669679458475583]]
        equal = [
            [0.10970740090207148, 0.05554310438908683, -0.16202825288235173],
            [0.028713732083848312, 0.02723123537715982, 0.039297190820965854],
            [0.04013786545254364, 0.03758171592590418, 0.056802569831060565],
        ]
        for row, v in zip(equal, (-3.343e-3, 7.900e-6, 3.455e-5), strict=True):
            row.append(v)
        for rows in (rates, equal):
            space, rest = _leading([*rows, [0.0] * len(rows[0])])
            self.assertEqual(len(space), len(rows))
            self.assertLess(rest, 1e-15 * max(map(abs, rows[0])))
            for i, p in enumerate(space):
                for j, q in enumerate(space):
                    self.assertAlmostEqual(math.fsum(map(mul, p, q)), float(i == j))

    def test_a_model_that_is_not_stable(self) -> None:
        """Half of a mode that is nearly undamped cannot follow at once."""
        a = [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        a += [[-1.0, 0.0, -2e-8, 0.0], [0.0, -100.0, 0.0, -2e-7]]
        b = [[0.0], [0.0], [1.0], [1.0]]
        system = LinearSystem(a, b, [[1.0, 1.0, 0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "3 states unstable"):
            balanced_truncation(system, order=3, steady=True)
        # The search for a tolerance passes this number by.
        three = balanced_truncation(system, order=3)
        two = balanced_truncation(system, order=2, steady=True)
        self.assertLess(three.error, two.error)
        goal = 0.5 * (three.error + two.error)
        found = balanced_truncation(system, tolerance=goal, steady=True)
        self.assertEqual(found.order, 4)


class Motions(unittest.TestCase):
    """Bounds of the states against responses at many frequencies."""

    def systems(self, count: int, seed: int) -> list[LinearSystem]:
        """Return systems with one input and one output."""
        stream = random.Random(seed)
        return [far_apart(stream) for _ in range(count)]

    def places(self, system: LinearSystem) -> list[float]:
        """Return frequencies between the slowest and the fastest rate."""
        return [0.0, *(10.0 ** (0.5 * k) for k in range(-10, 11))]

    def test_states_and_outputs(self) -> None:
        """The responses are below the bounds, and not far below all of them."""
        closest = [0.0, 0.0]
        for system in self.systems(25, 4):
            n = system.size
            assert isinstance(system.state, tuple)
            one = [[float(i == j) for j in range(n)] for i in range(n)]
            form = StableForm(system.state)
            bounds = Motion(form, system.inputs, system.outputs).sizes
            sides = (
                LinearSystem(system.state, system.inputs, one),
                LinearSystem(system.state, one, system.outputs),
            )
            for k, (side, found) in enumerate(zip(sides, bounds, strict=True)):
                for w in self.places(system):
                    rows = side.transfer(1j * w)
                    values = [v for row in rows for v in row]
                    for value, bound in zip(values, found, strict=True):
                        self.assertLessEqual(abs(value), bound * (1.0 + 1e-9))
                        closest[k] = max(closest[k], abs(value) / bound)
        self.assertGreater(min(closest), 0.5)

    def test_signals_on_all_states(self) -> None:
        """Both ways to bound the answer, for signals of very different size."""
        stream = random.Random(5)
        for system in self.systems(25, 5):
            n = system.size
            assert isinstance(system.state, tuple)
            pushes = [10.0 ** stream.uniform(-6, 0) for _ in range(n)]
            form = StableForm(system.state)
            motion = Motion(form, system.inputs, system.outputs)
            signals = [[v * (i == j) for j in range(n)] for i, v in enumerate(pushes)]
            one = [[float(i == j) for j in range(n)] for i in range(n)]
            side = LinearSystem(system.state, signals, one)
            for careful in (False, True):
                found = motion.answer(pushes, careful)
                for w in self.places(system):
                    for row, bound in zip(side.transfer(1j * w), found, strict=True):
                        total = math.fsum(map(abs, row))
                        self.assertLessEqual(total, bound * (1.0 + 1e-9))

    def test_changes_of_the_matrix(self) -> None:
        """What is called lost covers changes of every entry, and is not much more."""
        stream = random.Random(6)
        closest = [0.0, 0.0]
        for system in self.systems(25, 6):
            assert isinstance(system.state, tuple)
            motion = Motion(StableForm(system.state), system.inputs, system.outputs)
            lost, safe = motion.lost
            (blurred,), calm = motion.blurred(system.outputs)
            self.assertTrue(safe and calm)
            exact = math.sqrt(variance(system))
            for _ in range(4):
                near = LinearSystem(
                    [
                        [v * (1.0 + stream.choice((-1, 1)) * motion.unit) for v in row]
                        for row in system.state
                    ],
                    system.inputs,
                    system.outputs,
                )
                for w in (0.0, 1e-2, 1.0, 1e2):
                    pairs = zip(response(system, w), response(near, w), strict=True)
                    change = math.hypot(*(float(x - y) for x, y in pairs))
                    self.assertLessEqual(change, lost)
                    closest[0] = max(closest[0], change / lost)
                change = abs(math.sqrt(variance(near)) - exact)
                self.assertLessEqual(change, blurred)
                closest[1] = max(closest[1], change / blurred)
        self.assertGreater(min(closest), 0.02)

    def test_a_form_of_another_matrix(self) -> None:
        """What a triangular form does not reproduce of its matrix is noticed."""
        a = [[-3.0, 1.0, 0.5], [0.0, -1.0, 2.0], [0.0, 0.0, -0.25]]
        system = LinearSystem(a, [[1.0], [0.5], [2.0]], [[1.0, 1.0, 1.0]])
        for k in range(3):
            for change in (1e-9, 1e-4, -1e-4):
                form = StableForm(a)
                place = max(range(3), key=lambda i: abs(form.unitary[i][k]))
                self.assertEqual(abs(form.unitary[place][k]), 1.0)
                form.triangular[k][k] += change
                near = [list(row) for row in a]
                near[place][place] += change
                other = LinearSystem(near, system.inputs, system.outputs)
                motion = Motion(form, system.inputs, system.outputs)
                pairs = zip(response(system, 0.0), response(other, 0.0), strict=True)
                lost, safe = motion.lost
                self.assertTrue(safe)
                gap = math.hypot(*(float(x - y) for x, y in pairs))
                self.assertLessEqual(gap, lost)
                gap = abs(math.sqrt(variance(system)) - math.sqrt(variance(other)))
                self.assertLessEqual(gap, motion.blurred(system.outputs)[0][0])

    def test_outputs_in_different_units(self) -> None:
        """A small output does not get the errors of a large one."""
        a = [[-1.0, 0.5], [0.0, -2.0]]
        form = StableForm(a)
        motion = Motion(form, [[1.0], [1.0]], [[1.0, 0.0], [0.0, 1e-12]])
        (large, small, nothing), safe = motion.blurred(
            [[1.0, 0.0], [0.0, 1e-12], [0.0, 0.0]]
        )
        self.assertTrue(safe)
        self.assertEqual(nothing, 0.0)
        self.assertLess(small, 1e-10 * large)
        self.assertGreater(small, 0.0)


class Solutions(unittest.TestCase):
    """Linear systems whose residuals are formed without rounding errors."""

    def test_a_matrix_of_hilbert(self) -> None:
        """All digits are right although the condition is ``1.5e10``."""
        n = 8
        rows = [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]
        goal = [[1.0, -2.0, 3.0, 0.5, 0.25, -1.0, 1.0, 7.0], [1.0] + [0.0] * 7]
        exact = solution(
            rational(rows), [*map(list, zip(*rational(goal), strict=True))]
        )
        for j, column in enumerate(corrected_solutions(rows, goal)):
            for x, y in zip(column, exact, strict=True):
                self.assertAlmostEqual(float(Fraction(x) / y[j]), 1.0, delta=4.0 * UNIT)

    def test_a_singular_matrix(self) -> None:
        """Nothing is returned if the corrections do not get small."""
        with self.assertRaises(ValueError):
            corrected_solutions([[1.0, 2.0], [2.0, 4.0]], [[1.0, 0.0]])
        # A triangle with the condition ``1e17`` that a reflection has turned.
        n, stream = 60, random.Random(1)
        rows = [
            [float(i == j) - (0.9 + 0.1 / (i + j + 1)) * (j > i) for j in range(n)]
            for i in range(n)
        ]
        v = [stream.gauss(0.0, 1.0) for _ in range(n)]
        share = 2.0 / math.fsum(x * x for x in v)
        sums = [share * math.fsum(map(mul, v, c)) for c in zip(*rows, strict=True)]
        rows = [
            [x - a * s for x, s in zip(row, sums, strict=True)]
            for row, a in zip(rows, v, strict=True)
        ]
        with self.assertRaisesRegex(ValueError, "too close"):
            corrected_solutions(rows, [[math.fsum(row) for row in rows]])


if __name__ == "__main__":
    unittest.main()
