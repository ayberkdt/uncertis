"""Tests of numerical derivatives whose steps are found from the function."""

from __future__ import annotations

import hashlib
import math
import random
import struct
import unittest
from collections.abc import Callable, Sequence

from uncertis.numerics.optimize import (
    HessianEstimate,
    central_hessian,
    central_jacobian,
    estimate_hessian,
    settled_directional_derivative,
    settled_gradient,
    settled_hessian,
    settled_jacobian,
    settled_matrix_derivatives,
)

UNITS = (2.0**-300, 2.0**-60, 2.0**-30, 2.0**-17, 2.0**17, 2.0**30, 2.0**300)


def wave(x: float) -> float:
    """Return a function with every order of derivative.

    References:
        [EQ-OPT-FD-006]. An invented function.

    """
    return math.exp(0.3 * x) + math.sin(1.7 * x)


def slope(x: float) -> float:
    """Return the first derivative of :func:`wave`.

    References:
        [EQ-OPT-FD-006]. Derived by hand.

    """
    return 0.3 * math.exp(0.3 * x) + 1.7 * math.cos(1.7 * x)


def bend(x: float) -> float:
    """Return the second derivative of :func:`wave`.

    References:
        [EQ-OPT-FD-006]. Derived by hand.

    """
    return 0.09 * math.exp(0.3 * x) - 2.89 * math.sin(1.7 * x)


def error_at(x: float) -> float:
    """Return a number between minus one and one that looks random.

    References:
        [EQ-OPT-FD-006]. No equation is evaluated.

    """
    digest = hashlib.blake2b(struct.pack("d", x), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2.0**63 - 1.0


Curve = tuple[
    Callable[[float], float], Callable[[float], float], Callable[[float], float]
]


def curves(rate: float, turn: float) -> tuple[Curve, ...]:
    """Return a wave, a bell and a step, each with its two derivatives.

    References:
        [EQ-OPT-FD-006]. Derived by hand.

    """
    return (
        (
            lambda z: math.sin(rate * z + turn),
            lambda z: rate * math.cos(rate * z + turn),
            lambda z: -rate * rate * math.sin(rate * z + turn),
        ),
        (
            lambda z: math.exp(-0.5 * z * z),
            lambda z: -z * math.exp(-0.5 * z * z),
            lambda z: (z * z - 1.0) * math.exp(-0.5 * z * z),
        ),
        (
            lambda z: math.tanh(rate * z + turn),
            lambda z: rate / math.cosh(min(300.0, abs(rate * z + turn))) ** 2,
            lambda z: (
                -2.0
                * rate
                * rate
                * math.tanh(rate * z + turn)
                / math.cosh(min(300.0, abs(rate * z + turn))) ** 2
            ),
        ),
    )


class SettledDifferencesTests(unittest.TestCase):
    """Derivatives in every unit, and the same numbers as before in good ones."""

    def close(self, found: float, wanted: float, share: float) -> None:
        """Compare two numbers relative to the wanted one."""
        self.assertLessEqual(abs(found - wanted), share * abs(wanted), (found, wanted))

    def test_every_unit(self) -> None:
        """A coordinate in another unit has the same derivative in that unit."""
        for unit in UNITS:
            for x in (-1.9, 0.4, 2.6):
                with self.subTest(unit=unit, x=x):

                    def measured(v: Sequence[float], unit: float = unit) -> float:
                        """Return the function of the number in another unit."""
                        return wave(v[0] / unit)

                    first, _ = settled_gradient(measured, (x * unit,))
                    self.close(first[0] * unit, slope(x), 1e-6)
                    second, _ = settled_hessian(measured, (x * unit,))
                    self.close(second[0][0] * unit * unit, bend(x), 1e-4)

    def test_a_coordinate_that_is_zero(self) -> None:
        """Zero says nothing about the unit, and steps on both sides are tried."""
        for unit in (2.0**-40, 2.0**-20, 1.0, 2.0**20, 2.0**33):
            with self.subTest(unit=unit):
                first, _ = settled_gradient(lambda v, u=unit: wave(v[0] / u), (0.0,))
                self.close(first[0] * unit, 2.0, 1e-6)
                second, _ = settled_hessian(lambda v, u=unit: wave(v[0] / u), (0.0,))
                self.close(second[0][0] * unit * unit, 0.09, 1e-4)

    def test_a_bell_at_zero_in_a_large_unit(self) -> None:
        """Nothing changes over the usual step, but a long way off it does."""
        for unit in (3e3, 3.5e5, 1e9):
            for constant in (0.0, 100.0):
                with self.subTest(unit=unit, constant=constant):
                    found, _ = settled_hessian(
                        lambda v, u=unit, c=constant: (
                            c + math.exp(-0.5 * (v[0] / u) ** 2)
                        ),
                        (0.0,),
                    )
                    self.close(found[0][0] * unit * unit, -1.0, 1e-3)

    def test_the_usual_rule_was_wrong(self) -> None:
        """With steps of at least 6e-6 a length of 1e-9 has no digit that is right."""
        first, _ = central_jacobian(lambda v: (wave(v[0] / 1e-9),), (4e-10,))
        self.assertGreater(abs(first[0][0] * 1e-9 - slope(0.4)), 1.0)

    def test_the_usual_step_is_kept_where_it_is_right(self) -> None:
        """Numbers that were right stay the same to the last bit."""

        def model(v: Sequence[float]) -> tuple[float, ...]:
            """Return three outputs of two coordinates."""
            a, b = v
            return wave(a) + b, math.exp(-b) * a, a * b + 40.0

        point = (1.2, 0.7)
        found, evaluations = settled_jacobian(model, point)
        usual, _ = central_jacobian(model, point)
        self.assertEqual(found, usual)
        self.assertEqual(evaluations, 8)

        def hill(v: Sequence[float]) -> float:
            """Return a function of two coordinates with a bend in each of them."""
            return wave(v[0]) * math.exp(-0.4 * v[1] * v[1])

        curved, evaluations = settled_hessian(hill, point)
        before, _ = central_hessian(hill, point)
        self.assertEqual(curved, before)
        self.assertEqual(evaluations, 4 * 2**2 + 1)

    def test_a_stationary_point(self) -> None:
        """A derivative of zero has no digits, and few evaluations are enough."""
        for unit in (1.0, 1e-9, 1e9):
            for level in (0.0, 1234.5):

                def loss(
                    v: Sequence[float], unit: float = unit, level: float = level
                ) -> float:
                    """Return a loss with its minimum at 1.3 units."""
                    y = v[0] / unit - 1.3
                    return level + 50.0 * y * y + 20.0 * y**3

                with self.subTest(unit=unit, level=level):
                    first, evaluations = settled_gradient(loss, (1.3 * unit,))
                    self.assertLessEqual(abs(first[0]) * unit, 1e-6)
                    self.assertLessEqual(evaluations, 12)
                    second, _ = settled_hessian(loss, (1.3 * unit,))
                    self.close(second[0][0] * unit * unit, 100.0, 1e-5)

    def test_a_date(self) -> None:
        """The unit can be far smaller than the number."""

        def light(v: Sequence[float]) -> float:
            """Return a signal of 0.3 days at a day after 1858."""
            return math.sin(v[0] / 0.3)

        day = 59123.4
        first, _ = settled_gradient(light, (day,))
        self.close(first[0], math.cos(day / 0.3) / 0.3, 1e-6)
        second, _ = settled_hessian(light, (day,))
        self.close(second[0][0], -math.sin(day / 0.3) / 0.09, 1e-4)

    def test_an_odd_curve_is_not_straight(self) -> None:
        """Over a long step a cube has no second difference."""

        def cube(v: Sequence[float]) -> float:
            """Return a cube in a small unit, with a slope that is easy to miss."""
            y = v[0] / 1e-9
            return y + y**3

        first, _ = settled_gradient(cube, (2e-9,))
        self.close(first[0] * 1e-9, 13.0, 1e-7)

    def test_a_flat_place(self) -> None:
        """At a cube's flat place the derivative is zero, also next to other outputs."""
        for unit in (1e-9, 1e-3, 1.0, 1e6):
            with self.subTest(unit=unit):
                alone, _ = settled_jacobian(
                    lambda v, u=unit: ((v[0] / u) ** 3,), (0.0,)
                )
                self.assertLessEqual(abs(alone[0][0]) * unit, 1e-8)
                rows, _ = settled_jacobian(
                    lambda v, u=unit: (1.0 + (v[0] / u) ** 3, math.sin(1.8 * v[0] / u)),
                    (0.0,),
                )
                self.assertLessEqual(abs(rows[0][0]) * unit, 1e-8)
                self.close(rows[1][0] * unit, 1.8, 3e-5)

    def test_every_output_has_its_own_step(self) -> None:
        """One output changes over a millionth, another over one."""

        def outputs(v: Sequence[float]) -> tuple[float, ...]:
            """Return a fast and a slow function, and one without the coordinate."""
            return math.sin(v[0] / 1e-6), math.exp(v[0]), 7.0

        rows, _ = settled_jacobian(outputs, (0.7,))
        self.close(rows[0][0], math.cos(0.7e6) * 1e6, 1e-6)
        self.close(rows[1][0], math.exp(0.7), 1e-8)
        self.assertEqual(rows[2][0], 0.0)

    def test_a_coordinate_without_influence(self) -> None:
        """Nothing depends on it. Zero has no unit, and other places are looked at."""
        for x, used in ((0.0, 8), (0.5, 3), (30.0, 3)):
            with self.subTest(x=x):
                self.assertEqual(
                    settled_jacobian(lambda _: (3.0,), (x,)), (((0.0,),), used)
                )
                second, _ = settled_hessian(lambda _: 3.0, (x,))
                self.assertEqual(second, ((0.0,),))

    def test_next_to_a_border(self) -> None:
        """A function that ends at a point has a derivative just before it."""

        def root(v: Sequence[float]) -> tuple[float, ...]:
            """Return a root that has no value beyond ``1e-12``."""
            return (math.sqrt(1e-12 - v[0]),)

        rows, _ = settled_jacobian(root, (0.5e-12,))
        self.close(rows[0][0], -0.5 / math.sqrt(0.5e-12), 1e-6)
        rows, _ = settled_jacobian(lambda v: (math.log(v[0]),), (1e-200,))
        self.close(rows[0][0], 1e200, 1e-6)
        with self.assertRaises(ValueError):
            settled_jacobian(lambda v: (math.log(-1.0 - v[0] * v[0]),), (0.0,))
        with self.assertRaises(ValueError):
            settled_hessian(lambda v: math.log(-1.0 - v[0] * v[0]), (0.0,))

    def test_at_a_border(self) -> None:
        """One side is enough, also where the other one is too near to be of use."""

        def decay(
            v: Sequence[float], unit: float = 1.0, side: float = 1.0
        ) -> tuple[float, ...]:
            """Return a function that has values on one side of zero only."""
            if side * v[0] < 0.0:
                raise ValueError("outside of the domain")
            return (math.exp(-side * v[0] / unit) + math.sqrt(1.0 + side * v[0]),)

        for unit in (1e-12, 1e-6, 1.0, 1e6):
            for side in (1.0, -1.0):
                for x in (0.0, 1e-20):
                    with self.subTest(unit=unit, side=side, x=x):
                        rows, _ = settled_jacobian(
                            lambda v, u=unit, s=side: decay(v, u, s), (side * x,)
                        )
                        wanted = side * (0.5 - math.exp(-x / unit) / unit)
                        self.close(rows[0][0], wanted, 1e-5)

        # A parabola continues the function, so that few steps give many digits.
        rows, evaluations = settled_jacobian(
            lambda v: (math.log(math.exp(-v[0]) + math.sqrt(v[0])),), (1.0,)
        )
        self.assertLessEqual(evaluations, 5)

        def half(v: Sequence[float]) -> tuple[float, ...]:
            """Return a decay that has no values below zero."""
            if v[0] < 0.0:
                raise ValueError("outside of the domain")
            return (math.exp(-v[0]),)

        rows, evaluations = settled_jacobian(half, (0.0,))
        self.close(rows[0][0], -1.0, 1e-9)
        self.assertLessEqual(evaluations, 10)

        # Rounding errors are all that is left of a second derivative there.
        def cut(v: Sequence[float]) -> float:
            """Return a cosine that ends right after zero."""
            if v[0] > 1e-9:
                raise ValueError("outside of the domain")
            return 100.0 + math.cos(v[0])

        with self.assertRaises(ValueError):
            settled_hessian(cut, (0.0,))

    def test_something_short_next_to_something_long(self) -> None:
        """A pulse that is over, and a drift that hides a short transient."""
        unit = 1e-9

        def signals(v: Sequence[float]) -> tuple[float, ...]:
            """Return a pulse, a drift with a transient, and a drift."""
            z = v[0] / unit
            pulse = z * math.exp(-0.5 * z * z)
            return pulse, 0.3 * z + math.sin(1.3 * z), v[0]

        rows, _ = settled_jacobian(signals, (0.0,))
        self.close(rows[0][0] * unit, 1.0, 1e-5)
        self.close(rows[1][0] * unit, 1.6, 2e-5)
        self.close(rows[2][0], 1.0, 1e-12)

        def valley(v: Sequence[float]) -> float:
            """Return a parabola with a ripple that is much shorter."""
            z = v[0] / unit
            return 0.7 * z * z + math.cos(1.3 * z)

        second, _ = settled_hessian(valley, (0.0,))
        self.close(second[0][0] * unit * unit, 1.4 - 1.69, 1e-3)

    def test_a_pulse_in_a_function_with_errors(self) -> None:
        """A straight line over long steps does not hide what is there at the point."""
        for case in range(60):
            rng = random.Random(case)
            unit, rate = 10.0 ** rng.randint(-6, 8), rng.uniform(0.3, 3.0)
            drift, constant = 10.0 ** rng.randint(-3, -1), rng.choice((0.0, 1.0))

            def signal(
                v: Sequence[float],
                unit: float = unit,
                rate: float = rate,
                drift: float = drift,
                constant: float = constant,
            ) -> tuple[float, ...]:
                """Return a pulse and a drift with errors in the eighth digit."""
                z = v[0] / unit
                pulse = math.exp(-0.5 * z * z) * math.sin(rate * z)
                return (constant + pulse + drift * z + 1e-8 * error_at(z),)

            with self.subTest(case=case, unit=unit):
                rows, _ = settled_jacobian(signal, (0.0,))
                self.close(rows[0][0] * unit, rate + drift, 1e-3)

    def test_errors_of_the_function_in_every_unit(self) -> None:
        """Agreement by chance is not taken for a derivative.

        The best possible errors are about ``R^(2/3)`` and ``R^(1/2)`` for a relative
        error ``R`` of the function. A second derivative that is wrong must have a large
        estimated error.
        """
        rng = random.Random(4)
        for case in range(1500):
            unit = 10.0 ** rng.uniform(-14.0, 3.0)
            share = 10.0 ** rng.uniform(-9.0, -3.0)
            rate, turn = rng.uniform(0.3, 3.0), rng.uniform(-1.5, 1.5)
            curve, first, second = rng.choice(curves(rate, turn))
            x = rng.choice((0.0, rng.uniform(-3.0, 3.0))) * unit
            z, constant = x / unit, rng.choice((0.0, 1.0))

            def value(
                v: Sequence[float],
                curve: Callable[[float], float] = curve,
                unit: float = unit,
                share: float = share,
                constant: float = constant,
            ) -> float:
                """Return a value with a relative error."""
                y = v[0] / unit
                return (constant + curve(y)) * (1.0 + share * error_at(y))

            with self.subTest(case=case, unit=unit, share=share, z=z):
                size = 1.0 + constant + rate * rate + abs(first(z))
                slope_here, _ = settled_gradient(value, (x,))
                self.assertAlmostEqual(
                    slope_here[0] * unit / size,
                    first(z) / size,
                    delta=100.0 * share ** (2.0 / 3.0) + 3e-5,
                )
                found = estimate_hessian(value, (x,))
                bow = found.matrix[0][0] * unit * unit
                size = abs(second(z)) + abs(bow) + 0.1 * rate * rate
                off = abs(bow - second(z)) / size
                self.assertLessEqual(off, max(0.3, 30.0 * found.error))

    def test_agreements_by_chance(self) -> None:
        """Two quotients agree by chance, for a wave or for errors of the function.

        A step that is a multiple of a period stays one if it is changed by a factor of
        ten. The cases were found among about 50,000 random ones.
        """
        cases = (
            (0, 5.900346647078767e-08, 0.7043858513453785, -1.3558500052869018, 0.0),
            (0, 72.4539088012601, 1.9631160474381613, -0.0802374164207389, 0.0),
            (0, 4.062095286462861e-12, 0.6800320747236772, 1.1476349980311271, 0.0),
            (1, 2.1878025109752994, 1.0, 0.0, 0.9308253141719565),
            (0, 8.257607688594815e-11, 2.9107100061278555, -0.7652647823694838, 0.0),
            (1, 4.941913535237433e-05, 1.0, 0.0, 0.0),
            (1, 4.192310748858954e-11, 1.0, 0.0, 0.0),
            (1, 2.712927798667167e-14, 1.0, 0.0, 0.0),
            (0, 4.632227295637353e-10, 2.8919522575344896, -0.8061203424, 2.0104914238),
        )
        shares = (
            3.757017669928488e-07,
            4.946539117684623e-07,
            5.256798932318204e-09,
            8.228631910520572e-05,
            1.0900795038733482e-06,
            4.366541425680555e-05,
            3.6649439254897716e-06,
            1.021993523903864e-08,
            0.00011357427264662379,
        )
        for (which, unit, rate, turn, place), share in zip(cases, shares, strict=True):
            curve, first, second = curves(rate, turn)[which]
            x, constant = place * unit, 1.0 if place > 2.0 else 0.0
            z = x / unit

            def value(
                v: Sequence[float],
                curve: Callable[[float], float] = curve,
                unit: float = unit,
                share: float = share,
                constant: float = constant,
            ) -> float:
                """Return a value with a relative error."""
                y = v[0] / unit
                return (constant + curve(y)) * (1.0 + share * error_at(y))

            with self.subTest(unit=unit, share=share):
                found, _ = settled_gradient(value, (x,))
                size = 1.0 + constant + rate * rate + abs(first(z))
                self.assertAlmostEqual(
                    found[0] * unit / size,
                    first(z) / size,
                    delta=100.0 * share ** (2.0 / 3.0) + 3e-5,
                )
                bows, _ = settled_hessian(value, (x,))
                size = abs(second(z)) + 0.1 * rate * rate
                self.assertAlmostEqual(
                    bows[0][0] * unit * unit / size, second(z) / size, delta=0.1
                )

    def test_a_bursting_function(self) -> None:
        """A decay in picoseconds overflows for a microsecond of negative time."""

        def ring(v: Sequence[float]) -> tuple[float, ...]:
            """Return a damped oscillation and something slow."""
            z = v[0] / 1e-12
            return math.exp(-0.3 * z) * math.sin(1.7 * z), math.exp(v[0])

        rows, _ = settled_jacobian(ring, (0.0,))
        self.close(rows[0][0] * 1e-12, 1.7, 1e-5)
        self.close(rows[1][0], 1.0, 1e-8)

    def test_a_model_that_cannot_be_solved_far_away(self) -> None:
        """Errors of a solver at other places only mean that there is no value."""

        def solved(v: Sequence[float]) -> tuple[float, ...]:
            """Return a curve, or fail far from the point."""
            if abs(v[0]) > 1e-3:
                raise RuntimeError("no convergence")
            return (100.0 + 1e-7 * v[0],)

        rows, _ = settled_jacobian(solved, (0.0,))
        self.close(rows[0][0], 1e-7, 1e-2)

    def test_what_the_function_says_at_the_point(self) -> None:
        """An error at the point itself is told, also that of a wrong shape."""

        def picky(v: Sequence[float]) -> tuple[float, ...]:
            """Refuse the point."""
            raise ValueError("needs three numbers")

        with self.assertRaisesRegex(ValueError, "needs three numbers"):
            settled_jacobian(picky, (1.0,))
        with self.assertRaisesRegex(ValueError, "no value at x"):
            settled_jacobian(lambda v: (1.0 / v[0],), (0.0,))
        with self.assertRaisesRegex(ValueError, "not finite at x"):
            settled_hessian(lambda v: math.inf, (0.0,))

    def test_an_error_of_the_function_itself(self) -> None:
        """With errors of 1e-9 four digits are left, and shorter steps lose them."""

        def rough(v: Sequence[float]) -> float:
            """Return a function that is known to nine digits."""
            return round(wave(v[0]), 9)

        for x in (-1.1, 0.4, 0.9, 2.3):
            with self.subTest(x=x):
                first, evaluations = settled_gradient(rough, (x,))
                self.close(first[0], slope(x), 2e-4)
                self.assertLessEqual(evaluations, 30)

    def test_mixed_derivatives(self) -> None:
        """Two coordinates in very different units have the right mixed derivative."""

        def field(v: Sequence[float]) -> float:
            """Return a product of functions of a small and of a large number."""
            return wave(v[0] / 1e-9) * math.exp(v[1] / 1e7)

        found, _ = settled_hessian(field, (4e-10, 3e6))
        self.close(found[0][1], slope(0.4) * math.exp(0.3) * 1e9 * 1e-7, 1e-5)
        self.close(found[1][1], wave(0.4) * math.exp(0.3) * 1e-14, 1e-5)
        self.assertEqual(found[0][1], found[1][0])

    def test_mixed_derivatives_of_straight_axes(self) -> None:
        """Along the axes nothing tells the unit, and long steps are wrong."""
        for unit in (1e-9, 1.0, 1e6):
            for name, function, x, wanted in (
                ("cube", lambda a, b: a + a**3 * b, 1.0, 3.0),
                ("sine", lambda a, b: a + math.sin(a) * b, 1.0, math.cos(1.0)),
                ("product", lambda a, b: a + b + math.sin(a * b), 1.0, 1.0),
                (
                    "pulse",
                    lambda a, b: b * math.exp(-0.5 * a * a),
                    1.0,
                    -math.exp(-0.5),
                ),
                ("bilinear", lambda a, b: a * b, 0.0, 1.0),
                ("waves", lambda a, b: math.sin(a) * math.sin(b), 0.0, 1.0),
            ):
                with self.subTest(unit=unit, name=name):
                    found, _ = settled_hessian(
                        lambda v, u=unit, f=function: f(v[0] / u, v[1]), (x * unit, 0.0)
                    )
                    self.close(found[0][1] * unit, wanted, 1e-4)

    def test_sums_have_no_mixed_derivative(self) -> None:
        """Rounding errors are taken for what they are."""
        for level in (0.0, 1e4):
            for point in ((0.0, 0.0, 0.0), (1.3, -0.4, 2e-7)):
                with self.subTest(level=level, point=point):
                    found, _ = settled_hessian(
                        lambda v, c=level: (
                            c + math.sin(v[0]) + v[1] + 3.0 * v[2] * v[2]
                        ),
                        point,
                    )
                    self.close(found[2][2], 6.0, 1e-3)
                    for i, j in ((0, 1), (0, 2), (1, 2)):
                        self.assertLessEqual(abs(found[i][j]), 1e-3)

    def test_random_products_in_random_units(self) -> None:
        """Second derivatives of sums of products, also at zero."""
        shapes = {
            "one": (lambda y: 1.0, lambda y: 0.0, lambda y: 0.0),
            "line": (lambda y: y, lambda y: 1.0, lambda y: 0.0),
            "cube": (
                lambda y: y + y**3,
                lambda y: 1.0 + 3.0 * y * y,
                lambda y: 6.0 * y,
            ),
            "wave": (
                lambda y: math.sin(1.2 * y + 0.4),
                lambda y: 1.2 * math.cos(1.2 * y + 0.4),
                lambda y: -1.44 * math.sin(1.2 * y + 0.4),
            ),
            "bell": (
                lambda y: math.exp(-0.5 * y * y),
                lambda y: -y * math.exp(-0.5 * y * y),
                lambda y: (y * y - 1.0) * math.exp(-0.5 * y * y),
            ),
        }
        rng = random.Random(3)
        wrong = 0
        for _ in range(400):
            terms = [
                (rng.choice((1.0, -0.7, 2.5)), rng.choices(list(shapes), k=2))
                for _ in range(rng.randint(1, 3))
            ]
            units = [10.0 ** rng.uniform(-12.0, 6.0) for _ in range(2)]
            y = [0.0 if rng.random() < 0.3 else rng.uniform(-2.0, 2.0) for _ in units]

            def total(
                v: Sequence[float], orders: tuple[int, int] = (0, 0), terms=terms
            ) -> float:
                """Return a sum of products, or one of its derivatives."""
                return math.fsum(
                    c * shapes[one][orders[0]](v[0]) * shapes[two][orders[1]](v[1])
                    for c, (one, two) in terms
                )

            found, _ = settled_hessian(
                lambda v, f=total, u=units: f((v[0] / u[0], v[1] / u[1])),
                [a * b for a, b in zip(y, units, strict=True)],
            )
            wanted = {(0, 0): (2, 0), (0, 1): (1, 1), (1, 1): (0, 2)}
            truth = {at: total(y, orders) for at, orders in wanted.items()}
            scale = max(1.0, *map(abs, truth.values()))
            wrong += any(
                abs(found[i][j] * units[i] * units[j] - v) > 2e-3 * scale
                for (i, j), v in truth.items()
            )
        # The rule with steps of 1e-4 is wrong in 245 of these cases.
        self.assertEqual(wrong, 0)

    def test_errors_of_a_function_of_two_coordinates(self) -> None:
        """The error is measured, and sums are not taken for something else."""
        rng = random.Random(5)
        for case in range(60):
            noise = random.Random(case)
            point = (rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0))

            def rough(v: Sequence[float], noise: random.Random = noise) -> float:
                """Return a sum with errors of ``1e-10``."""
                exact = 3.0 * v[0] * v[0] + math.cosh(v[1]) + 0.5 * v[0] * v[1]
                return exact + 1e-10 * noise.uniform(-1.0, 1.0)

            with self.subTest(case=case):
                found, _ = settled_hessian(rough, point)
                self.close(found[0][0], 6.0, 0.05)
                self.close(found[1][1], math.cosh(point[1]), 0.1)
                self.assertAlmostEqual(found[0][1], 0.5, delta=0.1)

    def test_matrices(self) -> None:
        """A matrix is differentiated by every coordinate."""

        def turned(v: Sequence[float]) -> list[list[float]]:
            """Return a matrix of a small and of a usual coordinate."""
            a, b = v[0] / 1e-8, v[1]
            return [[a * b, math.sin(a)], [b, 2.0], [a, a + b]]

        (by_a, by_b), _ = settled_matrix_derivatives(turned, (3e-9, 0.6))
        for found, wanted in (
            (by_a, ((0.6, math.cos(0.3)), (0.0, 0.0), (1.0, 1.0))),
            (by_b, ((0.3, 0.0), (1.0, 0.0), (0.0, 1.0))),
        ):
            unit = 1e-8 if found is by_a else 1.0
            for row, line in zip(found, wanted, strict=True):
                for a, b in zip(row, line, strict=True):
                    self.assertAlmostEqual(a * unit, b, delta=1e-7)
        with self.assertRaises(ValueError):
            settled_matrix_derivatives(
                lambda v: [[1.0, v[0]]] if v[0] > 0.5 else [[1.0], [v[0]]], (0.5,)
            )

    def test_directions(self) -> None:
        """The derivative along a direction does not depend on how it is measured."""

        def model(v: Sequence[float]) -> tuple[float, ...]:
            """Return two outputs of two small numbers."""
            a, b = v[0] / 1e-9, v[1] / 1e-9
            return wave(a) * b, a - b * b

        point = (4e-10, 1.1e-9)
        for size in (1e-30, 1e-9, 1.0, 1e30):
            with self.subTest(size=size):
                found, _ = settled_directional_derivative(
                    model, point, (2.0 * size, -size)
                )
                wanted = (
                    2.0 * slope(0.4) * 1.1 - wave(0.4),
                    2.0 + 2.2,
                )
                for a, b in zip(found, wanted, strict=True):
                    self.close(a * 1e-9 / size, b, 1e-7)
        still, _ = settled_directional_derivative(model, point, (0.0, 0.0))
        self.assertEqual(still, (0.0, 0.0))

    def test_directions_in_mixed_units(self) -> None:
        """A direction moves unknowns whose units differ by twelve orders.

        The length of the point is that of its largest unknown. It says nothing about
        a small one that moves, or about one that is next to zero.
        """
        times = [0.2 * i for i in range(12)]
        rng = random.Random(3)
        for u in ((1.0, 1.0), (1.0, 1e-9), (1e-9, 1.0), (1e-6, 1e6), (1e9, 1e9)):
            for size in (rng.random() + 0.3, 0.0, 1e-18):
                for way in ((1.0, 0.0), (0.0, 1.0), (1.0, 1e-6), (rng.random(), -0.8)):
                    with self.subTest(u=u, size=size, way=way):
                        z = (1.3, size)
                        found, evaluations = settled_directional_derivative(
                            lambda x, u=u: [
                                x[0] / u[0] * math.exp(-x[1] / u[1] * t) for t in times
                            ],
                            (z[0] * u[0], z[1] * u[1]),
                            (way[0] * u[0], way[1] * u[1]),
                        )
                        wanted = [
                            (way[0] - t * z[0] * way[1]) * math.exp(-z[1] * t)
                            for t in times
                        ]
                        largest = max(map(abs, wanted))
                        for a, b in zip(found, wanted, strict=True):
                            self.assertAlmostEqual(a / largest, b / largest, delta=2e-5)
                        self.assertLessEqual(evaluations, 140)
        nothing, _ = settled_directional_derivative(lambda x: [3.0], (1e6,), (1.0,))
        self.assertEqual(nothing, (0.0,))

    def test_every_output_of_a_direction(self) -> None:
        """One output can stand still over a step that another one feels."""
        rng = random.Random(1)
        for case in range(300):
            units = [10.0 ** rng.randint(-12, 9) for _ in range(2)]
            z = [rng.choice((0.0, 1e-15, rng.uniform(-2.0, 2.0))) for _ in range(2)]
            way = [rng.choice((0.0, rng.uniform(-1.0, 1.0))) for _ in range(2)]
            chosen = [
                (
                    rng.choice(curves(1.0, rng.choice((0.0, 0.4)))),
                    rng.choice(curves(1.0, 0.4)),
                    rng.choice((0.0, 1.0)),
                )
                for _ in range(rng.randint(1, 3))
            ]
            point = [a * u for a, u in zip(z, units, strict=True)]
            a, b = (v / u for v, u in zip(point, units, strict=True))
            with self.subTest(case=case, units=units, z=z, way=way):
                found, _ = settled_directional_derivative(
                    lambda v, u=units, fs=chosen: [
                        one[0](v[0] / u[0]) * (1.0 + two[0](v[1] / u[1])) + constant
                        for one, two, constant in fs
                    ],
                    point,
                    [w * u for w, u in zip(way, units, strict=True)],
                )
                for value, (one, two, constant) in zip(found, chosen, strict=True):
                    parts = (
                        one[1](a) * way[0] * (1.0 + two[0](b)),
                        one[0](a) * two[1](b) * way[1],
                    )
                    size = constant + sum(map(abs, parts)) + 0.01
                    self.assertAlmostEqual(value / size, sum(parts) / size, delta=1e-4)

    def test_random_functions_in_random_units(self) -> None:
        """Waves, bells and curves of fifth order, also far from zero."""
        rng = random.Random(8)
        for case in range(600):
            unit = 10.0 ** rng.uniform(-12.0, 9.0)
            far = round(10.0 ** rng.uniform(0.0, 5.0)) if case % 3 == 0 else 0
            rate, turn = rng.uniform(0.3, 3.0), rng.uniform(-1.0, 1.0)
            x = (rng.uniform(-3.0, 3.0) + far) * unit
            y = x / unit - far
            powers = [rng.gauss(0.0, 1.0) for _ in range(6)]
            wanted = (
                rate * math.cos(rate * y + turn),
                -y * math.exp(-0.5 * y * y),
                math.fsum(k * c * y ** (k - 1) for k, c in enumerate(powers) if k),
            )

            def outputs(
                v: Sequence[float],
                unit: float = unit,
                far: int = far,
                rate: float = rate,
                turn: float = turn,
                powers: Sequence[float] = tuple(powers),
            ) -> tuple[float, ...]:
                """Return a wave, a bell and a polynomial."""
                z = v[0] / unit - far
                return (
                    math.sin(rate * z + turn),
                    math.exp(-0.5 * z * z),
                    math.fsum(c * z**k for k, c in enumerate(powers)),
                )

            rows, _ = settled_jacobian(outputs, (x,))
            # The function itself loses digits far from zero.
            limit = 1e-5 + 1e-9 * far
            for row, slope_there, size in zip(
                rows, wanted, (rate, 1.0, 10.0 + abs(wanted[2])), strict=True
            ):
                with self.subTest(case=case, unit=unit, far=far):
                    self.assertAlmostEqual(
                        row[0] * unit / size, slope_there / size, delta=limit
                    )

    def test_the_inverse_of_a_matrix_of_differences(self) -> None:
        """A singular information is refused at every point, and not by chance."""
        readings = (1.0, 1.2, 0.9, 1.1, 0.8)

        def loss(v: Sequence[float], tilt: float = 0.0) -> float:
            """Return a loss that depends on the sum of two numbers for no tilt."""
            return 0.5 * math.fsum(
                (z - v[0] - v[1] * (1.0 + tilt * k)) ** 2
                for k, z in enumerate(readings)
            )

        # At the last three points rounding errors make the matrix regular.
        for point in (
            (0.5, 0.5),
            (0.3, 0.7),
            (2.0, -1.0),
            (100.0, -99.0),
            (0.1, 0.9),
            (0.7, 0.4),
            (3.0, 2.0),
        ):
            with self.subTest(point=point):
                found = estimate_hessian(loss, point)
                self.assertLess(found.error, 1e-5)
                with self.assertRaisesRegex(ValueError, "beyond the errors"):
                    found.inverse()
        for tilt in (1.0, 1e-2, 1e-3):
            with self.subTest(tilt=tilt):
                found = estimate_hessian(lambda v, e=tilt: loss(v, e), (0.5, 0.5))
                # Normal equations: sums of the two columns 1 and 1 + e k.
                column = [1.0 + tilt * k for k in range(5)]
                a, b, c = 5.0, math.fsum(column), math.fsum(v * v for v in column)
                self.close(found.inverse()[0][0], c / (a * c - b * b), 0.1)
        saddle = estimate_hessian(lambda v: v[0] ** 2 - v[1] ** 2, (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "positive definite"):
            saddle.inverse()
        flat = estimate_hessian(lambda v: v[0] ** 2 + v[1], (1.0, 1.0))
        self.assertEqual(flat.error, 1.0)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            flat.inverse()

    def test_one_entry_with_a_large_error_among_many(self) -> None:
        """The errors of the other entries count with their own size."""
        share = 0.985

        def loss(v: Sequence[float]) -> float:
            """Return a loss with one mixed derivative that changes quickly."""
            half = 0.5 * math.fsum(x * x for x in v)
            return half + share * math.sin(40.0 * v[0]) / 40.0 * v[1]

        found = estimate_hessian(loss, (0.0,) * 8, relative_step=1e-3)
        self.assertGreater(found.error, 2e-4)
        assert found.spread is not None
        self.assertLess(found.spread, 2.0 * found.error)
        exact = 1.0 / (1.0 - share**2)
        self.close(found.inverse()[0][0], exact, 1e-4)
        first = HessianEstimate(found.matrix, found.error, 0, found.spread)
        self.close(first.inverse()[0][0], exact, 0.03)
        # One number for all eight unknowns says that nothing is known.
        for unknown in (
            HessianEstimate(found.matrix, found.error, 0),
            HessianEstimate(found.matrix, found.error, 0, 8.0 * found.error),
            HessianEstimate(found.matrix, math.nan, 0, math.nan),
        ):
            with self.assertRaisesRegex(ValueError, "beyond the errors"):
                unknown.inverse()

    def test_two_numbers_that_can_almost_replace_each_other(self) -> None:
        """The inverse is measured along the axes of the matrix, down to ``1e-16``.

        With ``c = 1 + e``, ``a = x + y`` and ``b = x + c y`` the loss
        ``cosh a + 3 b^2 / 2`` has the matrix ``cosh a [[1, 1], [1, 1]] + 3 [[1, c],
        [c, c^2]]`` with the determinant ``3 e^2 cosh a``.
        """
        x, y = 0.3, 0.4
        curvature = math.cosh(x + y)
        for small in (1e-1, 1e-3, 1e-5, 1e-6, 1e-8):
            for unit in (1.0, 1e-9, 1e7):
                with self.subTest(small=small, unit=unit):
                    c = 1.0 + small

                    def loss(
                        v: Sequence[float], c: float = c, u: float = unit
                    ) -> float:
                        """Return the loss for a second number in another unit."""
                        a, b = v[0] - x, v[1] / u - y
                        far = a + c * b
                        return math.cosh(x + y + a + b) + 1.5 * far * far

                    found = estimate_hessian(loss, (x, y * unit))
                    determinant = 3.0 * (c - 1.0) ** 2 * curvature
                    exact = (
                        ((curvature + 3.0 * c * c) / determinant, 1.0),
                        ((curvature + 3.0) / determinant, unit * unit),
                    )
                    inverse = found.inverse()
                    for k, (value, scale) in enumerate(exact):
                        self.close(inverse[k][k] / scale / value, 1.0, 1e-3)
                    self.assertAlmostEqual(
                        found.log_determinant(),
                        math.log(determinant) - 2.0 * math.log(unit),
                        delta=1e-3,
                    )
                    self.assertEqual(found.frame is not None, small <= 1e-3)

    def test_what_a_function_does_not_depend_on_stays_unknown(self) -> None:
        """Better coordinates do not make a singular matrix regular."""
        law = random.Random(7)
        for case in range(60):
            size = law.randint(2, 5)
            rows = [
                [law.gauss(0.0, 1.0) for _ in range(size)]
                for _ in range(law.randint(1, size - 1))
            ]

            def loss(v: Sequence[float], rows: list[list[float]] = rows) -> float:
                """Return a loss that depends on fewer combinations than numbers."""
                return math.fsum(
                    math.cosh(math.fsum(a * b for a, b in zip(row, v, strict=True)))
                    for row in rows
                )

            with self.subTest(case=case):
                point = [law.uniform(-0.5, 0.5) for _ in range(size)]
                with self.assertRaisesRegex(ValueError, "positive definite"):
                    estimate_hessian(loss, point).inverse()

    def test_rounding_errors_of_the_coordinates_are_no_curvature(self) -> None:
        """Far along a valley without an end the coordinates cancel to noise.

        A run without a limit for the distance inverted 14 of 6,000 such matrices.
        """
        for a, b, c in (
            (-0.021, -0.108, -0.083),
            (0.895, 0.974, -0.029),
            (-0.063, -0.069, -0.84),
            (0.328, -0.885, 0.983),
            (-0.084, -0.747, 0.063),
            (0.244, -0.177, 0.663),
            (-0.716, -0.949, -0.127),
            (0.875, 0.682, 0.668),
        ):
            with self.subTest(a=a, b=b, c=c):

                def loss(v: Sequence[float], n: tuple[float, ...] = (a, b, c)) -> float:
                    """Return a loss that depends on one combination."""
                    return math.cosh(n[0] * v[0] + n[1] * v[1] + n[2])

                with self.assertRaisesRegex(ValueError, "positive definite"):
                    estimate_hessian(loss, (0.0, 0.0)).inverse()

    def test_a_function_that_ends_while_it_is_measured_again(self) -> None:
        """The inverse belongs to the coordinates in which it was measured.

        The first version kept the coordinates of a round that had failed, with the
        matrix of the round before. A variance was then 150 times too large.
        """

        def answer(limit: int, digits: int) -> float | None:
            """Return a variance if a rounded loss ends after some calls."""
            calls = 0

            def loss(v: Sequence[float]) -> float:
                """Return a loss with the matrix ``[[4, 4.3], [4.3, 4.63]]`` at zero."""
                nonlocal calls
                calls += 1
                if calls > limit:
                    raise ValueError("no value")
                a, b = v[0] + v[1], v[0] + 1.1 * v[1]
                return round(math.cosh(a) + 1.5 * b * b, digits)

            try:
                return estimate_hessian(loss, (0.0, 0.0)).inverse()[0][0]
            except ValueError:
                return None

        exact = 4.63 / (4.0 * 4.63 - 4.3**2)
        for digits in (9, 10, 11):
            with self.subTest(digits=digits):
                found = [answer(limit, digits) for limit in range(10, 260, 5)]
                self.assertIn(None, found)
                self.assertIsNotNone(found[-1])
                for value in found:
                    if value is not None:
                        self.close(value / exact, 1.0, 0.1)

    def test_wrong_input(self) -> None:
        """Outputs that change their number and steps that are not positive."""

        def changing(v: Sequence[float]) -> tuple[float, ...]:
            """Return one or two outputs."""
            return (1.0,) if v[0] > 0.3 else (1.0, 2.0)

        with self.assertRaises(ValueError):
            settled_jacobian(changing, (0.3,))
        for step in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(step=step), self.assertRaises(ValueError):
                settled_jacobian(lambda v: (v[0],), (1.0,), relative_step=step)


if __name__ == "__main__":
    unittest.main()
