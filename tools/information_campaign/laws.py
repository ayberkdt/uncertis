"""Families of laws, normal laws, and the geometry of fitted models.

References:
    [EQ-INFO-FAMILY-001], [EQ-INFO-NORMAL-001], [EQ-LM-NONLIN-001], [EQ-LM-LIMIT-001],
    [EQ-NUM-POLYGAMMA-001].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

import mpmath
import numpy as np
from scipy import integrate, optimize

from tools.groups_campaign._tally import Tally
from uncertis.numerics import admath, polygamma
from uncertis.stats.inference import model_limits, nonlinearity
from uncertis.stats.information import ExponentialFamily, normal_geodesic


def _curvature(metric: Callable[[Any, Any], Any], x: Any, y: Any) -> Any:
    """Return the curvature of a diagonal metric by the formula for orthogonal nets.

    References:
        [EQ-INFO-FAMILY-001]; derivatives are taken in 40 digits.

    """
    root = [lambda a, b, k=k: mpmath.sqrt(metric(a, b)[k]) for k in (0, 1)]
    e, g = root
    one = mpmath.diff(lambda a: mpmath.diff(lambda s: g(s, y), a) / e(a, y), x)
    two = mpmath.diff(lambda b: mpmath.diff(lambda s: e(x, s), b) / g(x, b), y)
    return -(one + two) / (e(x, y) * g(x, y))


def families(rng: random.Random, count: int) -> Tally:
    """Compare the curvature of five families with references in 40 digits.

    The references use the usual parameters, in which the metric is diagonal: mean and
    standard deviation, mean and shape, shares on a sphere.

    References:
        [EQ-INFO-FAMILY-001], [EQ-GEO-CURV-001].

    """
    tally = Tally()
    inverse = ExponentialFamily(
        lambda t: -2 * admath.sqrt(t[0] * t[1]) - 0.5 * admath.log(-2 * t[1]),
        (-1.0, -1.0),
        name="inverse normal",
    )
    normal, gamma = ExponentialFamily.normal(), ExponentialFamily.gamma()
    beta, table = ExponentialFamily.dirichlet(2), ExponentialFamily.table(3)
    with mpmath.workdps(40):
        for k in range(count):
            u, v = rng.gauss(0, 2), math.exp(rng.uniform(-2, 2))
            shape = math.exp(rng.uniform(-1.5, 4))
            a, b = (math.exp(rng.uniform(-1.5, 3)) for _ in "ab")
            cases = {
                "normal": (
                    normal,
                    (u / v**2, -0.5 / v**2),
                    _curvature(lambda m, s: (1 / s**2, 2 / s**2), u, v),
                ),
                "inverse normal": (
                    inverse,
                    (-shape / (2 * v**2), -shape / 2),
                    _curvature(lambda m, s: (s / m**3, 1 / (2 * s**2)), v, shape),
                ),
                "gamma": (
                    gamma,
                    (shape, -shape / v),
                    # In mean and shape the metric is diagonal.
                    _curvature(
                        lambda m, s: (s / m**2, mpmath.polygamma(1, s) - 1 / s),
                        v,
                        shape,
                    ),
                ),
                "table": (table, (u, rng.gauss(0, 1)), mpmath.mpf(1) / 4),
                "beta": (beta, (a, b), _hessian_curvature(a, b)),
            }
            for name, (family, natural, exact) in cases.items():
                found = float(family.metric.scalar_curvature.at(natural).nested()) / 2
                off = abs(found - float(exact))
                tally.note(f"{name}, error", off)
                tally.expect(off <= 1e-9, f"{k}: {name} off by {off:.1e}")
    for k in range(count):
        order, x = rng.randint(2, 20), 10 ** rng.uniform(-3, 4)
        with mpmath.workdps(40):
            exact = mpmath.polygamma(order, mpmath.mpf(x))
            if not 1e-290 < abs(exact) < 1e290:
                continue
            off = float(abs(polygamma(order, x) / exact - 1))
        tally.note("polygamma, relative error", off)
        tally.expect(off <= 1e-13, f"{k}: polygamma off by {off:.1e}")
    return tally


def _hessian_curvature(a: float, b: float) -> Any:
    """Return the curvature of the beta laws from third derivatives of the potential.

    References:
        [EQ-INFO-FAMILY-001]. For a metric of second derivatives the fourth ones cancel.

    """
    s = mpmath.mpf(a) + b
    p, q, r = (mpmath.polygamma(1, v) for v in (a, b, s))
    x, y, z = (mpmath.polygamma(2, v) for v in (a, b, s))
    # The metric and the slopes of its entries.
    g = mpmath.matrix([[p - r, -r], [-r, q - r]])
    slopes = [
        mpmath.matrix([[x - z, -z], [-z, -z]]),
        mpmath.matrix([[-z, -z], [-z, y - z]]),
    ]
    up, size = g**-1, mpmath.det(g)
    total = mpmath.mpf(0)
    for i in (0, 1):
        for j in (0, 1):
            total += up[i, j] * (
                slopes[0][0, i] * slopes[1][1, j] - slopes[0][1, i] * slopes[0][1, j]
            )
    return -total / (4 * size)


def normal_laws(rng: random.Random, count: int) -> Tally:
    """Integrate the equation of geodesics between random normal laws.

    The start of the way gives position and velocity. The reference integrates from
    there and must end at the second law; the length is that of the velocity.

    References:
        [EQ-INFO-NORMAL-001], [EQ-INFO-NORMAL-002].

    """
    tally = Tally()
    generator = np.random.default_rng(rng.randrange(2**32))

    def law(n: int) -> tuple[Any, Any]:
        """Return a random mean and covariance.

        References:
            [EQ-INFO-NORMAL-001]. No equation is evaluated.

        """
        a = generator.normal(size=(n, n))
        noise = 10.0 ** generator.uniform(-2, 0)
        scale = 10.0 ** generator.uniform(-1, 1)
        return 2 * generator.normal(size=n), (a @ a.T + noise * np.eye(n)) * scale

    for k in range(count):
        n = int(generator.integers(2, 6))
        (m0, s0), (m1, s1) = law(n), law(n)
        way = normal_geodesic(m0.tolist(), s0.tolist(), m1.tolist(), s1.tolist())
        # Velocity at the start from six points nearby.
        weights = {1: 45, 2: -9, 3: 1}
        rate, slope, h = np.zeros(n), np.zeros((n, n)), 2e-3
        for step, weight in weights.items():
            for sign in (1, -1):
                mean, spread = way.at(sign * step * h)
                rate += sign * weight * np.array(mean) / (60 * h)
                slope += sign * weight * np.array(spread) / (60 * h)
        inner = np.linalg.solve(s0, slope)
        length = math.sqrt(
            float(rate @ np.linalg.solve(s0, rate) + 0.5 * np.trace(inner @ inner))
        )

        def motion(_: float, y: Any, n: int = n) -> Any:
            """Return the equation of geodesics of the normal laws.

            References:
                [EQ-INFO-NORMAL-001].

            """
            s = y[n : n + n * n].reshape(n, n)
            v = y[n + n * n : 2 * n + n * n]
            w = y[2 * n + n * n :].reshape(n, n)
            both = np.linalg.solve(s, np.column_stack([v, w]))
            return np.concatenate(
                [
                    v,
                    w.ravel(),
                    w @ both[:, 0],
                    (w @ both[:, 1:] - np.outer(v, v)).ravel(),
                ]
            )

        end = integrate.solve_ivp(
            motion,
            (0, 1),
            np.concatenate([m0, s0.ravel(), rate, slope.ravel()]),
            method="DOP853",
            rtol=1e-12,
            atol=1e-13,
        ).y[:, -1]
        root = np.linalg.inv(np.linalg.cholesky(s1))
        off = max(
            float(np.max(np.abs(root @ (end[:n] - m1)))),
            float(
                np.max(np.abs(root @ (end[n : n + n * n].reshape(n, n) - s1) @ root.T))
            ),
        )
        tally.note("end of the integrated geodesic", off)
        tally.note("length", abs(length - way.distance))
        tally.expect(off <= 1e-7, f"{k}: end off by {off:.1e}")
        tally.expect(abs(length - way.distance) <= 1e-7, f"{k}: length")
        tally.expect(way.lower <= way.distance * (1 + 1e-12), f"{k}: lower bound")
        tally.note("lower bound against the distance", way.lower / way.distance)
        tally.note(
            "length without the skew matrix", _plain(m0, s0, m1, s1) / way.distance
        )
    return tally


def _plain(m0: Any, s0: Any, m1: Any, s1: Any) -> float:
    """Return the length of the way of matrices without the skew part.

    References:
        [EQ-INFO-NORMAL-001].

    """
    n = len(m0)
    root = np.linalg.inv(np.linalg.cholesky(s0))
    m, s = root @ (m1 - m0), root @ s1 @ root.T
    low = np.eye(2 * n + 1)
    low[n, :n], low[n + 1 :, n] = m, -m
    low[n + 1 :, :n] = -0.5 * np.outer(m, m)
    middle = np.zeros((2 * n + 1, 2 * n + 1))
    middle[:n, :n], middle[n, n], middle[n + 1 :, n + 1 :] = np.linalg.inv(s), 1.0, s
    values = np.linalg.eigvalsh(low @ middle @ low.T)[-n:]
    return 0.5 * math.sqrt(2 * float(np.sum(np.log(np.maximum(values, 1.0)) ** 2)))


def curved_models(rng: random.Random, count: int) -> Tally:
    """Change the parameters of random models, and search all directions.

    References:
        [EQ-LM-NONLIN-001].

    """
    tally = Tally()
    generator = np.random.default_rng(rng.randrange(2**32))
    for k in range(count):
        p = rng.randint(1, 4)
        n = p + rng.randint(1, 6)
        waves = [
            [
                (
                    rng.gauss(0, 1),
                    [rng.gauss(0, 0.7) for _ in range(p)],
                    rng.uniform(0, 6),
                )
                for _ in range(3)
            ]
            for _ in range(n)
        ]
        turn = [[rng.gauss(0, 1) + 2 * (i == j) for j in range(p)] for i in range(p)]
        place = [rng.uniform(-1, 1) for _ in range(p)]

        def model(t: Sequence[Any], waves: Any = waves) -> list[Any]:
            """Return a sum of waves for every reading.

            References:
                [EQ-LM-NONLIN-001]. No equation is evaluated.

            """
            return [
                admath.fsum(
                    [
                        a
                        * admath.sin(
                            admath.fsum([u * w for u, w in zip(t, f, strict=True)]) + c
                        )
                        for a, f, c in row
                    ]
                )
                for row in waves
            ]

        def other(z: Sequence[Any], turn: Any = turn, model: Any = model) -> list[Any]:
            """Return the same model with other parameters.

            References:
                [EQ-LM-NONLIN-001]. No equation is evaluated.

            """
            bent = [v + 0.2 * admath.sin(v) for v in z]
            return model(
                [
                    admath.fsum([a * b for a, b in zip(row, bent, strict=True)])
                    for row in turn
                ]
            )

        # The new parameters of the same point, by the method of Newton.
        flat = np.linalg.solve(np.array(turn), np.array(place))
        same = [
            float(
                optimize.brentq(
                    lambda z, v=v: z + 0.2 * math.sin(z) - v, v - 1, v + 1, xtol=1e-15
                )
            )
            for v in flat
        ]
        try:
            one, two = nonlinearity(model, place, 1.0), nonlinearity(other, same, 1.0)
        except ArithmeticError:
            tally.outcomes["parameters not determined"] += 1
            continue
        size = one.intrinsic_limit + 1e-12
        off = abs(one.intrinsic - two.intrinsic) / size
        tally.note("intrinsic curvature, relative change", off)
        tally.expect(off <= 1e-10, f"{k}: changed by {off:.1e}")
        off = abs(one.intrinsic_mean - two.intrinsic_mean) / size
        tally.expect(off <= 1e-10, f"{k}: mean changed by {off:.1e}")
        # Derivatives of the reference by hand.
        t = np.array(place)
        v, w = np.zeros((n, p)), np.zeros((n, p, p))
        for r, row in enumerate(waves):
            for a, f, c in row:
                f_ = np.array(f)
                v[r] += a * math.cos(f_ @ t + c) * f_
                w[r] -= a * math.sin(f_ @ t + c) * np.outer(f_, f_)
        q, _ = np.linalg.qr(v)
        d = generator.normal(size=(100_000 // max(1, count // 100), p))
        bent = np.einsum("ri,sij,rj->rs", d, w, d)
        along = bent @ q
        across = bent - along @ q.T
        length = np.sum((d @ v.T) ** 2, axis=1)
        radius = _radius(p)
        for name, part, found, limit in (
            ("across", across, one.intrinsic, one.intrinsic_limit),
            ("along", along, one.effects, one.effects_limit),
        ):
            best = radius * float(np.max(np.linalg.norm(part, axis=1) / length))
            tally.expect(
                found >= best * (1 - 1e-9), f"{k}: a direction {name} bends more"
            )
            tally.expect(found <= limit * (1 + 1e-12), f"{k}: limit {name}")
            if limit > 0:
                tally.note(f"{name}: search against the result", best / found)
                tally.note(f"{name}: result against its limit", found / limit)
    return tally


def _radius(size: int) -> float:
    """Return the radius of the confidence region for a known variance.

    References:
        [EQ-LM-NONLIN-001].

    """
    return math.sqrt(
        2
        * float(
            mpmath.findroot(
                lambda x: mpmath.gammainc(size / 2, 0, x, regularized=True) - 0.95,
                size / 2 + 2,
            )
        )
    )


def biases(rng: random.Random, count: int) -> Tally:
    """Fit five models to simulated readings and compare the mean error.

    References:
        [EQ-LM-NONLIN-002].

    """
    tally = Tally()
    generator = np.random.default_rng(rng.randrange(2**32))
    x = np.array([0.02, 0.06, 0.11, 0.22, 0.56, 1.1])
    t = np.linspace(0.2, 3.0, 10)
    cases: dict[str, tuple[Any, Any, Any, float]] = {
        "enzyme": (
            lambda p: [p[0] * v / (p[1] + v) for v in x],
            lambda p: np.array([p[0] * v / (p[1] + v) for v in x]),
            [200.0, 0.06],
            8.0,
        ),
        "decay": (
            lambda p: [p[0] * admath.exp(-p[1] * v) for v in t],
            lambda p: p[0] * np.exp(-p[1] * t),
            [2.0, 0.8],
            0.06,
        ),
        "rate only": (
            lambda p: [admath.exp(-p[0] * v) for v in t],
            lambda p: np.exp(-p[0] * t),
            [1.0],
            0.08,
        ),
        "growth": (
            lambda p: [p[0] / (1 + p[1] * admath.exp(-p[2] * v)) for v in 2 * t],
            lambda p: p[0] / (1 + p[1] * np.exp(-p[2] * 2 * t)),
            [5.0, 9.0, 1.2],
            0.08,
        ),
        "wave": (
            lambda p: [p[0] * admath.sin(p[1] * v + p[2]) for v in t],
            lambda p: p[0] * np.sin(p[1] * t + p[2]),
            [1.0, 2.0, 0.4],
            0.1,
        ),
    }
    for name, (model, plain, truth, sigma) in cases.items():
        found = nonlinearity(model, truth, sigma)
        exact, start = plain(truth), np.array(truth)
        errors = np.empty((count, len(truth)))
        for i in range(count):
            y = exact + sigma * generator.normal(size=len(exact))
            fit = optimize.least_squares(
                lambda p, y=y, plain=plain: plain(p) - y,
                start,
                xtol=1e-11,
                ftol=1e-11,
                x_scale=np.abs(start),
            )
            errors[i] = fit.x - start
        mean, scatter = errors.mean(axis=0), errors.std(axis=0) / math.sqrt(count)
        for j, bias in enumerate(found.bias):
            distance = abs(bias - mean[j]) / scatter[j]
            tally.note("distance in standard errors of the simulation", distance)
            tally.note(
                "bias in standard errors of the simulation", abs(bias) / scatter[j]
            )
            tally.expect(distance <= 4.0, f"{name}, parameter {j}: {distance:.1f}")
    return tally


def edges(rng: random.Random, count: int) -> Tally:
    """Compare the ways to known limits with an integration of the reference.

    References:
        [EQ-LM-LIMIT-001].

    """
    tally = Tally()
    x = np.array([0.1, 0.2, 0.4, 0.6, 0.9])
    t = np.linspace(0.2, 3.0, 12)
    dose = np.array([0.3, 0.6, 1.0, 2.0, 4.0, 8.0])
    cases: dict[str, tuple[Any, Any, Callable[[], list[float]], float, Any]] = {
        # Name: model, model in NumPy, estimates, sigma, growth and kind of the edge.
        "enzyme, low concentrations": (
            lambda p: [p[0] * v / (p[1] + v) for v in x],
            lambda p: p[0] * x / (p[1] + x),
            lambda: [rng.uniform(5, 15), rng.uniform(3, 8)],
            0.05,
            ((1.0, 1.0), False),
        ),
        "enzyme, high concentrations": (
            lambda p: [p[0] * v / (p[1] + v) for v in 40 * x],
            lambda p: p[0] * 40 * x / (p[1] + 40 * x),
            lambda: [rng.uniform(5, 15), rng.uniform(0.1, 0.4)],
            0.3,
            ((0.0, -1.0), False),
        ),
        "two rates": (
            lambda p: [admath.exp(-p[0] * v) + admath.exp(-p[1] * v) for v in t],
            lambda p: np.exp(-p[0] * t) + np.exp(-p[1] * t),
            lambda: [1.0, rng.uniform(1.1, 1.6)],
            0.1,
            ((1.0, -1.0), True),
        ),
        "small offset": (
            lambda p: [p[0] * admath.exp(-p[1] * v) + p[2] for v in t],
            lambda p: p[0] * np.exp(-p[1] * t) + p[2],
            lambda: [2.0, rng.uniform(0.6, 1.2), rng.uniform(0.02, 0.06)],
            0.05,
            ((0.0, 0.0, -1.0), False),
        ),
        "steep switch": (
            lambda p: [p[0] / (1 + (p[1] / v) ** p[2]) for v in dose],
            lambda p: p[0] / (1 + (p[1] / dose) ** p[2]),
            lambda: [1.0, 1.0, rng.uniform(5, 8)],
            0.05,
            ((0.0, 0.0, 1.0), False),
        ),
    }
    for k in range(count):
        for name, (model, plain, draw, sigma, (growth, finite)) in cases.items():
            truth = draw()
            found = model_limits(model, truth, sigma)
            tally.expect(found, f"{k}: {name}: nothing found")
            if not found:
                continue
            near = min(found, key=lambda limit: limit.width)
            wrong = max(
                abs(a - b) for a, b in zip(_signed(near.growth), growth, strict=True)
            )
            tally.note("growth, error", wrong)
            tally.expect(
                wrong <= 0.05 and near.finite == finite, f"{k}: {name}: {near.growth}"
            )
            width = _width(plain, truth, sigma, near, finite)
            off = abs(width - near.width)
            tally.note("width, error", off)
            tally.note("width", near.width)
            tally.expect(off <= 1e-6 * (1 + width), f"{k}: {name}: width {off:.1e}")
            tally.expect(near.loss <= near.width * (1 + 1e-6), f"{k}: {name}: loss")
    return tally


def _signed(growth: Sequence[float]) -> list[float]:
    """Return the rates of growth, exchanged so that the first large one is positive.

    References:
        [EQ-LM-LIMIT-001]. Two equal rates may be named in both orders.

    """
    if len(growth) == 2 and growth[0] * growth[1] < -0.5:
        return [1.0, -1.0]
    return list(growth)


def _width(
    plain: Any, truth: Sequence[float], sigma: float, near: Any, finite: bool
) -> float:
    """Return the length of the way to an edge by an integration of its own.

    The state is moved along the surface of predictions; derivatives come from steps
    along the imaginary axis and from differences.

    References:
        [EQ-LM-LIMIT-001].

    """
    p = len(truth)
    start = np.log(np.array(truth))

    def slopes(z: Any) -> Any:
        """Return the derivatives of the predictions.

        References:
            [EQ-LM-LIMIT-001].

        """
        rows = []
        for i in range(p):
            shifted = z.astype(complex)
            shifted[i] += 1e-30j
            rows.append(plain(np.exp(shifted)).imag / 1e-30 / sigma)
        return np.array(rows).T

    def bend(z: Any, v: Any) -> Any:
        """Return the second derivative along a direction.

        References:
            [EQ-LM-LIMIT-001].

        """
        size = np.max(np.abs(v))
        unit, h = v / size, 1e-3
        total = np.zeros(len(plain(np.exp(z))))
        for step, weight in ((1, 45), (2, -9), (3, 1)):
            for sign in (1, -1):
                total += sign * weight * (slopes(z + sign * step * h * unit) @ unit)
        return total / (60 * h) * size * size

    def motion(_: float, y: Any) -> Any:
        """Return the geodesic with the path in the logarithms as its parameter.

        References:
            [EQ-LM-LIMIT-001].

        """
        z, v = y[:p], y[p : 2 * p]
        size = np.linalg.norm(v)
        pull = -np.linalg.lstsq(slopes(z), bend(z, v), rcond=None)[0]
        return np.concatenate([v / size, pull / size, [1.0 / size]])

    values, vectors = np.linalg.eigh(slopes(start).T @ slopes(start))
    way = vectors[:, 0] / math.sqrt(values[0])
    # Of both signs take the one that leads to the edge that was found.
    goal = np.log(np.array(near.parameters)) - start
    best = math.inf
    for sign in (1.0, -1.0):
        if not finite and sign * float(way @ goal) < 0:
            continue
        y = np.concatenate([start, sign * way, [0.0]])
        path = 0.0
        stride = 0.02 if finite else 0.25
        length = math.nan
        rest = math.inf
        while path < 40.0 and rest > 1e-5 * y[-1]:
            ahead = integrate.solve_ivp(
                motion, (0, stride), y, method="DOP853", rtol=1e-11, atol=1e-12
            )
            if not ahead.success or not np.all(np.isfinite(ahead.y[:, -1])):
                break
            new = ahead.y[:, -1]
            speeds = np.linalg.norm(y[p : 2 * p]), np.linalg.norm(new[p : 2 * p])
            growth = motion(0.0, new)[p : 2 * p] @ new[p : 2 * p] / speeds[1] ** 2
            y, path = new, path + stride
            if growth > 0:
                rest = 1.0 / ((2.0 if finite else 1.0) * growth * speeds[1])
                length = float(y[-1]) + rest
            if finite and growth > 0:
                stride = min(stride, 0.3 / growth)
                if growth > 3e3:
                    break
        if math.isfinite(length):
            best = min(best, length)
    return best
