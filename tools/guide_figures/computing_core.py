"""Figure of the guide on the same digits in less time (ADR-0699 to ADR-0710).

- ``times-as-fast``: how many times as fast ten kinds of work have become, in Python
  alone and with the compiled kernels.

The times are the stored measurements in ``benchmarks/results/``; nothing is measured
while the figure is drawn.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from matplotlib import ticker

from uncertis._scimeta import source as _source
from uncertis.visualization import theme

from . import GuideFigure
from .applied_mathematics import SIZE

RESULTS = Path(__file__).resolve().parents[2] / "benchmarks" / "results"
#: Cases of ``benchmarks/computing_core.py`` and what they do.
ROWS = (
    ("many/inverse_30", "Inverse of 30 rows, solved together"),
    ("dense/lu_solve/30", "Linear system, 30 unknowns"),
    ("dense/symmetric_eigen/30", "Eigenvalues, 30 rows"),
    ("dense/matmul/30", "Product of matrices, 30 rows"),
    ("transforms/fft_1000", "Fourier transform, 1,000 numbers"),
    ("autodiff/recorded_value", "Recorded formula, 178 operations"),
    ("sparse/cholesky_1600", "Factor of a sparse matrix"),
    ("models/gaussian_process_fit", "Fit of a Gaussian process"),
    ("models/kalman_filter", "Kalman filter, 100 steps"),
    ("ode/event", "Orbit up to an event"),
    ("autodiff/reverse_gradient", "Derivative, not recorded"),
)


@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _times(part: str) -> dict[str, float]:
    """Return the smallest times of one stored file, by the name of the case.

    References:
        [REF-UNCERTIS-REPORTING]. No equation is evaluated.

    """
    path = RESULTS / f"computing_core_{part}_py313.json"
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    return {name: float(case["best"]) for name, case in cases.items()}


@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _gains() -> tuple[Any, dict[str, str]]:
    """Draw the gain of every kind of work, without and with kernels.

    References:
        [REF-UNCERTIS-REPORTING]. No equation is evaluated.

    """
    before = {**_times("before"), **_times("second_before"), **_times("third_before")}
    python, kernels = _times("after"), _times("kernels")
    gains = [
        (label, before[name] / python[name], before[name] / kernels[name])
        for name, label in ROWS
    ]
    axes = theme.new_axes(figsize=SIZE)
    blue, dark = theme.role_colour("observed"), theme.role_colour("model")
    places = [float(len(gains) - k) for k in range(len(gains))]
    for y, (_, low, high) in zip(places, gains, strict=True):
        axes.plot([low, high], [y, y], color=theme.role_colour("context"), linewidth=1)
    # Where both agree, the small mark of Python lies on the large one.
    theme.points(axes, [g[2] for g in gains], places, color=dark, size=95.0)
    theme.points(axes, [g[1] for g in gains], places, color=blue, size=32.0, marker="D")
    for y, (_, _, high) in zip(places, gains, strict=True):
        axes.annotate(
            f"{high:.0f}" if high >= 10.0 else f"{high:.1f}",
            (high, y),
            xytext=(8.0, 0.0),
            textcoords="offset points",
            va="center",
        )
    axes.set_xscale("log")
    axes.set_xlim(0.8, 1600.0)
    axes.set_ylim(0.3, len(gains) + 1.4)
    axes.set_yticks(places, [g[0] for g in gains])
    axes.xaxis.set_major_locator(ticker.FixedLocator([1.0, 10.0, 100.0, 1000.0]))
    axes.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes.xaxis.set_minor_formatter(ticker.NullFormatter())
    for gain, text, colour in (
        (gains[0][1], "Python alone", blue),
        (gains[0][2], "with kernels", dark),
    ):
        theme.direct_labels(axes, [(gain * 0.42, len(gains) + 0.75, text, colour)])
    theme.axis_labels(axes, "Times as fast as before", "")
    theme.title_block(
        axes,
        "The same digits, up to several hundred times as fast",
        "Old Python code against the present one, on one machine",
    )
    named = {name: gain for (name, _), gain in zip(ROWS, gains, strict=True)}
    facts = {
        "inverse in Python": f"{named['many/inverse_30'][1]:.0f} times",
        "inverse with kernels": f"{named['many/inverse_30'][2]:.0f} times",
        "formula in Python": f"{named['autodiff/recorded_value'][1]:.0f} times",
        "linear system": f"{named['dense/lu_solve/30'][2]:.0f} times",
    }
    return axes.figure, facts


FIGURES = [
    GuideFigure(
        name="times-as-fast",
        guide="same-digits-in-less-time",
        alt=(
            "For eleven kinds of work two marks on a logarithmic scale show how many "
            "times as fast it is than before, in Python alone and with compiled kernels"
        ),
        draw=_gains,
    ),
]
