"""Value-and-gradient oracle choosing forward mode, reverse mode, or differences.

:class:`GradientEvaluator` is the single place where the inference engines
(HMC, NUTS, ADVI, the probabilistic-programming layer) turn a log-density
into a value and a gradient. It lives in its own module because it uses both
:mod:`uncertis.numerics.autodiff.forward` (forward mode, ADR-0065) and
:mod:`uncertis.numerics.autodiff.reverse` (reverse mode, ADR-0069), and the
latter builds on the former.

Options (``GRADIENT_OPTIONS``)
    ``"auto"``
        forward mode; if the function rejects dual numbers with a
        ``TypeError`` while its float evaluation succeeds, switch permanently
        to finite differences and record the reason.
    ``"auto-reverse"``
        the same with reverse mode.
    ``"auto-recorded"``
        the same with reverse mode that is repeated from a record where the function has
        one, with the same bits. The function must depend on its argument alone. The
        method is still ``"reverse"``, because this is what the record contains.
    ``"autodiff"`` / ``"forward"``
        forward mode only (raises if unsupported).
    ``"reverse"``
        reverse mode only (raises if unsupported).
    ``"recorded"``
        reverse mode whose operations are written down and then repeated without
        Python (:mod:`uncertis.numerics.autodiff.recording`). The same bits, 30 to 100
        times as fast with the compiled kernels and 5 times without them. The function
        must depend on its argument alone.
    ``"finite-difference"`` / ``"finite"``
        always the injected finite-difference callable.
    a callable
        an analytic gradient.

The recorded ``method`` is ``"autodiff"`` (forward mode, the label used since
ADR-0065), ``"reverse"``, ``"recorded"``, ``"finite-difference"``, or ``"analytic"``.

A function that is written with ``math`` refuses numbers with derivatives. Then a copy
with ``admath`` takes its place (:func:`~uncertis.numerics.with_admath`, ADR-0766).
``"auto"`` uses differences instead, because the forward mode would take several times
as long.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff.differentiated import Differentiated
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    LostDerivativeError,
    _differentiation,
    _first_order,
    _seeds,
)
from uncertis.numerics.autodiff.recording import PATIENCE, RecordedFunction
from uncertis.numerics.autodiff.reverse import _input_adjoints, _record_scalar
from uncertis.numerics.autodiff.substitution import with_admath

GradientCallable = Callable[[tuple[float, ...]], Sequence[float]]
FiniteDifference = Callable[
    [Callable[[tuple[float, ...]], float], tuple[float, ...]], Sequence[float]
]

GRADIENT_OPTIONS: tuple[str, ...] = (
    "auto",
    "auto-reverse",
    "auto-recorded",
    "autodiff",
    "forward",
    "reverse",
    "recorded",
    "finite-difference",
    "finite",
)
_ALIASES = {"forward": "autodiff", "finite": "finite-difference"}
_AUTOMATIC = {
    "auto": "autodiff",
    "auto-reverse": "reverse",
    "auto-recorded": "reverse",
}
_EXACT = ("autodiff", "reverse", "recorded")
_OTHER_OPTIONS = (
    ". The options 'recorded' and 'reverse' differentiate a copy of the function with "
    "admath"
)


class GradientEvaluator:
    """Value-and-gradient oracle: analytic, autodiff, or finite differences.

    ``option`` selects the gradient (see the module docstring for the full
    list): ``"auto"`` (default, forward mode with finite-difference
    fallback), ``"auto-reverse"`` (reverse mode with fallback), ``"auto-recorded"`` (the
    same, repeated from a record), ``"autodiff"``
    or ``"forward"`` and ``"reverse"`` (one mode, no fallback), ``"recorded"``
    (reverse mode, repeated from a record),
    ``"finite-difference"`` or ``"finite"``, or a callable analytic gradient.
    A fallback happens only when evaluating the function on dual numbers or
    reverse-mode variables raises a ``TypeError`` (including
    :class:`~uncertis.numerics.AutodiffUnsupportedError`) while the plain
    float evaluation succeeds; errors that also occur for floats propagate
    unchanged.

    A function that uses ``math`` raises this error. Its copy with ``admath`` is asked
    then, unless the option is ``"auto"``, and from then on if it takes the numbers. The
    copy is made for every use, so it sees the global names as they are. What it stores
    under a global name is lost.

    A gradient after many decisions is compared with the function once, and so is the
    value of a copy. This finds a bisection inside of the function, whose result has no
    derivative (:mod:`~uncertis.numerics.autodiff.differentiated`). It has the same
    consequence as an unsupported operation.

    The evaluator never counts function calls itself; wrap ``function`` in a
    counter to account for them. One dual or one reverse-mode evaluation is
    one call; the backward sweep of reverse mode does not call the function.

    Args:
        function: Scalar function of a tuple of numbers.
        option: Gradient choice (see above).
        finite_difference: ``(f, x) -> grad`` used by the finite-difference
            modes (required for ``"auto"``, ``"auto-reverse"``, ``"auto-recorded"`` and
            the finite-difference options).

    Raises:
        TypeError: If ``function`` or a callable ``option`` is not callable.
        ValueError: For an unknown option or a missing ``finite_difference``.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-BAYDIN-ETAL-2018,
        Section 3], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """

    __slots__ = (
        "_analytic",
        "_differentiated",
        "_finite_difference",
        "_function",
        "_record",
        "fallback_reason",
        "gradient_evaluations",
        "method",
        "repeats",
        "requested",
    )

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __init__(
        self,
        function: Callable[..., object],
        option: str | GradientCallable = "auto",
        *,
        finite_difference: FiniteDifference | None = None,
    ) -> None:
        """Validate the option and choose the initial method.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No equation is evaluated.

        """
        if not callable(function):
            raise TypeError("function must be callable")
        self._function = function
        # The forward mode of a copy takes several times as long as differences.
        self._differentiated = Differentiated(function, copies=option != "auto")
        self._finite_difference = finite_difference
        self._analytic: GradientCallable | None = None
        self._record: RecordedFunction | None = None
        #: Whether a record may take the place of calls of the function.
        self.repeats = False
        self.fallback_reason: str | None = None
        self.gradient_evaluations = 0
        if callable(option):
            self._analytic = option
            self.requested = "analytic"
            self.method = "analytic"
            return
        if option not in GRADIENT_OPTIONS:
            raise ValueError(
                "gradient must be one of "
                + ", ".join(map(repr, GRADIENT_OPTIONS))
                + ", or a callable"
            )
        requested = _ALIASES.get(option, option)
        if requested not in _EXACT and finite_difference is None:
            raise ValueError("finite_difference is required for this option")
        self.requested = requested
        self.method = _AUTOMATIC.get(requested, requested)
        self.repeats = requested in ("recorded", "auto-recorded")

    @property
    @_equation("EQ-AD-CONFIRM-001")
    def comparisons(self) -> int:
        """Return how many calls of the function served to compare derivatives.

        References:
            [EQ-AD-CONFIRM-001]. No equation is evaluated.

        """
        return self._differentiated.comparisons

    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def compiled(self) -> object:
        """Return the record of value and gradient for a loop in compiled code.

        ``None`` if there is none, or if the kernels are absent or off.

        References:
            Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

        """
        if not self.repeats or self._record is None:
            return None
        return self._record.compiled_slopes

    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def _float_value(self, x: tuple[float, ...]) -> float:
        """Evaluate the function on plain floats.

        References:
            Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

        """
        return float(cast(float, self._function(x)))

    @_equation("EQ-AD-DUAL-001")
    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Chapter 3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def _automatic(
        self, x: tuple[float, ...]
    ) -> tuple[float, tuple[float, ...] | None]:
        """Return value and gradient by the current automatic mode.

        The gradient is ``None`` for a non-finite value; reverse mode then
        skips the backward sweep.

        References:
            [EQ-AD-DUAL-001], [EQ-AD-REVERSE-001],
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        if self.repeats:
            if self._record is None or self._record.dimension != len(x):
                self._record = RecordedFunction(
                    self._function,
                    len(x),
                    patience=PATIENCE,
                    warn=self.method == "recorded",
                )
            return self._record.value_and_gradient(x)
        if self.method == "reverse":
            value, tape, index = _record_scalar(self._differentiated, x)
            if not math.isfinite(value):
                return value, None
            return value, _input_adjoints(tape, index, len(x), value)
        seeds = _seeds(x)
        with _differentiation(seeds[0].order):
            output = self._differentiated(seeds)
        value, grad = _first_order(output, len(x), seeds[0].order)
        if not math.isfinite(value):
            return value, None
        return value, grad

    @_equation("EQ-AD-DUAL-001")
    @_equation("EQ-AD-REVERSE-001")
    @_equation("EQ-OPT-FD-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Chapter 3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    @_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
    def value_and_gradient(
        self, x: Sequence[float]
    ) -> tuple[float, tuple[float, ...] | None]:
        """Return ``(f(x), grad f(x))``, with ``None`` for a non-finite ``f(x)``.

        Args:
            x: Evaluation point.

        Returns:
            Value and gradient (``None`` when the value is not finite, so no
            derivative work is wasted outside the support).

        Raises:
            AutodiffUnsupportedError: In ``"autodiff"``/``"forward"``,
                ``"reverse"`` or ``"recorded"`` mode for a function that does not
                support it.
            RecordingError: In ``"recorded"`` mode for a function that depends on
                something else than its argument.
            ValueError: If an analytic gradient has the wrong length.

        Equation:
            [EQ-AD-DUAL-001], [EQ-AD-REVERSE-001], [EQ-OPT-FD-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3],
            [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

        """
        point = tuple(float(v) for v in x)
        if self.method in _EXACT:
            try:
                value, grad = self._automatic(point)
            except TypeError as error:
                if self.requested in _EXACT:
                    if isinstance(error, AutodiffUnsupportedError):
                        raise
                    mode = (
                        "Dual numbers"
                        if self.method == "autodiff"
                        else "reverse-mode variables"
                    )
                    raise AutodiffUnsupportedError(
                        f"function does not support {mode}: {error}"
                    ) from error
                value = self._float_value(point)
                self.method, self.repeats = "finite-difference", False
                self.fallback_reason = f"{type(error).__name__}: {error}"
                lost = isinstance(error, LostDerivativeError)
                if not lost and with_admath(self._function) is not self._function:
                    self.fallback_reason += _OTHER_OPTIONS
            else:
                if grad is None:
                    return value, None
                self.gradient_evaluations += 1
                return value, grad
        else:
            value = self._float_value(point)
        if not math.isfinite(value):
            return value, None
        self.gradient_evaluations += 1
        if self._analytic is not None:
            grad = tuple(float(g) for g in self._analytic(point))
            if len(grad) != len(point):
                raise ValueError("gradient must match the state dimension")
            return value, grad
        assert self._finite_difference is not None
        evaluate = cast(Callable[[tuple[float, ...]], float], self._float_value)
        return value, tuple(float(g) for g in self._finite_difference(evaluate, point))

    @_equation("EQ-AD-DUAL-001")
    @_equation("EQ-AD-REVERSE-001")
    @_equation("EQ-OPT-FD-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def gradient(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return ``grad f(x)``.

        Args:
            x: Evaluation point with a finite value.

        Returns:
            Gradient.

        Raises:
            ValueError: If ``f(x)`` is not finite.

        Equation:
            [EQ-AD-DUAL-001], [EQ-AD-REVERSE-001], [EQ-OPT-FD-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        value, grad = self.value_and_gradient(x)
        if grad is None:
            raise ValueError(f"function value {value} is not finite")
        return grad
