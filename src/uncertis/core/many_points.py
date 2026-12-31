"""Values of a function at many points that are known in advance (ADR-0719).

A function of one point can offer two more methods. ``many(points)`` returns its values
at all points, and ``outcomes(points)`` does so without stopping at an error: it returns
the exception in the place of the value. The functions of a
:class:`~uncertis.uq.modeling.ProbabilisticModel` have them, and run the points in
parallel, as a batch or from a cache. Algorithms call :func:`values_at` and its
relatives, which work with every function.

Main entry points:
    ``values_at``: The values at many points.
    ``outcomes_at``: The values there, and the errors where there are none.
    ``values_of_groups``: The same for groups of points, one group after the other.
    ``search_together``: Searches that each need one value after the other.
    ``Composition``: A function with something before and after it.
    ``Ahead``: A function that is asked for some points before an algorithm starts.

Assumptions:
    The value at a point does not depend on the points before it.

Common pitfalls:
    - Points must be drawn before they are evaluated. This changes nothing as long as
      the function takes no numbers from the same generator.

References:
    [EQ-BATCH-001].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from itertools import chain
from typing import Any, TypeVar

from uncertis._scimeta import equation as _equation
from uncertis.core._keeping import kept

__all__ = [
    "Ahead",
    "Composition",
    "outcomes_at",
    "search_together",
    "takes_many",
    "values_at",
    "values_of_groups",
]

_Asked = TypeVar("_Asked")
_Told = TypeVar("_Told")
_Found = TypeVar("_Found")


@_equation("EQ-BATCH-001")
def _method(function: Callable[[Any], Any], name: str) -> Callable[..., Any] | None:
    """Return a method of a function for many points, or ``None``.

    A function of the user may be an object with an attribute of that name, such as a
    list of ``outcomes``, that is no method.

    References:
        [EQ-BATCH-001]. No equation is evaluated.

    """
    found = getattr(function, name, None)
    return found if callable(found) else None


@_equation("EQ-BATCH-001")
def takes_many(function: Callable[[Any], Any]) -> bool:
    """Return whether a function can be asked for its values at many points together.

    References:
        [EQ-BATCH-001].

    """
    while isinstance(function, Composition | Ahead):
        function = function.function
    return _method(function, "many") is not None


@_equation("EQ-BATCH-001")
def values_at(
    function: Callable[[Any], Any], points: Iterable[Sequence[float]]
) -> list[Any]:
    """Return the values of a function at many points, in their order.

    Args:
        function: Function of one point. If it has a method ``many``, this is called
            once with a list of all points and has to return as many values; the
            function of a model evaluates them in parallel or as a batch (ADR-0719).
        points: The points.

    Returns:
        One value for each point.

    Raises:
        ValueError: If ``many`` returns another number of values.

    Equation:
        [EQ-BATCH-001].

    References:
        [EQ-BATCH-001].

    """
    many = _method(function, "many")
    if many is None:
        return [kept(function(point)) for point in points]
    asked = list(points)
    return _as_many(many(asked), asked)


@_equation("EQ-BATCH-001")
def outcomes_at(
    function: Callable[[Any], Any], points: Iterable[Sequence[float]]
) -> list[Any]:
    """Return the value of a function or its error at each of many points.

    An error at one point does not keep the function from the others.

    Args:
        function: Function of one point. If it has a method ``outcomes``, this is called
            once with a list of all points and returns values and exceptions.
        points: The points.

    Returns:
        A value or an exception for each point, in their order.

    Raises:
        ValueError: If ``outcomes`` returns another number of values.

    Equation:
        [EQ-BATCH-001].

    References:
        [EQ-BATCH-001].

    """
    together = _method(function, "outcomes")
    if together is not None:
        asked = list(points)
        return _as_many(together(asked), asked)
    found: list[Any] = []
    for point in points:
        try:
            found.append(kept(function(point)))
        except Exception as error:
            found.append(error)
    return found


@_equation("EQ-BATCH-001")
def _as_many(found: Iterable[Any], points: Sequence[Any]) -> list[Any]:
    """Return values as a list if there is one for each point.

    References:
        [EQ-BATCH-001].

    """
    values = list(found)
    if len(values) != len(points):
        raise ValueError(f"expected {len(points)} values, received {len(values)}")
    return values


@_equation("EQ-BATCH-001")
def values_of_groups(
    function: Callable[[Any], Any],
    groups: Iterable[Sequence[Any]],
    *,
    together: int = 4096,
) -> Iterator[list[Any]]:
    """Yield the values of a function for one group of points after the other.

    If the function can take many points, the groups are collected until they have
    ``together`` points. So small groups do not limit the number of parallel runs, and
    not all points have to be in memory.

    Args:
        function: Function of one point; see :func:`values_at`.
        groups: Groups of points.
        together: From how many points on they are evaluated.

    Yields:
        The values at the points of a group.

    Equation:
        [EQ-BATCH-001].

    References:
        [EQ-BATCH-001].

    """
    waiting: list[Sequence[Any]] = []
    size, limit = 0, together if takes_many(function) else 1
    for group in chain(groups, (None,)):
        if group is not None:
            waiting.append(group)
            size += len(group)
        if waiting and (group is None or size >= limit):
            values = values_at(function, chain.from_iterable(waiting))
            start = 0
            for one in waiting:
                yield values[start : start + len(one)]
                start += len(one)
            waiting, size = [], 0


@_equation("EQ-BATCH-001")
def search_together(
    searches: Sequence[Generator[_Asked, _Told, _Found]],
    answer: Callable[[list[tuple[int, _Asked]]], Sequence[_Told]],
) -> list[_Found]:
    """Let several searches take their steps together, and return what they find.

    A search is a generator. It yields what it wants to know, is sent the answer, and
    returns its result; an example is
    :func:`~uncertis.numerics.optimize.root_finding.brent_search`.

    Args:
        searches: The searches.
        answer: Gets the questions of all searches that still run, each with the number
            of its search, and returns the answers.

    Returns:
        The results in the order of the searches.

    Raises:
        ValueError: If the number of answers is wrong.

    Equation:
        [EQ-BATCH-001].

    References:
        [EQ-BATCH-001].

    """
    found: dict[int, _Found] = {}
    asked: list[tuple[int, _Asked]] = []
    for k, search in enumerate(searches):
        try:
            asked.append((k, next(search)))
        except StopIteration as end:
            found[k] = end.value
    while asked:
        answers = answer(asked)
        following: list[tuple[int, _Asked]] = []
        for (k, _), told in zip(asked, answers, strict=True):
            try:
                following.append((k, searches[k].send(told)))
            except StopIteration as end:
                found[k] = end.value
        asked = following
    return [found[k] for k in range(len(searches))]


class Composition:
    """The function ``after(function(before(point)))``, also at many points together.

    Attributes:
        function: Function of a point, perhaps with a method ``many``.
        before: What happens to a point first, or ``None``.
        after: What happens to a value, for example a check, or ``None``.
        joined: A function of the original point and the value that belongs to it, or
            ``None``. It comes last.

    References:
        [EQ-BATCH-001].

    """

    __slots__ = ("after", "before", "function", "joined")

    @_equation("EQ-BATCH-001")
    def __init__(
        self,
        function: Callable[[Any], Any],
        *,
        before: Callable[[Any], Any] | None = None,
        after: Callable[[Any], Any] | None = None,
        joined: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        """Keep the functions.

        References:
            [EQ-BATCH-001].

        """
        self.function = function
        self.before = before
        self.after = after
        self.joined = joined

    @_equation("EQ-BATCH-001")
    def __call__(self, point: Any) -> Any:
        """Return the value at one point.

        References:
            [EQ-BATCH-001].

        """
        value = self.function(point if self.before is None else self.before(point))
        return self._finished(point, value)

    @_equation("EQ-BATCH-001")
    def _finished(self, point: Any, value: Any) -> Any:
        """Return what becomes of a value of the function.

        References:
            [EQ-BATCH-001].

        """
        if self.after is not None:
            value = self.after(value)
        return value if self.joined is None else self.joined(point, value)

    @_equation("EQ-BATCH-001")
    def many(self, points: Iterable[Any]) -> list[Any]:
        """Return the values at many points; the function gets all of them together.

        A function that cannot take them is called once for each point, and every value
        goes through ``after`` before the next call.

        References:
            [EQ-BATCH-001].

        """
        if not takes_many(self.function):
            return [self(point) for point in points]
        before, given = self.before, list(points)
        asked = given if before is None else [before(point) for point in given]
        found = values_at(self.function, asked)
        if self.after is None and self.joined is None:
            return found
        return list(map(self._finished, given, found))

    @_equation("EQ-BATCH-001")
    def outcomes(self, points: Iterable[Any]) -> list[Any]:
        """Return the value or the error at each of many points.

        References:
            [EQ-BATCH-001].

        """
        before, given = self.before, list(points)
        found = [p if before is None else _tried(before, p) for p in given]
        good = [k for k, p in enumerate(found) if not isinstance(p, Exception)]
        values = outcomes_at(self.function, [found[k] for k in good])
        for k, value in zip(good, values, strict=True):
            if not isinstance(value, Exception):
                value = _tried(self._finished, given[k], value)
            found[k] = value
        return found


@_equation("EQ-BATCH-001")
def _tried(function: Callable[..., Any], *arguments: Any) -> Any:
    """Return the value of a function or its error.

    References:
        [EQ-BATCH-001].

    """
    try:
        return function(*arguments)
    except Exception as error:
        return error


class Ahead:
    """A function that was asked for some of its values in advance.

    An algorithm that needs one value after the other is written with single calls. If
    it is certain to need some points, they are asked for before it starts, and the
    calls find the values here. An error is raised when the algorithm comes to its
    point. Calls at other points go to the function.

    Attributes:
        function: The function.

    References:
        [EQ-BATCH-001].

    """

    __slots__ = ("_known", "function")

    @_equation("EQ-BATCH-001")
    def __init__(self, function: Callable[[Any], Any]) -> None:
        """Start without values.

        References:
            [EQ-BATCH-001].

        """
        self.function = function
        self._known: dict[Any, list[Any]] = {}

    @staticmethod
    @_equation("EQ-BATCH-001")
    def _key(point: tuple[float, ...]) -> Any:
        """Return what tells a point from all others, also ``0.0`` from ``-0.0``.

        References:
            [EQ-BATCH-001].

        """
        if 0.0 in point:
            return point, tuple([math.copysign(1.0, value) for value in point])
        return point

    @_equation("EQ-BATCH-001")
    def ask(self, points: Iterable[tuple[float, ...]]) -> None:
        """Ask the function for points; one that is given twice is used up twice.

        References:
            [EQ-BATCH-001].

        """
        asked = list(points)
        self.put(asked, outcomes_at(self.function, asked))

    @_equation("EQ-BATCH-001")
    def put(
        self, points: Iterable[tuple[float, ...]], outcomes: Iterable[Any]
    ) -> None:
        """Take over values and errors that are known already.

        References:
            [EQ-BATCH-001].

        """
        for point, value in zip(points, outcomes, strict=True):
            self._known.setdefault(self._key(point), []).append(value)

    @_equation("EQ-BATCH-001")
    def seen(self, point: tuple[float, ...]) -> Any:
        """Return the next value or error for a point without using it up, or ``None``.

        References:
            [EQ-BATCH-001].

        """
        waiting = self._known.get(self._key(point))
        return waiting[0] if waiting else None

    @_equation("EQ-BATCH-001")
    def __call__(self, point: tuple[float, ...]) -> Any:
        """Return the value at a point, or raise the error that belongs to it.

        References:
            [EQ-BATCH-001].

        """
        known = self._take(point)
        if not known:
            return self.function(point)
        if isinstance(known[0], Exception):
            raise known[0]
        return known[0]

    @_equation("EQ-BATCH-001")
    def outcomes(self, points: Iterable[tuple[float, ...]]) -> list[Any]:
        """Return known values and errors, and ask for all others together.

        References:
            [EQ-BATCH-001].

        """
        asked = list(points)
        found = [self._take(point) for point in asked]
        missing = [k for k, known in enumerate(found) if not known]
        others = outcomes_at(self.function, [asked[k] for k in missing])
        for k, value in zip(missing, others, strict=True):
            found[k] = [value]
        return [known[0] for known in found]

    @_equation("EQ-BATCH-001")
    def _take(self, point: tuple[float, ...]) -> list[Any]:
        """Return the next known value at a point, or an empty list.

        References:
            [EQ-BATCH-001].

        """
        key = self._key(point)
        waiting = self._known.get(key)
        if waiting is None:
            return []
        if len(waiting) == 1:
            return self._known.pop(key)
        return [waiting.pop(0)]
