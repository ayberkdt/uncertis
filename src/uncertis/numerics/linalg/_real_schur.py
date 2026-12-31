"""The Schur form of a real matrix in real arithmetic, and what follows from it.

``A = Q T Q'`` with an orthogonal matrix ``Q`` and a matrix ``T`` that is upper
triangular except for blocks of two rows on its diagonal, each of which has a pair of
conjugate eigenvalues. Reflections bring the matrix to Hessenberg form, and steps with
two shifts at a time make the entries below the diagonal vanish, all of it with real
numbers. Eigenvectors, the complex triangle and the functions of real matrices start
from here.

The arithmetic is written down in every detail, so that the results have the same bits
with every version of Python and in compiled code (ADR-0736).

References:
    [EQ-SPEC-SCHUR-001], [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled

Rows = list[list[float]]
Matrix = tuple[tuple[float, ...], ...]
ComplexVector = tuple[complex, ...]
ComplexMatrix = tuple[ComplexVector, ...]

EPS = 2.0**-52
# Computational choices (not from the literature): the iteration gives up after so many
# steps for one eigenvalue, and every tenth of them has shifts that belong to no block.
_MOST_STEPS = 300
_UNUSUAL = 10
# An entry below the diagonal counts as zero if it is a rounding error of the entries
# beside it. If eigenvalues are equal up to rounding errors, it can stay a little above
# that for a long time. In every ten steps the limit is another multiple of the error.
_LIMITS = (1.0, 1.0, 1.0, 2.0, 4.0, 8.0, 16.0)
# A vector with a larger component is scaled back.
_LARGE = 2.0**300


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
def block_roots(a: float, b: float, c: float, d: float) -> tuple[float, float, float]:
    """Return the distances of the eigenvalues of ``[[a, b], [c, d]]`` from ``d``.

    Returns:
        ``p``, ``q`` and ``r``: the eigenvalues are ``d + p`` and ``d + q`` if ``r`` is
        zero, and ``d + p + i r`` and its conjugate otherwise.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.5]. The quadratic equation
        for the distances is solved with the root of larger size first.

    """
    half = 0.5 * (a - d)
    coupling = math.sqrt(abs(b)) * math.sqrt(abs(c))
    size = max(abs(half), coupling)
    if size == 0.0:
        return 0.0, 0.0, 0.0
    sign = math.copysign(1.0, b) * math.copysign(1.0, c)
    one, two = half / size, coupling / size
    level = one * one + sign * (two * two)
    if level < 0.0:
        return half, half, size * math.sqrt(-level)
    far = half + math.copysign(size * math.sqrt(level), half)
    return far, (-sign * (coupling / far) * coupling if far else 0.0), 0.0


@_compiled("real_schur")
@_equation("EQ-SPEC-SCHUR-001")
@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Sections 7.4 and 7.5", relation="background")
def real_schur(matrix: Matrix, whole: bool) -> tuple[Matrix, Matrix]:
    """Return ``T`` and ``Q'`` with ``A = Q T Q'``.

    Args:
        matrix: A square matrix of finite numbers of moderate size.
        whole: If false, only the blocks on the diagonal of ``T`` are right, and ``Q'``
            is left out. This is enough for the eigenvalues, and it takes half the time.

    Raises:
        ArithmeticError: If the iteration does not converge.

    Equation:
        [EQ-SPEC-SCHUR-001], [EQ-SUR-ROM-012].

    References:
        [EQ-SPEC-SCHUR-001], [EQ-SUR-ROM-012],
        [REF-GOLUB-VANLOAN-2013, Sections 7.4 and 7.5].

    """
    n = len(matrix)
    h = [list(row) for row in matrix]
    if whole:  # Behind the rows of T are those of Q', which change in the same way.
        for i, row in enumerate(h):
            row += [0.0] * i + [1.0] + [0.0] * (n - 1 - i)
    for k in range(n - 2):
        _reflect(h, k)
    norm = max([abs(v) for row in h for v in row[:n]], default=0.0) or 1.0
    high = n - 1
    steps = 0
    while high > 0:
        low = high
        limit = EPS * _LIMITS[min(steps // 10, len(_LIMITS) - 1)]
        while low > 0:
            local = abs(h[low - 1][low - 1]) + abs(h[low][low]) or norm
            if abs(h[low][low - 1]) <= limit * local:
                h[low][low - 1] = 0.0
                break
            low -= 1
        if low >= high - 1:
            if low < high:
                _split(h, low, whole)
            high = low - 1
            steps = 0
            continue
        steps += 1
        if steps > _MOST_STEPS:
            raise ArithmeticError("the iteration for the eigenvalues did not converge")
        x, y = h[high][high], h[high - 1][high - 1]
        w = h[high][high - 1] * h[high - 1][high]
        if steps % _UNUSUAL == 0:
            size = abs(h[high][high - 1]) + abs(h[high - 1][high - 2])
            x = y = x + 0.75 * size
            w = -0.4375 * size * size
        part = (0, 2 * n) if whole else (low, high + 1)
        _double_step(h, (low, high), part, (x, y, w))
    if not whole:
        return tuple(map(tuple, h)), ()
    return tuple([tuple(row[:n]) for row in h]), tuple([tuple(row[n:]) for row in h])


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.4", relation="background")
def _reflect(h: Rows, k: int) -> None:
    """Make the entries of a column below its first subdiagonal one zero.

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.4]. The reflection is
        ``1 - s v v'`` with ``v_1 = 1``.

    """
    n, start = len(h), k + 1
    column = [row[k] for row in h[start:]]
    rest = math.hypot(*column[1:])
    if rest == 0.0:
        return
    first = column[0]
    beta = -math.copysign(math.hypot(first, rest), first)
    share = (beta - first) / beta
    v = [1.0, *[x / (first - beta) for x in column[1:]]]
    parts = [row[start:] for row in h[start:]]
    sums = [share * math.fsum(map(mul, v, c)) for c in zip(*parts, strict=True)]
    for a, row, part in zip(v, h[start:], parts, strict=True):
        row[start:] = [x - a * s for x, s in zip(part, sums, strict=True)]
    for row in h:
        part = row[start:n]
        s = share * math.fsum(map(mul, part, v))
        row[start:n] = [x - s * a for x, a in zip(part, v, strict=True)]
    h[start][k] = beta
    for row in h[start + 1 :]:
        row[k] = 0.0


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
def _first_column(
    h: Rows, low: int, high: int, shifts: tuple[float, float, float]
) -> tuple[int, tuple[float, float, float]]:
    """Return where a double step starts and the direction of its first reflection.

    Args:
        h: Hessenberg matrix.
        low: First row of the active block.
        high: Last row of the active block.
        shifts: The two entries on the diagonal of a block with the two shifts as
            eigenvalues, the last one first, and the product of its other two entries.

    Returns:
        The row, and the first column of the shifted product divided by a factor.
        The step starts below ``low`` if two small entries follow each other.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.5].

    """
    x, y, w = shifts
    for m in range(high - 2, low - 1, -1):
        z = h[m][m]
        right, left = x - z, y - z
        a = (right * left - w) / h[m + 1][m] + h[m][m + 1]
        b = h[m + 1][m + 1] - z - right - left
        c = h[m + 2][m + 1]
        size = abs(a) + abs(b) + abs(c) or 1.0
        a, b, c = a / size, b / size, c / size
        if m == low:
            break
        above = abs(h[m][m - 1]) * (abs(b) + abs(c))
        around = abs(h[m - 1][m - 1]) + abs(z) + abs(h[m + 1][m + 1])
        if above <= EPS * abs(a) * around:
            break
    return m, (a, b, c)


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
def _double_step(
    h: Rows,
    active: tuple[int, int],
    part: tuple[int, int],
    shifts: tuple[float, float, float],
) -> None:
    """Make one step with two shifts in the active block of a Hessenberg matrix.

    The shifts may be a conjugate pair; the arithmetic stays real.

    Args:
        h: Hessenberg matrix, perhaps with the rows of ``Q'`` behind its own.
        active: First and last row of the active block.
        part: The first row in which columns are changed, and the first number of a row
            that stays when rows are changed.
        shifts: Those of ``_first_column``.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.5]. A reflection in
        three planes makes a bulge, and further ones move it out of the matrix.

    """
    low, high = active
    top, stop = part
    start, (p, b, c) = _first_column(h, low, high, shifts)
    for k in range(start, high):
        three = k + 1 < high
        if k > start:
            p, b = h[k][k - 1], h[k + 1][k - 1]
            c = h[k + 2][k - 1] if three else 0.0
        rest = math.hypot(b, c)
        if rest == 0.0:
            continue
        beta = -math.copysign(math.hypot(p, rest), p)
        share = (beta - p) / beta
        if k > start:
            h[k][k - 1] = beta
            h[k + 1][k - 1] = 0.0
            if three:
                h[k + 2][k - 1] = 0.0
        elif k > low:
            # The entries below this one are zero to rounding.
            h[k][k - 1] *= 1.0 - share
        b, c = b / (p - beta), c / (p - beta)
        one, two = h[k], h[k + 1]
        ones, twos = one[k:stop], two[k:stop]
        if three:
            six = h[k + 2]
            sixes = six[k:stop]
            sums = [
                share * (x + b * y + c * z)
                for x, y, z in zip(ones, twos, sixes, strict=True)
            ]
            six[k:stop] = [z - s * c for z, s in zip(sixes, sums, strict=True)]
        else:
            sums = [share * (x + b * y) for x, y in zip(ones, twos, strict=True)]
        one[k:stop] = [x - s for x, s in zip(ones, sums, strict=True)]
        two[k:stop] = [y - s * b for y, s in zip(twos, sums, strict=True)]
        near, far = k + 1, k + 2
        for row in h[top : min(k + 3, high) + 1]:
            if three:
                s = share * (row[k] + b * row[near] + c * row[far])
                row[far] -= s * c
            else:
                s = share * (row[k] + b * row[near])
            row[k] -= s
            row[near] -= s * b


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.6", relation="background")
def _split(h: Rows, k: int, whole: bool) -> None:
    """Make a block of two rows with real eigenvalues triangular by a rotation.

    A block with conjugate eigenvalues stays as it is.

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.6]. ``(p, c)`` is the
        eigenvector for ``d + p``. The difference of the two entries beside the
        diagonal is the same before and after a rotation.

    """
    a, b = h[k][k : k + 2]
    c, d = h[k + 1][k : k + 2]
    far, near, turn = block_roots(a, b, c, d)
    if turn:
        return
    h[k][k : k + 2] = d + far, b - c
    h[k + 1][k : k + 2] = 0.0, d + near
    if not whole:
        return
    size = math.hypot(far, c)
    cosine, sine = far / size, c / size
    one, two = h[k][k + 2 :], h[k + 1][k + 2 :]
    h[k][k + 2 :] = [cosine * x + sine * y for x, y in zip(one, two, strict=True)]
    h[k + 1][k + 2 :] = [cosine * y - sine * x for x, y in zip(one, two, strict=True)]
    for row in h[:k]:
        x, y = row[k : k + 2]
        row[k : k + 2] = cosine * x + sine * y, cosine * y - sine * x


@_equation("EQ-SUR-ROM-012")
def diagonal_values(t: Matrix) -> list[complex]:
    """Return the eigenvalues of a real Schur form in the order of its diagonal.

    Returns:
        Real numbers have the imaginary part zero. The others are exact conjugate
        pairs, and the one with the positive imaginary part comes first.

    References:
        [EQ-SUR-ROM-012]. The eigenvalues of the blocks on the diagonal are returned.

    """
    n = len(t)
    values = [complex(t[k][k]) for k in range(n)]
    for k in range(n - 1):
        if t[k + 1][k] != 0.0:
            d = t[k + 1][k + 1]
            half, _, turn = block_roots(t[k][k], t[k][k + 1], t[k + 1][k], d)
            values[k : k + 2] = complex(d + half, turn), complex(d + half, -turn)
    return values


@_compiled("complex_triangle")
@_equation("EQ-SPEC-SCHUR-001")
def complex_triangle(t: Matrix, turned: Matrix) -> tuple[ComplexMatrix, ComplexMatrix]:
    """Return ``T`` and ``Q`` with an upper triangular complex ``T`` and ``A = Q T Q*``.

    Args:
        t: Real Schur form.
        turned: The matrix ``Q'`` that belongs to it.

    References:
        [EQ-SPEC-SCHUR-001]. Each block of two rows is made triangular by a unitary
        rotation, whose first column is the eigenvector ``(p + i r, c)`` of the block.

    """
    n = len(t)
    rows = [list(map(complex, row)) for row in t]
    q = [list(map(complex, row)) for row in zip(*turned, strict=True)]
    for k in range(n - 1):
        c = t[k + 1][k]
        if c == 0.0:
            continue
        a, b, d = t[k][k], t[k][k + 1], t[k + 1][k + 1]
        half, _, turn = block_roots(a, b, c, d)
        size = math.hypot(half, turn, c)
        real, imaginary, sine = half / size, turn / size, c / size
        up, low = t[k][k + 2 :], t[k + 1][k + 2 :]
        rows[k][k + 2 :] = [
            complex(real * x + sine * y, -imaginary * x)
            for x, y in zip(up, low, strict=True)
        ]
        rows[k + 1][k + 2 :] = [
            complex(real * y - sine * x, imaginary * y)
            for x, y in zip(up, low, strict=True)
        ]
        cosine, conjugate = complex(real, imaginary), complex(real, -imaginary)
        weight = complex(sine)
        for row in (*rows[:k], *q):
            x, y = row[k], row[k + 1]
            row[k] = x * cosine + y * weight
            row[k + 1] = y * conjugate - x * weight
        gap = (d - a) * sine
        square = real * real - imaginary * imaginary
        rows[k][k] = complex(d + half, turn)
        rows[k][k + 1] = complex(
            b * square - c * (sine * sine) + gap * real,
            -2.0 * b * real * imaginary - gap * imaginary,
        )
        rows[k + 1][k] = 0j
        rows[k + 1][k + 1] = complex(d + half, -turn)
    return tuple(map(tuple, rows)), tuple(map(tuple, q))


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.6", relation="background")
def _real_solution(t: Matrix, k: int, small: float) -> list[float]:
    """Return ``y`` with ``T y = t_kk y`` and ``y_k = 1``, up to its row ``k``.

    Args:
        t: Real Schur form.
        k: Row of a real eigenvalue.
        small: Smallest difference of two eigenvalues. Equal ones are taken apart by it,
            which is a rounding error of the matrix.

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.6].

    """
    value = t[k][k]
    y = [1.0]
    i = k - 1
    while i >= 0:
        row = t[i]
        rest = math.fsum(map(mul, row[i + 1 : k + 1], y))
        if i == 0 or row[i - 1] == 0.0:
            gap = value - row[i]
            y.insert(0, rest / (gap if abs(gap) >= small else small))
            i -= 1
        else:
            # (value - B) (u, v) = (above, rest) with the block B = [[a, b], [c, d]].
            a, b = t[i - 1][i - 1 : i + 1]
            c, d = row[i - 1 : i + 1]
            above = math.fsum(map(mul, t[i - 1][i + 1 : k + 1], y))
            p, s = value - a, value - d
            if abs(p) >= abs(c):
                ratio = c / p
                gap = s - ratio * b
                v = (rest + ratio * above) / (gap if abs(gap) >= small else small)
                u = (above + b * v) / p
            else:
                ratio = p / c
                gap = ratio * s - b
                v = (above + ratio * rest) / (gap if abs(gap) >= small else small)
                u = (s * v - rest) / c
            y[:0] = u, v
            i -= 2
        if max(map(abs, y[:2])) >= _LARGE:
            y = [v / _LARGE for v in y]
    return y


@_equation("EQ-SUR-ROM-012")
def _apart(gap: complex, small: float) -> complex:
    """Return the difference of two eigenvalues, or a small number for equal ones.

    References:
        [EQ-SUR-ROM-012]. Equal eigenvalues are taken apart by a rounding error.

    """
    return complex(small) if abs(gap.real) + abs(gap.imag) < small else gap


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.6", relation="background")
def _pair(
    value: complex,
    block: tuple[tuple[float, ...], tuple[float, ...]],
    right: tuple[complex, complex],
    small: float,
) -> list[complex]:
    """Return ``(u, v)`` with ``(z - B) (u, v) = right`` for a block of two rows.

    The row with the larger number in front is used to eliminate ``u``.

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.6].

    """
    (a, b), (c, d) = (map(complex, row) for row in block)
    above, rest = right
    p, s = value - a, value - d
    if abs(p.real) + abs(p.imag) >= abs(c.real):
        ratio = c / p
        v = (rest + ratio * above) / _apart(s - ratio * b, small)
        return [(above + b * v) / p, v]
    ratio = p / c
    v = (above + ratio * rest) / _apart(ratio * s - b, small)
    return [(s * v - rest) / c, v]


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.6", relation="background")
def _complex_solution(
    t: Matrix, k: int, small: float
) -> tuple[list[float], list[float]]:
    """Return the real and the imaginary part of ``y`` with ``T y = z y``.

    ``z`` is the eigenvalue with the positive imaginary part of the block in the rows
    ``k`` and ``k + 1``, and ``y`` ends with these rows.

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.6].

    """
    (a, b), (c, d) = t[k][k : k + 2], t[k + 1][k : k + 2]
    half, _, turn = block_roots(a, b, c, d)
    value = complex(d + half, turn)
    real, imaginary = [half, c], [turn, 0.0]
    i = k - 1
    while i >= 0:
        first = i if i == 0 or t[i][i - 1] == 0.0 else i - 1
        above, rest = (
            complex(
                math.fsum(map(mul, row[i + 1 : k + 2], real)),
                math.fsum(map(mul, row[i + 1 : k + 2], imaginary)),
            )
            for row in (t[first], t[i])
        )
        if first == i:
            found = [rest / _apart(value - complex(t[i][i]), small)]
        else:
            block = (t[first][first : i + 1], t[i][first : i + 1])
            found = _pair(value, block, (above, rest), small)
        real[:0] = [v.real for v in found]
        imaginary[:0] = [v.imag for v in found]
        if max(map(abs, (*real[:2], *imaginary[:2]))) >= _LARGE:
            real = [v / _LARGE for v in real]
            imaginary = [v / _LARGE for v in imaginary]
        i = first - 1
    return real, imaginary


@_equation("EQ-SUR-ROM-012")
def _moved(lines: Matrix, weights: Sequence[float], y: Sequence[float]) -> list[float]:
    """Return ``D Q y`` for the first components of ``y``; the others are zero.

    References:
        [EQ-SUR-ROM-012]. The vector goes back to the coordinates of the matrix.

    """
    return [
        w * math.fsum(map(mul, line, y)) for line, w in zip(lines, weights, strict=True)
    ]


@_equation("EQ-SUR-ROM-012")
def _length(sizes: Sequence[float], top: float) -> float:
    """Return the length of a vector from the sizes of its components.

    References:
        [EQ-SUR-ROM-012]. The largest size is taken out before the squares are formed.

    """
    shares = [v / top for v in sizes]
    return top * math.sqrt(math.fsum(map(mul, shares, shares)))


@_compiled("schur_vectors")
@_equation("EQ-SUR-ROM-012")
@_equation("EQ-LINALG-BAL-001")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.6", relation="background")
def schur_vectors(
    t: Matrix, turned: Matrix, weights: tuple[float, ...]
) -> tuple[ComplexVector, ...]:
    """Return the eigenvectors ``x = D Q y`` of ``D Q T Q' D^(-1)``.

    Args:
        t: Real Schur form with entries of at most about one.
        turned: The matrix ``Q'`` that belongs to it.
        weights: Diagonal of ``D``.

    Returns:
        One vector for each eigenvalue in the order of the diagonal. All have the length
        one, and their largest component is a positive real number. The vectors of real
        eigenvalues are real, and those of conjugate eigenvalues are conjugate.

    Equation:
        [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001].

    References:
        [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001],
        [REF-GOLUB-VANLOAN-2013, Section 7.6].

    """
    n = len(t)
    small = EPS * max([abs(v) for row in t for v in row], default=0.0) or EPS
    lines = tuple(zip(*turned, strict=True))
    found: list[ComplexVector] = []
    while len(found) < n:
        k = len(found)
        if k + 1 == n or t[k + 1][k] == 0.0:
            x = _moved(lines, weights, _real_solution(t, k, small))
            sizes = list(map(abs, x))
            top = max(sizes)
            length = math.copysign(_length(sizes, top), x[sizes.index(top)])
            found.append(tuple([complex(v / length) for v in x]))
            continue
        x, y = (_moved(lines, weights, part) for part in _complex_solution(t, k, small))
        sizes = list(map(math.hypot, x, y))
        top = max(sizes)
        at = sizes.index(top)
        length = _length(sizes, top)
        # The largest component is turned into a real number.
        cosine, sine = x[at] / top, y[at] / top
        pairs = list(zip(x, y, strict=True))
        real = [(p * cosine + q * sine) / length for p, q in pairs]
        imaginary = [(q * cosine - p * sine) / length for p, q in pairs]
        imaginary[at] = 0.0
        first = tuple(map(complex, real, imaginary))
        found += first, tuple([v.conjugate() for v in first])
    return tuple(found)
