"""Surfaces from and to files: STL, as text or binary, and OBJ.

An STL file is a list of single triangles. It does not say which corners belong
together, so points with the same coordinates are joined ([EQ-NUM-SURFACE-001]). The
result is checked like every other surface: a file with a hole gives a surface with a
border, and a file that is no surface gives an error that names the place.

Main entry points:
    ``read_surface``, ``write_surface``: by the ending of the name.

Assumptions:
    Files with triangles. In OBJ files faces with more corners are cut into a fan, and
    normals, colors and groups are ignored.

Common pitfalls:
    - Binary STL stores numbers with seven digits. Points that were equal stay equal.
    - Files have no unit. The numbers are used as they are.

Guide: docs/foundations/triangle-surfaces.md

References:
    [EQ-NUM-SURFACE-001].

"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.numerics.surfaces.mesh import Point3, TriangleSurface

__all__ = ["read_surface", "write_surface"]

_RECORD = struct.Struct("<12fH")


@_equation("EQ-NUM-SURFACE-001")
@_scientific_method("uncertis.read_surface", operation="numerics.surfaces.read_file")
def read_surface(path: str | Path) -> TriangleSurface:
    """Return the surface in a file that ends with ``.stl`` or ``.obj``.

    Raises:
        ValueError: If the file has another ending, is damaged, or holds no surface.

    References:
        [EQ-NUM-SURFACE-001]. No equation is evaluated.

    """
    place = Path(path)
    kind = place.suffix.lower()
    if kind == ".obj":
        return _from_obj(place.read_text(encoding="utf-8", errors="replace"))
    if kind != ".stl":
        raise ValueError("only files that end with .stl or .obj can be read")
    data = place.read_bytes()
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        # Some binary files begin with the word of the text format, so the size decides.
        if len(data) == 84 + _RECORD.size * count:
            return _joined(_binary_corners(data, count))
    if data.lstrip()[:5].lower() != b"solid":
        raise ValueError(
            "the file is neither a complete binary STL file nor a text one"
        )
    return _joined(_text_corners(data.decode("ascii", errors="replace")))


@_equation("EQ-NUM-SURFACE-001")
def _binary_corners(data: bytes, count: int) -> Iterator[Point3]:
    """Yield the corners of all triangles of a binary file.

    References:
        [EQ-NUM-SURFACE-001]. No equation is evaluated.

    """
    for k in range(count):
        numbers = _RECORD.unpack_from(data, 84 + _RECORD.size * k)
        for i in (3, 6, 9):
            yield numbers[i], numbers[i + 1], numbers[i + 2]


@_equation("EQ-NUM-SURFACE-001")
def _text_corners(text: str) -> Iterator[Point3]:
    """Yield the corners of all triangles of a text file.

    Raises:
        ValueError: If a line with a corner does not hold three numbers.

    References:
        [EQ-NUM-SURFACE-001]. No equation is evaluated.

    """
    for number, line in enumerate(text.splitlines(), 1):
        words = line.split()
        if words and words[0].lower() == "vertex":
            if len(words) != 4:
                raise ValueError(f"line {number}: a corner needs three numbers")
            yield _numbers(words[1:], number)


@_equation("EQ-NUM-SURFACE-001")
def _numbers(words: list[str], line: int) -> Point3:
    """Return three numbers of a line.

    Raises:
        ValueError: If a word is no number.

    References:
        [EQ-NUM-SURFACE-001]. No equation is evaluated.

    """
    try:
        return float(words[0]), float(words[1]), float(words[2])
    except (ValueError, IndexError):
        raise ValueError(f"line {line}: three numbers are needed") from None


@_equation("EQ-NUM-SURFACE-001")
def _joined(corners: Iterator[Point3]) -> TriangleSurface:
    """Return the surface of single triangles whose equal corners are joined.

    References:
        [EQ-NUM-SURFACE-001].

    """
    number: dict[Point3, int] = {}
    names = [number.setdefault(corner, len(number)) for corner in corners]
    if len(names) % 3:
        raise ValueError("the number of corners is no multiple of three")
    triangles = [
        (names[k], names[k + 1], names[k + 2]) for k in range(0, len(names), 3)
    ]
    # Triangles whose corners fall together have no area and carry no information.
    kept = [t for t in triangles if len(set(t)) == 3]
    used = sorted({p for t in kept for p in t})
    fresh = {p: k for k, p in enumerate(used)}
    places = list(number)
    return TriangleSurface(
        [places[p] for p in used],
        [(fresh[a], fresh[b], fresh[c]) for a, b, c in kept],
    )


@_equation("EQ-NUM-SURFACE-001")
def _from_obj(text: str) -> TriangleSurface:
    """Return the surface in the text of an OBJ file.

    Raises:
        ValueError: If a line is damaged.

    References:
        [EQ-NUM-SURFACE-001]. No equation is evaluated.

    """
    points: list[Point3] = []
    triangles: list[tuple[int, int, int]] = []
    for number, line in enumerate(text.splitlines(), 1):
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        if words[0] == "v":
            points.append(_numbers(words[1:4], number))
        elif words[0] == "f":
            names = []
            for word in words[1:]:
                try:
                    name = int(word.split("/", 1)[0])
                except ValueError:
                    name = 0
                # Numbers start at one, negative ones count back from the last point.
                if name == 0 or name < -len(points):
                    raise ValueError(f"line {number}: wrong corner {word!r}")
                names.append(name - 1 if name > 0 else len(points) + name)
            if len(names) < 3:
                raise ValueError(f"line {number}: a face needs three corners")
            triangles += [
                (names[0], names[k], names[k + 1]) for k in range(1, len(names) - 1)
            ]
    return TriangleSurface(points, triangles)


@_equation("EQ-NUM-SURFACE-001")
@_scientific_method("uncertis.write_surface", operation="numerics.surfaces.write_file")
def write_surface(
    path: str | Path, surface: TriangleSurface, *, text: bool = False
) -> None:
    """Write a surface to a file that ends with ``.stl`` or ``.obj``.

    Args:
        path: Name of the file.
        surface: The surface.
        text: Whether an STL file is written as text. OBJ files always are.

    Raises:
        ValueError: If the name has another ending.

    References:
        [EQ-NUM-SURFACE-001]. No equation is evaluated.

    """
    place = Path(path)
    kind = place.suffix.lower()
    if kind == ".obj":
        lines = [f"v {x!r} {y!r} {z!r}" for x, y, z in surface.points]
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in surface.triangles]
        place.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    if kind != ".stl":
        raise ValueError("only files that end with .stl or .obj can be written")
    if text:
        lines = ["solid surface"]
        for triangle, (x, y, z) in zip(surface.triangles, surface.normals, strict=True):
            lines += [f"facet normal {x!r} {y!r} {z!r}", "outer loop"]
            for p in triangle:
                a, b, c = surface.points[p]
                lines.append(f"vertex {a!r} {b!r} {c!r}")
            lines += ["endloop", "endfacet"]
        lines.append("endsolid surface")
        place.write_text("\n".join(lines) + "\n", encoding="ascii")
        return
    parts = [b"triangle surface".ljust(80), struct.pack("<I", len(surface.triangles))]
    for (p, q, r), normal in zip(surface.triangles, surface.normals, strict=True):
        corners = (*surface.points[p], *surface.points[q], *surface.points[r])
        parts.append(_RECORD.pack(*normal, *corners, 0))
    place.write_bytes(b"".join(parts))
