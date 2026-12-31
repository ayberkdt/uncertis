"""Surfaces made of triangles: geometry, operators, exact distances and flows.

A curved surface of a real part comes as a list of triangles, from a drawing or from a
scanner. This package checks that the triangles form a surface and then computes on it
what the smooth theory promises: curvature, the Laplace operator with its spectrum,
shortest ways, and the parts of a flow. Random fields on such surfaces are in
``stats.processes``.

Main entry points:
    ``TriangleSurface``: a checked surface, also from a sphere, a ring or a function.
    ``read_surface``, ``write_surface``: STL and OBJ files.
    ``stiffness``, ``mass_matrix``, ``balanced``, ``surface_spectrum``: functions on it.
    ``surface_distances``: exact shortest ways.
    ``flow_parts``, ``circulations``: slope, whirls and circulation of a flow.

Assumptions:
    Triangles in space that form an oriented surface, with or without borders.

Common pitfalls:
    - Results belong to the triangles. How near they are to the smooth surface behind
      them is seen by refining the mesh.
    - All methods are written in pure Python and are made for up to some ten thousand
      points.

Guide: docs/foundations/triangle-surfaces.md

References:
    [REF-MEYER-ETAL-2003], [REF-DZIUK-1988], [REF-MITCHELL-MOUNT-PAPADIMITRIOU-1987],
    [REF-XIN-WANG-2009].

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from uncertis.numerics.surfaces.distances import SurfaceDistances, surface_distances
    from uncertis.numerics.surfaces.files import read_surface, write_surface
    from uncertis.numerics.surfaces.flows import (
        FlowParts,
        circulations,
        edge_flow,
        flow_parts,
    )
    from uncertis.numerics.surfaces.mesh import TriangleSurface
    from uncertis.numerics.surfaces.operators import (
        SurfaceSpectrum,
        balanced,
        mass_matrix,
        masses,
        stiffness,
        surface_gradient,
        surface_spectrum,
    )
else:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)

__all__ = [
    "FlowParts",
    "SurfaceDistances",
    "SurfaceSpectrum",
    "TriangleSurface",
    "balanced",
    "circulations",
    "edge_flow",
    "flow_parts",
    "mass_matrix",
    "masses",
    "read_surface",
    "stiffness",
    "surface_distances",
    "surface_gradient",
    "surface_spectrum",
    "write_surface",
]
