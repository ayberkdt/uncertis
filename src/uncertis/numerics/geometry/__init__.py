"""Tensor calculus on manifolds: charts, tensors, forms, metrics and geodesics.

Tensors here are geometric objects: they belong to a point, their indices are upper or
lower ones, and their components follow a rule when the coordinates change. (Tables with
many indices and small ranks are in :mod:`uncertis.numerics.tensor`.) Fields are
functions of the coordinates, written with operators and
:class:`~uncertis.numerics.admath`. All derivatives come from their power series, so
that there is no difference quotient and no symbolic algebra. With fractions as
coordinates and rational functions the results are exact.

Main entry points:
    ``Chart``, ``CoordinateMap``, ``cartesian``, ``polar_map``, ``cylindrical_map``,
        ``spherical_map``: coordinates and maps between them.
    ``Tensor``, ``tensor``: components at a point with the kinds of their indices.
    ``TensorField``, ``scalar_field``, ``vector_field``, ``pullback``,
        ``lie_derivative``, ``lie_bracket``: fields and derivatives without a metric.
    ``DifferentialForm``: wedge product, exterior derivative, pullback and integrals.
    ``Metric``: lengths, covariant derivative, curvature, gradient, divergence,
        Laplacian and Hodge dual.
    ``GeodesicFlow``: geodesics, exponential map, its inverse and parallel transport.
    ``Curve``, ``curve_from_curvatures``: curvatures, frames and the way back.
    ``Submanifold``, ``level_set_shape``: how surfaces of any dimension bend in space.
    ``GeodesicSpread``: how neighbouring geodesics spread, and conjugate points.
    ``Connection``, ``holonomy_angles``: other rules for carrying vectors, and what a
        round trip changes.

Assumptions:
    Functions are smooth near the points where they are evaluated.

Common pitfalls:
    - Components in curvilinear coordinates are not physical components. The length of a
      vector needs the metric.
    - Signs of the curvature tensor differ between books. The conventions are stated in
      :mod:`uncertis.numerics.geometry.metrics`.

Guide: docs/foundations/tensor-calculus.md; for curves and surfaces in space
docs/foundations/curves-and-surfaces.md (ADR-0678), for round trips
docs/foundations/round-trips.md (ADR-0679).

References:
    [EQ-GEO-TENSOR-001], [EQ-GEO-FIELD-001], [EQ-GEO-FORM-002],
    [EQ-GEO-METRIC-003], [EQ-GEO-GEODESIC-001], [REF-LEE-2012], [REF-LEE-2018],
    [REF-WALD-1984].

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from uncertis.numerics.geometry.charts import (
        Chart,
        CoordinateMap,
        cartesian,
        cylindrical_map,
        polar_map,
        spherical_map,
    )
    from uncertis.numerics.geometry.connections import Connection, holonomy_angles
    from uncertis.numerics.geometry.curves import (
        Curve,
        CurveFrame,
        ShapedCurve,
        curve_from_curvatures,
    )
    from uncertis.numerics.geometry.fields import (
        TensorField,
        lie_bracket,
        lie_derivative,
        pullback,
        scalar_field,
        vector_field,
    )
    from uncertis.numerics.geometry.forms import DifferentialForm, FormIntegral
    from uncertis.numerics.geometry.geodesics import (
        Geodesic,
        GeodesicFlow,
        GeodesicSegment,
    )
    from uncertis.numerics.geometry.jacobi import ConjugatePoint, GeodesicSpread
    from uncertis.numerics.geometry.metrics import ConnectionCoefficients, Metric
    from uncertis.numerics.geometry.submanifolds import (
        Shape,
        Submanifold,
        level_set_shape,
    )
    from uncertis.numerics.geometry.tensors import Tensor, tensor
else:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)

__all__ = [
    "Chart",
    "ConjugatePoint",
    "Connection",
    "ConnectionCoefficients",
    "CoordinateMap",
    "Curve",
    "CurveFrame",
    "DifferentialForm",
    "FormIntegral",
    "Geodesic",
    "GeodesicFlow",
    "GeodesicSegment",
    "GeodesicSpread",
    "Metric",
    "Shape",
    "ShapedCurve",
    "Submanifold",
    "Tensor",
    "TensorField",
    "cartesian",
    "curve_from_curvatures",
    "cylindrical_map",
    "holonomy_angles",
    "level_set_shape",
    "lie_bracket",
    "lie_derivative",
    "polar_map",
    "pullback",
    "scalar_field",
    "spherical_map",
    "tensor",
    "vector_field",
]
