"""Lie algebras and Lie groups: brackets, rotations, poses, curves, means, densities.

Guide: docs/foundations/lie-groups.md. The decisions are recorded in ADR-0637 (algebras
and series of brackets) and ADR-0638 (groups).

Main entry points:
    Algebras: ``LieAlgebra``, ``named_algebra``, ``generated_algebra``, ``classify``,
        ``familiar_name``, ``root_system``, ``cartan_subalgebra``.
    Series of brackets: ``baker_campbell_hausdorff``, ``product_series``,
        ``zassenhaus``, ``logarithm_of_product``, ``group_law``, ``splitting_error``,
        ``bracket_bound``.
    Groups: ``SO2``, ``SO3``, ``SE2``, ``SE3``, ``SE23``, ``SpatialMotions``,
        ``PlanarMotions``, ``Translations``, ``DirectProduct``, ``GroupElement``.
    Curves and means: ``interpolate``, ``GroupSpline``, ``interpolating_spline``,
        ``HermiteSpline``,
        ``intrinsic_mean``, ``intrinsic_median``.
    Functions of a rotation: ``RotationFunction``, ``rotation_representation``,
        ``representation_generators``.

Assumptions:
    Structure constants are rational numbers. Elements act from the left, and rotations
    come first in every vector.

Common pitfalls:
    - ``exp(x) exp(y)`` is not ``exp(x + y)``.
    - A half turn has two logarithms; the call then raises ``CutLocusError``.
    - The covariance of a pose depends on the frame in which its vectors are written.

References:
    [EQ-LIE-ALG-001], [EQ-LIE-BCH-001], [EQ-LIE-GROUP-001], [EQ-LIE-CURVE-001],
    [EQ-LIE-MEAN-001], [EQ-LIE-HARM-001].

"""

from uncertis.numerics.lie.algebra import LieAlgebra, generated_algebra
from uncertis.numerics.lie.curves import (
    CurvePoint,
    GroupSpline,
    HermiteSpline,
    interpolate,
    interpolating_spline,
)
from uncertis.numerics.lie.families import named_algebra
from uncertis.numerics.lie.groups import (
    SE2,
    SE3,
    SE23,
    SO2,
    SO3,
    CutLocusError,
    DirectProduct,
    GroupElement,
    LieGroup,
    PlanarMotions,
    Rotations,
    SpatialMotions,
    Translations,
)
from uncertis.numerics.lie.harmonic import (
    RotationFunction,
    representation_generators,
    rotation_representation,
)
from uncertis.numerics.lie.means import GroupMean, intrinsic_mean, intrinsic_median
from uncertis.numerics.lie.roots import (
    Classification,
    RootSystem,
    cartan_subalgebra,
    classify,
    familiar_name,
    root_system,
)
from uncertis.numerics.lie.series import (
    LieSeries,
    SeriesValue,
    SplittingError,
    baker_campbell_hausdorff,
    bracket_bound,
    group_law,
    logarithm_of_product,
    product_series,
    splitting_error,
    zassenhaus,
)

__all__ = [
    "SE2",
    "SE3",
    "SE23",
    "SO2",
    "SO3",
    "Classification",
    "CurvePoint",
    "CutLocusError",
    "DirectProduct",
    "GroupElement",
    "GroupMean",
    "GroupSpline",
    "HermiteSpline",
    "LieAlgebra",
    "LieGroup",
    "LieSeries",
    "PlanarMotions",
    "RootSystem",
    "RotationFunction",
    "Rotations",
    "SeriesValue",
    "SpatialMotions",
    "SplittingError",
    "Translations",
    "baker_campbell_hausdorff",
    "bracket_bound",
    "cartan_subalgebra",
    "classify",
    "familiar_name",
    "generated_algebra",
    "group_law",
    "interpolate",
    "interpolating_spline",
    "intrinsic_mean",
    "intrinsic_median",
    "logarithm_of_product",
    "named_algebra",
    "product_series",
    "representation_generators",
    "root_system",
    "rotation_representation",
    "splitting_error",
    "zassenhaus",
]
