"""Scale types, admissible transformations and the meaningfulness rule.

A unit says how a value is written; a scale type says which statements
about values are meaningful. Each :class:`ScaleType` names a group of
admissible transformations (Stevens' typology, made precise by the
uniqueness theorems of representational measurement theory): nominal
scales allow any one-to-one relabelling, ordinal scales any strictly
increasing map, interval scales positive affine maps ``a x + b``, ratio
scales similarities ``a x`` and absolute scales only the identity.

A statement about values is meaningful on a scale when its truth value is
unchanged by every admissible transformation [EQ-MEAS-SCALE-001]. The
registry :data:`WEAKEST_SCALE` names, for each common summary, the weakest
scale on which comparing that summary between groups is meaningful.
:func:`meaningfulness` returns a diagnostic instead of refusing the
computation; ``strict=True`` raises instead.

References:
    [REF-STEVENS-1946], [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971],
    [REF-HAND-1996], [REF-VELLEMAN-WILKINSON-1993],
    [REF-JCGM-200-2012, entries 1.26, 1.28, 1.30 and 2.1].

"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.core.validation import require_finite_real


class ScaleType(StrEnum):
    """Scale types ordered from weakest to strongest.

    References:
        [REF-STEVENS-1946], [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971]. No mathematical
        equation is evaluated.

    """

    NOMINAL = "nominal"
    ORDINAL = "ordinal"
    INTERVAL = "interval"
    RATIO = "ratio"
    ABSOLUTE = "absolute"

    @property
    @_source("REF-STEVENS-1946", where=None, relation="background")
    def strength(self) -> int:
        """Return the position in the order nominal < ... < absolute.

        References:
            [REF-STEVENS-1946]. No mathematical equation is evaluated.

        """
        return list(ScaleType).index(self)

    @property
    @_source(
        "REF-JCGM-200-2012",
        where="entries 1.30 and 2.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def is_measurement(self) -> bool:
        """Return whether values on this scale are quantities (not nominal).

        The first note to VIM 2.1 states that measurement does not apply to
        nominal properties; a nominal rating is an examination.

        References:
            [REF-JCGM-200-2012, entries 1.30 and 2.1]. No mathematical
            equation is evaluated.

        """
        return self is not ScaleType.NOMINAL


class ScaleEvidence(StrEnum):
    """Where a declared scale type comes from.

    ``DECLARED`` is a user assertion; ``CONVENTIONAL`` is an SI quantity
    whose scale the SI defines; ``TESTED`` means an explicit empirical test
    of quantitative structure, which this library does not provide.

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971], [REF-HAND-1996].
        No mathematical equation is evaluated.

    """

    DECLARED = "declared"
    CONVENTIONAL = "conventional"
    TESTED = "tested"


WEAKEST_SCALE: Mapping[str, ScaleType] = {
    "mode": ScaleType.NOMINAL,
    "frequency": ScaleType.NOMINAL,
    "median": ScaleType.ORDINAL,
    "quantile": ScaleType.ORDINAL,
    "rank_test": ScaleType.ORDINAL,
    "mean": ScaleType.INTERVAL,
    "standard_deviation": ScaleType.INTERVAL,
    "difference": ScaleType.INTERVAL,
    "ratio": ScaleType.RATIO,
    "coefficient_of_variation": ScaleType.RATIO,
    "geometric_mean": ScaleType.RATIO,
}
"""Weakest scale on which comparing each summary between groups is meaningful."""


@dataclass(frozen=True)
class Meaningfulness:
    """Diagnostic for one summary computed on one scale.

    Args:
        statistic: Registered summary name.
        scale: Scale of the data.
        required: Weakest scale on which the summary is meaningful.
        meaningful: Whether ``scale`` is at least ``required``.
        message: Plain-language explanation.

    References:
        [EQ-MEAS-SCALE-001], [REF-HAND-1996].

    """

    statistic: str
    scale: ScaleType
    required: ScaleType
    meaningful: bool
    message: str


@_equation("EQ-MEAS-SCALE-001")
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_source("REF-VELLEMAN-WILKINSON-1993", where=None, relation="background")
@_scientific_method(
    "uncertis.meaningfulness", operation="measurement.scale.meaningfulness_check"
)
def meaningfulness(
    statistic: str, scale: ScaleType | str, *, strict: bool = False
) -> Meaningfulness:
    """Return whether comparing ``statistic`` across groups is meaningful.

    Args:
        statistic: Key of :data:`WEAKEST_SCALE`.
        scale: Scale type of the data.
        strict: Raise instead of returning a negative diagnostic.

    Returns:
        The diagnostic.

    Raises:
        KeyError: If the statistic is not registered.
        ValueError: If ``strict`` is true and the comparison is not
            meaningful, or the scale name is unknown.

    References:
        [EQ-MEAS-SCALE-001], [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971],
        [REF-VELLEMAN-WILKINSON-1993].

    """
    if statistic not in WEAKEST_SCALE:
        raise KeyError(f"no meaningfulness rule for {statistic!r}")
    level = ScaleType(scale)
    need = WEAKEST_SCALE[statistic]
    ok = level.strength >= need.strength
    if ok:
        message = f"{statistic} comparisons are meaningful on a {level} scale"
    else:
        message = (
            f"{statistic} comparisons need at least a {need} scale; on a {level} "
            "scale an admissible transformation can reverse them"
        )
    if strict and not ok:
        raise ValueError(message)
    return Meaningfulness(statistic, level, need, ok, message)


@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_source("REF-STEVENS-1946", where=None, relation="background")
@_scientific_method(
    "uncertis.is_admissible", operation="measurement.scale.admissibility_check"
)
def is_admissible(
    scale: ScaleType | str,
    original: Sequence[float],
    transformed: Sequence[float],
    *,
    rtol: float = 1e-12,
) -> bool:
    """Return whether ``transformed`` arises from ``original`` admissibly.

    The check uses the observed values only: nominal requires a one-to-one
    map, ordinal a strictly increasing map, interval an exact positive affine
    map, ratio an exact positive similarity and absolute the identity.

    Args:
        scale: Scale type.
        original: Finite values.
        transformed: Values after the transformation, aligned with
            ``original``.
        rtol: Relative tolerance of the affine and similarity checks: the
            absolute and ratio checks compare each value with its predicted
            image to ``rtol`` of their magnitude, the interval check to
            ``rtol`` of the largest image magnitude, so no decision depends on
            the unit in which the values are written.

    Returns:
        Whether the map is in the admissible group of ``scale``.

    Raises:
        ValueError: If the sequences differ in length or hold non-finite
            values.

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971], [REF-STEVENS-1946].
        No mathematical equation is evaluated.

    """
    known_number(rtol, "rtol")
    level = ScaleType(scale)
    x = [require_finite_real(v, name="original") for v in original]
    y = [require_finite_real(v, name="transformed") for v in transformed]
    if len(x) != len(y):
        raise ValueError("original and transformed must have the same length")
    pairs: dict[float, float] = {}
    for a, b in zip(x, y, strict=True):
        if pairs.setdefault(a, b) != b:
            return False
    keys = sorted(pairs)
    images = [pairs[k] for k in keys]
    if level is ScaleType.NOMINAL:
        return len(set(images)) == len(images)
    if any(b <= a for a, b in itertools.pairwise(images)):
        return False
    if level is ScaleType.ORDINAL:
        return True

    def close(u: float, v: float, scale: float | None = None) -> bool:
        """Return whether two numbers agree to ``rtol`` of a magnitude.

        Args:
            u: First number.
            v: Second number.
            scale: Magnitude the tolerance is relative to; the larger of
                ``|u|`` and ``|v|`` when omitted.

        Returns:
            Whether ``|u - v| <= rtol * scale``.

        References:
            [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971]. No
            mathematical equation is evaluated.

        """
        if scale is None:
            scale = max(abs(u), abs(v))
        return abs(u - v) <= rtol * scale

    if level is ScaleType.ABSOLUTE:
        return all(close(k, pairs[k]) for k in keys)
    if level is ScaleType.RATIO:
        nonzero = [k for k in keys if k != 0.0]
        if any(pairs[k] != 0.0 for k in keys if k == 0.0):
            return False
        if not nonzero:
            return True
        a = pairs[nonzero[0]] / nonzero[0]
        return a > 0.0 and all(close(pairs[k], a * k) for k in keys)
    if len(keys) < 2:
        return True
    a = (images[-1] - images[0]) / (keys[-1] - keys[0])
    b = images[0] - a * keys[0]
    largest = max(max(abs(v) for v in images), max(abs(a * k + b) for k in keys))
    return a > 0.0 and all(close(pairs[k], a * k + b, largest) for k in keys)
