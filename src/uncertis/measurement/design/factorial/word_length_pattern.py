"""Generalized word-length pattern and aberration of two-level designs.

For a two-level design of ``n`` runs with columns coded ``-1`` and ``+1``, the
J-characteristic of a set ``S`` of columns is the sum over runs of the product
of the columns in ``S``. A regular fraction has ``|J_S| = n`` for the words of
its defining relation and ``J_S = 0`` otherwise; a nonregular design, such as
a Plackett-Burman design, has intermediate values [EQ-MEAS-DOE-083].

The generalized word-length pattern ``(A_1, ..., A_k)`` collects
``A_s = sum over |S| = s of (J_S / n)^2``, the generalized resolution is
``r + 1 - max_{|S| = r} |J_S| / n`` for the smallest ``r`` with a nonzero
J-characteristic, and one design has less aberration than another when its
pattern is lexicographically smaller [EQ-MEAS-DOE-084]. For a regular
fraction the pattern is the ordinary word-length vector and the resolution is
the ordinary one; an identity ties the total ``sum_s A_s`` to the multiplicity
of repeated runs, and the projections of a design onto subsets of columns are
ranked by the same pattern [EQ-MEAS-DOE-085].

Assumptions:
    Every entry is ``-1`` or ``+1``. The number of subsets is ``2^k``, so
    the enumeration is limited to ``max_factors`` columns.

Common pitfalls:
    - The pattern includes the words of length one and two, so an unbalanced
      column (``J != 0`` of length one) is a visible aberration instead of
      being ignored.
    - Two designs with the same pattern are not necessarily equivalent; the
      pattern is a summary, compared exactly here by rational arithmetic.
    - A design whose nonempty J-characteristics are all zero (a full
      factorial in these columns) has infinite generalized resolution.

References:
    [REF-FRIES-HUNTER-1980], [REF-PLACKETT-BURMAN-1946], [EQ-MEAS-DOE-083],
    [EQ-MEAS-DOE-084], [EQ-MEAS-DOE-085].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least

__all__ = [
    "GeneralizedWordLength",
    "ProjectionAberration",
    "compare_aberration",
    "generalized_word_length_pattern",
    "j_characteristic",
    "minimum_aberration_index",
    "projection_aberration_ranking",
]


@_equation("EQ-MEAS-DOE-083")
def _signs(design: Sequence[Sequence[float]]) -> list[list[int]]:
    """Validate a two-level design and return its entries as integers.

    Args:
        design: Rows of ``-1`` and ``+1``.

    Returns:
        The same design with integer entries.

    Raises:
        ValueError: If the design is empty, ragged or has another entry.

    References:
        [EQ-MEAS-DOE-083]. No mathematical equation is evaluated.

    """
    if len(design) == 0 or len(design[0]) == 0:
        raise ValueError("need at least one run and one column")
    k = len(design[0])
    out: list[list[int]] = []
    for row in design:
        if len(row) != k:
            raise ValueError("every run needs the same number of columns")
        if any(x != 1 and x != -1 for x in row):
            raise ValueError("entries must be -1 or +1")
        out.append([int(x) for x in row])
    return out


@_equation("EQ-MEAS-DOE-083")
@_scientific_method(
    "uncertis.j_characteristic",
    operation="measurement.design.column_set_orthogonality_count",
)
def j_characteristic(design: Sequence[Sequence[float]], columns: Sequence[int]) -> int:
    """Return the J-characteristic of a set of columns.

    Args:
        design: Rows of ``-1`` and ``+1``.
        columns: Distinct zero-based column indices; the empty set gives
            the number of runs.

    Returns:
        ``sum_i prod_{j in columns} d_ij``, an integer.

    Raises:
        ValueError: If the design is invalid or a column index is invalid
            or repeated.

    References:
        [EQ-MEAS-DOE-083].

    """
    signs = _signs(design)
    k = len(signs[0])
    cols = list(columns)
    if len(set(cols)) != len(cols) or any(
        isinstance(c, bool) or not isinstance(c, int) or not 0 <= c < k for c in cols
    ):
        raise ValueError("columns must be distinct valid indices")
    return sum(math.prod(row[c] for c in cols) for row in signs)


@dataclass(frozen=True)
class GeneralizedWordLength:
    """Generalized word-length pattern of a two-level design.

    Args:
        runs: Number of runs ``n``.
        factors: Number of columns ``k``.
        j_square_sums: ``sum_{|S| = s} J_S^2`` for ``s = 1 .. k`` (integers).
        max_abs_j: ``max_{|S| = s} |J_S|`` for ``s = 1 .. k``.
        pattern: ``A_s = j_square_sums[s - 1] / n^2``.
        exact_pattern: The same as exact fractions.
        resolution: Generalized resolution, infinity when every nonempty
            J-characteristic is zero.
        strength: The largest ``t`` with every ``J_S = 0`` for
            ``1 <= |S| <= t`` (the strength of the orthogonal array).

    References:
        [EQ-MEAS-DOE-083], [EQ-MEAS-DOE-084].

    """

    runs: int
    factors: int
    j_square_sums: tuple[int, ...]
    max_abs_j: tuple[int, ...]
    pattern: tuple[float, ...]
    exact_pattern: tuple[Fraction, ...]
    resolution: float
    strength: int


@_equation("EQ-MEAS-DOE-083")
@_equation("EQ-MEAS-DOE-084")
def _pattern_of(signs: list[list[int]]) -> GeneralizedWordLength:
    """Compute the generalized word-length pattern by enumerating subsets.

    Args:
        signs: Validated rows of integer signs.

    Returns:
        The pattern record.

    References:
        [EQ-MEAS-DOE-083], [EQ-MEAS-DOE-084]. The pattern is evaluated.

    """
    n = len(signs)
    k = len(signs[0])
    sums = [0] * (k + 1)
    peaks = [0] * (k + 1)
    for mask in range(1, 1 << k):
        cols = [c for c in range(k) if (mask >> c) & 1]
        j = sum(math.prod(row[c] for c in cols) for row in signs)
        size = len(cols)
        sums[size] += j * j
        peaks[size] = max(peaks[size], abs(j))
    exact = tuple(Fraction(sums[s], n * n) for s in range(1, k + 1))
    first = next((s for s in range(1, k + 1) if peaks[s] > 0), None)
    if first is None:
        resolution = math.inf
        strength = k
    else:
        resolution = first + 1.0 - peaks[first] / n
        strength = first - 1
    return GeneralizedWordLength(
        runs=n,
        factors=k,
        j_square_sums=tuple(sums[1:]),
        max_abs_j=tuple(peaks[1:]),
        pattern=tuple(float(a) for a in exact),
        exact_pattern=exact,
        resolution=resolution,
        strength=strength,
    )


@_equation("EQ-MEAS-DOE-083")
@_equation("EQ-MEAS-DOE-084")
@_source("REF-FRIES-HUNTER-1980", where=None, relation="background")
@_scientific_method(
    "uncertis.generalized_word_length_pattern",
    operation="measurement.design.word_length_pattern",
)
def generalized_word_length_pattern(
    design: Sequence[Sequence[float]], *, max_factors: int = 16
) -> GeneralizedWordLength:
    """Return the generalized word-length pattern of a two-level design.

    Every nonempty subset of columns is enumerated, so the cost is
    ``2^k n k`` operations [EQ-MEAS-DOE-083], [EQ-MEAS-DOE-084].

    Args:
        design: Rows of ``-1`` and ``+1``.
        max_factors: Largest number of columns accepted.

    Returns:
        The pattern with its generalized resolution and strength.

    Raises:
        ValueError: If the design is invalid or has more than
            ``max_factors`` columns.

    References:
        [EQ-MEAS-DOE-083], [EQ-MEAS-DOE-084], [REF-FRIES-HUNTER-1980].

    """
    integer_at_least(max_factors, "max_factors", 0)
    signs = _signs(design)
    if len(signs[0]) > max_factors:
        raise ValueError("more columns than max_factors")
    return _pattern_of(signs)


@_equation("EQ-MEAS-DOE-084")
@_scientific_method(
    "uncertis.compare_aberration", operation="measurement.design.aberration_comparison"
)
def compare_aberration(
    first: GeneralizedWordLength, second: GeneralizedWordLength
) -> int:
    """Compare two designs by generalized aberration.

    The pattern vectors ``(A_1, A_2, ...)`` are compared lexicographically
    as exact fractions; the smaller vector has less aberration
    [EQ-MEAS-DOE-084].

    Args:
        first: First pattern.
        second: Second pattern, with the same number of columns.

    Returns:
        ``-1`` if ``first`` has less aberration, ``1`` if ``second`` has,
        ``0`` if the patterns are equal.

    Raises:
        ValueError: If the numbers of columns differ.

    References:
        [EQ-MEAS-DOE-084].

    """
    if first.factors != second.factors:
        raise ValueError("the designs must have the same number of columns")
    if first.exact_pattern < second.exact_pattern:
        return -1
    if first.exact_pattern > second.exact_pattern:
        return 1
    return 0


@_equation("EQ-MEAS-DOE-084")
@_scientific_method(
    "uncertis.minimum_aberration_index",
    operation="measurement.design.aberration_selection",
)
def minimum_aberration_index(
    designs: Sequence[Sequence[Sequence[float]]], *, max_factors: int = 16
) -> tuple[int, int]:
    """Return the design of minimum generalized aberration among several.

    Args:
        designs: Candidate designs with the same number of columns.
        max_factors: Largest number of columns accepted.

    Returns:
        The index of the first design with the smallest pattern and the
        number of designs sharing that pattern.

    Raises:
        ValueError: If there is no design or the column counts differ.

    References:
        [EQ-MEAS-DOE-084].

    """
    if len(designs) == 0:
        raise ValueError("need at least one design")
    patterns = [
        generalized_word_length_pattern(d, max_factors=max_factors) for d in designs
    ]
    best = 0
    for i in range(1, len(patterns)):
        if compare_aberration(patterns[i], patterns[best]) < 0:
            best = i
    ties = sum(1 for p in patterns if compare_aberration(p, patterns[best]) == 0)
    return best, ties


@dataclass(frozen=True)
class ProjectionAberration:
    """The pattern of the projection of a design onto some columns.

    Args:
        columns: The zero-based columns kept.
        pattern: Generalized word-length pattern of the projection.

    References:
        [EQ-MEAS-DOE-085].

    """

    columns: tuple[int, ...]
    pattern: GeneralizedWordLength


@_equation("EQ-MEAS-DOE-084")
@_equation("EQ-MEAS-DOE-085")
@_scientific_method(
    "uncertis.projection_aberration_ranking",
    operation="measurement.design.subset_projection_ordering",
)
def projection_aberration_ranking(
    design: Sequence[Sequence[float]], size: int, *, max_projections: int = 5000
) -> tuple[ProjectionAberration, ...]:
    """Rank the projections onto ``size`` columns by generalized aberration.

    Args:
        design: Rows of ``-1`` and ``+1``.
        size: Number of columns of each projection.
        max_projections: Largest number of projections examined.

    Returns:
        Every projection, the one with the least aberration first (ties in
        column order).

    Raises:
        ValueError: If ``size`` is out of range or there are more than
            ``max_projections`` projections.

    References:
        [EQ-MEAS-DOE-085], [EQ-MEAS-DOE-084].

    """
    integer_at_least(max_projections, "max_projections", 0)
    signs = _signs(design)
    k = len(signs[0])
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= k:
        raise ValueError("size must be an integer between 1 and the number of columns")
    if math.comb(k, size) > max_projections:
        raise ValueError("more projections than max_projections")
    found = []
    for cols in itertools.combinations(range(k), size):
        sub = [[row[c] for c in cols] for row in signs]
        found.append(ProjectionAberration(cols, _pattern_of(sub)))
    found.sort(key=lambda item: (item.pattern.exact_pattern, item.columns))
    return tuple(found)
