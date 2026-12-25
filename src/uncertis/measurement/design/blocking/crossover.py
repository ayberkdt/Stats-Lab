"""Crossover designs, mutually orthogonal Latin squares and resolvability.

This module adds three groups of exact, standard-library tools to the block
designs of :mod:`uncertis.measurement.design.blocking.incomplete_blocks`:

* Williams designs: Latin squares of sequences that are balanced for
  first-order carryover (every ordered pair of different successive treatments
  occurs equally often), one square for an even number of treatments ``t`` and
  two for odd ``t`` [EQ-MEAS-DOE-030], and the least-squares estimates and
  variances of the direct and carryover effects of the standard additive
  model, computed in exact rational arithmetic [EQ-MEAS-DOE-031];
* complete sets of mutually orthogonal Latin squares (MOLS) for the prime
  power orders 2, 3, 4, 5, 7, 8 and 9 from arithmetic in a finite field
  ``GF(p^k)`` with a stated irreducible polynomial [EQ-MEAS-DOE-032], so that
  Graeco-Latin squares of orders 3, 4, 5, 7, 8 and 9 are available; order 6
  is refused with its reason and order 10 as not constructed by a finite
  field (a Graeco-Latin square of order 10 found by a search is returned by
  :func:`uncertis.measurement.design.graeco_latin_square_search`);
* the affine plane of order ``n`` built from a complete set of MOLS
  [EQ-MEAS-DOE-033] and an exact search for a resolution (a partition of the
  blocks into parallel classes) of any equireplicate block design
  [EQ-MEAS-DOE-034].

Assumptions:
    The crossover model has fixed subject, period, direct-treatment and
    first-order carryover effects, independent equal-variance errors, no
    carryover into the first period and no treatment-by-period or
    carryover-by-treatment interaction. Treatment and carryover effects are
    reported under the sum-to-zero convention, so only their differences are
    free of the convention.

Common pitfalls:
    - A Williams design is balanced for first-order carryover only. It says
      nothing about second-order carryover, and with an odd number of
      treatments a single square is not balanced: both squares are needed.
    - The direct-effect estimates are adjusted for carryover, so they are
      less precise than they would be with no carryover in the model; the
      reported variance factors include that loss.
    - A resolution search is exact and can be expensive for a design with
      many parallel classes; the search stops with an error at its limit and
      never reports a guess.

References:
    [EQ-MEAS-DOE-030], [EQ-MEAS-DOE-031], [EQ-MEAS-DOE-032],
    [EQ-MEAS-DOE-033], [EQ-MEAS-DOE-034], [EQ-MEAS-DOE-018],
    [REF-MONTGOMERY-2017].

"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import integer_at_least
from uncertis.measurement.design.blocking._shared import checked_int as _int
from uncertis.measurement.design.blocking._shared import is_prime as _is_prime
from uncertis.measurement.design.blocking.incomplete_blocks import (
    BalancedIncompleteBlockDesign,
)
from uncertis.measurement.design.blocking.protocols import is_latin_square

__all__ = [
    "CarryoverBalance",
    "CrossoverDesign",
    "CrossoverFit",
    "FiniteField",
    "MolsCheck",
    "Resolvability",
    "affine_plane_from_mols",
    "analyze_crossover",
    "carryover_balance",
    "check_mols",
    "check_resolution",
    "finite_field",
    "graeco_latin_pair",
    "mols",
    "resolvability",
    "williams_design",
]

Square = tuple[tuple[int, ...], ...]

# ======================================================================
# Williams designs
# ======================================================================


@dataclass(frozen=True)
class CrossoverDesign:
    """A set of treatment sequences for a crossover trial.

    Args:
        treatments: Number of treatments ``t``, labelled ``0 .. t - 1``.
        sequences: One sequence of treatments per subject; all sequences have
            the same number of periods.
        name: Short description of the construction.

    Raises:
        ValueError: If the sequences are empty, ragged or use a label outside
            ``0 .. t - 1``.

    References:
        [EQ-MEAS-DOE-030].

    """

    treatments: int
    sequences: tuple[tuple[int, ...], ...]
    name: str = ""

    @_equation("EQ-MEAS-DOE-030")
    def __post_init__(self) -> None:
        """Validate the sequences.

        Raises:
            ValueError: If the shape or a label is invalid.

        References:
            [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

        """
        if isinstance(self.treatments, bool) or not isinstance(self.treatments, int):
            raise TypeError("treatments must be an integer")
        if self.treatments < 2:
            raise ValueError("a crossover design needs at least two treatments")
        sequences = tuple(tuple(s) for s in self.sequences)
        if not sequences or not sequences[0]:
            raise ValueError("at least one non-empty sequence is required")
        periods = len(sequences[0])
        for seq in sequences:
            if len(seq) != periods:
                raise ValueError("all sequences must have the same length")
            for label in seq:
                if (
                    isinstance(label, bool)
                    or not isinstance(label, int)
                    or not 0 <= label < self.treatments
                ):
                    raise ValueError(
                        f"treatment labels must be integers in 0 .. "
                        f"{self.treatments - 1}"
                    )
        object.__setattr__(self, "sequences", sequences)

    @property
    @_equation("EQ-MEAS-DOE-030")
    def periods(self) -> int:
        """Return the number of periods.

        Returns:
            The common length of the sequences.

        References:
            [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

        """
        return len(self.sequences[0])

    @property
    @_equation("EQ-MEAS-DOE-030")
    def subjects(self) -> int:
        """Return the number of subjects (sequences).

        Returns:
            The number of rows.

        References:
            [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

        """
        return len(self.sequences)


@_equation("EQ-MEAS-DOE-030")
@_scientific_method(
    "uncertis.williams_design", operation="measurement.design.crossover_construction"
)
def williams_design(treatments: int, *, replicates: int = 1) -> CrossoverDesign:
    """Return a Williams design for ``t`` treatments in ``t`` periods.

    The first sequence is ``0, 1, t - 1, 2, t - 2, ...``; the other rows add
    ``i`` to every entry modulo ``t``. For even ``t`` these ``t`` sequences are
    balanced for first-order carryover; for odd ``t`` the reversed sequences
    are appended (``2 t`` rows) [EQ-MEAS-DOE-030]. The balance is counted
    before the design is returned.

    Args:
        treatments: Number of treatments ``t >= 2``.
        replicates: Number of subjects per sequence, at least one.

    Returns:
        The design with ``t * replicates`` subjects (even ``t``) or
        ``2 t * replicates`` subjects (odd ``t``).

    Raises:
        TypeError: If an argument is not an integer.
        ValueError: If ``t < 2`` or ``replicates < 1``.
        RuntimeError: If the constructed design fails the count (never for a
            correct construction).

    References:
        [EQ-MEAS-DOE-030].

    """
    t = _int(treatments, "treatments")
    reps = _int(replicates, "replicates")
    if t < 2:
        raise ValueError("a Williams design needs at least two treatments")
    if reps < 1:
        raise ValueError("replicates must be at least one")
    first: list[int] = [0]
    low, high = 1, t - 1
    while len(first) < t:
        first.append(low)
        low += 1
        if len(first) < t:
            first.append(high)
            high -= 1
    rows = [tuple((x + i) % t for x in first) for i in range(t)]
    if t % 2 == 1:
        rows += [tuple(reversed(r)) for r in rows]
    sequences = tuple(r for r in rows for _ in range(reps))
    design = CrossoverDesign(t, sequences, f"Williams design, {t} treatments")
    if not carryover_balance(design).balanced:
        raise RuntimeError("the constructed Williams design is not balanced")
    return design


@dataclass(frozen=True)
class CarryoverBalance:
    """Counts of successive treatment pairs in a crossover design.

    Args:
        counts: ``counts[a][b]`` is the number of times treatment ``b``
            directly follows treatment ``a`` in a sequence.
        pair_count: The common off-diagonal count when it is common, else
            ``None``.
        period_balanced: Whether every treatment occurs equally often in
            every period.
        balanced: Whether every ordered pair of different treatments occurs
            equally often, no treatment follows itself and the design is
            period balanced.

    References:
        [EQ-MEAS-DOE-030].

    """

    counts: tuple[tuple[int, ...], ...]
    pair_count: int | None
    period_balanced: bool
    balanced: bool


@_equation("EQ-MEAS-DOE-030")
@_scientific_method(
    "uncertis.carryover_balance", operation="measurement.design.crossover_balance_check"
)
def carryover_balance(design: CrossoverDesign) -> CarryoverBalance:
    """Count the successive treatment pairs of a crossover design.

    Args:
        design: The sequences.

    Returns:
        The count matrix and the balance flags. For the Williams design of
        ``t`` treatments the off-diagonal count is ``1`` (even ``t``) or ``2``
        (odd ``t``) times the number of replicates.

    References:
        [EQ-MEAS-DOE-030].

    """
    t = design.treatments
    counts = [[0] * t for _ in range(t)]
    for seq in design.sequences:
        for a, b in zip(seq[:-1], seq[1:], strict=True):
            counts[a][b] += 1
    off = {counts[a][b] for a in range(t) for b in range(t) if a != b}
    diagonal_zero = all(counts[a][a] == 0 for a in range(t))
    pair_count = off.pop() if len(off) == 1 else None
    period_balanced = True
    for period in range(design.periods):
        column = [seq[period] for seq in design.sequences]
        if len({column.count(a) for a in range(t)}) != 1:
            period_balanced = False
    balanced = pair_count is not None and diagonal_zero and period_balanced
    return CarryoverBalance(
        tuple(tuple(r) for r in counts), pair_count, period_balanced, balanced
    )


# ----------------------------------------------------------- estimation


@_equation("EQ-MEAS-DOE-031")
def _effect_row(label: int | None, levels: int) -> list[int]:
    """Return the sum-to-zero coding of a level.

    Args:
        label: Level ``0 .. levels - 1``, or ``None`` for no effect.
        levels: Number of levels.

    Returns:
        ``levels - 1`` integers: an indicator for all levels but the last,
        ``-1`` throughout for the last, zeros for ``None``.

    References:
        [EQ-MEAS-DOE-031]. No mathematical equation is evaluated.

    """
    if label is None:
        return [0] * (levels - 1)
    if label == levels - 1:
        return [-1] * (levels - 1)
    return [1 if label == k else 0 for k in range(levels - 1)]


@_equation("EQ-MEAS-DOE-031")
def _invert(matrix: list[list[Fraction]]) -> list[list[Fraction]] | None:
    """Invert a square rational matrix by Gauss-Jordan elimination.

    Args:
        matrix: Square matrix of fractions.

    Returns:
        The exact inverse, or ``None`` if the matrix is singular.

    References:
        [EQ-MEAS-DOE-031]. The inverse of the normal-equation matrix is the
        covariance factor of the estimates.

    """
    n = len(matrix)
    work = [
        row[:] + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    for col in range(n):
        pivot = next((r for r in range(col, n) if work[r][col] != 0), None)
        if pivot is None:
            return None
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [x / scale for x in work[col]]
        for r in range(n):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    x - factor * y for x, y in zip(work[r], work[col], strict=True)
                ]
    return [row[n:] for row in work]


@dataclass(frozen=True)
class CrossoverFit:
    """Least-squares fit of the additive crossover model.

    The model is ``y = mu + s_i + p_j + tau_d(i,j) + lambda_d(i,j-1) + e``
    with sum-to-zero subject, period, direct and carryover effects and no
    carryover term in the first period [EQ-MEAS-DOE-031].

    Args:
        mu: Overall mean.
        subject: Subject effects (sum zero).
        period: Period effects (sum zero).
        direct: Direct treatment effects ``tau`` (sum zero).
        carryover: First-order carryover effects ``lambda`` (sum zero).
        df: Residual degrees of freedom.
        sigma2: Residual mean square, or ``None`` when ``df = 0``.
        direct_factor: Covariance factor of ``direct``: the covariance is
            ``sigma^2`` times this ``t x t`` matrix.
        carryover_factor: Covariance factor of ``carryover``.
        residuals: Residuals in the order of the response table.

    References:
        [EQ-MEAS-DOE-031].

    """

    mu: float
    subject: tuple[float, ...]
    period: tuple[float, ...]
    direct: tuple[float, ...]
    carryover: tuple[float, ...]
    df: int
    sigma2: float | None
    direct_factor: tuple[tuple[Fraction, ...], ...]
    carryover_factor: tuple[tuple[Fraction, ...], ...]
    residuals: tuple[tuple[float, ...], ...]

    @_equation("EQ-MEAS-DOE-031")
    def direct_difference(self, a: int, b: int) -> tuple[float, Fraction]:
        """Return the estimate of ``tau_a - tau_b`` and its variance factor.

        Args:
            a: First treatment.
            b: Second treatment.

        Returns:
            The estimate and ``v`` with ``Var = sigma^2 v`` (exact).

        References:
            [EQ-MEAS-DOE-031].

        """
        return _difference(self.direct, self.direct_factor, a, b)

    @_equation("EQ-MEAS-DOE-031")
    def carryover_difference(self, a: int, b: int) -> tuple[float, Fraction]:
        """Return the estimate of ``lambda_a - lambda_b`` and its factor.

        Args:
            a: First treatment.
            b: Second treatment.

        Returns:
            The estimate and ``v`` with ``Var = sigma^2 v`` (exact).

        References:
            [EQ-MEAS-DOE-031].

        """
        return _difference(self.carryover, self.carryover_factor, a, b)


@_equation("EQ-MEAS-DOE-031")
def _difference(
    values: tuple[float, ...],
    factor: tuple[tuple[Fraction, ...], ...],
    a: int,
    b: int,
) -> tuple[float, Fraction]:
    """Return a difference of two effects and its variance factor.

    Args:
        values: Estimated effects.
        factor: Covariance factor of the effects.
        a: First index.
        b: Second index.

    Returns:
        ``values[a] - values[b]`` and ``F[a][a] + F[b][b] - 2 F[a][b]``.

    Raises:
        ValueError: If an index is out of range.

    References:
        [EQ-MEAS-DOE-031].

    """
    n = len(values)
    if not (0 <= a < n and 0 <= b < n):
        raise ValueError("treatment index out of range")
    var = factor[a][a] + factor[b][b] - 2 * factor[a][b]
    return values[a] - values[b], var


@_equation("EQ-MEAS-DOE-031")
@_scientific_method(
    "uncertis.analyze_crossover", operation="measurement.design.crossover_effects"
)
def analyze_crossover(
    design: CrossoverDesign, responses: Sequence[Sequence[float]]
) -> CrossoverFit:
    """Fit direct and first-order carryover effects by least squares.

    The normal-equation matrix has integer entries and is inverted in exact
    rational arithmetic, so rank deficiency is detected exactly and the
    variance factors are exact [EQ-MEAS-DOE-031].

    Args:
        design: Sequences of the subjects.
        responses: One row of responses per subject, one value per period.

    Returns:
        The fit.

    Raises:
        ValueError: If the responses do not match the design, are not finite,
            or the effects are not all estimable (singular normal equations,
            for example two treatments, or two periods).

    References:
        [EQ-MEAS-DOE-031].

    """
    t, n_sub, n_per = design.treatments, design.subjects, design.periods
    if len(responses) != n_sub or any(len(r) != n_per for r in responses):
        raise ValueError("responses must have one row per subject and period")
    y: list[float] = []
    rows: list[list[int]] = []
    for i, seq in enumerate(design.sequences):
        for j, treatment in enumerate(seq):
            value = float(responses[i][j])
            if not math.isfinite(value):
                raise ValueError("responses must be finite")
            previous = seq[j - 1] if j > 0 else None
            rows.append(
                [1]
                + _effect_row(i, n_sub)
                + _effect_row(j, n_per)
                + _effect_row(treatment, t)
                + _effect_row(previous, t)
            )
            y.append(value)
    p = len(rows[0])
    if len(rows) <= p - 1 or n_sub < 2 or n_per < 2:
        raise ValueError("too few observations for the crossover model")
    xtx = [
        [Fraction(sum(r[a] * r[b] for r in rows)) for b in range(p)] for a in range(p)
    ]
    inverse = _invert(xtx)
    if inverse is None:
        raise ValueError(
            "the direct and carryover effects are not all estimable in this design"
        )
    xty = [sum(r[a] * v for r, v in zip(rows, y, strict=True)) for a in range(p)]
    beta = [sum(float(inverse[a][b]) * xty[b] for b in range(p)) for a in range(p)]
    fitted = [sum(c * b for c, b in zip(r, beta, strict=True)) for r in rows]
    resid = [v - f for v, f in zip(y, fitted, strict=True)]
    df = len(rows) - p
    sigma2 = sum(e * e for e in resid) / df if df > 0 else None
    o_s = 1
    o_p = o_s + (n_sub - 1)
    o_d = o_p + (n_per - 1)
    o_c = o_d + (t - 1)

    def full(free: list[float]) -> tuple[float, ...]:
        """Complete a sum-to-zero vector from its free coordinates.

        Args:
            free: The first ``m - 1`` coordinates.

        Returns:
            All ``m`` coordinates, summing to zero.

        References:
            [EQ-MEAS-DOE-031]. No other equation is evaluated.

        """
        return (*free, -sum(free))

    def factor(offset: int) -> tuple[tuple[Fraction, ...], ...]:
        """Return the covariance factor of a complete effect vector.

        Args:
            offset: Column of the first free coordinate.

        Returns:
            ``T C T'`` with ``T`` the sum-to-zero completion and ``C`` the
            block of the inverse normal matrix.

        References:
            [EQ-MEAS-DOE-031].

        """
        m = t
        completion = [
            [Fraction(int(i == j)) for j in range(m - 1)] for i in range(m - 1)
        ] + [[Fraction(-1)] * (m - 1)]
        block = [
            [inverse[offset + a][offset + b] for b in range(m - 1)]
            for a in range(m - 1)
        ]
        tc = [
            [
                sum((completion[i][k] * block[k][j] for k in range(m - 1)), Fraction(0))
                for j in range(m - 1)
            ]
            for i in range(m)
        ]
        return tuple(
            tuple(
                sum((tc[i][k] * completion[j][k] for k in range(m - 1)), Fraction(0))
                for j in range(m)
            )
            for i in range(m)
        )

    grid = tuple(tuple(resid[i * n_per : (i + 1) * n_per]) for i in range(n_sub))
    return CrossoverFit(
        mu=beta[0],
        subject=full(beta[o_s:o_p]),
        period=full(beta[o_p:o_d]),
        direct=full(beta[o_d:o_c]),
        carryover=full(beta[o_c : o_c + t - 1]),
        df=df,
        sigma2=sigma2,
        direct_factor=factor(o_d),
        carryover_factor=factor(o_c),
        residuals=grid,
    )


# ======================================================================
# Finite fields and mutually orthogonal Latin squares
# ======================================================================

# Irreducible monic polynomials of degree k over GF(p), coefficients from the
# constant term upwards, for the prime powers p^k with k > 1 constructed here.
_MODULI: dict[int, tuple[int, int, tuple[int, ...]]] = {
    4: (2, 2, (1, 1, 1)),  # x^2 + x + 1
    8: (2, 3, (1, 1, 0, 1)),  # x^3 + x + 1
    9: (3, 2, (1, 0, 1)),  # x^2 + 1
}


@dataclass(frozen=True)
class FiniteField:
    """The field ``GF(q)``, ``q = p^k``, with table arithmetic.

    Elements are the integers ``0 .. q - 1``; the digits of an element in
    base ``p`` are the coefficients of a polynomial of degree below ``k``
    (digit ``i`` multiplies ``x^i``). Addition adds coefficients modulo ``p``;
    multiplication multiplies the polynomials and reduces modulo the stated
    irreducible polynomial [EQ-MEAS-DOE-032].

    Args:
        order: ``q``.
        characteristic: ``p``.
        degree: ``k``.
        modulus: Coefficients of the irreducible monic polynomial of degree
            ``k`` from the constant term up (``(1, 1, 1)`` is ``x^2 + x + 1``).
        add_table: ``add_table[a][b] = a + b``.
        mul_table: ``mul_table[a][b] = a b``.

    References:
        [EQ-MEAS-DOE-032].

    """

    order: int
    characteristic: int
    degree: int
    modulus: tuple[int, ...]
    add_table: tuple[tuple[int, ...], ...]
    mul_table: tuple[tuple[int, ...], ...]

    @_equation("EQ-MEAS-DOE-032")
    def add(self, a: int, b: int) -> int:
        """Add two elements.

        Args:
            a: Element.
            b: Element.

        Returns:
            ``a + b`` in the field.

        References:
            [EQ-MEAS-DOE-032].

        """
        return self.add_table[a][b]

    @_equation("EQ-MEAS-DOE-032")
    def multiply(self, a: int, b: int) -> int:
        """Multiply two elements.

        Args:
            a: Element.
            b: Element.

        Returns:
            ``a b`` in the field.

        References:
            [EQ-MEAS-DOE-032].

        """
        return self.mul_table[a][b]

    @_equation("EQ-MEAS-DOE-032")
    def inverse(self, a: int) -> int:
        """Return the multiplicative inverse of a nonzero element.

        Args:
            a: Nonzero element.

        Returns:
            ``b`` with ``a b = 1``.

        Raises:
            ValueError: If ``a`` is zero.

        References:
            [EQ-MEAS-DOE-032].

        """
        if a == 0:
            raise ValueError("zero has no inverse")
        return self.mul_table[a].index(1)


@_equation("EQ-MEAS-DOE-032")
def _digits(value: int, p: int, k: int) -> list[int]:
    """Return the ``k`` base-``p`` digits of ``value``, lowest first.

    Args:
        value: Element index.
        p: Base.
        k: Number of digits.

    Returns:
        The digits.

    References:
        [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

    """
    out = []
    for _ in range(k):
        out.append(value % p)
        value //= p
    return out


@_equation("EQ-MEAS-DOE-032")
def _from_digits(digits: Sequence[int], p: int) -> int:
    """Return the element index with the given base-``p`` digits.

    Args:
        digits: Digits, lowest first.
        p: Base.

    Returns:
        The index.

    References:
        [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

    """
    value = 0
    for d in reversed(digits):
        value = value * p + d
    return value


@_equation("EQ-MEAS-DOE-032")
@_scientific_method(
    "uncertis.finite_field", operation="numerics.algebra.finite_field_construction"
)
def finite_field(order: int) -> FiniteField:
    """Build the finite field of a prime-power order ``q``.

    Primes use arithmetic modulo ``q``. The orders 4, 8 and 9 use the
    irreducible polynomials ``x^2 + x + 1`` and ``x^3 + x + 1`` over GF(2) and
    ``x^2 + 1`` over GF(3) [EQ-MEAS-DOE-032]. The field axioms that matter for
    the construction are checked: commutativity and distributivity of the
    tables, an identity and an inverse for every nonzero element.

    Args:
        order: A prime or one of 4, 8, 9.

    Returns:
        The field.

    Raises:
        TypeError: If ``order`` is not an integer.
        ValueError: If no field is constructed for this order.
        RuntimeError: If a field axiom fails (never for the stated moduli).

    References:
        [EQ-MEAS-DOE-032].

    """
    q = _int(order, "order")
    if q in _MODULI:
        p, k, modulus = _MODULI[q]
    elif _is_prime(q):
        p, k, modulus = q, 1, (0, 1)
    else:
        raise ValueError(
            f"no finite field is constructed for order {q}: only primes and "
            "the prime powers 4, 8 and 9"
        )
    add = [
        [
            _from_digits(
                [
                    (x + y) % p
                    for x, y in zip(_digits(a, p, k), _digits(b, p, k), strict=True)
                ],
                p,
            )
            for b in range(q)
        ]
        for a in range(q)
    ]
    mul = [[0] * q for _ in range(q)]
    for a in range(q):
        da = _digits(a, p, k)
        for b in range(q):
            db = _digits(b, p, k)
            prod = [0] * (2 * k - 1)
            for i, x in enumerate(da):
                for j, y in enumerate(db):
                    prod[i + j] = (prod[i + j] + x * y) % p
            if k > 1:
                for deg in range(2 * k - 2, k - 1, -1):
                    lead = prod[deg]
                    if lead:
                        for i in range(k + 1):
                            prod[deg - k + i] = (
                                prod[deg - k + i] - lead * modulus[i]
                            ) % p
            mul[a][b] = _from_digits(prod[:k], p)
    field = FiniteField(
        q, p, k, modulus, tuple(tuple(r) for r in add), tuple(tuple(r) for r in mul)
    )
    _check_field(field)
    return field


@_equation("EQ-MEAS-DOE-032")
def _check_field(field: FiniteField) -> None:
    """Verify the field axioms on the tables.

    Args:
        field: The candidate field.

    Raises:
        RuntimeError: If an axiom fails.

    References:
        [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

    """
    q = field.order
    elements = range(q)
    for a in elements:
        if field.add_table[a][0] != a or field.mul_table[a][1 % q] != a:
            raise RuntimeError("identity element check failed")
        if a and sorted(field.mul_table[a]) != list(elements):
            raise RuntimeError("a nonzero element has no inverse")
        if sorted(field.add_table[a]) != list(elements):
            raise RuntimeError("addition is not a group table")
        for b in elements:
            if field.add_table[a][b] != field.add_table[b][a]:
                raise RuntimeError("addition is not commutative")
            if field.mul_table[a][b] != field.mul_table[b][a]:
                raise RuntimeError("multiplication is not commutative")
            for c in elements:
                left = field.mul_table[a][field.add_table[b][c]]
                right = field.add_table[field.mul_table[a][b]][field.mul_table[a][c]]
                if left != right:
                    raise RuntimeError("distributivity check failed")
                if (
                    field.mul_table[field.mul_table[a][b]][c]
                    != field.mul_table[a][field.mul_table[b][c]]
                ):
                    raise RuntimeError("multiplication is not associative")


@_equation("EQ-MEAS-DOE-018")
@_equation("EQ-MEAS-DOE-032")
@_scientific_method(
    "uncertis.mols", operation="measurement.design.orthogonal_latin_squares"
)
def mols(order: int) -> tuple[Square, ...]:
    """Return a complete set of ``n - 1`` mutually orthogonal Latin squares.

    For ``n = q`` a prime power and ``c`` running through the nonzero field
    elements, ``L_c(i, j) = c i + j`` in ``GF(q)`` [EQ-MEAS-DOE-032]. Every
    square is checked to be Latin and every pair to be orthogonal before the
    set is returned.

    Args:
        order: A prime or one of 4, 8, 9.

    Returns:
        ``order - 1`` squares with symbols ``0 .. order - 1``, in the order of
        ``c = 1, 2, ..., order - 1``.

    Raises:
        TypeError: If ``order`` is not an integer.
        ValueError: If ``order`` is 6 (no pair of orthogonal Latin squares
            exists, Tarry), 2 or 1 (no pair), 10 (not constructed) or any
            other order that is not constructed.
        RuntimeError: If the constructed set fails the orthogonality count.

    References:
        [EQ-MEAS-DOE-032], [EQ-MEAS-DOE-018].

    """
    n = _int(order, "order")
    if n == 6:
        raise ValueError(
            "no pair of orthogonal Latin squares of order 6 exists (Tarry's "
            "result, quoted and not re-derived here), so there is no "
            "Graeco-Latin square of order 6"
        )
    if n in (1, 2):
        raise ValueError(
            f"order {n} has at most one Latin square up to relabelling, so no "
            "pair of orthogonal squares exists"
        )
    if n == 10:
        raise ValueError(
            "order 10 is not constructed here: it is not a prime power, so the "
            "finite-field construction does not apply"
        )
    if n < 1:
        raise ValueError("order must be positive")
    try:
        field = finite_field(n)
    except ValueError:
        raise ValueError(
            f"order {n} is not constructed here: only primes and the prime "
            "powers 4, 8 and 9 are built by the finite-field construction"
        ) from None
    squares = tuple(
        tuple(
            tuple(field.add(field.multiply(c, i), j) for j in range(n))
            for i in range(n)
        )
        for c in range(1, n)
    )
    check = check_mols(squares)
    if not check.complete:
        raise RuntimeError("the constructed squares are not mutually orthogonal")
    return squares


@_equation("EQ-MEAS-DOE-032")
@_scientific_method(
    "uncertis.graeco_latin_pair",
    operation="measurement.design.orthogonal_latin_squares",
)
def graeco_latin_pair(order: int) -> tuple[Square, Square]:
    """Return two orthogonal Latin squares of a prime-power order ``n >= 3``.

    Args:
        order: A prime or one of 4, 8, 9, at least 3.

    Returns:
        The squares ``L_1`` and ``L_2`` of :func:`mols`.

    Raises:
        ValueError: As for :func:`mols`.

    References:
        [EQ-MEAS-DOE-032].

    """
    squares = mols(order)
    return squares[0], squares[1]


@dataclass(frozen=True)
class MolsCheck:
    """Orthogonality count of a set of Latin squares.

    Args:
        order: Common order ``n``.
        squares: Number of squares.
        all_latin: Whether every square is a Latin square.
        pair_counts: ``pair_counts[(a, b)]`` is the number of distinct
            ordered symbol pairs of squares ``a < b``; ``n^2`` when
            orthogonal.
        orthogonal: Whether every pair has ``n^2`` distinct pairs.
        complete: Whether the set is orthogonal and has ``n - 1`` squares.

    References:
        [EQ-MEAS-DOE-032].

    """

    order: int
    squares: int
    all_latin: bool
    pair_counts: dict[tuple[int, int], int]
    orthogonal: bool
    complete: bool


@_equation("EQ-MEAS-DOE-018")
@_equation("EQ-MEAS-DOE-032")
@_scientific_method(
    "uncertis.check_mols", operation="measurement.design.orthogonal_square_check"
)
def check_mols(squares: Sequence[Sequence[Sequence[Hashable]]]) -> MolsCheck:
    """Count the distinct symbol pairs of every pair of squares.

    Args:
        squares: Latin squares of one order.

    Returns:
        The counts and flags.

    Raises:
        ValueError: If no square is given or the orders differ.

    References:
        [EQ-MEAS-DOE-032], [EQ-MEAS-DOE-018].

    """
    if not squares:
        raise ValueError("at least one square is required")
    n = len(squares[0])
    if any(len(s) != n for s in squares):
        raise ValueError("all squares must have the same order")
    all_latin = all(is_latin_square(s) for s in squares)
    counts: dict[tuple[int, int], int] = {}
    for a in range(len(squares)):
        for b in range(a + 1, len(squares)):
            counts[(a, b)] = len(
                {
                    (squares[a][i][j], squares[b][i][j])
                    for i in range(n)
                    for j in range(n)
                }
            )
    orthogonal = all_latin and all(c == n * n for c in counts.values())
    return MolsCheck(
        n,
        len(squares),
        all_latin,
        counts,
        orthogonal,
        orthogonal and len(squares) == n - 1,
    )


# ======================================================================
# Affine planes from MOLS and resolvability
# ======================================================================


@_equation("EQ-MEAS-DOE-032")
@_equation("EQ-MEAS-DOE-033")
@_scientific_method(
    "uncertis.affine_plane_from_mols",
    operation="measurement.design.resolvable_design_construction",
)
def affine_plane_from_mols(order: int) -> BalancedIncompleteBlockDesign:
    """Return the affine plane of order ``n`` built from ``n - 1`` MOLS.

    Points are the cells ``(i, j)`` numbered ``i n + j``. The lines are the
    ``n`` rows, the ``n`` columns and, for every square, the ``n`` sets of
    cells carrying one symbol, so ``v = n^2``, ``k = n``, ``lambda = 1``,
    ``r = n + 1`` and ``b = n^2 + n`` [EQ-MEAS-DOE-033]. The blocks are listed
    class by class: rows, columns, then the symbol classes of ``L_1, L_2, ...``.

    Args:
        order: A prime or one of 4, 8, 9.

    Returns:
        The design, whose blocks form ``n + 1`` parallel classes.

    Raises:
        ValueError: As for :func:`mols`.

    References:
        [EQ-MEAS-DOE-033], [EQ-MEAS-DOE-032].

    """
    n = _int(order, "order")
    squares = mols(n)
    lines: list[tuple[int, ...]] = []
    lines += [tuple(i * n + j for j in range(n)) for i in range(n)]
    lines += [tuple(i * n + j for i in range(n)) for j in range(n)]
    for square in squares:
        for symbol in range(n):
            lines.append(
                tuple(
                    i * n + j
                    for i in range(n)
                    for j in range(n)
                    if square[i][j] == symbol
                )
            )
    return BalancedIncompleteBlockDesign(
        n * n, tuple(lines), f"affine plane of order {n} from MOLS"
    )


@dataclass(frozen=True)
class Resolvability:
    """Result of a resolution search.

    Args:
        points: Number of points ``v``.
        blocks: Number of blocks ``b``.
        block_size: Common block size ``k``.
        parallel_classes: Number of parallel classes (sets of ``v / k``
            disjoint blocks covering all points) found among the blocks.
        resolvable: Whether the blocks partition into parallel classes.
        resolution: One resolution (block indices per class) when resolvable,
            else an empty tuple.
        reason: Why the design is not resolvable, empty when it is.

    References:
        [EQ-MEAS-DOE-034].

    """

    points: int
    blocks: int
    block_size: int
    parallel_classes: int
    resolvable: bool
    resolution: tuple[tuple[int, ...], ...]
    reason: str


@_equation("EQ-MEAS-DOE-034")
@_scientific_method(
    "uncertis.check_resolution", operation="measurement.design.resolution_check"
)
def check_resolution(
    blocks: Sequence[Sequence[int]],
    points: int,
    classes: Sequence[Sequence[int]],
) -> bool:
    """Check that ``classes`` is a resolution of ``blocks``.

    Args:
        blocks: The blocks (lists of points).
        points: Number of points; points are ``0 .. points - 1``.
        classes: Groups of block indices.

    Returns:
        ``True`` when the groups partition the block indices and every group
        covers each point exactly once.

    Raises:
        TypeError: If an integer is expected and something else is given.

    References:
        [EQ-MEAS-DOE-034]. No mathematical equation is evaluated.

    """
    integer_at_least(points, "points")
    seen = sorted(i for c in classes for i in c)
    if seen != list(range(len(blocks))):
        return False
    for c in classes:
        covered = sorted(x for i in c for x in blocks[i])
        if covered != list(range(points)):
            return False
    return True


@_equation("EQ-MEAS-DOE-034")
def _parallel_classes(
    sets: list[frozenset[int]], points: int, limit: int
) -> Iterator[tuple[int, ...]]:
    """Enumerate the parallel classes among the blocks.

    Args:
        sets: Blocks as sets of points.
        points: Number of points.
        limit: Maximum number of classes to produce.

    Yields:
        Sorted tuples of block indices that partition the points.

    Raises:
        ValueError: If more than ``limit`` classes exist.

    References:
        [EQ-MEAS-DOE-034]. No mathematical equation is evaluated.

    """
    by_point: list[list[int]] = [[] for _ in range(points)]
    for index, block in enumerate(sets):
        for x in block:
            by_point[x].append(index)
    found = 0

    def extend(
        covered: frozenset[int], chosen: tuple[int, ...]
    ) -> Iterator[tuple[int, ...]]:
        """Extend a partial class by covering the smallest free point.

        Args:
            covered: Points covered so far.
            chosen: Block indices chosen so far.

        Yields:
            Completed classes.

        References:
            [EQ-MEAS-DOE-034]. No mathematical equation is evaluated.

        """
        if len(covered) == points:
            yield tuple(sorted(chosen))
            return
        free = next(x for x in range(points) if x not in covered)
        for index in by_point[free]:
            if not sets[index] & covered:
                yield from extend(covered | sets[index], (*chosen, index))

    for cls in extend(frozenset(), ()):
        found += 1
        if found > limit:
            raise ValueError(
                f"more than {limit} parallel classes: the search limit is "
                "exceeded, resolvability is undecided"
            )
        yield cls


@_equation("EQ-MEAS-DOE-034")
@_scientific_method(
    "uncertis.resolvability", operation="measurement.design.block_resolvability"
)
def resolvability(
    blocks: Sequence[Sequence[int]],
    points: int,
    *,
    max_classes: int = 100000,
) -> Resolvability:
    """Decide exactly whether a block design is resolvable.

    A resolution partitions the blocks into parallel classes, each class
    covering every point exactly once. All parallel classes are enumerated
    and a partition of the blocks into classes is searched by exact cover
    [EQ-MEAS-DOE-034].

    Args:
        blocks: Blocks as sequences of distinct points ``0 .. points - 1``;
            repeated blocks are allowed and counted separately.
        points: Number of points ``v``.
        max_classes: Stop with an error beyond this many parallel classes.

    Returns:
        The decision with a resolution when one exists.

    Raises:
        TypeError: If ``points`` is not an integer.
        ValueError: If the blocks are malformed, of unequal size, or the
            search limit is exceeded.

    References:
        [EQ-MEAS-DOE-034].

    """
    integer_at_least(max_classes, "max_classes", 0)
    v = _int(points, "points")
    sets = [frozenset(b) for b in blocks]
    if v < 1 or not sets:
        raise ValueError("a design needs points and blocks")
    for raw, s in zip(blocks, sets, strict=True):
        if len(s) != len(raw) or not s <= set(range(v)):
            raise ValueError("blocks must hold distinct points in 0 .. points - 1")
    k = len(sets[0])
    if k < 1 or any(len(s) != k for s in sets):
        raise ValueError("all blocks must have the same size")
    b = len(sets)

    def verdict(
        found: int,
        resolvable: bool,
        resolution: tuple[tuple[int, ...], ...],
        reason: str,
    ) -> Resolvability:
        """Assemble the result record.

        Args:
            found: Number of parallel classes.
            resolvable: The decision.
            resolution: Block indices per class.
            reason: Reason for a negative decision.

        Returns:
            The record.

        References:
            [EQ-MEAS-DOE-034]. No mathematical equation is evaluated.

        """
        return Resolvability(v, b, k, found, resolvable, resolution, reason)

    if v % k:
        return verdict(0, False, (), f"the block size {k} does not divide {v}")
    per_class = v // k
    if b % per_class:
        return verdict(
            0, False, (), f"{b} blocks cannot form classes of {per_class} blocks"
        )
    classes = list(_parallel_classes(sets, v, max_classes))
    if not classes:
        return verdict(0, False, (), "the design has no parallel class")
    by_block: list[list[int]] = [[] for _ in range(b)]
    for index, cls in enumerate(classes):
        for blk in cls:
            by_block[blk].append(index)
    wanted = b // per_class

    def partition(
        used: frozenset[int], chosen: tuple[int, ...]
    ) -> tuple[int, ...] | None:
        """Cover every block by disjoint classes.

        Args:
            used: Blocks covered so far.
            chosen: Class indices chosen so far.

        Returns:
            Class indices of a resolution, or ``None``.

        References:
            [EQ-MEAS-DOE-034]. No mathematical equation is evaluated.

        """
        if len(used) == b:
            return chosen
        if len(chosen) >= wanted:
            return None
        free = next(i for i in range(b) if i not in used)
        for index in by_block[free]:
            cls = frozenset(classes[index])
            if not cls & used:
                result = partition(used | cls, (*chosen, index))
                if result is not None:
                    return result
        return None

    picked = partition(frozenset(), ())
    if picked is None:
        return verdict(
            len(classes), False, (), "the blocks do not partition into parallel classes"
        )
    resolution = tuple(classes[i] for i in picked)
    return verdict(len(classes), True, resolution, "")
