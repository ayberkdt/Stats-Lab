"""Dependence-free bounds of a quotient whose numerator changes sign.

:mod:`uncertis.uq.pbox.operations` and :mod:`uncertis.uq.pbox.infinite` bound
the distribution function of ``X / Y`` without a dependence assumption only
when the numerator keeps one sign, because their route needs ``X / Y`` to be
monotone in ``Y``, which fails for a numerator that takes both signs. This
module removes that restriction for a divisor ``Y > 0`` and gives, for any
joint law of ``(X, Y)`` whose marginal distribution functions lie in two
p-boxes, a lower and an upper bound of ``P(X / Y <= z)``.

**Derived here** (EQ-MEAS-GUM-120):

* For ``Y > 0`` the event ``{X / Y <= z}`` is the event ``{X - z Y <= 0}``.
* ``z = 0``: the event is ``{X <= 0}`` whatever the dependence, so the bounds
  are the p-box bounds of ``X`` at 0 (no dependence enters).
* ``z > 0``: ``X - z Y = X + V`` with ``V = -z Y``; ``z < 0``:
  ``X - z Y = X + V`` with ``V = |z| Y``. In both cases the event is
  ``{X + V <= 0}``.
* The Frechet inequalities ``P(A and B) >= P(A) + P(B) - 1`` and
  ``P(A or B) <= P(A) + P(B)`` applied to ``{X <= t, V <= -t}`` and its
  complement give, for p-box marginals, the lower bound
  ``sup_t max(0, F_lo(t) + G_lo(-t) - 1)`` and the upper bound
  ``inf_t min(1, F_up(t) + G_up(-t))``. The supremum and the infimum are taken
  exactly over the finitely many constant pieces of the step functions (the
  breakpoints, the midpoints between them and a point beyond each end), as in
  :func:`uncertis.uq.pbox.intervals.frechet_cdf_bounds` for a sum.
* **Exact comparisons.** Every cell end and the threshold ``z`` are floats,
  taken at their exact values: all comparisons ``x <= t`` and ``z y_j >= t``
  are decided in rational arithmetic (``fractions.Fraction``), never on a
  rounded product. Hence the bounds are valid and sharp at thresholds that lie
  within an ulp of a ratio of two cell ends (``z = 1.0 / 3.0`` against the
  ends 1 and 3 is below 1/3 and the event ``1 / 3 <= z`` is false). The cost
  is that the routine of :mod:`uncertis.uq.pbox.intervals` is not called; the
  tests compare the two (the new bounds are inside the float routine's and
  equal to them away from ties).

**Derived here** (EQ-MEAS-GUM-121): an explicit coupling that attains each
bound for two discrete marginals of equal-weight atoms. With ``N`` the least
common multiple of the two atom counts every atom is split into ``N / n``
sub-atoms of probability ``1 / N``, so a coupling is a permutation of the
sub-atoms (a copula that is a piecewise measure-preserving map of the
quantile levels). At a threshold ``t*`` chosen among the atoms the tail of
one variable beyond ``t*`` is paired, countermonotonically, with the block of
the other variable immediately below its threshold, and the remaining
sub-atoms are paired in order. The record of EQ-MEAS-GUM-121 proves, in exact
arithmetic, that the probability of ``{X + V <= 0}`` of that coupling is the
bound; the tests recount it from the constructed pairs with exact rational
comparisons, compare it with an independent optimum (a maximum bipartite
matching written in the test) and with the minimum and the maximum over all
permutations.

**Classical and not read:** the Frechet inequalities; that the pointwise
Frechet bounds of a sum are sharp for any marginals (Makarov, Ruschendorf) is
not asserted for continuous marginals here. What the tests establish is
sharpness for the equal-weight discrete laws they enumerate or construct, and
a gap of at most ``2 / n`` between the p-box bounds of a continuous law and
the bounds of its ``n``-atom discretisation (a Lipschitz argument given in
the record of EQ-MEAS-GUM-121).

**Conditions.** The divisor must satisfy ``Y >= y_min > 0`` (the first left
end is positive) and its left ends must be finite. The reduction itself holds
for any ``Y > 0``; a divisor whose p-box has a left end at or below zero is
refused because the box then admits ``Y = 0`` or ``Y < 0``, where ``X / Y``
is undefined or the event ``{X / Y <= z}`` is not ``{X - z Y <= 0}``, and to
match the refusal of :mod:`uncertis.uq.pbox.infinite`. The numerator may
have any sign and cell ends of either infinity; the divisor's right ends may
be ``+inf``. The thresholds must be finite. The bounds are valid only for the
marginals stated; they say nothing about a joint law with other marginals.
When the divisor's p-box reaches ``+inf`` the bounds jump at ``z = 0``: the
last divisor cell may lie arbitrarily far out, so the quotient bound for
``z`` just above 0 can exceed ``P(X <= 0)`` while the bound at ``z = 0`` is
exactly that of ``X``; the bounds are still nondecreasing in ``z``.

References:
    [EQ-MEAS-GUM-120], [EQ-MEAS-GUM-121], [EQ-MEAS-GUM-045],
    [EQ-MEAS-GUM-043], [EQ-MEAS-GUM-081], [EQ-MEAS-GUM-083].

"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.uq.pbox.intervals import CdfBounds, PBox

__all__ = [
    "SignedQuotientCoupling",
    "signed_quotient_cdf_bounds",
    "signed_quotient_extremal_coupling",
]

_MAX_SUBATOMS = 2_000_000

Dyadic = tuple[int, int] | float


@_equation("EQ-MEAS-GUM-120")
def _require_positive_divisor(y: PBox) -> None:
    """Require a divisor whose support stays above zero with finite left ends.

    Args:
        y: P-box of the divisor.

    Raises:
        ValueError: If the first left end is not positive (the support
            reaches or crosses zero) or a left end is infinite.

    References:
        [EQ-MEAS-GUM-120]. No mathematical equation is evaluated.

    """
    if not y.lower[0] > 0.0:
        raise ValueError(
            "the divisor's support reaches zero or below "
            f"(smallest left end {y.lower[0]}); X / Y is undefined at Y = 0 and "
            "the bounds are not defined"
        )
    if math.isinf(y.lower[-1]):
        raise ValueError("a divisor cell concentrated at +inf is not allowed")


@_equation("EQ-MEAS-GUM-120")
def _split(values: Sequence[float]) -> list[Dyadic]:
    """Return the exact dyadic form ``(m, e)`` of floats, ``value = m / 2**e``.

    Args:
        values: Floats, possibly infinite.

    Returns:
        ``(m, e)`` with integer ``m`` and ``e >= 0`` for a finite value and the
        float infinity itself otherwise; the order of the input is kept.

    References:
        [EQ-MEAS-GUM-120]. The exact representation is evaluated.

    """
    out: list[Dyadic] = []
    for v in values:
        if math.isinf(v):
            out.append(v)
        else:
            m, d = v.as_integer_ratio()
            out.append((m, d.bit_length() - 1))
    return out


@_equation("EQ-MEAS-GUM-120")
def _units(
    parts: Sequence[Dyadic], shift: int, factor: int = 1, extra: int = 0
) -> list[int | float]:
    """Return keys in units of ``2**-shift`` as exact integers.

    Args:
        parts: Dyadic values from :func:`_split`.
        shift: Exponent of the common denominator, at least ``e + extra`` for
            every finite entry.
        factor: Integer multiplier of the numerators.
        extra: Exponent already contained in ``factor`` (the denominator of
            the multiplier).

    Returns:
        ``factor * m * 2**(shift - e - extra)`` for a finite entry, the float
        infinity otherwise.

    References:
        [EQ-MEAS-GUM-120]. The keys are evaluated exactly.

    """
    return [
        p if isinstance(p, float) else (factor * p[0]) << (shift - p[1] - extra)
        for p in parts
    ]


@_equation("EQ-MEAS-GUM-045")
def _candidates(breaks: Sequence[int], unit: int) -> list[int]:
    """Return one exact point in every constant piece of step functions.

    Args:
        breaks: Finite integer breakpoints, all even.
        unit: Length of one real unit in the same scale (``2**shift``).

    Returns:
        The breakpoints, the midpoints between neighbours and a point one unit
        beyond each end; ``[0]`` when there is no breakpoint.

    References:
        [EQ-MEAS-GUM-045]. No mathematical equation is evaluated.

    """
    pts = sorted(set(breaks))
    if not pts:
        return [0]
    out = list(pts)
    out.extend((a + b) >> 1 for a, b in zip(pts, pts[1:], strict=False))
    out.append(pts[0] - unit)
    out.append(pts[-1] + unit)
    return out


@_equation("EQ-MEAS-GUM-120")
def _frechet_at_zero(
    x: tuple[list[Dyadic], list[Dyadic]],
    y: tuple[list[Dyadic], list[Dyadic]],
    z: float,
) -> tuple[float, float]:
    """Return the Frechet bounds of ``P(X + V <= 0)`` with exact comparisons.

    All keys are integers in units of ``2**-shift`` (``shift`` large enough to
    hold every end of ``X``, every product ``|z| y`` and one bit more, so that
    every key is even and midpoints are integers).

    Args:
        x: Dyadic forms of the left and right ends of ``X`` (independent of
            ``z``).
        y: Dyadic forms of the left and right ends of the divisor.
        z: Nonzero finite threshold; ``V = -z Y`` for ``z > 0`` and
            ``V = |z| Y`` for ``z < 0``.

    Returns:
        ``(lower, upper)`` of ``P(X / Y <= z)``.

    References:
        [EQ-MEAS-GUM-120]. The bounds are evaluated.

    """
    (xl_p, xu_p), (yl_p, yu_p) = x, y
    nx, ny = len(xl_p), len(yl_p)
    cn, cd = abs(z).as_integer_ratio()
    ce = cd.bit_length() - 1
    ex = max((p[1] for p in xl_p + xu_p if not isinstance(p, float)), default=0)
    ey = max((p[1] for p in yl_p + yu_p if not isinstance(p, float)), default=0)
    shift = max(ex, ce + ey) + 1
    xu = _units(xu_p, shift)
    xl = _units(xl_p, shift)
    zyl = _units(yl_p, shift, cn, ce)
    zyu = _units(yu_p, shift, cn, ce)
    pos = z > 0.0

    def finite(keys: Sequence[int | float], sign: int) -> list[int]:
        """Return the finite keys times a sign.

        Args:
            keys: Integer keys, possibly infinite floats.
            sign: ``1`` or ``-1``.

        Returns:
            The finite entries multiplied by the sign.

        References:
            [EQ-MEAS-GUM-120]. No mathematical equation is evaluated.

        """
        return [sign * int(v) for v in keys if not isinstance(v, float)]

    # Breakpoints in t: the ends of X, and the t at which P(V <= -t) changes
    # (V = -z Y for z > 0, V = |z| Y for z < 0).
    lower_breaks = finite(xu, 1) + (finite(zyl, 1) if pos else finite(zyu, -1))
    upper_breaks = finite(xl, 1) + (finite(zyu, 1) if pos else finite(zyl, -1))
    unit = 1 << shift
    total = nx * ny
    best_lower = 0
    for t in _candidates(lower_breaks, unit):
        fx = bisect_right(xu, t)
        g = ny - bisect_left(zyl, t) if pos else bisect_right(zyu, -t)
        best_lower = max(best_lower, fx * ny + g * nx - total)
    best_upper = total
    for t in _candidates(upper_breaks, unit):
        fx = bisect_right(xl, t)
        g = ny - bisect_left(zyu, t) if pos else bisect_right(zyl, -t)
        best_upper = min(best_upper, fx * ny + g * nx)
    return float(Fraction(best_lower, total)), float(Fraction(best_upper, total))


@_equation("EQ-MEAS-GUM-045")
@_equation("EQ-MEAS-GUM-120")
@_scientific_method(
    "uncertis.signed_quotient_cdf_bounds", operation="uq.pbox.quotient_cdf_bounds"
)
def signed_quotient_cdf_bounds(x: PBox, y: PBox, points: Sequence[float]) -> CdfBounds:
    """Bound ``P(X / Y <= z)`` for a numerator of any sign, under any dependence.

    ``Y > 0`` gives ``{X / Y <= z} = {X - z Y <= 0}``. For ``z = 0`` this is
    ``{X <= 0}``; otherwise it is ``{X + V <= 0}`` with ``V = -z Y`` (``z >
    0``) or ``V = |z| Y`` (``z < 0``), and the Frechet bounds of a sum are
    taken at the threshold 0 for the p-boxes of ``X`` and ``V``, with every
    comparison decided exactly on the float values of the cell ends and of
    ``z``.

    Args:
        x: P-box of ``X``; any sign, ends possibly infinite.
        y: P-box of ``Y``; first left end positive, right ends possibly
            ``+inf``.
        points: Finite thresholds ``z``.

    Returns:
        The bounds of ``P(X / Y <= z)`` at each threshold; both are
        nondecreasing in ``z``.

    Raises:
        ValueError: If the divisor's support reaches zero, a divisor cell is
            concentrated at ``+inf`` or a threshold is not finite.

    Equation:
        [EQ-MEAS-GUM-120].

    References:
        [EQ-MEAS-GUM-120]; [EQ-MEAS-GUM-045] (Frechet bounds of a sum, the
        same pieces); derived here.

    """
    _require_positive_divisor(y)
    pts = tuple(float(z) for z in points)
    if not all(math.isfinite(z) for z in pts):
        raise ValueError("thresholds must be finite")
    lower: list[float] = []
    upper: list[float] = []
    xp = (_split(x.lower), _split(x.upper))
    yp = (_split(y.lower), _split(y.upper))
    for z in pts:
        if z == 0.0:
            lo, up = x.cdf_bounds(0.0)
        else:
            lo, up = _frechet_at_zero(xp, yp, z)
        lower.append(lo)
        upper.append(up)
    return CdfBounds(pts, tuple(lower), tuple(upper))


@dataclass(frozen=True, slots=True)
class SignedQuotientCoupling:
    """A coupling of two discrete laws built to attain a Frechet bound.

    Attributes:
        z: Threshold of the event ``{X / Y <= z}``.
        bound: ``"lower"`` or ``"upper"``.
        threshold: The point ``t*`` of the construction, a value of ``X`` or
            the negative of a value of ``V = -z Y`` or ``|z| Y``, as a float
            (``t*`` itself is rational; the float is its nearest value).
        pairs: The ``N`` equally likely pairs ``(x, y)``.
        probability: Fraction of the pairs with ``x <= z y`` decided exactly.

    References:
        [EQ-MEAS-GUM-121]. No mathematical equation is evaluated.

    """

    z: float
    bound: str
    threshold: float
    pairs: tuple[tuple[float, float], ...]
    probability: float


@_equation("EQ-MEAS-GUM-121")
def _atoms(values: Sequence[float], name: str) -> list[float]:
    """Return sorted finite atoms.

    Args:
        values: Equal-weight atoms.
        name: Name for the message.

    Returns:
        The sorted list.

    Raises:
        ValueError: If empty or not finite.

    References:
        [EQ-MEAS-GUM-121]. No mathematical equation is evaluated.

    """
    out = sorted(float(v) for v in values)
    if not out or not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} needs at least one finite atom")
    return out


@_equation("EQ-MEAS-GUM-121")
@_scientific_method(
    "uncertis.signed_quotient_extremal_coupling",
    operation="uq.pbox.quotient_bound_coupling",
)
def signed_quotient_extremal_coupling(
    x_atoms: Sequence[float],
    y_atoms: Sequence[float],
    z: float,
    *,
    bound: str,
) -> SignedQuotientCoupling:
    """Construct a coupling attaining a Frechet bound of ``P(X / Y <= z)``.

    ``X`` and ``Y`` are discrete with equal-weight atoms (``n`` and ``m`` of
    them, ``Y > 0``). With ``V = -z Y`` (``z > 0``) or ``|z| Y`` (``z < 0``)
    and ``N = lcm(n, m)`` sub-atoms ordered by exact value, let ``cx`` count
    the sub-atoms of ``X`` that are at most ``t`` and ``cv`` those of ``V`` at
    most ``-t`` (lower bound) or below ``-t`` (upper bound). All comparisons
    are exact on the float values.

    * Lower bound: ``t*`` maximises ``cx + cv - N``, which is at least 0
      (at ``t = max x`` it equals ``cv``); the bound is that value over
      ``N``. The ``N - cx`` largest sub-atoms of ``X`` are paired
      countermonotonically with the ``N - cx`` sub-atoms of ``V`` just below
      ``-t*``, the ``N - cv`` largest of ``V`` with the ``N - cv`` of ``X``
      just below ``t*``, and the lowest ``cx + cv - N`` of each in order.
    * Upper bound: ``t*`` minimises ``cx + cv``, which is at most ``N`` (at
      ``t = -min v`` it equals ``cx``); the bound is that value over ``N``.
      The ``cx`` lowest sub-atoms of ``X`` are paired countermonotonically
      with the ``cx`` of ``V`` just above the lowest ``cv``, the ``cv``
      lowest of ``V`` with the ``cv`` of ``X`` just above the lowest ``cx``,
      and the rest in order.

    The record of EQ-MEAS-GUM-121 proves that the probability of the
    constructed coupling is the bound. The returned probability is counted
    from the constructed pairs (exactly), not taken from the bound.

    Args:
        x_atoms: Equal-weight atoms of ``X`` (any sign).
        y_atoms: Equal-weight atoms of ``Y``, all positive.
        z: Nonzero finite threshold.
        bound: ``"lower"`` or ``"upper"``.

    Returns:
        The coupling and its probability of ``{X / Y <= z}``.

    Raises:
        ValueError: If an atom is not finite, ``y`` is not positive, ``z`` is
            zero or not finite, ``bound`` is unknown or ``N`` is too large.

    Equation:
        [EQ-MEAS-GUM-121].

    References:
        [EQ-MEAS-GUM-121]; derived here.

    """
    if bound not in ("lower", "upper"):
        raise ValueError("bound must be 'lower' or 'upper'")
    if not math.isfinite(z) or z == 0.0:
        raise ValueError("z must be finite and nonzero (z = 0 is exact: {X <= 0})")
    xs = _atoms(x_atoms, "x_atoms")
    ys = _atoms(y_atoms, "y_atoms")
    if ys[0] <= 0.0:
        raise ValueError("the divisor atoms must be positive")
    n, m = len(xs), len(ys)
    big = n * m // math.gcd(n, m)
    if big > _MAX_SUBATOMS:
        raise ValueError(f"{big} sub-atoms exceed {_MAX_SUBATOMS}")
    sx, sv = big // n, big // m
    c = Fraction(abs(z))
    xq = [Fraction(v) for v in xs]
    vy = sorted(((-c * Fraction(v) if z > 0.0 else c * Fraction(v)), v) for v in ys)
    ws = [p[0] for p in vy]
    candidates = sorted(set(xq) | {-w for w in ws})
    best_t = candidates[0]
    best: int | None = None
    for t in candidates:
        cx = bisect_right(xq, t) * sx
        cv = (bisect_right(ws, -t) if bound == "lower" else bisect_left(ws, -t)) * sv
        score = cx + cv - big if bound == "lower" else -(cx + cv)
        if best is None or score > best:
            best, best_t = score, t
    cx = bisect_right(xq, best_t) * sx
    perm = list(range(big))
    if bound == "lower":
        cv = bisect_right(ws, -best_t) * sv
        for i in range(big - cx):
            perm[cx + i] = cv - 1 - i
        for j in range(big - cv):
            perm[cx - 1 - j] = cv + j
    else:
        cv = bisect_left(ws, -best_t) * sv
        for i in range(cx):
            perm[i] = cv + cx - 1 - i
        for j in range(cv):
            perm[cx + j] = cv - 1 - j
    pairs = tuple((xs[k // sx], vy[perm[k] // sv][1]) for k in range(big))
    fz = Fraction(z)
    hit = sum(1 for a, b in pairs if Fraction(a) <= fz * Fraction(b))
    return SignedQuotientCoupling(z, bound, float(best_t), pairs, hit / big)
