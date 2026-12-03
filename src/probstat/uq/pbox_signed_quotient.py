"""Dependence-free bounds of a quotient whose numerator changes sign.

:mod:`probstat.uq.pbox_operations` and :mod:`probstat.uq.pbox_infinite` bound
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
  ``{X + V <= 0}`` and the p-box of ``V`` follows from that of ``Y`` by a
  positive scaling (and a negation), the scaled ends being rounded outward
  when the product is not exact, so the bounds stay valid in floating point.
* The distribution function of the sum of two variables with given marginals
  is bounded by the Frechet inequalities ``P(A and B) >= P(A) + P(B) - 1`` and
  ``P(A or B) <= P(A) + P(B)`` applied to ``{X <= t, V <= -t}`` and its
  complement. That routine already exists and is reused unchanged:
  :func:`probstat.uq.interval_pbox.frechet_cdf_bounds` with
  ``operation="sum"``, evaluated at the threshold 0.

**Derived here** (EQ-MEAS-GUM-121): an explicit coupling that attains each
bound for two discrete marginals of equal-weight atoms. With ``N`` the least
common multiple of the two atom counts every atom is split into ``N / n``
sub-atoms of probability ``1 / N``, so a coupling is a permutation of the
sub-atoms (a copula that is a piecewise measure-preserving map of the
quantile levels). At a threshold ``t*`` chosen among the atoms the tail of
one variable beyond ``t*`` is paired, countermonotonically, with the block of
the other variable immediately below its threshold, and the remaining
sub-atoms are paired in order; the probability of ``{X + V <= 0}`` of that
coupling is meant to be the Frechet bound (lower bound: ``P(X <= t*) +
P(V <= -t*) - 1``; upper bound: ``P(X <= t*) + P(V < -t*)``), which is a
claim that the tests check and that is not proved here for every pair of
laws. The tests construct these couplings and compare their probability with
the bound, and also compare both bounds with the minimum and the maximum over
all permutations for equal atom counts (a brute-force independent route).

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
match the refusal of :mod:`probstat.uq.pbox_infinite`. The numerator may
have any sign and cell ends of either infinity; the divisor's right ends may
be ``+inf``. The thresholds must be finite. The bounds are valid only for the
marginals stated; they say nothing about a joint law with other marginals.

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

from .interval_pbox import CdfBounds, PBox, frechet_cdf_bounds, pbox_negate

__all__ = [
    "SignedQuotientCoupling",
    "signed_quotient_cdf_bounds",
    "signed_quotient_extremal_coupling",
]

_MAX_SUBATOMS = 2_000_000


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


def _scale(c: float, v: float, *, up: bool) -> float:
    """Return ``c * v`` for ``c > 0`` and ``v > 0``, rounded outward if inexact.

    Args:
        c: Positive scale.
        v: Positive finite or ``+inf`` value.
        up: Round up (for a right end) instead of down (for a left end).

    Returns:
        The float product when it is exact, otherwise its neighbour in the
        requested direction; ``+inf`` for an infinite ``v``.

    References:
        [EQ-MEAS-GUM-120]. The product is evaluated.

    """
    if math.isinf(v):
        return v
    q = c * v
    if math.isinf(q):
        return q if up else math.nextafter(q, 0.0)
    if Fraction(q) == Fraction(c) * Fraction(v):
        return q
    return math.nextafter(q, math.inf if up else 0.0)


def _scaled_term(y: PBox, z: float) -> PBox:
    """Return the p-box of ``V`` with ``X - z Y = X + V``.

    Args:
        y: P-box of the positive divisor.
        z: Nonzero threshold.

    Returns:
        The p-box of ``-z Y`` for ``z > 0`` and of ``|z| Y`` for ``z < 0``.

    References:
        [EQ-MEAS-GUM-120]. The scaling is evaluated.

    """
    c = abs(z)
    scaled = PBox(
        tuple(_scale(c, v, up=False) for v in y.lower),
        tuple(_scale(c, v, up=True) for v in y.upper),
    )
    return pbox_negate(scaled) if z > 0.0 else scaled


def signed_quotient_cdf_bounds(x: PBox, y: PBox, points: Sequence[float]) -> CdfBounds:
    """Bound ``P(X / Y <= z)`` for a numerator of any sign, under any dependence.

    ``Y > 0`` gives ``{X / Y <= z} = {X - z Y <= 0}``. For ``z = 0`` this is
    ``{X <= 0}``; otherwise it is ``{X + V <= 0}`` with ``V = -z Y`` (``z >
    0``) or ``V = |z| Y`` (``z < 0``), and the Frechet bounds of a sum
    (:func:`probstat.uq.frechet_cdf_bounds`, ``operation="sum"``) are taken at
    the threshold 0 for the p-boxes of ``X`` and ``V``.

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
            concentrated at ``+inf``, a threshold is not finite or the
            product of the cell counts is too large for the Frechet routine.

    Equation:
        [EQ-MEAS-GUM-120].

    References:
        [EQ-MEAS-GUM-120]; [EQ-MEAS-GUM-045] (Frechet bounds of a sum, reused);
        derived here.

    """
    _require_positive_divisor(y)
    pts = tuple(float(z) for z in points)
    if not all(math.isfinite(z) for z in pts):
        raise ValueError("thresholds must be finite")
    lower: list[float] = []
    upper: list[float] = []
    for z in pts:
        if z == 0.0:
            lo, up = x.cdf_bounds(0.0)
        else:
            b = frechet_cdf_bounds(x, _scaled_term(y, z), [0.0], operation="sum")
            lo, up = b.lower[0], b.upper[0]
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
            the negative of a value of ``V = -z Y`` or ``|z| Y``.
        pairs: The ``N`` equally likely pairs ``(x, y)``.
        probability: Fraction of the pairs with ``x / y <= z``.

    References:
        [EQ-MEAS-GUM-121]. No mathematical equation is evaluated.

    """

    z: float
    bound: str
    threshold: float
    pairs: tuple[tuple[float, float], ...]
    probability: float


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
    and ``N = lcm(n, m)`` sub-atoms ordered by value, let ``cx`` count the
    sub-atoms of ``X`` that are at most ``t`` and ``cv`` those of ``V`` at
    most ``-t`` (lower bound) or below ``-t`` (upper bound).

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

    Whether the pairs outside the lower (upper) bound's event really have a
    sum above (at most) 0 is a property of the optimal ``t*`` that this
    function does not assume: the returned probability is counted from the
    constructed pairs, and the tests compare it with the bound.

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
    c = abs(z)
    vy = sorted((-c * v if z > 0.0 else c * v, v) for v in ys)
    ws = [p[0] for p in vy]
    candidates = sorted(set(xs) | {-w for w in ws})
    best_t = candidates[0]
    best = None
    for t in candidates:
        cx = bisect_right(xs, t) * sx
        cv = (bisect_right(ws, -t) if bound == "lower" else bisect_left(ws, -t)) * sv
        score = cx + cv - big if bound == "lower" else -(cx + cv)
        if best is None or score > best:
            best, best_t = score, t
    cx = bisect_right(xs, best_t) * sx
    if bound == "lower":
        cv = bisect_right(ws, -best_t) * sv
        perm = list(range(big))
        for i in range(big - cx):
            perm[cx + i] = cv - 1 - i
        for j in range(big - cv):
            perm[cx - 1 - j] = cv + j
    else:
        cv = bisect_left(ws, -best_t) * sv
        perm = list(range(big))
        for i in range(cx):
            perm[i] = cv + cx - 1 - i
        for j in range(cv):
            perm[cx + j] = cv - 1 - j
    pairs = tuple((xs[k // sx], vy[perm[k] // sv][1]) for k in range(big))
    hit = sum(1 for a, b in pairs if a / b <= z)
    return SignedQuotientCoupling(z, bound, best_t, pairs, hit / big)
