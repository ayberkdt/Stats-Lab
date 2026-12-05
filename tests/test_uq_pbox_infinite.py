"""Tests for p-boxes with infinite cell ends.

The roadmap stores no fixture for these operations, so no identifier starts
with ``FX-``. The oracles are:

* the finite-end results of :mod:`uncertis.uq.pbox.operations` (the new
  functions must equal them cell by cell and bound by bound at relative 1e-12
  when every end is finite);
* brute-force enumeration written in this file (all cell pairs, the extreme
  corners over all four corners, and for the dependence-free bounds a double
  loop over every pair of cell ends that does not negate the p-boxes);
* closed forms recomputed here (the exact laws of the minimum and the maximum
  of two exponential variables, of the ratio of an exponential variable and a
  uniform one, and the identity bounds of a map that ignores one input);
* seeded draws of laws that lie inside the input boxes (normal and
  exponential families, independent and dependent couplings) compared within
  four binomial standard errors. A simulation is never an expected value.

References:
    [EQ-MEAS-GUM-080], [EQ-MEAS-GUM-081], [EQ-MEAS-GUM-082],
    [EQ-MEAS-GUM-083], [EQ-MEAS-GUM-050], [EQ-MEAS-GUM-051],
    [EQ-MEAS-GUM-052], [EQ-MEAS-GUM-053], [EQ-MEAS-GUM-044].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from bisect import bisect_right
from collections.abc import Callable

from uncertis.stats.distributions import Exponential, Normal, Uniform
from uncertis.uq import (
    PBox,
    dependency_bounds,
    dependency_free_cdf_bounds,
    dependency_free_pbox,
    minmax_cdf_bounds,
    pbox_envelope,
    pbox_extremum,
    pbox_from_interval,
    pbox_from_law,
    pbox_maximum,
    pbox_minimum,
    pbox_monotone,
    pbox_monotone_infinite,
    pbox_monotone_unary,
    pbox_negate,
    pbox_quotient,
    pbox_quotient_infinite,
    quotient_dependency_bounds,
    quotient_dependency_free_bounds,
)

Func2 = Callable[[float, float], float]
REL = 1e-12


def _sum(a: float, b: float) -> float:
    """Return ``a + b``.

    Args:
        a: First argument.
        b: Second argument.

    Returns:
        The sum.

    References:
        [EQ-MEAS-GUM-080]. The sum is evaluated.

    """
    return a + b


def _product(a: float, b: float) -> float:
    """Return ``a b``.

    Args:
        a: First argument.
        b: Second argument.

    Returns:
        The product.

    References:
        [EQ-MEAS-GUM-080]. The product is evaluated.

    """
    return a * b


def _decay(a: float, b: float) -> float:
    """Return ``a exp(-b)``, increasing in ``a >= 0`` and decreasing in ``b``.

    Args:
        a: Nonnegative first argument.
        b: Second argument.

    Returns:
        The value.

    References:
        [EQ-MEAS-GUM-080]. The function is evaluated.

    """
    return a * math.exp(-b)


def _squash(a: float, b: float) -> float:
    """Return ``tanh(a) + exp(-b)``, increasing in ``a`` and decreasing in ``b``.

    The limits at ``+-inf`` exist in both arguments, so every corner of every
    cell is defined.

    Args:
        a: First argument.
        b: Second argument.

    Returns:
        The value.

    References:
        [EQ-MEAS-GUM-080]. The function is evaluated.

    """
    return math.tanh(a) + math.exp(-b)


def _close(a: float, b: float, rel: float = REL) -> bool:
    """Return whether two floats agree at a relative tolerance.

    Args:
        a: First value, possibly infinite.
        b: Second value, possibly infinite.
        rel: Relative tolerance (absolute for values below one).

    Returns:
        ``True`` if equal, both the same infinity, or within tolerance.

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    if a == b:
        return True
    if math.isinf(a) or math.isinf(b):
        return False
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


class _Shifted:
    """A law shifted by a constant, with the ``quantile`` of its base.

    References:
        [EQ-MEAS-GUM-081]. No mathematical equation is evaluated.

    """

    def __init__(self, base: Exponential | Normal, shift: float) -> None:
        """Store the base law and the shift.

        Args:
            base: The base law.
            shift: The added constant.

        References:
            [EQ-MEAS-GUM-081]. No mathematical equation is evaluated.

        """
        self.base = base
        self.shift = shift

    def quantile(self, p: float) -> float:
        """Return the quantile of the shifted law.

        Args:
            p: Probability.

        Returns:
            ``shift + base.quantile(p)``.

        References:
            [EQ-MEAS-GUM-081]. The quantile is evaluated.

        """
        return self.shift + self.base.quantile(p)


def _assert_pboxes_equal(
    case: unittest.TestCase, a: PBox, b: PBox, label: object
) -> None:
    """Assert two p-boxes equal cell by cell at relative 1e-12.

    Args:
        case: The test case.
        a: First p-box.
        b: Second p-box.
        label: Message label.

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    case.assertEqual(a.n, b.n, label)
    for u, v in zip(a.lower + a.upper, b.lower + b.upper, strict=True):
        case.assertTrue(_close(u, v), (label, u, v))


def _finite_pairs() -> list[tuple[str, PBox, PBox]]:
    """Return finite p-boxes used for the equality tests.

    Returns:
        Labelled pairs of p-boxes with finite ends and a positive second.

    References:
        [EQ-MEAS-GUM-050]. No mathematical equation is evaluated.

    """
    ux = pbox_envelope([Uniform(1.0, 2.0), Uniform(1.2, 2.3)], 9)
    uy = pbox_envelope([Uniform(0.5, 1.5), Uniform(0.7, 1.9)], 7)
    return [
        ("uniform", ux, uy),
        ("point", pbox_from_interval(0.5, 2.0, 5), pbox_from_interval(1.0, 3.0, 4)),
        (
            "narrow",
            pbox_from_law(Uniform(0.0, 1.0), 6),
            pbox_from_law(Uniform(1.0, 2.0), 8),
        ),
    ]


class FiniteEndsAgreeWithTheExistingOperations(unittest.TestCase):
    """With every end finite the new code equals pbox_operations at 1e-12."""

    def test_independent_monotone_maps_equal_the_existing_ones(self) -> None:
        """Sum, product, decay and quotient maps equal ``pbox_monotone``."""
        cases: list[tuple[Func2, tuple[int, int]]] = [
            (_sum, (1, 1)),
            (_product, (1, 1)),
            (_decay, (1, -1)),
            (lambda a, b: a / b, (1, -1)),
            (lambda a, b: a - b, (1, -1)),
            (lambda a, b: -a - 2 * b, (-1, -1)),
        ]
        for label, bx, by in _finite_pairs():
            for k, (fn, dirs) in enumerate(cases):
                for cells in (None, 7):
                    ref = pbox_monotone(bx, by, fn, directions=dirs, cells=cells)
                    got = pbox_monotone_infinite(
                        bx, by, fn, directions=dirs, cells=cells
                    )
                    _assert_pboxes_equal(self, got, ref, (label, k, cells))

    def test_quotient_minimum_maximum_equal_the_existing_ones(self) -> None:
        """Quotient, minimum and maximum equal the finite-end functions."""
        for label, bx, by in _finite_pairs():
            _assert_pboxes_equal(
                self,
                pbox_quotient_infinite(bx, by),
                pbox_quotient(bx, by),
                (label, "quotient"),
            )
            _assert_pboxes_equal(
                self,
                pbox_extremum(bx, by, operation="min", cells=11),
                pbox_minimum(bx, by, cells=11),
                (label, "min"),
            )
            _assert_pboxes_equal(
                self,
                pbox_extremum(bx, by, operation="max"),
                pbox_maximum(bx, by),
                (label, "max"),
            )

    def test_unary_map_equals_the_pairing_with_a_point(self) -> None:
        """A one-argument map equals the two-argument map with a point mass."""
        point = pbox_from_interval(0.0, 0.0, 1)
        for label, bx, _ in _finite_pairs():
            for fn, d in (
                (math.exp, 1),
                (lambda a: -3.0 * a + 1.0, -1),
                (lambda a: math.exp(-a), -1),
            ):
                ref = pbox_monotone(
                    bx, point, lambda a, b, f=fn: f(a) + b, directions=(d, 1)
                )
                got = pbox_monotone_unary(bx, fn, direction=d)
                _assert_pboxes_equal(self, got, ref, (label, d))
            _assert_pboxes_equal(
                self,
                pbox_monotone_unary(bx, lambda a: -a, direction=-1),
                pbox_negate(bx),
                label,
            )

    def test_dependence_free_bounds_equal_the_existing_ones(self) -> None:
        """Bounds equal ``dependency_bounds`` for every dependence label."""
        cases: list[tuple[Func2, tuple[int, int]]] = [
            (_sum, (1, 1)),
            (_product, (1, 1)),
            (_decay, (1, -1)),
            (min, (1, 1)),
            (lambda a, b: a - b, (1, -1)),
        ]
        for label, bx, by in _finite_pairs():
            pts = [0.05 * k for k in range(-5, 120)]
            for k, (fn, dirs) in enumerate(cases):
                for dep in ("any", "pqd", "nqd"):
                    ref = dependency_bounds(
                        bx, by, pts, fn, directions=dirs, dependence=dep
                    )
                    got = dependency_free_cdf_bounds(
                        bx, by, pts, fn, directions=dirs, dependence=dep
                    )
                    for u, v in zip(
                        ref.lower + ref.upper, got.lower + got.upper, strict=True
                    ):
                        self.assertTrue(_close(u, v), (label, k, dep))
            for dep in ("any", "pqd", "nqd"):
                ref = quotient_dependency_bounds(bx, by, pts, dependence=dep)
                got = quotient_dependency_free_bounds(bx, by, pts, dependence=dep)
                for u, v in zip(
                    ref.lower + ref.upper, got.lower + got.upper, strict=True
                ):
                    self.assertTrue(_close(u, v), (label, "quotient", dep))


def _corners(fn: Func2, a: float, b: float, c: float, d: float) -> tuple[float, float]:
    """Return the extremes of ``fn`` over the corners of ``[a, b] x [c, d]``.

    All four corners are used whatever the directions are; a corner at which
    the function is undefined (NaN) is skipped, which is correct for a
    monotone function because the extremes sit at the other corners.

    Args:
        fn: The function.
        a: Left end of the first cell.
        b: Right end of the first cell.
        c: Left end of the second cell.
        d: Right end of the second cell.

    Returns:
        ``(smallest, largest)`` value.

    References:
        [EQ-MEAS-GUM-080]. The function is evaluated.

    """
    values = [fn(u, v) for u in (a, b) for v in (c, d)]
    values = [v for v in values if not math.isnan(v)]
    return min(values), max(values)


def _brute_pbox(bx: PBox, by: PBox, fn: Func2) -> PBox:
    """Return the independent p-box by enumerating every cell pair.

    Args:
        bx: First p-box.
        by: Second p-box.
        fn: A function monotone in each argument.

    Returns:
        The sorted extremes over the four corners of every pair.

    References:
        [EQ-MEAS-GUM-080]. The function is evaluated.

    """
    lo: list[float] = []
    hi: list[float] = []
    for (a, b), (c, d) in itertools.product(
        zip(bx.lower, bx.upper, strict=True), zip(by.lower, by.upper, strict=True)
    ):
        low, high = _corners(fn, a, b, c, d)
        lo.append(low)
        hi.append(high)
    return PBox(tuple(sorted(lo)), tuple(sorted(hi)))


def _exp_box(rate: float, n: int) -> PBox:
    """Return the p-box of an exponential law (last cell unbounded).

    Args:
        rate: Rate.
        n: Number of cells.

    Returns:
        The p-box.

    References:
        [EQ-MEAS-GUM-043]. The quantile function is evaluated.

    """
    return pbox_from_law(Exponential(rate), n)


class InfiniteEndsByEnumeration(unittest.TestCase):
    """Cells with infinite ends against enumeration of every cell pair."""

    def setUp(self) -> None:
        """Build boxes with unbounded cells.

        References:
            [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

        """
        self.normal = pbox_envelope([Normal(-0.5, 0.8), Normal(0.4, 1.3)], 7)
        self.positive = pbox_envelope([Exponential(0.5), Exponential(1.5)], 6)
        self.divisor = pbox_negate(self.positive)
        self.divisor = pbox_envelope(
            [_Shifted(Exponential(1.0), 1.0), _Shifted(Exponential(2.0), 1.5)], 5
        )

    def test_boxes_have_infinite_ends(self) -> None:
        """The test boxes do contain infinite ends (otherwise they test nothing)."""
        self.assertEqual(self.normal.lower[0], -math.inf)
        self.assertEqual(self.normal.upper[-1], math.inf)
        self.assertEqual(self.positive.upper[-1], math.inf)
        self.assertEqual(self.divisor.upper[-1], math.inf)

    def test_maps_equal_the_enumeration(self) -> None:
        """Four maps with infinite ends equal the enumerated corner extremes."""
        cases: list[tuple[str, PBox, PBox, Func2, tuple[int, int]]] = [
            ("squash", self.normal, self.positive, _squash, (1, -1)),
            ("sum", self.normal, self.positive, _sum, (1, 1)),
            ("product", self.positive, self.positive, _product, (1, 1)),
            ("decay", self.positive, self.normal, _decay, (1, -1)),
        ]
        for label, bx, by, fn, dirs in cases:
            got = pbox_monotone_infinite(bx, by, fn, directions=dirs)
            _assert_pboxes_equal(self, got, _brute_pbox(bx, by, fn), label)
            if label in ("sum", "product"):
                self.assertTrue(math.isinf(got.upper[-1]), label)
            if label == "sum":
                self.assertTrue(math.isinf(got.lower[0]), label)

    def test_quotient_equals_the_enumeration_for_both_divisor_signs(self) -> None:
        """Numerator of any sign over a positive or a negative divisor."""
        for numerator in (self.normal, self.positive, pbox_negate(self.positive)):
            for sign, divisor in ((1, self.divisor), (-1, pbox_negate(self.divisor))):
                got = pbox_quotient_infinite(numerator, divisor)
                ref = _brute_pbox(numerator, divisor, lambda a, b: a / b)
                _assert_pboxes_equal(self, got, ref, (numerator.n, sign))
        got = pbox_quotient_infinite(self.normal, self.divisor)
        self.assertEqual(got.lower[0], -math.inf)
        self.assertEqual(got.upper[-1], math.inf)

    def test_counts_of_the_distribution_function_by_enumeration(self) -> None:
        """The bounds are the pair counts ``#{hi <= s}`` and ``#{lo <= s}``."""
        got = pbox_quotient_infinite(self.normal, self.divisor)
        pairs = [
            _corners(lambda a, b: a / b, a, b, c, d)
            for (a, b), (c, d) in itertools.product(
                zip(self.normal.lower, self.normal.upper, strict=True),
                zip(self.divisor.lower, self.divisor.upper, strict=True),
            )
        ]
        for s in [-30.0, -3.0, -1.0, -0.2, 0.0, 0.3, 1.0, 5.0, 40.0]:
            low = sum(1 for _, h in pairs if h <= s) / len(pairs)
            up = sum(1 for lo, _ in pairs if lo <= s) / len(pairs)
            self.assertEqual(got.cdf_bounds(s), (low, up))

    def test_extremum_of_infinite_boxes(self) -> None:
        """Minimum and maximum equal the existing functions and the pairing."""
        for op, ref in (("min", pbox_minimum), ("max", pbox_maximum)):
            got = pbox_extremum(self.normal, self.positive, operation=op)
            _assert_pboxes_equal(self, got, ref(self.normal, self.positive), op)
            fn = min if op == "min" else max
            _assert_pboxes_equal(
                self, got, _brute_pbox(self.normal, self.positive, fn), op
            )

    def test_unary_map_with_infinite_ends(self) -> None:
        """A map of one argument sends an infinite end to the limit."""
        got = pbox_monotone_unary(self.normal, math.tanh)
        self.assertEqual((got.lower[0], got.upper[-1]), (-1.0, 1.0))
        for a, b, lo, hi in zip(
            self.normal.lower, self.normal.upper, got.lower, got.upper, strict=True
        ):
            self.assertEqual((lo, hi), (math.tanh(a), math.tanh(b)))
        down = pbox_monotone_unary(self.positive, lambda t: math.exp(-t), direction=-1)
        self.assertEqual(down.upper[-1], 1.0)
        self.assertEqual(down.lower[0], 0.0)


def _frechet_lower(p: float, q: float, aligned: bool) -> float:
    """Return the lower bound of a joint probability from its marginals.

    Args:
        p: Lower bound of the first marginal probability.
        q: Lower bound of the second.
        aligned: Whether the product (quadrant dependence) bound applies.

    Returns:
        ``p q`` or ``max(0, p + q - 1)``.

    References:
        [EQ-MEAS-GUM-083], [EQ-MEAS-GUM-053]. The bound is evaluated.

    """
    return p * q if aligned else max(0.0, p + q - 1.0)


def brute_dependence_free(
    bx: PBox,
    by: PBox,
    s: float,
    fn: Func2,
    dirs: tuple[int, int],
    dependence: str,
) -> tuple[float, float]:
    """Return the dependence-free bounds at ``s`` by a double loop over ends.

    No p-box is negated: for a nondecreasing argument the event is
    ``{X <= t}`` at a right end ``t`` with probability at least
    ``#{upper <= t} / n``, and for a nonincreasing one it is ``{X >= t}`` at
    a left end with probability at least ``#{lower >= t} / n``; the upper
    bound uses the opposite events.

    Args:
        bx: P-box of the first input.
        by: P-box of the second input.
        s: Threshold.
        fn: The function.
        dirs: Directions of ``fn``.
        dependence: ``"any"``, ``"pqd"`` or ``"nqd"``.

    Returns:
        The lower and upper bound of ``P(fn(X, Y) <= s)``.

    References:
        [EQ-MEAS-GUM-083]. The bounds are evaluated.

    """
    aligned = (dependence == "pqd" and dirs[0] * dirs[1] > 0) or (
        dependence == "nqd" and dirs[0] * dirs[1] < 0
    )

    def side(box: PBox, d: int, event_below: bool) -> list[tuple[float, float]]:
        """Return the (end, probability bound) pairs of one input.

        Args:
            box: The p-box.
            d: Direction of the function in this input.
            event_below: Whether the event is the one that makes ``g`` small.

        Returns:
            Pairs of an end and the lower bound of the event's probability.

        References:
            [EQ-MEAS-GUM-083]. The counts are evaluated.

        """
        n = box.n
        use_upper = (d > 0) == event_below
        if use_upper:
            return [(t, sum(1 for u in box.upper if u <= t) / n) for t in box.upper]
        return [(t, sum(1 for u in box.lower if u >= t) / n) for t in box.lower]

    best_low = 0.0
    for t, p in side(bx, dirs[0], True):
        for u, q in side(by, dirs[1], True):
            if fn(t, u) <= s:
                best_low = max(best_low, _frechet_lower(p, q, aligned))
    best_up = 0.0
    for t, p in side(bx, dirs[0], False):
        for u, q in side(by, dirs[1], False):
            if fn(t, u) > s:
                best_up = max(best_up, _frechet_lower(p, q, aligned))
    return best_low, 1.0 - best_up


class DependenceFreeBoundsByEnumeration(unittest.TestCase):
    """Williamson-Downs style bounds with infinite ends against a double loop."""

    def setUp(self) -> None:
        """Build boxes with unbounded cells.

        References:
            [EQ-MEAS-GUM-083]. No mathematical equation is evaluated.

        """
        self.normal = pbox_envelope([Normal(-0.5, 0.8), Normal(0.4, 1.3)], 6)
        self.positive = pbox_envelope([Exponential(0.5), Exponential(1.5)], 5)
        self.divisor = pbox_envelope(
            [_Shifted(Exponential(1.0), 1.0), _Shifted(Exponential(2.0), 1.5)], 5
        )

    def test_bounds_equal_the_double_loop(self) -> None:
        """Five maps and three dependence labels equal the double loop."""
        cases: list[tuple[str, PBox, PBox, Func2, tuple[int, int]]] = [
            ("squash", self.normal, self.positive, _squash, (1, -1)),
            ("sum", self.normal, self.positive, _sum, (1, 1)),
            ("product", self.positive, self.positive, _product, (1, 1)),
            ("decay", self.positive, self.normal, _decay, (1, -1)),
            ("diff", self.normal, self.positive, lambda a, b: a - b, (1, -1)),
        ]
        thresholds = [-4.0, -1.5, -0.7, 0.0, 0.4, 1.0, 1.7, 3.0, 8.0]
        for label, bx, by, fn, dirs in cases:
            for dep in ("any", "pqd", "nqd"):
                got = dependency_free_cdf_bounds(
                    bx, by, thresholds, fn, directions=dirs, dependence=dep
                )
                for k, s in enumerate(thresholds):
                    low, up = brute_dependence_free(bx, by, s, fn, dirs, dep)
                    self.assertTrue(_close(got.lower[k], low), (label, dep, s))
                    self.assertTrue(_close(got.upper[k], up), (label, dep, s))

    def test_quotient_bounds_equal_the_double_loop(self) -> None:
        """A nonnegative numerator over positive and negative divisors."""
        thresholds = [-3.0, -0.5, 0.0, 0.2, 0.9, 2.0, 7.0, 50.0]
        for numerator, sign_x in ((self.positive, 1), (pbox_negate(self.positive), -1)):
            for divisor, sign_y in (
                (self.divisor, 1),
                (pbox_negate(self.divisor), -1),
            ):
                dirs = (sign_y, -sign_x)
                for dep in ("any", "pqd", "nqd"):
                    got = quotient_dependency_free_bounds(
                        numerator, divisor, thresholds, dependence=dep
                    )
                    for k, s in enumerate(thresholds):
                        low, up = brute_dependence_free(
                            numerator, divisor, s, lambda a, b: a / b, dirs, dep
                        )
                        self.assertTrue(_close(got.lower[k], low), (dirs, dep, s))
                        self.assertTrue(_close(got.upper[k], up), (dirs, dep, s))

    def test_bounds_are_nested_with_the_independent_pbox(self) -> None:
        """The independent p-box lies inside the dependence-free bounds."""
        cases: list[tuple[PBox, PBox, Func2, tuple[int, int]]] = [
            (self.normal, self.positive, _squash, (1, -1)),
            (self.positive, self.positive, _product, (1, 1)),
            (self.normal, self.positive, _sum, (1, 1)),
        ]
        thresholds = [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 12.0]
        for bx, by, fn, dirs in cases:
            ind = pbox_monotone_infinite(bx, by, fn, directions=dirs)
            free = dependency_free_cdf_bounds(bx, by, thresholds, fn, directions=dirs)
            pqd = dependency_free_cdf_bounds(
                bx, by, thresholds, fn, directions=dirs, dependence="pqd"
            )
            for k, s in enumerate(thresholds):
                lo, up = ind.cdf_bounds(s)
                self.assertLessEqual(free.lower[k], lo + 1e-12)
                self.assertGreaterEqual(free.upper[k], up - 1e-12)
                self.assertLessEqual(free.lower[k], pqd.lower[k] + 1e-12)
                self.assertGreaterEqual(free.upper[k], pqd.upper[k] - 1e-12)

    def test_a_map_that_ignores_one_input_returns_the_other_box(self) -> None:
        """With a point mass for ``Y`` the bounds of ``X + Y`` are those of ``X``."""
        point = pbox_from_interval(0.0, 0.0, 1)
        for box in (self.normal, self.positive, self.divisor):
            got = dependency_free_pbox(box, point, _sum, cells=box.n)
            _assert_pboxes_equal(self, got, box, box.n)
            ind = pbox_monotone_infinite(box, point, _sum)
            _assert_pboxes_equal(self, ind, box, box.n)

    def test_pbox_discretisation_stays_within_one_cell_of_the_steps(self) -> None:
        """The p-box bounds lie outside the step bounds by less than ``1 / n``."""
        pts = [-5.0 + 0.25 * k for k in range(60)]
        for n in (5, 12, 40):
            for dep in ("any", "pqd"):
                steps = dependency_free_cdf_bounds(
                    self.normal, self.positive, pts, _sum, dependence=dep
                )
                box = dependency_free_pbox(
                    self.normal, self.positive, _sum, dependence=dep, cells=n
                )
                for k, s in enumerate(pts):
                    lo, up = box.cdf_bounds(s)
                    self.assertLessEqual(lo, steps.lower[k] + 1e-12)
                    self.assertGreater(lo, steps.lower[k] - 1.0 / n - 1e-12)
                    self.assertGreaterEqual(up, steps.upper[k] - 1e-12)
                    self.assertLess(up, steps.upper[k] + 1.0 / n + 1e-12)


class ExtremumUnderDependence(unittest.TestCase):
    """Minimum and maximum as p-boxes under any dependence and pqd."""

    def test_pbox_bounds_enclose_the_closed_form_bounds_within_one_cell(self) -> None:
        """Bounds of ``minmax_cdf_bounds`` and the p-box differ by under ``1/n``."""
        bx = pbox_envelope([Normal(-0.5, 0.8), Normal(0.4, 1.3)], 8)
        by = _exp_box(1.0, 6)
        pts = [-4.0 + 0.2 * k for k in range(50)]
        for op in ("min", "max"):
            for dep in ("any", "pqd"):
                steps = minmax_cdf_bounds(bx, by, pts, operation=op, dependence=dep)
                for n in (6, 16, 48):
                    box = pbox_extremum(bx, by, operation=op, dependence=dep, cells=n)
                    self.assertEqual(box.n, n)
                    for k, s in enumerate(pts):
                        lo, up = box.cdf_bounds(s)
                        self.assertLessEqual(lo, steps.lower[k] + 1e-12, (op, dep, n))
                        self.assertGreater(lo, steps.lower[k] - 1 / n - 1e-12)
                        self.assertGreaterEqual(up, steps.upper[k] - 1e-12)
                        self.assertLess(up, steps.upper[k] + 1 / n + 1e-12)

    def test_the_independent_and_quadrant_boxes_nest(self) -> None:
        """Independent p-box inside the pqd p-box inside the any p-box."""
        bx = pbox_envelope([Normal(-0.5, 0.8), Normal(0.4, 1.3)], 8)
        by = _exp_box(1.0, 6)
        pts = [-3.0 + 0.3 * k for k in range(20)]
        for op in ("min", "max"):
            ind = pbox_extremum(bx, by, operation=op, cells=48)
            pqd = pbox_extremum(bx, by, operation=op, dependence="pqd", cells=48)
            anyd = pbox_extremum(bx, by, operation=op, dependence="any", cells=48)
            for s in pts:
                a, b, c = ind.cdf_bounds(s), pqd.cdf_bounds(s), anyd.cdf_bounds(s)
                self.assertLessEqual(c[0], a[0] + 1.0 / 48 + 1e-12)
                self.assertGreaterEqual(c[1], a[1] - 1.0 / 48 - 1e-12)
                self.assertLessEqual(c[0], b[0] + 1e-12)
                self.assertGreaterEqual(c[1], b[1] - 1e-12)

    def test_exponential_minimum_and_maximum_exact_laws(self) -> None:
        """Exact laws of two independent exponential variables lie inside."""
        l1, l2 = 0.7, 1.9
        bx, by = _exp_box(l1, 60), _exp_box(l2, 45)
        low = pbox_extremum(bx, by, operation="min")
        high = pbox_extremum(bx, by, operation="max")
        gap = 0.0
        for k in range(1, 80):
            s = 0.05 * k
            fmin = 1.0 - math.exp(-(l1 + l2) * s)
            fmax = (1.0 - math.exp(-l1 * s)) * (1.0 - math.exp(-l2 * s))
            for box, exact in ((low, fmin), (high, fmax)):
                lo, up = box.cdf_bounds(s)
                self.assertLessEqual(lo, exact + 1e-12)
                self.assertGreaterEqual(up, exact - 1e-12)
                gap = max(gap, up - lo)
        self.assertLess(gap, 0.06)


class QuotientExactLaw(unittest.TestCase):
    """The ratio of an exponential and a uniform variable against its law."""

    def test_exact_cdf_of_exponential_over_uniform_lies_inside(self) -> None:
        """``P(X / Y <= z) = 1 - (e^(-l z) - e^(-2 l z)) / (l z)`` lies inside."""
        rate = 0.8
        bx = _exp_box(rate, 50)
        by = pbox_from_law(Uniform(1.0, 2.0), 40)
        box = pbox_quotient_infinite(bx, by, cells=500)
        worst = 0.0
        for k in range(1, 100):
            z = 0.1 * k
            exact = 1.0 - (math.exp(-rate * z) - math.exp(-2 * rate * z)) / (rate * z)
            lo, up = box.cdf_bounds(z)
            self.assertLessEqual(lo, exact + 1e-12, z)
            self.assertGreaterEqual(up, exact - 1e-12, z)
            worst = max(worst, up - lo)
        self.assertLess(worst, 0.1)
        self.assertEqual(box.upper[-1], math.inf)

    def test_unbounded_numerator_over_unbounded_divisor(self) -> None:
        """A divisor extending to infinity gives cells ending at zero."""
        bx = _exp_box(1.0, 4)
        by = pbox_envelope([_Shifted(Exponential(1.0), 1.0)], 4)
        box = pbox_quotient_infinite(bx, by)
        self.assertEqual(box.lower[0], 0.0)
        self.assertEqual(box.upper[-1], math.inf)
        # left end 0: the cells with numerator end 0 (4 pairs) plus the other
        # numerator cells over the divisor cell that extends to infinity (3)
        self.assertEqual(sum(1 for v in box.lower if v == 0.0), 4 + 3)


def _draws(rng: random.Random, law: object, size: int) -> list[float]:
    """Draw from a law by inversion of its quantile function.

    Args:
        rng: Seeded generator.
        law: An object with a ``quantile`` method.
        size: Number of draws.

    Returns:
        The draws.

    References:
        [EQ-MEAS-GUM-044]. Seeded draws; no equation is an expected value.

    """
    out = []
    for _ in range(size):
        u = rng.random() or 0.5
        out.append(law.quantile(u))  # type: ignore[attr-defined]
    return out


class SeededLawsStayInside(unittest.TestCase):
    """Draws of laws inside the input boxes stay inside the output bounds."""

    SIZE = 20000

    def setUp(self) -> None:
        """Build the families of laws and their envelope boxes.

        References:
            [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

        """
        self.xlaws = [Normal(m, s) for m in (-0.5, 0.0, 0.5) for s in (0.8, 1.2)]
        self.ylaws = [_Shifted(Exponential(r), 1.0) for r in (0.5, 1.0, 2.0)]
        self.zlaws = [Exponential(r) for r in (0.5, 1.0, 2.0)]
        self.bx = pbox_envelope(self.xlaws, 40)
        self.by = pbox_envelope(self.ylaws, 30)
        self.bz = pbox_envelope(self.zlaws, 30)

    def _check(
        self,
        zs: list[float],
        bounds: Callable[[float], tuple[float, float]],
        label: object,
    ) -> None:
        """Assert the empirical distribution function is inside the bounds.

        Args:
            zs: Draws of the output.
            bounds: Maps a threshold to the lower and upper bound.
            label: Message label.

        References:
            [EQ-MEAS-GUM-044]. Seeded draws; no equation is an expected value.

        """
        zs = sorted(zs)
        n = len(zs)
        for q in (0.05, 0.2, 0.5, 0.8, 0.95):
            s = zs[int(q * n)]
            f = bisect_right(zs, s) / n
            lo, up = bounds(s)
            se = math.sqrt(max(f * (1 - f), 1e-4) / n)
            self.assertGreaterEqual(f, lo - 4 * se, (label, q))
            self.assertLessEqual(f, up + 4 * se, (label, q))

    def test_independent_laws_stay_inside_the_independent_boxes(self) -> None:
        """Quotient, squash, minimum and maximum of independent draws."""
        rng = random.Random(3210)
        ops: list[tuple[str, PBox, list[object], list[object], Func2]] = [
            (
                "quotient",
                pbox_quotient_infinite(self.bz, self.by, cells=600),
                list(self.zlaws),
                list(self.ylaws),
                lambda a, b: a / b,
            ),
            (
                "squash",
                pbox_monotone_infinite(
                    self.bx, self.bz, _squash, directions=(1, -1), cells=600
                ),
                list(self.xlaws),
                list(self.zlaws),
                _squash,
            ),
            (
                "min",
                pbox_extremum(self.bx, self.bz, operation="min", cells=600),
                list(self.xlaws),
                list(self.zlaws),
                min,
            ),
            (
                "max",
                pbox_extremum(self.bx, self.bz, operation="max", cells=600),
                list(self.xlaws),
                list(self.zlaws),
                max,
            ),
        ]
        for name, box, lawsx, lawsy, fn in ops:
            for ix, lx in enumerate(lawsx):
                for iy, ly in enumerate(lawsy):
                    xs = _draws(rng, lx, self.SIZE)
                    ys = _draws(rng, ly, self.SIZE)
                    zs = [fn(a, b) for a, b in zip(xs, ys, strict=True)]
                    self._check(zs, box.cdf_bounds, (name, ix, iy))

    def test_dependent_couplings_stay_inside_the_dependence_free_bounds(self) -> None:
        """Comonotone, countermonotone and Gaussian-copula draws stay inside."""
        rng = random.Random(4321)
        norm = Normal(0.0, 1.0)
        ops: list[
            tuple[str, PBox, PBox, list[object], list[object], Func2, tuple[int, int]]
        ] = [
            (
                "quotient",
                self.bz,
                self.by,
                list(self.zlaws),
                list(self.ylaws),
                lambda a, b: a / b,
                (1, -1),
            ),
            (
                "squash",
                self.bx,
                self.bz,
                list(self.xlaws),
                list(self.zlaws),
                _squash,
                (1, -1),
            ),
            (
                "sum",
                self.bx,
                self.bz,
                list(self.xlaws),
                list(self.zlaws),
                _sum,
                (1, 1),
            ),
        ]
        for name, bx, by, lawsx, lawsy, fn, dirs in ops:
            for rho in (1.0, -0.999, 0.6, 0.0):
                for lx, ly in zip(lawsx[:3], lawsy, strict=False):
                    zs = []
                    for _ in range(self.SIZE):
                        z1 = rng.gauss(0.0, 1.0)
                        z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * rng.gauss(0.0, 1.0)
                        u = min(max(norm.cdf(z1), 1e-12), 1 - 1e-12)
                        v = min(max(norm.cdf(z2), 1e-12), 1 - 1e-12)
                        zs.append(
                            fn(lx.quantile(u), ly.quantile(v))  # type: ignore[attr-defined]
                        )
                    self._check(
                        zs,
                        lambda s, bx=bx, by=by, fn=fn, dirs=dirs: _free_at(
                            bx, by, fn, dirs, s
                        ),
                        (name, rho),
                    )


def _free_at(
    bx: PBox, by: PBox, fn: Func2, dirs: tuple[int, int], s: float
) -> tuple[float, float]:
    """Return the dependence-free bounds at one threshold.

    Args:
        bx: First p-box.
        by: Second p-box.
        fn: The function.
        dirs: Its directions.
        s: Threshold.

    Returns:
        The lower and upper bound.

    References:
        [EQ-MEAS-GUM-083]. The bounds are evaluated.

    """
    got = dependency_free_cdf_bounds(bx, by, [s], fn, directions=dirs)
    return got.lower[0], got.upper[0]


class Refusals(unittest.TestCase):
    """Inputs that must be refused, each with a reason."""

    def test_divisor_reaching_zero_is_refused_with_the_reason(self) -> None:
        """A divisor whose support contains or touches zero is refused."""
        num = _exp_box(1.0, 4)
        for den in (
            pbox_from_law(Normal(0.0, 1.0), 4),
            pbox_from_law(Uniform(0.0, 1.0), 4),
            pbox_from_law(Uniform(-2.0, 0.0), 4),
            pbox_from_interval(-1.0, 2.0, 3),
        ):
            with self.assertRaisesRegex(ValueError, "contains or touches zero"):
                pbox_quotient_infinite(num, den)
            with self.assertRaisesRegex(ValueError, "contains or touches zero"):
                quotient_dependency_free_bounds(num, den, [1.0])

    def test_dependence_free_quotient_needs_a_numerator_of_one_sign(self) -> None:
        """A numerator that changes sign has no direction in the divisor."""
        num = pbox_from_law(Normal(0.0, 1.0), 4)
        den = pbox_envelope([_Shifted(Exponential(1.0), 1.0)], 4)
        with self.assertRaisesRegex(ValueError, "one sign"):
            quotient_dependency_free_bounds(num, den, [1.0])
        self.assertEqual(pbox_quotient_infinite(num, den).n, 16)

    def test_undefined_limits_are_refused(self) -> None:
        """``inf - inf`` and ``0 * inf`` at a used corner are refused."""
        normal = pbox_from_law(Normal(0.0, 1.0), 3)
        positive = _exp_box(1.0, 3)
        zero = pbox_from_interval(0.0, 0.0, 1)
        with self.assertRaisesRegex(ValueError, "undefined"):
            pbox_monotone_infinite(positive, zero, _product)
        with self.assertRaisesRegex(ValueError, "undefined"):
            dependency_free_cdf_bounds(positive, zero, [0.0], _product)
        with self.assertRaisesRegex(ValueError, "undefined"):
            pbox_monotone_unary(normal, lambda a: a - a)
        # the same maps are fine when the used corners are defined
        self.assertEqual(pbox_monotone_infinite(normal, normal, _sum).n, 9)

    def test_non_monotone_functions_are_rejected(self) -> None:
        """A function that contradicts its stated direction is rejected."""
        box = pbox_from_law(Normal(0.0, 1.0), 6)
        other = pbox_from_law(Uniform(0.0, 1.0), 4)
        with self.assertRaisesRegex(ValueError, "monotone"):
            pbox_monotone_infinite(box, other, _sum, directions=(-1, 1))
        with self.assertRaisesRegex(ValueError, "monotone"):
            pbox_monotone_infinite(box, other, lambda a, b: a * a + b)
        with self.assertRaisesRegex(ValueError, "monotone"):
            pbox_monotone_unary(box, math.tanh, direction=-1)
        with self.assertRaisesRegex(ValueError, "monotone"):
            dependency_free_cdf_bounds(box, other, [0.0], lambda a, b: a * a + b)

    def test_cell_at_an_infinite_value_and_bad_arguments(self) -> None:
        """Point masses at infinity, bad labels, bad sizes and bad cells."""
        bad = PBox((0.0, math.inf), (1.0, math.inf))
        good = pbox_from_law(Uniform(1.0, 2.0), 3)
        with self.assertRaisesRegex(ValueError, "concentrated"):
            pbox_monotone_infinite(bad, good, _sum)
        with self.assertRaisesRegex(ValueError, "concentrated"):
            pbox_quotient_infinite(good, bad)
        with self.assertRaisesRegex(ValueError, "direction"):
            pbox_monotone_infinite(good, good, _sum, directions=(1, 2))
        with self.assertRaisesRegex(ValueError, "direction"):
            pbox_monotone_infinite(good, good, _sum, directions=(1,))
        with self.assertRaisesRegex(ValueError, "direction"):
            pbox_monotone_unary(good, math.exp, direction=0)
        with self.assertRaisesRegex(ValueError, "cells"):
            pbox_monotone_infinite(good, good, _sum, cells=10)
        with self.assertRaisesRegex(ValueError, "cells"):
            pbox_monotone_unary(good, math.exp, cells=4)
        with self.assertRaisesRegex(ValueError, "cells"):
            pbox_extremum(good, good, operation="min", dependence="any", cells=0)
        with self.assertRaisesRegex(ValueError, "dependence"):
            dependency_free_cdf_bounds(good, good, [0.0], _sum, dependence="x")
        with self.assertRaisesRegex(ValueError, "dependence"):
            dependency_free_pbox(good, good, _sum, dependence="x")
        with self.assertRaisesRegex(ValueError, "operation"):
            pbox_extremum(good, good, operation="avg")
        with self.assertRaisesRegex(ValueError, "dependence"):
            pbox_extremum(good, good, operation="min", dependence="nqd")
        with self.assertRaisesRegex(ValueError, "cells"):
            dependency_free_pbox(good, good, _sum, cells=0)

    def test_too_many_pairs_are_refused(self) -> None:
        """More than 250000 cell pairs are refused."""
        big = pbox_from_law(Uniform(0.0, 1.0), 600)
        with self.assertRaisesRegex(ValueError, "cell pairs"):
            pbox_monotone_infinite(big, big, _sum)
        with self.assertRaisesRegex(ValueError, "cell pairs"):
            dependency_free_cdf_bounds(big, big, [0.5], _sum)
        with self.assertRaisesRegex(ValueError, "cell pairs"):
            pbox_extremum(big, big, operation="max")

    def test_function_errors_are_reported(self) -> None:
        """An arithmetic error in the function becomes a ValueError."""
        good = pbox_from_law(Uniform(1.0, 2.0), 3)

        def boom(a: float, b: float) -> float:
            """Raise a division error.

            Args:
                a: Unused.
                b: Unused.

            Returns:
                Never returns.

            References:
                [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

            """
            return a / 0.0 + b

        with self.assertRaisesRegex(ValueError, "failed"):
            pbox_monotone_infinite(good, good, boom)
        with self.assertRaisesRegex(ValueError, "failed"):
            pbox_monotone_unary(good, lambda a: 1.0 / (a - a))


if __name__ == "__main__":
    unittest.main()
