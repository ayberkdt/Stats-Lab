"""Tests of the simplex projection and the Lipschitz form of Wasserstein DRO.

Row MR-11-08 of the mathematical-infrastructure ledger (document 11).

Every expected value comes from a route written in this file: hand solutions in
``fractions.Fraction``; for the projection an exact bisection on the threshold,
an enumeration of every support (each candidate point is built from its own
threshold and the closest feasible one is taken) and the optimality conditions
checked entry by entry; for the Lipschitz closed form the finite-support
transport program of ``worst_case_expectation_wasserstein_points`` on nested
candidate grids, whose value increases to the closed form. Nothing is taken from
the module under test except the object being tested.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.core import MODULE_STABILITY
from uncertis.engineering import risk
from uncertis.engineering.risk import (
    LIPSCHITZ_NORMS,
    LipschitzWorstCase,
    SimplexProjection,
    project_onto_simplex,
    worst_case_expectation_wasserstein_lipschitz,
    worst_case_expectation_wasserstein_points,
)
from uncertis.stats.causal import project_to_simplex

F = Fraction


def rational_vector(rng: random.Random, size: int, scale: int = 6) -> list[Fraction]:
    """Return a vector of rationals with small denominators.

    Args:
        rng: Seeded generator.
        size: Number of entries.
        scale: Largest absolute numerator over the denominator.

    Returns:
        The entries.

    """
    return [
        F(rng.randint(-scale * 7, scale * 7), rng.randint(1, 7)) for _ in range(size)
    ]


def squared_distance(a: list[Fraction], b: list[Fraction]) -> Fraction:
    """Return the exact squared Euclidean distance.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        ``sum (a_i - b_i)^2``.

    """
    return sum(((x - y) ** 2 for x, y in zip(a, b, strict=True)), F(0))


def bisection_threshold(v: list[Fraction], z: Fraction) -> Fraction:
    """Solve ``sum max(v_i - theta, 0) = z`` by exact bisection.

    The function is continuous, piecewise linear and strictly decreasing where
    it is positive, so the root is unique for ``z > 0``.

    Args:
        v: The vector.
        z: The target sum, positive.

    Returns:
        A threshold within ``2**-80`` of the root.

    """
    low, high = min(v) - z, max(v)
    for _ in range(100):
        mid = (low + high) / 2
        if sum((max(x - mid, F(0)) for x in v), F(0)) > z:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def enumerated_projection(v: list[Fraction], z: Fraction) -> list[Fraction]:
    """Return the projection by trying every support (independent route).

    For each non-empty support ``S`` the point that is zero off ``S`` and
    ``v_i - theta_S`` on it, with ``theta_S = (sum_S v - z) / |S|``, is feasible
    when all its entries are non-negative; the closest feasible one to ``v`` is
    the projection (the projection is a feasible point of this form).

    Args:
        v: The vector.
        z: The sum, positive.

    Returns:
        The closest feasible point.

    """
    best: list[Fraction] | None = None
    for size in range(1, len(v) + 1):
        for subset in itertools.combinations(range(len(v)), size):
            theta = (sum((v[i] for i in subset), F(0)) - z) / size
            cand = [v[i] - theta if i in subset else F(0) for i in range(len(v))]
            if any(c < 0 for c in cand):
                continue
            if best is None or squared_distance(cand, v) < squared_distance(best, v):
                best = cand
    assert best is not None
    return best


def optimality_holds(v: list[Fraction], w: list[Fraction], z: Fraction) -> bool:
    """Check the conditions of the projection entry by entry in exact arithmetic.

    There must be a ``theta`` with ``w_i = v_i - theta`` where ``w_i > 0`` and
    ``v_i <= theta`` where ``w_i = 0``, with ``w >= 0`` and ``sum w = z``.

    Args:
        v: The vector.
        w: The candidate projection.
        z: The required sum.

    Returns:
        ``True`` when all conditions hold.

    """
    if any(x < 0 for x in w) or sum(w, F(0)) != z:
        return False
    thetas = {v[i] - w[i] for i in range(len(v)) if w[i] > 0}
    if len(thetas) != 1:
        return False
    theta = thetas.pop()
    return all(v[i] <= theta for i in range(len(v)) if w[i] == 0)


class SimplexHandCases(unittest.TestCase):
    """Hand-solved projections."""

    def test_one_hot_case(self) -> None:
        """``(2, 0, -1)`` projects to ``(1, 0, 0)`` with threshold 1."""
        r = project_onto_simplex([2, 0, -1])
        self.assertEqual(r.point_exact, (F(1), F(0), F(0)))
        self.assertEqual(r.threshold_exact, F(1))
        self.assertEqual(r.support_size, 1)
        self.assertEqual(r.point, (1.0, 0.0, 0.0))

    def test_full_support_case(self) -> None:
        """``(3/5, 1/2, 2/5)`` has sum 3/2, threshold 1/6, point (13/30, 1/3, 7/30)."""
        r = project_onto_simplex([F(3, 5), F(1, 2), F(2, 5)])
        self.assertEqual(r.threshold_exact, F(1, 6))
        self.assertEqual(r.point_exact, (F(13, 30), F(1, 3), F(7, 30)))
        self.assertEqual(r.support_size, 3)

    def test_scaled_simplex(self) -> None:
        """``(3, 1, -2)`` on the simplex of sum 2 gives ``(2, 0, 0)``."""
        r = project_onto_simplex([3, 1, -2], 2)
        self.assertEqual(r.point_exact, (F(2), F(0), F(0)))
        self.assertEqual(r.radius, 2.0)
        r = project_onto_simplex([F(1), F(1), F(1)], F(1, 2))
        self.assertEqual(r.point_exact, (F(1, 6),) * 3)

    def test_zero_radius(self) -> None:
        """The simplex of sum zero is the origin; the threshold is the maximum."""
        r = project_onto_simplex([3, -1, 2], 0)
        self.assertEqual(r.point_exact, (F(0),) * 3)
        self.assertEqual(r.threshold_exact, F(3))
        self.assertTrue(r.optimal)

    def test_point_on_the_simplex_is_fixed(self) -> None:
        """A probability vector is its own projection with threshold zero."""
        p = [F(1, 2), F(1, 4), F(1, 4), F(0)]
        r = project_onto_simplex(p)
        self.assertEqual(list(r.point_exact), p)
        self.assertEqual(r.threshold_exact, F(0))

    def test_ties_and_single_entry(self) -> None:
        """Equal entries split the mass equally; one entry gets all of it."""
        self.assertEqual(project_onto_simplex([5, 5]).point_exact, (F(1, 2),) * 2)
        self.assertEqual(project_onto_simplex([-7]).point_exact, (F(1),))
        self.assertEqual(project_onto_simplex([4], 3).point_exact, (F(3),))

    def test_result_type_and_flags(self) -> None:
        """The result is a frozen record that reports exact optimality."""
        r = project_onto_simplex([0.3, 0.9, -0.2])
        self.assertIsInstance(r, SimplexProjection)
        self.assertTrue(r.optimal)
        self.assertEqual(r.kkt_violation, 0.0)
        self.assertEqual(r.method, "sort_threshold")
        with self.assertRaises(AttributeError):
            r.radius = 2.0  # type: ignore[misc]


class SimplexIndependentRoutes(unittest.TestCase):
    """The projection against a bisection, an enumeration and the conditions."""

    def test_bisection_on_the_threshold(self) -> None:
        """The threshold is the root found by exact bisection (seeded cases)."""
        rng = random.Random(4601)
        for _ in range(40):
            v = rational_vector(rng, rng.randint(1, 12))
            z = F(rng.randint(1, 20), rng.randint(1, 5))
            r = project_onto_simplex(v, z)
            root = bisection_threshold(v, z)
            self.assertLess(abs(r.threshold_exact - root), F(1, 2**60))
            for got, x in zip(r.point_exact, v, strict=True):
                self.assertLess(abs(got - max(x - root, F(0))), F(1, 2**60))

    def test_enumeration_of_supports(self) -> None:
        """The point equals the closest feasible point over all supports."""
        rng = random.Random(4602)
        for _ in range(60):
            v = rational_vector(rng, rng.randint(1, 7))
            z = F(rng.randint(1, 12), rng.randint(1, 4))
            r = project_onto_simplex(v, z)
            self.assertEqual(list(r.point_exact), enumerated_projection(v, z))

    def test_optimality_conditions_exact(self) -> None:
        """The conditions hold entry by entry, also for float inputs and larger n."""
        rng = random.Random(4603)
        for _ in range(40):
            v = rational_vector(rng, rng.randint(1, 30))
            z = F(rng.randint(0, 9), rng.randint(1, 3))
            r = project_onto_simplex(v, z)
            if z > 0:
                self.assertTrue(optimality_holds(v, list(r.point_exact), z))
            self.assertEqual(r.kkt_violation, 0.0)
        floats = [rng.uniform(-3.0, 3.0) for _ in range(200)]
        exact = [F(x) for x in floats]
        r = project_onto_simplex(floats)
        self.assertTrue(optimality_holds(exact, list(r.point_exact), F(1)))
        self.assertAlmostEqual(math.fsum(r.point), 1.0, places=12)

    def test_closest_among_random_feasible_points(self) -> None:
        """No random feasible point is closer to ``v`` than the projection."""
        rng = random.Random(4604)
        for _ in range(20):
            v = rational_vector(rng, 6)
            w = list(project_onto_simplex(v).point_exact)
            for _ in range(30):
                cuts = sorted(F(rng.randint(0, 40), 40) for _ in range(5))
                q = [b - a for a, b in zip([F(0), *cuts], [*cuts, F(1)], strict=True)]
                self.assertLessEqual(squared_distance(w, v), squared_distance(q, v))

    def test_projection_is_idempotent_and_translation_invariant(self) -> None:
        """``P(P(v)) = P(v)`` and ``P(v + c 1) = P(v)`` for the unit sum."""
        rng = random.Random(4605)
        for _ in range(20):
            v = rational_vector(rng, rng.randint(2, 9))
            w = project_onto_simplex(v).point_exact
            self.assertEqual(project_onto_simplex(list(w)).point_exact, w)
            shift = F(rng.randint(-9, 9), 3)
            moved = project_onto_simplex([x + shift for x in v]).point_exact
            self.assertEqual(moved, w)

    def test_agrees_with_the_existing_float_projection(self) -> None:
        """The causal-inference projection (floats, unit sum) gives the same point."""
        rng = random.Random(4606)
        for _ in range(25):
            v = [rng.uniform(-2.0, 2.0) for _ in range(rng.randint(1, 15))]
            ours = project_onto_simplex(v).point
            theirs = project_to_simplex(v)
            for a, b in zip(ours, theirs, strict=True):
                self.assertAlmostEqual(a, b, places=12)

    def test_large_vector(self) -> None:
        """A vector of 2000 entries is exact and quick."""
        rng = random.Random(4607)
        v = [rng.uniform(-1.0, 1.0) for _ in range(2000)]
        r = project_onto_simplex(v)
        self.assertEqual(r.kkt_violation, 0.0)
        self.assertEqual(sum(r.point_exact, F(0)), F(1))


class SimplexRefusals(unittest.TestCase):
    """Invalid input is refused."""

    def test_bad_input(self) -> None:
        """Empty, non-finite, non-real and negative-radius inputs raise."""
        with self.assertRaises(ValueError):
            project_onto_simplex([])
        with self.assertRaises(ValueError):
            project_onto_simplex([1.0, math.nan])
        with self.assertRaises(ValueError):
            project_onto_simplex([1.0, math.inf])
        with self.assertRaises(ValueError):
            project_onto_simplex([1.0], -1.0)
        with self.assertRaises(ValueError):
            project_onto_simplex([1.0], math.nan)
        with self.assertRaises(TypeError):
            project_onto_simplex(["a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            project_onto_simplex([True, 0.0])


def lp_value(
    atoms: list[float],
    weights: list[int] | None,
    grid: list[float],
    loss: object,
    radius: float,
    metric: str = "euclidean",
) -> Fraction:
    """Return the exact value of the finite-support transport program.

    Args:
        atoms: Atom points (scalars).
        weights: Atom weights or ``None``.
        grid: Candidate points.
        loss: Callable on a coordinate tuple.
        radius: Type-1 radius.
        metric: Ground metric.

    Returns:
        The exact optimum of the program of ADR-0441.

    """
    res = worst_case_expectation_wasserstein_points(
        atoms, weights, grid, loss, radius, metric=metric
    )
    assert res.converged and res.value_exact is not None
    return res.value_exact


class LipschitzClosedForm(unittest.TestCase):
    """The closed form against hand cases and the transport program."""

    def test_hand_case_absolute_value(self) -> None:
        """Atoms -1 and 1, loss |z|, radius 1: 1 + 1 * 1 = 2."""
        r = worst_case_expectation_wasserstein_lipschitz(
            [1, 1],
            None,
            1,
            lipschitz_constant=1,
            norm="euclidean",
            support_unbounded=True,
            growth_rate=1,
            atoms=[-1, 1],
        )
        self.assertIsInstance(r, LipschitzWorstCase)
        self.assertEqual(r.value_exact, F(2))
        self.assertEqual(r.mean_exact, F(1))
        self.assertEqual(r.premium_exact, F(1))
        self.assertTrue(r.converged)
        self.assertTrue(r.points_checked)
        self.assertEqual(r.method, "lipschitz_closed_form")

    def test_weights_constant_and_radius(self) -> None:
        """Weights are normalized exactly; the premium is radius times K."""
        r = worst_case_expectation_wasserstein_lipschitz(
            [F(1, 2), F(3, 2)],
            [1, 3],
            F(1, 4),
            lipschitz_constant=F(3, 2),
            norm="l1",
            support_unbounded=True,
            growth_rate=F(3, 2),
        )
        self.assertEqual(r.mean_exact, F(1, 8) + F(9, 8))
        self.assertEqual(r.premium_exact, F(3, 8))
        self.assertEqual(r.value_exact, F(5, 4) + F(3, 8))
        self.assertFalse(r.points_checked)

    def test_zero_radius_and_zero_constant(self) -> None:
        """Radius zero or a constant loss gives the empirical mean."""
        kw = {"norm": "linf", "support_unbounded": True}
        r = worst_case_expectation_wasserstein_lipschitz(
            [1, 4], None, 0, lipschitz_constant=2, growth_rate=2, **kw
        )
        self.assertEqual(r.value_exact, F(5, 2))
        r = worst_case_expectation_wasserstein_lipschitz(
            [3, 3], None, 5, lipschitz_constant=0, growth_rate=0, **kw
        )
        self.assertEqual(r.value_exact, F(3))

    def test_transport_program_increases_to_the_closed_form(self) -> None:
        """A smooth convex loss: the program value grows with the grid, stays below.

        ``L(z) = sqrt(1 + z^2)`` is 1-Lipschitz with slope 1 at infinity. The
        grids are nested (integers in ``[-R, R]``), so the values cannot
        decrease; the gap to the closed form roughly halves when ``R`` doubles.
        """
        atoms = [0.0, 2.0]
        weights = [1, 2]
        loss = lambda z: math.sqrt(1.0 + z[0] ** 2)  # noqa: E731
        losses = [F(math.sqrt(1.0 + a * a)) for a in atoms]
        closed = worst_case_expectation_wasserstein_lipschitz(
            losses,
            weights,
            F(1, 2),
            lipschitz_constant=1,
            norm="euclidean",
            support_unbounded=True,
            growth_rate=1,
            atoms=atoms,
        )
        values = []
        for radius_grid in (2, 4, 8, 16, 32):
            grid = [float(k) for k in range(-radius_grid, radius_grid + 1)]
            values.append(lp_value(atoms, weights, grid, loss, 0.5))
        for a, b in zip(values, values[1:], strict=False):
            self.assertLess(a, b)
        gaps = [closed.value_exact - v for v in values]
        self.assertTrue(all(g > 0 for g in gaps))
        for a, b in zip(gaps[1:], gaps[2:], strict=False):
            self.assertLess(b, a * F(3, 5))
        self.assertLess(gaps[-1], F(1, 200))

    def test_transport_program_reaches_the_closed_form_for_linear_pieces(self) -> None:
        """Loss |z|: the program value is the closed form once the grid is wide.

        Atoms -1 and 1 with radius 1: moving half of each atom's mass to 2 and
        -2 costs 1 and gains 1, so the value is 2 from the grid ``[-2, 2]`` on.
        On the grid ``[-1, 1]`` nothing outside the atoms' range is available
        and the value is the empirical mean 1.
        """
        loss = lambda z: abs(z[0])  # noqa: E731
        got = {}
        for half_width in (1, 2, 3, 6):
            grid = [float(k) for k in range(-half_width, half_width + 1)]
            got[half_width] = lp_value([-1.0, 1.0], None, grid, loss, 1.0)
        self.assertEqual(got[1], F(1))
        self.assertEqual(got[2], F(2))
        self.assertEqual(got[3], F(2))
        self.assertEqual(got[6], F(2))

    def test_program_never_exceeds_the_closed_form(self) -> None:
        """Random piecewise-linear K-Lipschitz losses: the program is at most the form.

        Each loss is ``b z + sum_j d_j |z - c_j|`` with one to four kinks ``c_j``
        and integer ``b`` and ``d_j``; it is Lipschitz with constant
        ``K = |b| + sum_j |d_j|`` (the first ``d_j`` is non-zero, so ``K >= 1``).
        """
        rng = random.Random(4608)
        for _ in range(24):
            atoms = [float(rng.randint(-4, 4)) for _ in range(rng.randint(1, 3))]
            slope = rng.randint(-2, 2)
            kinks = [float(rng.randint(-5, 5)) for _ in range(rng.randint(1, 4))]
            jumps = [rng.choice([-2, -1, 1, 2]) for _ in kinks]
            k = abs(slope) + sum(abs(d) for d in jumps)

            def loss(
                z: tuple[float],
                b: int = slope,
                c: list[float] = kinks,
                d: list[int] = jumps,
            ) -> float:
                return b * z[0] + sum(
                    dj * abs(z[0] - cj) for cj, dj in zip(c, d, strict=True)
                )

            grid = sorted({float(rng.randint(-9, 9)) for _ in range(8)} | set(atoms))
            radius = rng.choice([0.5, 1.0, 2.0])
            program = lp_value(atoms, None, grid, loss, radius)
            closed = worst_case_expectation_wasserstein_lipschitz(
                [loss((a,)) for a in atoms],
                None,
                radius,
                lipschitz_constant=k,
                norm="euclidean",
                support_unbounded=True,
                growth_rate=k,
                atoms=atoms,
            )
            self.assertLessEqual(program, closed.value_exact)

    def test_norm_bookkeeping_in_two_dimensions(self) -> None:
        """``L = |x1| + |x2|`` has K = 1 for the l1 ground norm and K = 2 for linf.

        Atoms (1, 1) and (-1, 1), radius 1, mean 2. Moving along the diagonal
        by one unit of the metric gains 1 (l1: one unit moves one coordinate)
        or 2 (linf: both coordinates move), so the closed forms are 3 and 4;
        the transport program on the integer grid ``[-3, 3]^2`` attains both.
        """
        atoms = [(1.0, 1.0), (-1.0, 1.0)]
        loss = lambda z: abs(z[0]) + abs(z[1])  # noqa: E731
        grid = [(float(a), float(b)) for a in range(-3, 4) for b in range(-3, 4)]
        for norm, k in (("l1", 1), ("linf", 2)):
            closed = worst_case_expectation_wasserstein_lipschitz(
                [2, 2],
                None,
                1,
                lipschitz_constant=k,
                norm=norm,
                support_unbounded=True,
                growth_rate=k,
                atoms=atoms,
            )
            self.assertEqual(closed.value_exact, F(2 + k))
            self.assertEqual(lp_value(atoms, None, grid, loss, 1.0, norm), F(2 + k))

    def test_exports_and_registration(self) -> None:
        """The new names are public, exported and the module stays experimental."""
        for name in (
            "LIPSCHITZ_NORMS",
            "LipschitzWorstCase",
            "SimplexProjection",
            "project_onto_simplex",
            "worst_case_expectation_wasserstein_lipschitz",
        ):
            self.assertIn(name, risk.__all__)
        self.assertEqual(LIPSCHITZ_NORMS, ("euclidean", "l1", "linf"))
        self.assertEqual(
            MODULE_STABILITY["engineering.risk.measures.dro"], "experimental"
        )
        self.assertEqual(
            MODULE_STABILITY["engineering.risk.measures.wasserstein_dro"],
            "experimental",
        )


class LipschitzRefusals(unittest.TestCase):
    """The closed form is refused unless every hypothesis is declared and met."""

    def call(self, **overrides: object) -> LipschitzWorstCase:
        """Call the function with valid defaults changed by ``overrides``.

        Args:
            overrides: Keyword arguments replacing the defaults.

        Returns:
            The result of the call.

        """
        kwargs: dict[str, object] = {
            "losses": [1, 1],
            "weights": None,
            "radius": 1,
            "lipschitz_constant": 1,
            "norm": "euclidean",
            "support_unbounded": True,
            "growth_rate": 1,
        }
        kwargs.update(overrides)
        return worst_case_expectation_wasserstein_lipschitz(**kwargs)  # type: ignore[arg-type]

    def test_valid_baseline(self) -> None:
        """The defaults of the helper are accepted."""
        self.assertEqual(self.call().value_exact, F(2))

    def test_bounded_support_refused(self) -> None:
        """A bounded support is refused; a non-bool declaration is a TypeError."""
        with self.assertRaises(ValueError):
            self.call(support_unbounded=False)
        with self.assertRaises(TypeError):
            self.call(support_unbounded=1)

    def test_growth_rate_must_equal_the_constant(self) -> None:
        """A smaller rate would overstate the worst case; a larger one is absurd."""
        with self.assertRaises(ValueError) as small:
            self.call(growth_rate=F(1, 2))
        self.assertIn("overstate", str(small.exception))
        with self.assertRaises(ValueError):
            self.call(growth_rate=2)

    def test_norm_and_constant_and_radius(self) -> None:
        """An unknown norm, negative constant, radius or non-finite value is refused."""
        for bad in ("discrete", "l2", "", None):
            with self.assertRaises(ValueError):
                self.call(norm=bad)
        with self.assertRaises(ValueError):
            self.call(lipschitz_constant=-1, growth_rate=-1)
        with self.assertRaises(ValueError):
            self.call(radius=-0.5)
        with self.assertRaises(ValueError):
            self.call(radius=math.inf)
        with self.assertRaises(ValueError):
            self.call(lipschitz_constant=math.nan, growth_rate=math.nan)
        with self.assertRaises(TypeError):
            self.call(radius="1")

    def test_losses_and_weights(self) -> None:
        """Empty losses, wrong-length or negative weights are refused."""
        with self.assertRaises(ValueError):
            self.call(losses=[])
        with self.assertRaises(ValueError):
            self.call(weights=[1.0])
        with self.assertRaises(ValueError):
            self.call(weights=[1.0, -1.0])
        with self.assertRaises(ValueError):
            self.call(weights=[0.0, 0.0])

    def test_atoms_contradicting_the_constant_are_refused(self) -> None:
        """Losses 0 and 2 at distance 1 cannot be 1-Lipschitz, in every norm."""
        for norm in LIPSCHITZ_NORMS:
            with self.assertRaises(ValueError):
                self.call(losses=[0, 2], atoms=[0, 1], norm=norm)
            ok = self.call(
                losses=[0, 2],
                atoms=[0, 1],
                lipschitz_constant=2,
                growth_rate=2,
                norm=norm,
            )
            self.assertEqual(ok.value_exact, F(1) + F(2))

    def test_atoms_check_uses_the_declared_norm(self) -> None:
        """Atoms (0, 0) and (1, 1), losses 0 and 2, K = 1: l1 distance 2, linf 1.

        The pair is consistent with K = 1 only in the l1 norm (2 <= 1 * 2); in
        the Euclidean norm the distance is sqrt(2) and in linf it is 1.
        """
        atoms = [(0, 0), (1, 1)]
        self.call(losses=[0, 2], atoms=atoms, norm="l1")
        for norm in ("euclidean", "linf"):
            with self.assertRaises(ValueError):
                self.call(losses=[0, 2], atoms=atoms, norm=norm)

    def test_atoms_check_is_exact_at_the_boundary(self) -> None:
        """Equality ``|L_i - L_k| = K d`` is accepted, one ulp more is not."""
        self.call(losses=[0, 5], atoms=[(0, 0), (3, 4)], lipschitz_constant=1)
        with self.assertRaises(ValueError):
            self.call(losses=[0, math.nextafter(5.0, 6.0)], atoms=[(0, 0), (3, 4)])
        with self.assertRaises(ValueError):
            self.call(losses=[0, 1], atoms=[(0, 0)])
        with self.assertRaises(ValueError):
            self.call(losses=[0, 1], atoms=[(0, 0), (1, 2, 3)])


if __name__ == "__main__":
    unittest.main()
