"""Tests for Williams designs, MOLS from finite fields and resolvability.

The roadmap names no stored fixture for these tools (``fixtures.json`` has no
crossover, MOLS or resolvability entry). Every expected number is therefore
recomputed in the test by a route independent of the code: pair counting with
``itertools``, a reference-coded least-squares fit solved by Cholesky
factors, polynomial root checks for the irreducible polynomials, brute-force
matching of blocks, and a seeded simulation compared within four Monte Carlo
standard errors (never used as an expected value).

References:
    [EQ-MEAS-DOE-030], [EQ-MEAS-DOE-031], [EQ-MEAS-DOE-032],
    [EQ-MEAS-DOE-033], [EQ-MEAS-DOE-034], [EQ-MEAS-DOE-018].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement.design import (
    CrossoverDesign,
    analyze_crossover,
    carryover_balance,
    check_mols,
    check_resolution,
    finite_field,
    graeco_latin_pair,
    is_graeco_latin_square,
    mols,
    orthogonal_latin_squares,
    resolvability,
    williams_design,
)
from uncertis.measurement.design import affine_plane_from_mols as plane_from_mols
from uncertis.measurement.design.blocking.protocols import is_latin_square
from uncertis.numerics.linalg import inverse_spd


def _pair_counts(
    seqs: tuple[tuple[int, ...], ...], t: int
) -> dict[tuple[int, int], int]:
    """Count ordered successive pairs by enumeration.

    Args:
        seqs: Sequences.
        t: Number of treatments.

    Returns:
        Count per ordered pair ``(a, b)``.

    References:
        [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

    """
    out = {(a, b): 0 for a in range(t) for b in range(t)}
    for s in seqs:
        for j in range(len(s) - 1):
            out[(s[j], s[j + 1])] += 1
    return out


class WilliamsDesignTests(unittest.TestCase):
    """Construction and counting of Williams designs (no stored fixture)."""

    def test_even_t_each_ordered_pair_once(self) -> None:
        """Even t: t sequences, every ordered pair of different treatments once.

        References:
            [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

        """
        for t in (2, 4, 6, 8):
            d = williams_design(t)
            self.assertEqual(d.subjects, t)
            self.assertEqual(d.periods, t)
            counts = _pair_counts(d.sequences, t)
            for (a, b), c in counts.items():
                self.assertEqual(c, 0 if a == b else 1, (t, a, b))
            self.assertTrue(is_latin_square(d.sequences))

    def test_odd_t_two_squares_each_pair_twice(self) -> None:
        """Odd t: 2 t sequences, every ordered pair of different treatments twice.

        References:
            [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

        """
        for t in (3, 5, 7, 9):
            d = williams_design(t)
            self.assertEqual(d.subjects, 2 * t)
            counts = _pair_counts(d.sequences, t)
            for (a, b), c in counts.items():
                self.assertEqual(c, 0 if a == b else 2, (t, a, b))
            self.assertTrue(is_latin_square(d.sequences[:t]))
            self.assertTrue(is_latin_square(d.sequences[t:]))
            bal = carryover_balance(d)
            self.assertTrue(bal.balanced)
            self.assertEqual(bal.pair_count, 2)

    def test_single_square_for_odd_t_is_not_balanced(self) -> None:
        """Odd t: one square alone is not balanced for carryover.

        References:
            [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

        """
        d = williams_design(5)
        single = CrossoverDesign(5, d.sequences[:5])
        bal = carryover_balance(single)
        self.assertFalse(bal.balanced)
        self.assertIsNone(bal.pair_count)
        self.assertTrue(bal.period_balanced)

    def test_replicates_multiply_counts(self) -> None:
        """Replicating every sequence multiplies the pair count.

        References:
            [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

        """
        d = williams_design(4, replicates=3)
        self.assertEqual(d.subjects, 12)
        self.assertEqual(carryover_balance(d).pair_count, 3)

    def test_refusals(self) -> None:
        """Bad arguments are refused.

        References:
            [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            williams_design(1)
        with self.assertRaises(ValueError):
            williams_design(4, replicates=0)
        with self.assertRaises(TypeError):
            williams_design(True)
        with self.assertRaises(ValueError):
            CrossoverDesign(3, ((0, 1), (0, 1, 2)))
        with self.assertRaises(ValueError):
            CrossoverDesign(3, ((0, 3),))


def _simulate(
    d: CrossoverDesign,
    tau: list[float],
    lam: list[float],
    noise: float = 0.0,
    rng: random.Random | None = None,
) -> list[list[float]]:
    """Generate responses from known effects.

    Args:
        d: Design.
        tau: Direct effects.
        lam: Carryover effects.
        noise: Standard deviation of the errors.
        rng: Random source for the errors and the nuisance effects.

    Returns:
        Responses, subjects by periods.

    References:
        [EQ-MEAS-DOE-031].

    """
    r = rng or random.Random(0)
    subj = [r.gauss(0, 2) for _ in range(d.subjects)]
    per = [r.gauss(0, 1) for _ in range(d.periods)]
    out = []
    for i, s in enumerate(d.sequences):
        row = []
        for j, a in enumerate(s):
            v = 5.0 + subj[i] + per[j] + tau[a] + (lam[s[j - 1]] if j else 0.0)
            row.append(v + (r.gauss(0, noise) if noise else 0.0))
        out.append(row)
    return out


class CrossoverEstimationTests(unittest.TestCase):
    """Least squares for direct and carryover effects (no stored fixture)."""

    def test_noiseless_exact_recovery(self) -> None:
        """Without noise the effects are recovered to rounding error.

        References:
            [EQ-MEAS-DOE-031]. Effects are compared after centring (sum to
            zero).

        """
        rng = random.Random(7)
        for t in (3, 4, 5, 7):
            d = williams_design(t)
            tau = [rng.gauss(0, 1) for _ in range(t)]
            lam = [rng.gauss(0, 1) for _ in range(t)]
            fit = analyze_crossover(d, _simulate(d, tau, lam, rng=rng))
            mt, ml = sum(tau) / t, sum(lam) / t
            for a in range(t):
                self.assertAlmostEqual(fit.direct[a], tau[a] - mt, delta=1e-9)
                self.assertAlmostEqual(fit.carryover[a], lam[a] - ml, delta=1e-9)
            self.assertAlmostEqual(sum(fit.direct), 0.0, delta=1e-9)
            self.assertAlmostEqual(sum(fit.carryover), 0.0, delta=1e-9)
            self.assertLess(max(abs(e) for r in fit.residuals for e in r), 1e-9)
            n_obs = d.subjects * d.periods
            self.assertEqual(fit.df, n_obs - (1 + (d.subjects - 1) + 3 * (t - 1)))

    def test_variance_factors_against_reference_coding(self) -> None:
        """Exact variance factors equal a reference-coded Cholesky fit.

        The reference fit uses subject dummies and a baseline treatment, solved
        by floating-point Cholesky factors: a different parametrization and a
        different solver.

        References:
            [EQ-MEAS-DOE-031].

        """
        for t in (3, 4, 5):
            d = williams_design(t)
            rows = []
            for i, s in enumerate(d.sequences):
                for j, a in enumerate(s):
                    row = [1.0]
                    row += [float(i == k) for k in range(1, d.subjects)]
                    row += [float(j == k) for k in range(1, d.periods)]
                    row += [float(a == k) for k in range(1, t)]
                    prev = s[j - 1] if j else None
                    row += [float(prev == k) for k in range(1, t)]
                    rows.append(row)
            p = len(rows[0])
            xtx = tuple(
                tuple(sum(r[a] * r[b] for r in rows) for b in range(p))
                for a in range(p)
            )
            inv = inverse_spd(xtx)
            o_d = 1 + (d.subjects - 1) + (d.periods - 1)
            o_c = o_d + t - 1
            fit = analyze_crossover(d, _simulate(d, [0.0] * t, [0.0] * t))
            for a, b in itertools.combinations(range(t), 2):
                for fn, off in (
                    (fit.direct_difference, o_d),
                    (fit.carryover_difference, o_c),
                ):
                    _, v = fn(a, b)
                    # baseline treatment 0 has no column
                    if a == 0:
                        ref = inv[off + b - 1][off + b - 1]
                    else:
                        ref = (
                            inv[off + a - 1][off + a - 1]
                            + inv[off + b - 1][off + b - 1]
                            - 2 * inv[off + a - 1][off + b - 1]
                        )
                    self.assertAlmostEqual(float(v), ref, delta=1e-10 * max(1, ref))

    def test_balanced_design_has_equal_difference_variances(self) -> None:
        """Balance gives one variance factor for all direct differences.

        Exact values recomputed from the normal equations: t = 3 gives 5/12
        and 3/4, t = 4 gives 11/20 and 4/5 (direct, carryover).

        References:
            [EQ-MEAS-DOE-031].

        """
        expected = {3: (Fraction(5, 12), Fraction(3, 4)),
                    4: (Fraction(11, 20), Fraction(4, 5))}  # fmt: skip
        for t, (vd, vc) in expected.items():
            d = williams_design(t)
            fit = analyze_crossover(d, _simulate(d, [0.0] * t, [0.0] * t))
            for a, b in itertools.combinations(range(t), 2):
                self.assertEqual(fit.direct_difference(a, b)[1], vd)
                self.assertEqual(fit.carryover_difference(a, b)[1], vc)

    def test_seeded_simulation_matches_variance_factor(self) -> None:
        """A seeded simulation agrees within four MCSE (check, not an oracle).

        References:
            [EQ-MEAS-DOE-031].

        """
        t, sigma, reps = 4, 1.5, 500
        d = williams_design(t)
        tau = [0.5, -0.2, 0.1, -0.4]
        lam = [0.3, 0.0, -0.1, -0.2]
        rng = random.Random(20261202)
        diffs, s2 = [], []
        factor = None
        for _ in range(reps):
            fit = analyze_crossover(d, _simulate(d, tau, lam, sigma, rng))
            est, factor = fit.direct_difference(0, 1)
            diffs.append(est)
            assert fit.sigma2 is not None
            s2.append(fit.sigma2)
        assert factor is not None
        mean = sum(diffs) / reps
        self.assertAlmostEqual(mean, tau[0] - tau[1], delta=4 * math.sqrt(
            sigma**2 * float(factor) / reps))  # fmt: skip
        var = sum((x - mean) ** 2 for x in diffs) / (reps - 1)
        target = sigma**2 * float(factor)
        self.assertLess(abs(var / target - 1), 4 * math.sqrt(2 / (reps - 1)))
        df = analyze_crossover(d, _simulate(d, tau, lam, sigma, rng)).df
        mean_s2 = sum(s2) / reps
        mcse = sigma**2 * math.sqrt(2 / df / reps)
        self.assertLess(abs(mean_s2 - sigma**2), 4 * mcse)

    def test_single_cyclic_square_of_three_is_saturated(self) -> None:
        """One 3 x 3 cyclic square fits exactly: no residual degrees of freedom.

        Nine observations and nine parameters: the effects are estimable, the
        residual variance is not (``sigma2`` is ``None``).

        References:
            [EQ-MEAS-DOE-031].

        """
        d = CrossoverDesign(3, ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
        tau, lam = [0.4, -0.1, 0.2], [0.0, 0.3, -0.2]
        fit = analyze_crossover(d, _simulate(d, tau, lam))
        self.assertEqual(fit.df, 0)
        self.assertIsNone(fit.sigma2)
        for a in range(3):
            self.assertAlmostEqual(fit.direct[a], tau[a] - sum(tau) / 3, delta=1e-9)

    def test_not_estimable_designs_are_refused(self) -> None:
        """Designs whose effects are aliased are refused.

        References:
            [EQ-MEAS-DOE-031]. No mathematical equation is evaluated.

        """
        d = williams_design(2)
        with self.assertRaises(ValueError):
            analyze_crossover(d, [[1.0, 2.0], [2.0, 1.0]])
        same = CrossoverDesign(3, ((0, 1, 2),) * 4)
        with self.assertRaises(ValueError):
            analyze_crossover(same, [[1.0, 2.0, 3.0]] * 4)
        d4 = williams_design(4)
        with self.assertRaises(ValueError):
            analyze_crossover(d4, [[1.0] * 4] * 3)
        with self.assertRaises(ValueError):
            analyze_crossover(d4, [[1.0, 2.0, 3.0, math.nan]] * 4)


def _is_irreducible_by_roots(p: int, modulus: tuple[int, ...]) -> bool:
    """Check that a degree 2 or 3 polynomial has no root in GF(p).

    Args:
        p: Prime.
        modulus: Coefficients from the constant term upwards.

    Returns:
        ``True`` when no element of GF(p) is a root (irreducible for degree
        two and three).

    References:
        [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

    """
    return all(sum(c * x**i for i, c in enumerate(modulus)) % p != 0 for x in range(p))


class FiniteFieldAndMolsTests(unittest.TestCase):
    """GF(q) tables and complete sets of orthogonal Latin squares."""

    def test_irreducible_polynomials(self) -> None:
        """The stated polynomials have no root, hence are irreducible.

        References:
            [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

        """
        for q in (4, 8, 9):
            f = finite_field(q)
            self.assertEqual(f.characteristic**f.degree, q)
            self.assertEqual(len(f.modulus), f.degree + 1)
            self.assertEqual(f.modulus[-1], 1)
            self.assertTrue(_is_irreducible_by_roots(f.characteristic, f.modulus))

    def test_field_tables(self) -> None:
        """Every nonzero element has an inverse; the group is cyclic.

        References:
            [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

        """
        for q in (2, 3, 4, 5, 7, 8, 9):
            f = finite_field(q)
            for a in range(1, q):
                self.assertEqual(f.multiply(a, f.inverse(a)), 1)
            orders = []
            for a in range(1, q):
                x, n = a, 1
                while x != 1:
                    x, n = f.multiply(x, a), n + 1
                orders.append(n)
            self.assertIn(q - 1, orders)
            with self.assertRaises(ValueError):
                f.inverse(0)

    def test_gf4_values_match_existing_construction(self) -> None:
        """GF(4): 2 * 2 = 3, 2 * 3 = 1, 3 * 3 = 2 as in EQ-MEAS-DOE-018.

        References:
            [EQ-MEAS-DOE-018], [EQ-MEAS-DOE-032].

        """
        f = finite_field(4)
        self.assertEqual(f.multiply(2, 2), 3)
        self.assertEqual(f.multiply(2, 3), 1)
        self.assertEqual(f.multiply(3, 3), 2)
        self.assertEqual(f.add(2, 3), 1)

    def test_mols_complete_sets_by_pair_counting(self) -> None:
        """A complete set has n - 1 Latin squares, every pair giving n^2 pairs.

        References:
            [EQ-MEAS-DOE-032]. Counting done here by a separate loop.

        """
        for n in (3, 4, 5, 7, 8, 9):
            sq = mols(n)
            self.assertEqual(len(sq), n - 1)
            for s in sq:
                rows = {tuple(r) for r in s}
                self.assertEqual(len(rows), n)
                for i in range(n):
                    self.assertEqual(sorted(s[i]), list(range(n)))
                    self.assertEqual(sorted(s[k][i] for k in range(n)), list(range(n)))
            for a, b in itertools.combinations(range(n - 1), 2):
                pairs = set()
                for i in range(n):
                    for j in range(n):
                        pairs.add((sq[a][i][j], sq[b][i][j]))
                self.assertEqual(len(pairs), n * n, (n, a, b))
            chk = check_mols(sq)
            self.assertTrue(chk.complete)
            self.assertEqual(len(chk.pair_counts), (n - 1) * (n - 2) // 2)

    def test_graeco_latin_orders_available(self) -> None:
        """Graeco-Latin squares exist for orders 3, 4, 5, 7, 8 and 9.

        References:
            [EQ-MEAS-DOE-032].

        """
        for n in (3, 4, 5, 7, 8, 9):
            a, b = graeco_latin_pair(n)
            self.assertTrue(is_graeco_latin_square(a, b))

    def test_agrees_with_existing_pairs(self) -> None:
        """For orders 3, 4, 5, 7 the pair equals the existing construction.

        References:
            [EQ-MEAS-DOE-018], [EQ-MEAS-DOE-032].

        """
        for n in (3, 4, 5, 7):
            old = orthogonal_latin_squares(n)
            new = mols(n)
            if n == 4:
                self.assertEqual(old, (new[1], new[2]))
            else:
                self.assertEqual(old, (new[0], new[1]))

    def test_refused_orders(self) -> None:
        """Orders 1, 2, 6, 10, 12 are refused with their reasons.

        References:
            [EQ-MEAS-DOE-032].

        """
        with self.assertRaisesRegex(ValueError, "Tarry"):
            mols(6)
        with self.assertRaisesRegex(ValueError, "not constructed"):
            mols(10)
        with self.assertRaisesRegex(ValueError, "not constructed"):
            mols(12)
        for n in (1, 2):
            with self.assertRaisesRegex(ValueError, "no pair"):
                mols(n)
        with self.assertRaises(ValueError):
            mols(0)
        with self.assertRaises(TypeError):
            mols(3.0)  # type: ignore[arg-type]

    def test_order_two_has_no_orthogonal_pair_by_enumeration(self) -> None:
        """Both Latin squares of order 2 are not orthogonal (brute force).

        References:
            [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

        """
        squares = [
            tuple(map(tuple, rows))
            for rows in itertools.product(
                list(itertools.permutations(range(2))), repeat=2
            )
            if is_latin_square(rows)
        ]
        self.assertEqual(len(squares), 2)
        for a, b in itertools.product(squares, repeat=2):
            self.assertFalse(is_graeco_latin_square(a, b))

    def test_check_mols_detects_failures(self) -> None:
        """A repeated square is not orthogonal to itself; ragged input fails.

        References:
            [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

        """
        s = mols(5)[0]
        chk = check_mols([s, s])
        self.assertFalse(chk.orthogonal)
        self.assertEqual(chk.pair_counts[(0, 1)], 5)
        with self.assertRaises(ValueError):
            check_mols([])
        with self.assertRaises(ValueError):
            check_mols([s, mols(3)[0]])


def _matching_exists(blocks: list[frozenset[int]]) -> bool:
    """Brute-force test for a resolution of 3-point blocks on 6 points.

    Args:
        blocks: Blocks of size three on six points.

    Returns:
        Whether the blocks split into disjoint pairs (parallel classes).

    References:
        [EQ-MEAS-DOE-034]. No mathematical equation is evaluated.

    """
    if not blocks:
        return True
    first, rest = blocks[0], blocks[1:]
    for i, other in enumerate(rest):
        if not first & other and _matching_exists(rest[:i] + rest[i + 1 :]):
            return True
    return False


class ResolvabilityTests(unittest.TestCase):
    """Affine planes from MOLS and the resolution search."""

    def test_affine_planes_are_resolvable_designs(self) -> None:
        """Parameters (n^2, n^2 + n, n + 1, n, 1) and n + 1 parallel classes.

        References:
            [EQ-MEAS-DOE-033], [EQ-MEAS-DOE-034].

        """
        for n in (3, 4, 5, 7, 8, 9):
            ap = plane_from_mols(n)
            p = ap.parameters
            self.assertEqual(
                (p.v, p.b, p.r, p.k, p.lam), (n * n, n * n + n, n + 1, n, 1)
            )
            res = resolvability(ap.blocks, ap.v)
            self.assertTrue(res.resolvable, n)
            self.assertEqual(res.parallel_classes, n + 1)
            self.assertEqual(len(res.resolution), n + 1)
            self.assertTrue(check_resolution(ap.blocks, ap.v, res.resolution))
            # the construction order is class by class
            built = tuple(tuple(range(c * n, (c + 1) * n)) for c in range(n + 1))
            self.assertTrue(check_resolution(ap.blocks, ap.v, built))

    def test_every_two_points_on_exactly_one_line(self) -> None:
        """Independent count of pair concurrences (lambda = 1).

        References:
            [EQ-MEAS-DOE-033]. No mathematical equation is evaluated.

        """
        for n in (4, 8, 9):
            ap = plane_from_mols(n)
            for x, y in itertools.combinations(range(n * n), 2):
                self.assertEqual(sum(x in b and y in b for b in ap.blocks), 1)

    def test_check_resolution_rejects_bad_partitions(self) -> None:
        """Classes must partition both blocks and points.

        References:
            [EQ-MEAS-DOE-034]. No mathematical equation is evaluated.

        """
        ap = plane_from_mols(3)
        self.assertFalse(check_resolution(ap.blocks, 9, [(0, 1, 3), (2, 4, 5)]))
        self.assertFalse(check_resolution(ap.blocks, 9, [(0, 1, 2)]))

    def test_design_without_parallel_class_is_not_resolvable(self) -> None:
        """2-(6,3,2) built from one block of each complementary pair.

        No two blocks are disjoint (disjoint triples of six points are
        complements), so there is no parallel class; checked against a
        brute-force search for every admissible choice.

        References:
            [EQ-MEAS-DOE-034].

        """
        triples = [frozenset(c) for c in itertools.combinations(range(6), 3)]
        pairs = [(t, frozenset(range(6)) - t) for t in triples if 0 in t]
        found = 0
        for choice in itertools.product((0, 1), repeat=10):
            blocks = [pairs[i][c] for i, c in enumerate(choice)]
            if all(
                sum(x in b and y in b for b in blocks) == 2
                for x, y in itertools.combinations(range(6), 2)
            ):
                found += 1
                res = resolvability([sorted(b) for b in blocks], 6)
                self.assertFalse(res.resolvable)
                self.assertEqual(res.parallel_classes, 0)
                self.assertFalse(_matching_exists(blocks))
        self.assertGreater(found, 0)

    def test_all_triples_of_six_is_resolvable(self) -> None:
        """All 20 triples of six points split into 10 complementary pairs.

        References:
            [EQ-MEAS-DOE-034].

        """
        blocks = [list(c) for c in itertools.combinations(range(6), 3)]
        res = resolvability(blocks, 6)
        self.assertTrue(res.resolvable)
        self.assertEqual(res.parallel_classes, 10)
        self.assertTrue(check_resolution(blocks, 6, res.resolution))

    def test_parallel_classes_exist_but_blocks_do_not_partition(self) -> None:
        """Nine blocks: rows and columns of a 3 x 3 grid plus copies of R0, R1, C0.

        Classes exist, but the extra copies of R0, R1 and C0 cannot be
        covered: only one class contains R2.

        References:
            [EQ-MEAS-DOE-034].

        """
        row = [[3 * i + j for j in range(3)] for i in range(3)]
        col = [[3 * i + j for i in range(3)] for j in range(3)]
        blocks = [*row, *col, row[0], row[1], col[0]]
        res = resolvability(blocks, 9)
        self.assertFalse(res.resolvable)
        self.assertEqual(res.parallel_classes, 6)
        self.assertIn("partition", res.reason)

    def test_necessary_conditions_and_limits(self) -> None:
        """Fano plane (3 does not divide 7), bad blocks and the search limit.

        References:
            [EQ-MEAS-DOE-034].

        """
        fano = [[0, 1, 2], [0, 3, 4], [0, 5, 6], [1, 3, 5], [1, 4, 6],
                [2, 3, 6], [2, 4, 5]]  # fmt: skip
        res = resolvability(fano, 7)
        self.assertFalse(res.resolvable)
        self.assertIn("does not divide", res.reason)
        with self.assertRaises(ValueError):
            resolvability([[0, 1], [0, 1, 2]], 4)
        with self.assertRaises(ValueError):
            resolvability([[0, 0]], 2)
        with self.assertRaises(ValueError):
            resolvability([[0, 5]], 2)
        with self.assertRaises(ValueError):
            resolvability(plane_from_mols(3).blocks, 9, max_classes=2)


if __name__ == "__main__":
    unittest.main()
