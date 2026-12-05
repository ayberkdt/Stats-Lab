"""Tests for incomplete blocks, Graeco-Latin squares, mixtures and run sheets.

Only one roadmap fixture of work package 07 applies to this module:
FX-07-NIST-EDDY (the stored coefficients, effects and residual SD sequence,
reproduced here through the same factorial analysis that the run sheet
exports). The block designs, Graeco-Latin squares and constrained mixtures
have no stored fixture; their expected numbers are recomputed from the
definitions in the test (hand-worked cases, exact rational enumeration and an
independent exact least-squares solution of the full linear model).

References:
    [EQ-MEAS-DOE-015], [EQ-MEAS-DOE-016], [EQ-MEAS-DOE-017],
    [EQ-MEAS-DOE-018], [EQ-MEAS-DOE-019], [EQ-MEAS-DOE-020],
    [EQ-MEAS-DOE-021], [EQ-MEAS-DOE-022], [REF-NIST-SEMATECH-DOE].

"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import itertools
import math
import unittest
from fractions import Fraction

from uncertis.measurement.design import (
    DIFFERENCE_SETS,
    ExperimentProtocol,
    ProtocolFactor,
    RandomizationRecord,
    affine_plane_bibd,
    all_subsets_bibd,
    analyze_bibd,
    analyze_bibd_plan,
    analyze_graeco_latin_square,
    audit_blocks_ext_randomization,
    bibd_parameters,
    check_bibd,
    check_mixture,
    constrained_mixture_design,
    constrained_mixture_feasibility,
    cyclic_bibd,
    difference_set_bibd,
    extreme_vertices,
    full_factorial,
    is_graeco_latin_square,
    is_latin_square,
    orthogonal_latin_squares,
    randomized_bibd,
    randomized_complete_block,
    randomized_graeco_latin,
    randomized_latin_square,
    run_sheet_csv,
    run_sheet_markdown,
    run_sheet_rows,
    two_level_effects,
)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def exact_rss(columns: list[list[int]], y: list[int]) -> Fraction:
    """Return the residual sum of squares of an exact least-squares fit.

    The normal equations ``X'X b = X'y`` are solved by Gauss-Jordan
    elimination in rational arithmetic; ``X`` must have full column rank.

    Args:
        columns: Columns of the design matrix.
        y: Response.

    Returns:
        ``y'y - b'X'y`` as a ``Fraction``.

    References:
        [EQ-MEAS-DOE-017]. No other equation is evaluated.

    """
    p = len(columns)
    a = [
        [Fraction(sum(u * v for u, v in zip(columns[i], columns[j], strict=True)))
         for j in range(p)]
        + [Fraction(sum(u * v for u, v in zip(columns[i], y, strict=True)))]
        for i in range(p)
    ]  # fmt: skip
    for c in range(p):
        pivot = next(r for r in range(c, p) if a[r][c] != 0)
        a[c], a[pivot] = a[pivot], a[c]
        a[c] = [v / a[c][c] for v in a[c]]
        for r in range(p):
            if r != c and a[r][c] != 0:
                f = a[r][c]
                a[r] = [u - f * v for u, v in zip(a[r], a[c], strict=True)]
    beta = [a[i][p] for i in range(p)]
    xty = [
        Fraction(sum(u * v for u, v in zip(columns[i], y, strict=True)))
        for i in range(p)
    ]
    return Fraction(sum(v * v for v in y)) - sum(
        (b * t for b, t in zip(beta, xty, strict=True)), Fraction(0)
    )


def dummies(labels: list[str]) -> list[list[int]]:
    """Return baseline-coded indicator columns of a classification.

    Args:
        labels: The class of each observation.

    Returns:
        One 0/1 column per class except the first.

    References:
        [EQ-MEAS-DOE-017]. No mathematical equation is evaluated.

    """
    classes = sorted(set(labels))
    return [[int(c == k) for c in labels] for k in classes[1:]]


# ----------------------------------------------------------------- BIBD


class BibdConstructionTests(unittest.TestCase):
    """Construction and the defining conditions of a BIBD."""

    def test_all_subsets_parameters_by_binomials(self) -> None:
        """The 3-subsets of 5 have b = C(5,3), r = C(4,2), lambda = C(3,1)."""
        d = all_subsets_bibd(5, 3)
        p = d.parameters
        self.assertEqual((p.v, p.b, p.r, p.k, p.lam), (5, 10, 6, 3, 3))
        self.assertEqual(
            (p.b, p.r, p.lam), (math.comb(5, 3), math.comb(4, 2), math.comb(3, 1))
        )
        self.assertEqual(p.b * p.k, p.v * p.r)
        self.assertEqual(p.r * (p.k - 1), p.lam * (p.v - 1))

    def test_fano_plane_every_pair_once(self) -> None:
        """The translates of {0,1,3} mod 7 hold every pair of points once."""
        d = cyclic_bibd(7, (0, 1, 3))
        self.assertEqual(len(d.blocks), 7)
        for a, b in itertools.combinations(range(7), 2):
            self.assertEqual(sum(1 for blk in d.blocks if a in blk and b in blk), 1)
        self.assertAlmostEqual(d.efficiency, 7 / 9, places=15)

    def test_listed_difference_sets_satisfy_both_identities(self) -> None:
        """Every listed (v, k, lambda) gives b = v, bk = vr, r(k-1) = lambda(v-1)."""
        for (v, k, lam), base in DIFFERENCE_SETS.items():
            with self.subTest(v=v, k=k, lam=lam):
                self.assertEqual(len(base), k)
                p = difference_set_bibd(v, k, lam).parameters
                self.assertEqual((p.v, p.b, p.k, p.lam), (v, v, k, lam))
                self.assertEqual(p.b * p.k, p.v * p.r)
                self.assertEqual(p.r * (p.k - 1), p.lam * (p.v - 1))
                self.assertEqual(p, bibd_parameters(v, k, lam))

    def test_difference_counts_by_enumeration(self) -> None:
        """Each non-zero residue is a difference of the base block lambda times."""
        for (v, k, lam), base in DIFFERENCE_SETS.items():
            counts = [0] * v
            for a, b in itertools.permutations(base, 2):
                counts[(a - b) % v] += 1
            self.assertEqual(counts[1:], [lam] * (v - 1), msg=str((v, k, lam)))

    def test_affine_planes(self) -> None:
        """The affine plane of order p has (p^2, p^2 + p, p + 1, p, 1)."""
        for p in (2, 3, 5, 7):
            q = affine_plane_bibd(p).parameters
            self.assertEqual(
                (q.v, q.b, q.r, q.k, q.lam), (p * p, p * p + p, p + 1, p, 1)
            )
        with self.assertRaisesRegex(ValueError, "prime"):
            affine_plane_bibd(4)

    def test_unlisted_and_invalid_constructions_refused(self) -> None:
        """A base block that is not a difference set, or an unlisted triple, raises."""
        with self.assertRaisesRegex(ValueError, "not a BIBD"):
            cyclic_bibd(7, (0, 1, 2))
        with self.assertRaisesRegex(ValueError, "no difference set is listed"):
            difference_set_bibd(9, 3, 1)
        with self.assertRaisesRegex(ValueError, "distinct"):
            cyclic_bibd(7, (0, 0, 1))
        with self.assertRaisesRegex(ValueError, "0 .. v - 1"):
            cyclic_bibd(7, (0, 1, 9))
        with self.assertRaises(ValueError):
            all_subsets_bibd(5, 5)
        with self.assertRaises(ValueError):
            all_subsets_bibd(40, 20)

    def test_necessary_conditions(self) -> None:
        """Integer r and b: (6,3,1) has r = 5/2, (8,3,2) has b = 56/3, (7,3,1) r = 3."""
        with self.assertRaisesRegex(ValueError, "r = lambda"):
            bibd_parameters(6, 3, 1)
        with self.assertRaisesRegex(ValueError, "b = v r / k"):
            bibd_parameters(8, 3, 2)
        p = bibd_parameters(7, 3, 1)
        self.assertEqual((p.r, p.b), (3, 7))
        with self.assertRaises(ValueError):
            bibd_parameters(5, 5, 1)

    def test_check_names_each_violation(self) -> None:
        """Each violated condition is named in the diagnostic."""
        ring = check_bibd([[0, 1], [1, 2], [2, 3], [3, 0]])
        self.assertFalse(ring.is_bibd)
        self.assertTrue(any("together unequally" in m for m in ring.violations))
        repeated = check_bibd([[0, 0, 1], [1, 2, 2]])
        self.assertTrue(any("twice" in m for m in repeated.violations))
        sizes = check_bibd([[0, 1], [1, 2, 3]])
        self.assertTrue(any("different sizes" in m for m in sizes.violations))
        unequal_r = check_bibd([[0, 1], [0, 2], [0, 3]])
        self.assertTrue(any("replicated unequally" in m for m in unequal_r.violations))
        complete = check_bibd([[0, 1, 2], [2, 1, 0]])
        self.assertTrue(any("complete" in m for m in complete.violations))
        with self.assertRaises(ValueError):
            check_bibd([])
        self.assertTrue(check_bibd(all_subsets_bibd(4, 2).blocks).is_bibd)


class BibdRandomizationTests(unittest.TestCase):
    """Seeded randomization of a BIBD and its record."""

    def setUp(self) -> None:
        """Build the Fano design and one plan."""
        self.design = difference_set_bibd(7, 3, 1)
        self.plan = randomized_bibd(self.design, 20261202)

    def test_plan_is_a_bibd_with_every_treatment_r_times(self) -> None:
        """Relabelling and permuting blocks keeps the BIBD conditions."""
        blocks = self.plan.blocks_in_run_order()
        found = check_bibd(blocks)
        self.assertTrue(found.is_bibd, msg=str(found.violations))
        self.assertEqual((found.treatments, found.blocks), (7, 7))
        self.assertEqual(len(self.plan.runs), 21)
        self.assertEqual(sorted(r.position for r in self.plan.runs), list(range(21)))
        self.assertEqual(self.plan.block_labels, tuple(f"B{j}" for j in range(1, 8)))
        self.assertEqual(sorted(self.plan.treatment_permutation), list(range(7)))
        self.assertEqual(sorted(self.plan.block_permutation), list(range(7)))

    def test_seed_determinism_and_difference(self) -> None:
        """The same seed gives the same plan; another seed changes the order."""
        again = randomized_bibd(self.design, 20261202)
        self.assertEqual(again.runs, self.plan.runs)
        self.assertEqual(again.record.digest, self.plan.record.digest)
        other = randomized_bibd(self.design, 20261203)
        self.assertNotEqual(other.runs, self.plan.runs)

    def test_record_digest_independent_recomputation_and_audit(self) -> None:
        """The digest equals SHA-256 of the canonical JSON; edits fail the audit."""
        rec = self.plan.record
        text = rec.canonical_json()
        self.assertEqual(rec.digest, hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertTrue(audit_blocks_ext_randomization(rec))
        swapped = (rec.order[1], rec.order[0], *rec.order[2:])
        forged = dataclasses.replace(rec, order=swapped)
        self.assertFalse(audit_blocks_ext_randomization(forged))
        rehashed = RandomizationRecord.create(
            rec.method, rec.seed, rec.parameters, swapped
        )
        self.assertTrue(rehashed.verify())
        self.assertFalse(audit_blocks_ext_randomization(rehashed))

    def test_protocol_audit_accepts_bibd_and_graeco_latin_records(self) -> None:
        """protocols.audit_randomization reproduces both new methods."""
        from uncertis.measurement.design.blocking.protocols import audit_randomization

        self.assertTrue(audit_randomization(self.plan.record))
        square = randomized_graeco_latin(5, 7).record
        self.assertTrue(audit_randomization(square))
        swapped = (square.order[1], square.order[0], *square.order[2:])
        rehashed = RandomizationRecord.create(
            square.method, square.seed, square.parameters, swapped
        )
        self.assertFalse(audit_randomization(rehashed))

    def test_audit_delegates_to_protocol_methods_and_refuses_unknown(self) -> None:
        """A block-plan record is audited by the protocol module; unknown raises."""
        plan = randomized_complete_block(["A", "B"], ["d1", "d2"], 5)
        self.assertTrue(audit_blocks_ext_randomization(plan.record))
        unknown = RandomizationRecord.create("mystery/v1", 1, {}, [("a",)])
        with self.assertRaisesRegex(ValueError, "unknown randomization method"):
            audit_blocks_ext_randomization(unknown)

    def test_label_validation(self) -> None:
        """Label counts must match the design; labels must be distinct text."""
        with self.assertRaisesRegex(ValueError, "needs 7 treatments"):
            randomized_bibd(self.design, 1, treatments=["a", "b", "c"])
        with self.assertRaises(ValueError):
            randomized_bibd(self.design, 1, block_labels=["x"] * 7)
        with self.assertRaises(TypeError):
            randomized_bibd(self.design, 1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            randomized_bibd(self.design, -1)
        named = randomized_bibd(
            self.design,
            3,
            treatments=list("ABCDEFG"),
            block_labels=[f"day{j}" for j in range(7)],
        )
        self.assertEqual({r.treatment for r in named.runs}, set("ABCDEFG"))
        self.assertEqual(named.runs[0].block, "day0")


class BibdAnalysisTests(unittest.TestCase):
    """Intrablock analysis, adjusted means and efficiency factor."""

    def setUp(self) -> None:
        """Use all 3-subsets of four treatments (v = 4, b = 4, r = 3, lambda = 2)."""
        d = all_subsets_bibd(4, 3)
        self.names = "ABCD"
        self.blocks = [[self.names[t] for t in b] for b in d.blocks]
        self.y = [
            [(7 * (3 * j + i) ** 2 + 5 * (3 * j + i)) % 13 + 10 for i in range(3)]
            for j in range(4)
        ]

    def test_efficiency_factor_and_variance_ratio(self) -> None:
        """E = lambda v / (r k) = 8/9 equals v (k-1) / ((v-1) k) and (2/r) / var."""
        res = analyze_bibd(self.blocks, self.y)
        self.assertEqual((res.parameters.v, res.parameters.lam), (4, 2))
        self.assertAlmostEqual(res.efficiency, 8 / 9, places=15)
        self.assertAlmostEqual(res.efficiency, 4 * 2 / (3 * 3), places=15)
        var_unit = 2 * 3 / (2 * 4)  # 2 k / (lambda v), in units of sigma^2
        self.assertAlmostEqual((2 / 3) / var_unit, res.efficiency, places=15)
        self.assertAlmostEqual(
            res.se_difference, math.sqrt(var_unit * res.ms_error), places=14
        )

    def test_matches_exact_full_model_least_squares(self) -> None:
        """SS_E and the adjusted SS_Trt equal the exact fit of blocks + treatments."""
        res = analyze_bibd(self.blocks, self.y)
        flat_block = [f"b{j}" for j in range(4) for _ in range(3)]
        flat_trt = [t for blk in self.blocks for t in blk]
        flat_y = [v for row in self.y for v in row]
        ones = [1] * 12
        full = exact_rss([ones, *dummies(flat_block), *dummies(flat_trt)], flat_y)
        reduced = exact_rss([ones, *dummies(flat_block)], flat_y)
        self.assertAlmostEqual(res.ss_error, float(full), delta=1e-12 * float(full))
        self.assertAlmostEqual(
            res.ss_treatments, float(reduced - full), delta=1e-12 * float(reduced)
        )
        self.assertEqual(res.df_error, 12 - 4 - 4 + 1)
        total = res.ss_blocks + res.ss_treatments + res.ss_error
        self.assertAlmostEqual(total, res.ss_total, delta=1e-10)

    def test_noiseless_additive_response_recovers_effects(self) -> None:
        """A response mu + beta_j + tau_i gives tau exactly and no residual."""
        tau = {"A": 3.0, "B": -1.0, "C": 0.5, "D": -2.5}
        beta = [4.0, -2.0, 1.0, 0.0]
        y = [[50 + beta[j] + tau[t] for t in blk] for j, blk in enumerate(self.blocks)]
        res = analyze_bibd(self.blocks, y)
        for t, eff in zip(res.treatments, res.treatment_effects, strict=True):
            self.assertAlmostEqual(eff, tau[t], places=12)
        self.assertAlmostEqual(sum(res.treatment_effects), 0.0, places=12)
        self.assertLess(res.ss_error, 1e-12 * res.ss_total)
        for t, m in zip(res.treatments, res.adjusted_means, strict=True):
            self.assertAlmostEqual(m, res.grand_mean + tau[t], places=12)

    def test_block_effect_alone_is_not_a_treatment_effect(self) -> None:
        """A block-only response has zero adjusted effects but unequal raw means."""
        beta = [0.0, 6.0, 12.0, 18.0]
        y = [[10 + beta[j]] * 3 for j in range(4)]
        res = analyze_bibd(self.blocks, y)
        for eff in res.treatment_effects:
            self.assertAlmostEqual(eff, 0.0, places=12)
        self.assertGreater(max(res.unadjusted_means) - min(res.unadjusted_means), 3.0)
        self.assertLess(res.ss_treatments, 1e-12 * res.ss_total)

    def test_plan_analysis_follows_label_and_not_position(self) -> None:
        """Responses by execution order are regrouped by block and treatment."""
        plan = randomized_bibd(
            difference_set_bibd(7, 3, 1), 11, treatments=list("ABCDEFG")
        )
        eff = dict(zip("ABCDEFG", (2.0, -1.0, 0.5, 0.0, 1.5, -3.0, 0.0), strict=True))
        beta = {f"B{j + 1}": float(j * j % 5) for j in range(7)}
        y = [20 + beta[r.block] + eff[r.treatment] for r in plan.runs]
        res = analyze_bibd_plan(plan, y)
        for t, e in zip(res.treatments, res.treatment_effects, strict=True):
            self.assertAlmostEqual(e, eff[t] - sum(eff.values()) / 7, places=12)
        with self.assertRaisesRegex(ValueError, "one response per run"):
            analyze_bibd_plan(plan, y[:-1])

    def test_refusals(self) -> None:
        """Non-BIBD blocks, shape mismatches and non-finite responses raise."""
        with self.assertRaisesRegex(ValueError, "not a BIBD"):
            analyze_bibd([["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]], [[1, 2]] * 4)
        with self.assertRaisesRegex(ValueError, "same shape"):
            analyze_bibd(self.blocks, self.y[:-1])
        bad = [list(r) for r in self.y]
        bad[0][0] = math.nan
        with self.assertRaises(ValueError):
            analyze_bibd(self.blocks, bad)


# ------------------------------------------------------------ Graeco-Latin


class GraecoLatinTests(unittest.TestCase):
    """Orthogonal Latin squares, randomization and analysis."""

    def test_prime_orders_and_four_are_orthogonal(self) -> None:
        """The constructed pair is Latin and the n^2 symbol pairs are distinct."""
        for n in (3, 4, 5, 7, 11, 13):
            a, b = orthogonal_latin_squares(n)
            self.assertTrue(is_latin_square(a) and is_latin_square(b), msg=str(n))
            self.assertEqual(
                len({(a[i][j], b[i][j]) for i in range(n) for j in range(n)}), n * n
            )
            self.assertTrue(is_graeco_latin_square(a, b))

    def test_prime_squares_by_formula(self) -> None:
        """Order 5: L1 = (i + j) mod 5 and L2 = (2 i + j) mod 5, recomputed."""
        a, b = orthogonal_latin_squares(5)
        for i, j in itertools.product(range(5), repeat=2):
            self.assertEqual(a[i][j], (i + j) % 5)
            self.assertEqual(b[i][j], (2 * i + j) % 5)

    def test_order_four_by_the_field_of_four_elements(self) -> None:
        """Rows derived by hand from x*x = x + 1: 2*2 = 3, 2*3 = 1, 3*3 = 2."""
        a, b = orthogonal_latin_squares(4)
        self.assertEqual(a, ((0, 1, 2, 3), (2, 3, 0, 1), (3, 2, 1, 0), (1, 0, 3, 2)))
        self.assertEqual(b, ((0, 1, 2, 3), (3, 2, 1, 0), (1, 0, 3, 2), (2, 3, 0, 1)))

    def test_orders_two_and_six_refused_with_reason(self) -> None:
        """No pair of orthogonal Latin squares exists for n = 2 and n = 6."""
        for n in (2, 6):
            with self.assertRaisesRegex(ValueError, f"order {n} exists"):
                orthogonal_latin_squares(n)
            with self.assertRaisesRegex(ValueError, "no Graeco-Latin square"):
                randomized_graeco_latin(n, 1)

    def test_unsupported_orders_refused(self) -> None:
        """Orders without a construction here raise, they do not fall back."""
        for n in (1, 8, 9, 10, 12):
            with self.assertRaisesRegex(ValueError, "not supported"):
                orthogonal_latin_squares(n)
        with self.assertRaises(TypeError):
            orthogonal_latin_squares(3.0)  # type: ignore[arg-type]

    def test_non_orthogonal_pair_is_detected(self) -> None:
        """A square paired with itself is Latin but not Graeco-Latin."""
        a, _ = orthogonal_latin_squares(5)
        self.assertFalse(is_graeco_latin_square(a, a))
        self.assertFalse(is_graeco_latin_square(a, a[:3]))

    def test_randomization_keeps_orthogonality_and_is_reproducible(self) -> None:
        """Permuted squares stay orthogonal over seeds; the record audits."""
        for n in (3, 4, 5, 7):
            for seed in range(8):
                plan = randomized_graeco_latin(n, seed)
                self.assertTrue(is_graeco_latin_square(plan.latin, plan.greek))
                self.assertEqual(plan.latin, randomized_graeco_latin(n, seed).latin)
        plan = randomized_graeco_latin(
            ["a", "b", "c", "d"], 9, greek_labels=list("wxyz")
        )
        self.assertTrue(audit_blocks_ext_randomization(plan.record))
        self.assertEqual(
            set(plan.record.order[0][0].split("/")[1]) & set("wxyz"), {plan.greek[0][0]}
        )
        forged = dataclasses.replace(plan.record, seed=10)
        self.assertFalse(audit_blocks_ext_randomization(forged))
        self.assertNotEqual(
            plan.latin, randomized_graeco_latin(["a", "b", "c", "d"], 10).latin
        )

    def test_label_validation(self) -> None:
        """Counts must match and labels must not contain the cell separator."""
        with self.assertRaisesRegex(ValueError, "same count"):
            randomized_graeco_latin(["a", "b", "c"], 1, greek_labels=["x", "y"])
        with self.assertRaisesRegex(ValueError, "'/'"):
            randomized_graeco_latin(["a/b", "c", "d"], 1)

    def test_anova_matches_exact_full_model(self) -> None:
        """SS_E equals the exact residual of rows + columns + both treatments."""
        n = 5
        latin, greek = orthogonal_latin_squares(n)
        y = [
            [(3 * i * i + 5 * j * j + 7 * i * j) % 11 + 20 for j in range(n)]
            for i in range(n)
        ]
        res = analyze_graeco_latin_square(latin, greek, y)
        cells = list(itertools.product(range(n), repeat=2))
        cols = [
            *dummies([f"r{i}" for i, _ in cells]),
            *dummies([f"c{j}" for _, j in cells]),
            *dummies([f"l{latin[i][j]}" for i, j in cells]),
            *dummies([f"g{greek[i][j]}" for i, j in cells]),
        ]
        flat = [y[i][j] for i, j in cells]
        full = exact_rss([[1] * len(cells), *cols], flat)
        self.assertAlmostEqual(
            res.ss_error, float(full), delta=1e-12 * max(float(full), 1.0)
        )
        self.assertEqual((res.df_effect, res.df_error), (4, 8))
        parts = (
            res.ss_rows + res.ss_columns + res.ss_latin + res.ss_greek + res.ss_error
        )
        self.assertAlmostEqual(parts, res.ss_total, delta=1e-10)

    def test_anova_noiseless_additive_response(self) -> None:
        """An additive response leaves no error and infinite F for active effects."""
        latin, greek = orthogonal_latin_squares(4)
        a = [0.0, 2.0, -1.0, 3.0]
        g = [0.0, 0.0, 0.0, 0.0]
        y = [
            [10 + a[latin[i][j]] + g[greek[i][j]] + i for j in range(4)]
            for i in range(4)
        ]
        res = analyze_graeco_latin_square(latin, greek, y)
        self.assertLess(res.ss_error, 1e-20)
        self.assertEqual(res.f_latin, math.inf)
        self.assertTrue(math.isnan(res.f_greek))
        self.assertEqual(res.df_error, 3)

    def test_anova_refusals(self) -> None:
        """Order 3 has no error degrees of freedom; bad shapes and squares raise."""
        latin, greek = orthogonal_latin_squares(3)
        with self.assertRaisesRegex(ValueError, "n >= 4"):
            analyze_graeco_latin_square(latin, greek, [[1, 2, 3]] * 3)
        a, b = orthogonal_latin_squares(4)
        with self.assertRaisesRegex(ValueError, "orthogonal"):
            analyze_graeco_latin_square(a, a, [[1.0] * 4] * 4)
        with self.assertRaisesRegex(ValueError, "same shape"):
            analyze_graeco_latin_square(a, b, [[1.0] * 4] * 3)


# --------------------------------------------------------- mixtures


def generic_vertices(
    lo: list[Fraction], hi: list[Fraction]
) -> set[tuple[Fraction, ...]]:
    """Enumerate vertices by solving every choice of active constraints.

    This does not use the extreme-vertices construction: it picks ``q - 1`` of
    the ``2 q`` bound constraints, adds ``sum x = 1`` and solves the linear
    system exactly, keeping feasible solutions.

    Args:
        lo: Lower bounds.
        hi: Upper bounds.

    Returns:
        The set of vertices.

    References:
        [EQ-MEAS-DOE-020]. No other equation is evaluated.

    """
    q = len(lo)
    found: set[tuple[Fraction, ...]] = set()
    constraints = [(i, side) for i in range(q) for side in (0, 1)]
    for active in itertools.combinations(constraints, q - 1):
        a = [[Fraction(1)] * q + [Fraction(1)]]
        for i, side in active:
            row = [Fraction(0)] * q
            row[i] = Fraction(1)
            a.append([*row, hi[i] if side else lo[i]])
        try:
            for c in range(q):
                pivot = next(r for r in range(c, q) if a[r][c] != 0)
                a[c], a[pivot] = a[pivot], a[c]
                a[c] = [v / a[c][c] for v in a[c]]
                for r in range(q):
                    if r != c and a[r][c] != 0:
                        f = a[r][c]
                        a[r] = [u - f * v for u, v in zip(a[r], a[c], strict=True)]
        except StopIteration:
            continue
        x = tuple(a[i][q] for i in range(q))
        if all(lo[i] <= x[i] <= hi[i] for i in range(q)):
            found.add(x)
    return found


class ConstrainedMixtureTests(unittest.TestCase):
    """Feasibility, extreme vertices and centroids of bounded mixtures."""

    def test_triangle_from_upper_bounds_one_half(self) -> None:
        """Bounds [0, 1/2] on three components leave the three edge midpoints."""
        d = constrained_mixture_design([0, 0, 0], [0.5, 0.5, 0.5])
        self.assertEqual(
            set(d.vertices), {(0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)}
        )
        self.assertEqual(d.dimension, 2)
        for c in d.overall_centroid:
            self.assertAlmostEqual(c, 1 / 3, places=15)
        self.assertEqual(len(d.facet_centroids), 3)

    def test_hexagon_vertices_and_facet_centroids_by_hand(self) -> None:
        """Upper bound 0.6: six vertices (0.6, 0.4, 0) permuted; facets are edges."""
        d = constrained_mixture_design([0, 0, 0], [0.6, 0.6, 0.6])
        expected = {tuple(p) for p in itertools.permutations((0.6, 0.4, 0.0))}
        self.assertEqual(set(d.vertices), expected)
        self.assertEqual(len(d.vertices), 6)
        for c in d.overall_centroid:
            self.assertAlmostEqual(c, 1 / 3, places=15)
        by_key = {(f.component, f.side): f for f in d.facet_centroids}
        self.assertEqual(len(by_key), 6)
        lower0 = by_key[(0, "lower")].centroid
        upper0 = by_key[(0, "upper")].centroid
        for got, want in zip(lower0, (0.0, 0.5, 0.5), strict=True):
            self.assertAlmostEqual(got, want, places=15)
        for got, want in zip(upper0, (0.6, 0.2, 0.2), strict=True):
            self.assertAlmostEqual(got, want, places=15)
        self.assertEqual(by_key[(0, "upper")].n_vertices, 2)

    def test_lower_bounds_only_is_a_shrunken_simplex(self) -> None:
        """Lower bound 0.1 on three components: vertices (0.8, 0.1, 0.1) permuted."""
        d = constrained_mixture_design([0.1] * 3, [1, 1, 1])
        found = {tuple(round(x, 12) for x in v) for v in d.vertices}
        self.assertEqual(found, {(0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8)})
        self.assertEqual(len(d.facet_centroids), 3)

    def test_vertices_agree_with_generic_enumeration(self) -> None:
        """Extreme vertices equal the exact active-set enumeration."""
        cases = [
            ([0.1, 0.2, 0.05, 0.0], [0.5, 0.6, 0.4, 0.3]),
            ([0.0, 0.1, 0.2], [0.7, 0.5, 0.45]),
            ([0.05, 0.1, 0.15, 0.1, 0.0], [0.4, 0.5, 0.3, 0.35, 0.25]),
            ([0.2, 0.2], [0.8, 0.9]),
        ]
        for lo_f, hi_f in cases:
            lo = [Fraction(repr(x)) for x in lo_f]
            hi = [Fraction(repr(x)) for x in hi_f]
            with self.subTest(lo=lo_f, hi=hi_f):
                d = constrained_mixture_design(lo_f, hi_f)
                self.assertEqual(set(d.vertices_exact), generic_vertices(lo, hi))
                check_mixture(d.vertices)
                for v in d.vertices_exact:
                    self.assertEqual(sum(v), 1)
                    self.assertTrue(
                        all(a <= x <= b for a, x, b in zip(lo, v, hi, strict=True))
                    )
                self.assertEqual(d.vertices, extreme_vertices(lo_f, hi_f))

    def test_overall_centroid_is_vertex_average(self) -> None:
        """The centroid is the exact mean of the vertices and is feasible."""
        lo_f, hi_f = [0.1, 0.2, 0.05, 0.0], [0.5, 0.6, 0.4, 0.3]
        d = constrained_mixture_design(lo_f, hi_f)
        n = len(d.vertices_exact)
        for i in range(4):
            mean = sum(v[i] for v in d.vertices_exact) / n
            self.assertAlmostEqual(d.overall_centroid[i], float(mean), places=15)
        check_mixture([d.overall_centroid])
        points = d.design_points()
        self.assertIn(d.overall_centroid, points)
        self.assertEqual(len(points), len(set(points)))

    def test_feasibility_and_effective_bounds(self) -> None:
        """Hand-worked tightening: U_1 = 0.9 becomes 1 - (0.1 + 0.1) = 0.8."""
        v = constrained_mixture_feasibility([0.1, 0.1, 0.1], [0.9, 0.5, 0.5])
        self.assertTrue(v.feasible)
        self.assertAlmostEqual(v.effective_upper[0], 0.8, places=15)
        self.assertAlmostEqual(v.effective_upper[1], 0.5, places=15)
        self.assertAlmostEqual(v.effective_lower[0], 0.1, places=15)  # max(0.1, 0.0)
        self.assertAlmostEqual(v.effective_lower[1], 0.1, places=15)

    def test_infeasible_and_malformed_bounds_refused(self) -> None:
        """Sums outside [1], inverted or out-of-range bounds and size limits raise."""
        low = constrained_mixture_feasibility([0.6, 0.6], [0.7, 0.7])
        self.assertFalse(low.feasible)
        self.assertIn("above 1", low.messages[0])
        high = constrained_mixture_feasibility([0.0, 0.0], [0.3, 0.3])
        self.assertIn("below 1", high.messages[0])
        with self.assertRaisesRegex(ValueError, "infeasible mixture bounds"):
            constrained_mixture_design([0.6, 0.6], [0.7, 0.7])
        with self.assertRaisesRegex(ValueError, "infeasible mixture bounds"):
            extreme_vertices([0.0, 0.0], [0.3, 0.3])
        with self.assertRaisesRegex(ValueError, "lower <= upper"):
            constrained_mixture_feasibility([0.5, 0.1], [0.4, 0.9])
        with self.assertRaisesRegex(ValueError, "lower <= upper"):
            constrained_mixture_feasibility([-0.1, 0.0], [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "same length"):
            constrained_mixture_feasibility([0.0], [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "components are supported"):
            constrained_mixture_feasibility([0.0] * 15, [1.0] * 15)
        with self.assertRaises(TypeError):
            constrained_mixture_feasibility([True, 0.0], [1.0, 1.0])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            constrained_mixture_feasibility([math.nan, 0.0], [1.0, 1.0])

    def test_degenerate_regions(self) -> None:
        """A point when lower bounds sum to one; a segment with a fixed component."""
        point = constrained_mixture_design([0.5, 0.3, 0.2], [0.9, 0.9, 0.9])
        self.assertEqual(point.vertices, ((0.5, 0.3, 0.2),))
        self.assertEqual((point.dimension, point.facet_centroids), (0, ()))
        segment = constrained_mixture_design([0.0, 0.0, 0.2], [0.8, 0.8, 0.2])
        self.assertEqual(segment.dimension, 1)
        self.assertEqual(set(segment.vertices), {(0.0, 0.8, 0.2), (0.8, 0.0, 0.2)})
        self.assertEqual(len(segment.facet_centroids), 2)

    def test_exact_arithmetic_has_no_rounding_trap(self) -> None:
        """Bounds 0.1 + 0.2 + 0.7 sum to exactly 1, so the region is one point."""
        d = constrained_mixture_design([0.1, 0.2, 0.7], [0.5, 0.5, 0.9])
        self.assertEqual(d.vertices, ((0.1, 0.2, 0.7),))
        fractions = constrained_mixture_design([Fraction(1, 3)] * 3, [1, 1, 1])
        self.assertEqual(fractions.vertices_exact, ((Fraction(1, 3),) * 3,))


# -------------------------------------------------------------- run sheets


def block_protocol(
    plan_record: RandomizationRecord,
    treatments: list[str],
    blocks: list[str],
    name: str = "Catalyst | blocks",
) -> ExperimentProtocol:
    """Build a protocol around a block-plan record.

    Args:
        plan_record: Randomization record of the plan.
        treatments: Treatment labels.
        blocks: Block labels.
        name: Protocol name.

    Returns:
        The protocol with the record attached.

    References:
        [EQ-MEAS-DOE-022]. No mathematical equation is evaluated.

    """
    return ExperimentProtocol(
        name=name,
        factors=(
            ProtocolFactor("treatment", tuple(treatments)),
            ProtocolFactor("block", tuple(blocks), role="block"),
        ),
        response="yield (g)",
        analysis="intrablock analysis of variance",
        blocking=("block",),
        randomization_restriction="within blocks",
        randomization=plan_record,
    )  # fmt: skip


class RunSheetTests(StoredValueMixin):
    """CSV and Markdown run sheets that carry the protocol fingerprint."""

    def setUp(self) -> None:
        """Build a BIBD plan and its protocol."""
        self.plan = randomized_bibd(
            difference_set_bibd(7, 3, 1), 7, treatments=list("ABCDEFG")
        )
        self.protocol = block_protocol(
            self.plan.record, list("ABCDEFG"), list(self.plan.block_labels)
        )

    def test_csv_round_trip_with_independent_fingerprint(self) -> None:
        """CSV rows equal the plan; each carries SHA-256 of the canonical JSON."""
        rows = list(csv.reader(io.StringIO(run_sheet_csv(self.protocol))))
        self.assertEqual(
            rows[0],
            ["protocol_fingerprint", "run", "block", "treatment",
             "actual_setting", "response", "notes"],
        )  # fmt: skip
        body = rows[1:]
        self.assertEqual(len(body), 21)
        digest = hashlib.sha256(
            self.protocol.canonical_json().encode("utf-8")
        ).hexdigest()
        for n, (row, run) in enumerate(zip(body, self.plan.runs, strict=True)):
            self.assertEqual(row[0], digest)
            self.assertEqual(row[1:4], [str(n + 1), run.block, run.treatment])
            self.assertEqual(row[4:], ["", "", ""])
        self.assertEqual(self.protocol.fingerprint(), digest)

    def test_markdown_header_and_table(self) -> None:
        """The Markdown names the fingerprint, seed and digest and lists every run."""
        md = run_sheet_markdown(self.protocol)
        self.assertTrue(md.endswith("\n"))
        self.assertIn(f"`{self.protocol.fingerprint()}`", md)
        self.assertIn(f"`{self.plan.record.digest}`", md)
        self.assertIn("- Seed: 7", md)
        self.assertIn("# Run sheet: Catalyst \\| blocks", md)
        table = [ln for ln in md.splitlines() if ln.startswith("|")]
        self.assertEqual(len(table), 2 + 21)
        self.assertEqual(
            table[0], "| run | block | treatment | actual_setting | response | notes |"
        )
        first = self.plan.runs[0]
        self.assertTrue(
            table[2].startswith(f"| 1 | {first.block} | {first.treatment} |")
        )

    def test_amendment_changes_fingerprint_in_the_sheet(self) -> None:
        """An amended protocol exports a different fingerprint and the same runs."""
        amended = dataclasses.replace(
            self.protocol, version=2, amendment_reason="block B3 spoiled, rerun"
        )
        a = run_sheet_rows(self.protocol)
        b = run_sheet_rows(amended)
        self.assertNotEqual(a[1][0], b[1][0])
        self.assertEqual([r[1:] for r in a], [r[1:] for r in b])

    def test_complete_block_latin_and_graeco_layouts(self) -> None:
        """Each supported method has its own columns and run counts."""
        rcb = randomized_complete_block(["A", "B", "C"], ["d1", "d2"], 3)
        rows = run_sheet_rows(block_protocol(rcb.record, ["A", "B", "C"], ["d1", "d2"]))
        self.assertEqual(rows[0][2:4], ("block", "treatment"))
        self.assertEqual(len(rows) - 1, 6)
        sq = randomized_latin_square(["A", "B", "C"], 4)
        lat = ExperimentProtocol(
            "Latin", (ProtocolFactor("treatment", ("A", "B", "C")),), "y", "ANOVA",
            randomization_restriction="latin square rows and columns",
            randomization=sq.record,
        )  # fmt: skip
        lrows = run_sheet_rows(lat)
        self.assertEqual(lrows[0][2:5], ("row", "column", "treatment"))
        self.assertEqual(
            [r[2:4] for r in lrows[1:4]], [("1", "1"), ("1", "2"), ("1", "3")]
        )
        self.assertEqual(
            [r[4] for r in lrows[1:]], [c for row in sq.square for c in row]
        )
        gl = randomized_graeco_latin(5, 6)
        gp = ExperimentProtocol(
            "GL", (ProtocolFactor("latin", gl.latin_labels),), "y", "ANOVA",
            randomization_restriction="latin square rows and columns",
            randomization=gl.record,
        )  # fmt: skip
        grows = run_sheet_rows(gp)
        self.assertEqual(grows[0][2:6], ("row", "column", "latin", "greek"))
        self.assertEqual(len(grows) - 1, 25)
        self.assertEqual((grows[7][4], grows[7][5]), (gl.latin[1][1], gl.greek[1][1]))

    def test_refusals(self) -> None:
        """No record, an edited record or an unknown method gives ValueError."""
        bare = dataclasses.replace(self.protocol, randomization=None)
        with self.assertRaisesRegex(ValueError, "no randomization record"):
            run_sheet_csv(bare)
        rec = self.plan.record
        swapped = (rec.order[1], rec.order[0], *rec.order[2:])
        forged = dataclasses.replace(
            self.protocol, randomization=dataclasses.replace(rec, order=swapped)
        )
        with self.assertRaisesRegex(ValueError, "fails its audit"):
            run_sheet_markdown(forged)
        unknown = dataclasses.replace(
            self.protocol,
            randomization=RandomizationRecord.create("mystery/v1", 1, {}, [("a",)]),
        )
        with self.assertRaisesRegex(ValueError, "unknown randomization method"):
            run_sheet_rows(unknown)

    def test_fx_07_nist_eddy_stored_numbers(self) -> None:
        """FX-07-NIST-EDDY: coefficients, effects and the residual SD sequence."""
        y = [1.7, 4.57, 0.55, 3.39, 1.51, 4.59, 0.67, 4.29]
        fit = two_level_effects(full_factorial(3), y, "ABC")
        for term, text in {
            "I": "2.65875", "A": "1.55125", "B": "-0.43375", "C": "0.10625",
            "AB": "0.06375", "AC": "0.12375", "BC": "0.14875", "ABC": "0.07125",
        }.items():  # fmt: skip
            self.assertStored(fit.coefficients[term], text)
        for term, text in {
            "A": "3.1025", "B": "-0.8675", "C": "0.2125", "AB": "0.1275",
            "AC": "0.2475", "BC": "0.2975", "ABC": "0.1425",
        }.items():  # fmt: skip
            self.assertStored(fit.effects[term], text)
        stored = [
            "1.74106",
            "0.572724",
            "0.30429",
            "0.267371",
            "0.233408",
            "0.191213",
            "0.180312",
        ]
        self.assertEqual(len(fit.residual_sd_sequence), len(stored))
        for actual, text in zip(fit.residual_sd_sequence, stored, strict=True):
            self.assertStored(actual, text)
        self.assertAlmostEqual(fit.effects["A"], 2 * fit.coefficients["A"], places=14)


if __name__ == "__main__":
    unittest.main()
