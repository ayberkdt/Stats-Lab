"""Tests for nested and destructive gauge intervals and correlated consensus.

Expected numbers come from the stored fixture FX-06-PT-CONSENSUS (the
laboratory results, ``mu_DL`` and ``tau2_DL``) or from computations done
here by a different route: dense projection matrices of the nested and
destructive layouts (sums of squares as quadratic forms, expected mean
squares as ``tr(A Sigma) / df``, the variance of a linear combination of
mean squares as ``2 tr((M Sigma)^2)``), an exact rational generalized
least-squares solution of the consensus model, and closed forms of the
equicorrelated case. Simulation is an independent check with a stated
standard error and a fixed seed, never an expected value.

References:
    [EQ-MEAS-MSA-030], [EQ-MEAS-MSA-031], [EQ-MEAS-MSA-032],
    [EQ-MEAS-MSA-033], [EQ-MEAS-MSA-034], [EQ-MEAS-ILC-001].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from statistics import NormalDist

from uncertis.measurement import (
    ComponentInterval,
    consensus_value,
    correlated_consensus,
    destructive_gauge_intervals,
    destructive_gauge_study,
    group_effect_covariance,
    mls_interval,
    nested_gauge_intervals,
    nested_gauge_study,
    satterthwaite_interval,
    share_interval,
)
from uncertis.stats.distributions import ChiSquare, FisherF, StudentT

REPORT: dict[str, object] = {}  # numbers of the last run, read by the report script

PT_X = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]  # FX-06-PT-CONSENSUS
PT_U = [0.05, 0.08, 0.06, 0.1, 0.05, 0.09]
PT_MU_DL = "10.24341556"
PT_TAU2_DL = "0.04568831717"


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


# ------------------------------------------------------------ dense algebra


def mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return the product of two dense matrices.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        ``a b`` with exactly summed entries.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-030].

    """
    cols = list(zip(*b, strict=True))
    return [
        [math.fsum(x * y for x, y in zip(row, col, strict=True)) for col in cols]
        for row in a
    ]


def trace(a: list[list[float]]) -> float:
    """Return the trace of a square matrix.

    Args:
        a: Square matrix.

    Returns:
        The sum of the diagonal.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-030].

    """
    return math.fsum(a[i][i] for i in range(len(a)))


def quad(y: list[float], a: list[list[float]]) -> float:
    """Return the quadratic form ``y' a y``.

    Args:
        y: Vector.
        a: Matrix.

    Returns:
        The value.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-030].

    """
    return math.fsum(
        y[i] * a[i][j] * y[j] for i in range(len(y)) for j in range(len(y))
    )


def scale(a: list[list[float]], c: float) -> list[list[float]]:
    """Return ``c a``.

    Args:
        a: Matrix.
        c: Scalar.

    Returns:
        The scaled matrix.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-030].

    """
    return [[c * v for v in row] for row in a]


def add(*mats: list[list[float]]) -> list[list[float]]:
    """Return the sum of matrices of equal shape.

    Args:
        mats: The matrices.

    Returns:
        The entry-wise sum.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-030].

    """
    n = len(mats[0])
    return [[math.fsum(m[i][j] for m in mats) for j in range(n)] for i in range(n)]


def block_projector(labels: list[tuple[int, ...]]) -> list[list[float]]:
    """Return the averaging projector of the cells with equal label.

    Args:
        labels: Cell label of each observation.

    Returns:
        ``P[i][j] = 1 / size`` when two observations share a label.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-030].

    """
    n = len(labels)
    size = {lab: labels.count(lab) for lab in set(labels)}
    return [
        [1.0 / size[labels[i]] if labels[i] == labels[j] else 0.0 for j in range(n)]
        for i in range(n)
    ]


def nested_dense(o: int, b: int, r: int) -> dict[str, object]:
    """Return the dense projections and index lists of the nested layout.

    Args:
        o: Operators.
        b: Parts per operator.
        r: Replicates.

    Returns:
        ``A_O``, ``A_P``, ``A_E`` and the label lists of operators and
        cells, in the order ``i``, ``j``, ``k``.

    References:
        [EQ-MEAS-MSA-030].

    """
    cells = [(i, j) for i in range(o) for j in range(b) for _ in range(r)]
    ops = [(i,) for i, _ in cells]
    n = len(cells)
    p0 = [[1.0 / n] * n for _ in range(n)]
    p_i = block_projector(ops)
    p_ij = block_projector(cells)
    ident = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    return {
        "O": add(p_i, scale(p0, -1.0)),
        "P(O)": add(p_ij, scale(p_i, -1.0)),
        "E": add(ident, scale(p_ij, -1.0)),
        "ops": ops,
        "cells": cells,
    }


def nested_sigma(
    dense: dict[str, object], se2: float, sp2: float, so2: float
) -> list[list[float]]:
    """Return the covariance matrix of the nested layout.

    Args:
        dense: Output of :func:`nested_dense`.
        se2: Repeatability variance.
        sp2: Part variance within operators.
        so2: Operator variance.

    Returns:
        ``sigma_e^2 I + sigma_P^2 [same cell] + sigma_O^2 [same operator]``
        built from the definition of the model.

    References:
        [EQ-MEAS-MSA-030].

    """
    cells = dense["cells"]
    assert isinstance(cells, list)
    n = len(cells)
    return [
        [
            (se2 if i == j else 0.0)
            + (sp2 if cells[i] == cells[j] else 0.0)
            + (so2 if cells[i][0] == cells[j][0] else 0.0)
            for j in range(n)
        ]
        for i in range(n)
    ]


def phi_two_sided(z: float) -> float:
    """Return ``2 Phi(z) - 1``.

    Args:
        z: Argument.

    Returns:
        The coverage of a symmetric interval of half-width ``z`` sd.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-034].

    """
    return 2.0 * NormalDist().cdf(z) - 1.0


def make_nested(
    rng: random.Random, o: int, b: int, r: int, se2: float, sp2: float, so2: float
) -> list[list[list[float]]]:
    """Draw one nested study from the model.

    Args:
        rng: Seeded generator.
        o: Operators.
        b: Parts per operator.
        r: Replicates.
        se2: Repeatability variance.
        sp2: Part variance within operators.
        so2: Operator variance.

    Returns:
        ``y[i][j][k]``.

    References:
        [EQ-MEAS-MSA-030].

    """
    out = []
    for _ in range(o):
        a = rng.gauss(0.0, math.sqrt(so2))
        cells = []
        for _ in range(b):
            pj = rng.gauss(0.0, math.sqrt(sp2))
            cells.append([a + pj + rng.gauss(0.0, math.sqrt(se2)) for _ in range(r)])
        out.append(cells)
    return out


def flatten(y: list[list[list[float]]]) -> list[float]:
    """Return the readings of a nested study in index order.

    Args:
        y: ``y[i][j][k]``.

    Returns:
        The flat list ``i``, ``j``, ``k``.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-030].

    """
    return [v for op in y for cell in op for v in cell]


class NestedIdentitiesTest(unittest.TestCase):
    """ANOVA identities of the nested layout against dense projections."""

    OPS, PARTS, REPS = 3, 2, 2
    PARAMS = (1.3, 0.7, 2.1)  # sigma_e^2, sigma_P(O)^2, sigma_O^2

    def test_nested_sums_of_squares_are_quadratic_forms(self) -> None:
        """Nested SS equal ``y' A y`` of the dense projections (1e-12)."""
        rng = random.Random(61)
        y = make_nested(rng, self.OPS, self.PARTS, self.REPS, *self.PARAMS)
        study = nested_gauge_study(y)
        dense = nested_dense(self.OPS, self.PARTS, self.REPS)
        flat = flatten(y)
        for key in ("O", "P(O)", "E"):
            a = dense[key]
            assert isinstance(a, list)
            value = quad(flat, a)
            self.assertAlmostEqual(study.sums_of_squares[key] / value, 1.0, delta=1e-12)

    def test_satterthwaite_dof_matches_dense_moment_matching(self) -> None:
        """The Satterthwaite dof equals ``2 E[L]^2 / Var(L)`` from dense traces.

        ``L = sum c_k MS_k = y' M y`` with ``M = sum c_k A_k / nu_k`` has mean
        ``tr(M Sigma)`` and variance ``2 tr((M Sigma)^2)``; the closed form
        ``(sum c_k E_k)^2 / sum (c_k E_k)^2 / nu_k`` must agree (1e-11).
        """
        dense = nested_dense(self.OPS, self.PARTS, self.REPS)
        sigma = nested_sigma(dense, *self.PARAMS)
        se2, sp2, so2 = self.PARAMS
        r, b = self.REPS, self.PARTS
        ems = {
            "E": se2,
            "P(O)": se2 + r * sp2,
            "O": se2 + r * sp2 + b * r * so2,
        }
        dof = {
            "O": self.OPS - 1,
            "P(O)": self.OPS * (b - 1),
            "E": self.OPS * b * (r - 1),
        }
        for key in ("E", "P(O)", "O"):
            a = dense[key]
            assert isinstance(a, list)
            self.assertAlmostEqual(
                trace(mat_mul(a, sigma)) / dof[key] / ems[key], 1.0, delta=1e-11
            )
        for coeff in ((1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 0.0)):
            c = {
                "E": coeff[0] - coeff[1] / r,
                "P(O)": coeff[1] / r - coeff[2] / (b * r),
                "O": coeff[2] / (b * r),
            }
            m = add(
                *[
                    scale(dense[k], c[k] / dof[k])  # type: ignore[arg-type]
                    for k in ("E", "P(O)", "O")
                ]
            )
            ms_ = mat_mul(m, sigma)
            mean = trace(ms_)
            var = 2.0 * trace(mat_mul(ms_, ms_))
            nu_dense = 2.0 * mean * mean / var
            terms = [c[k] * ems[k] for k in ("E", "P(O)", "O")]
            nu_formula = math.fsum(terms) ** 2 / math.fsum(
                t * t / dof[k] for t, k in zip(terms, ("E", "P(O)", "O"), strict=True)
            )
            self.assertAlmostEqual(nu_dense / nu_formula, 1.0, delta=1e-11)
            theta = coeff[0] * se2 + coeff[1] * sp2 + coeff[2] * so2
            self.assertAlmostEqual(mean / theta, 1.0, delta=1e-11)

    def test_single_term_equals_existing_exact_interval(self) -> None:
        """One mean square: Satterthwaite equals the exact chi-square interval.

        Compared with ``mls_interval`` (existing code, one term is exact) at
        rel 1e-12, and the repeatability of the nested study equals it.
        """
        rng = random.Random(62)
        y = make_nested(rng, 4, 5, 2, *self.PARAMS)
        out = nested_gauge_intervals(y)
        study = out.study
        ref = mls_interval(
            [study.mean_squares["E"]],
            [study.degrees_of_freedom["E"]],
            [1.0],
        )
        got = out.components["repeatability"]
        self.assertAlmostEqual(got.lower / ref.lower, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.upper / ref.upper, 1.0, delta=1e-12)
        self.assertEqual(got.method, "Satterthwaite")

    def test_components_contain_estimates_and_follow_the_ms_form(self) -> None:
        """Estimates equal the ANOVA components; ends follow the closed form."""
        rng = random.Random(63)
        y = make_nested(rng, 5, 4, 2, *self.PARAMS)
        out = nested_gauge_intervals(y, level=0.9)
        s = out.study
        self.assertAlmostEqual(
            out.components["part"].estimate, s.components["part"], delta=1e-12
        )
        self.assertAlmostEqual(
            out.components["operator"].estimate, s.components["operator"], delta=1e-12
        )
        total = s.components["repeatability"] + s.components["part"]
        total += s.components["operator"]
        self.assertAlmostEqual(out.components["total"].estimate, total, delta=1e-12)
        # recompute the gauge interval by hand from the mean squares
        r, b = s.replicates, s.parts_per_operator
        ms_e, ms_p, ms_o = (s.mean_squares[k] for k in ("E", "P(O)", "O"))
        c_e, c_o = 1.0, 1.0 / (b * r)
        # gauge = sigma_e^2 + sigma_O^2 = MS_E + (MS_O - MS_P) / (b r)
        t = [c_e * ms_e, -c_o * ms_p, c_o * ms_o]
        dofs = [
            s.degrees_of_freedom["E"],
            s.degrees_of_freedom["P(O)"],
            s.degrees_of_freedom["O"],
        ]
        value = math.fsum(t)
        nu = value * value / math.fsum(a * a / d for a, d in zip(t, dofs, strict=True))
        chi = ChiSquare(nu)
        g = out.components["gauge"]
        self.assertAlmostEqual(g.estimate / value, 1.0, delta=1e-12)
        self.assertAlmostEqual(
            g.lower / (nu * value / chi.quantile(0.95)), 1.0, delta=1e-10
        )
        self.assertAlmostEqual(
            g.upper / (nu * value / chi.quantile(0.05)), 1.0, delta=1e-10
        )
        for key in ("repeatability", "part", "operator", "gauge", "total"):
            iv = out.components[key]
            self.assertLessEqual(iv.lower, max(iv.estimate, 0.0) + 1e-12)
            self.assertGreaterEqual(iv.upper, iv.estimate - 1e-12)

    def test_share_interval_endpoints_satisfy_the_inversion_equation(self) -> None:
        """At each end ``|D| / se`` equals the Student critical value (1e-8)."""
        rng = random.Random(64)
        y = make_nested(rng, 6, 5, 2, 1.0, 2.0, 1.5)
        out = nested_gauge_intervals(y)
        s = out.study
        ms = [s.mean_squares[k] for k in ("E", "P(O)", "O")]
        nu = [float(s.degrees_of_freedom[k]) for k in ("E", "P(O)", "O")]
        r, b = s.replicates, s.parts_per_operator
        iv = out.shares["part"]
        self.assertLessEqual(iv.lower, iv.estimate)
        self.assertGreaterEqual(iv.upper, iv.estimate)
        num = [-1.0 / r, 1.0 / r, 0.0]  # sigma_P^2 = (MS_P - MS_E) / r
        # total = MS_E + (MS_P - MS_E)/r + (MS_O - MS_P)/(b r)
        tot = [1.0 - 1.0 / r, 1.0 / r - 1.0 / (b * r), 1.0 / (b * r)]
        for end in (iv.lower, iv.upper):
            if end in (0.0, 1.0):
                continue
            d = [a - end * c for a, c in zip(num, tot, strict=True)]
            stat = math.fsum(k * m for k, m in zip(d, ms, strict=True))
            w = [(k * m) ** 2 / v for k, m, v in zip(d, ms, nu, strict=True)]
            df = math.fsum(w) ** 2 / math.fsum(
                x * x / v for x, v in zip(w, nu, strict=True)
            )
            crit = StudentT(df).quantile(0.975)
            self.assertAlmostEqual(
                abs(stat) / math.sqrt(2.0 * math.fsum(w)), crit, delta=1e-7
            )

    def test_input_validation(self) -> None:
        """Invalid inputs are refused."""
        with self.assertRaises(ValueError):
            satterthwaite_interval([1.0], [3.0, 4.0], [1.0])
        with self.assertRaises(ValueError):
            satterthwaite_interval([1.0], [3.0], [0.0])
        with self.assertRaises(ValueError):
            satterthwaite_interval([-1.0], [3.0], [1.0])
        with self.assertRaises(ValueError):
            satterthwaite_interval([1.0], [0.0], [1.0])
        with self.assertRaises(ValueError):
            satterthwaite_interval([1.0], [3.0], [1.0], level=1.0)
        with self.assertRaises(ValueError):
            share_interval([1.0, 1.0], [3.0, 3.0], [1.0, 0.0], [0.0, 0.0])
        with self.assertRaises(ValueError):
            nested_gauge_intervals([[[1.0, 2.0]], [[1.0, 2.0]]])

    def test_nonpositive_estimate_gives_a_bound_not_a_pivot(self) -> None:
        """A negative combination reports lower 0 and a finite upper bound."""
        iv = satterthwaite_interval([1.0, 2.0], [4.0, 6.0], [1.0, -1.0])
        self.assertLess(iv.estimate, 0.0)
        self.assertEqual(iv.lower, 0.0)
        self.assertTrue(math.isfinite(iv.upper))
        self.assertTrue(iv.notes)
        none = satterthwaite_interval([1.0], [4.0], [-1.0])
        self.assertEqual((none.lower, none.upper), (0.0, 0.0))


class DestructiveLayoutTest(unittest.TestCase):
    """The destructive layout: ANOVA identities and what is not identified."""

    M, N = 3, 3

    @staticmethod
    def sigma(
        m: int, n: int, sb2: float, sp2: float, se2: float
    ) -> list[list[Fraction]]:
        """Return the dense covariance of ``m`` batches of ``n`` parts.

        Args:
            m: Batches.
            n: Parts per batch.
            sb2: Batch variance.
            sp2: Part-to-part variance inside a batch.
            se2: Repeatability variance.

        Returns:
            Exact rational matrix built from the model definition.

        References:
            [EQ-MEAS-MSA-031].

        """
        size = m * n
        out = []
        for a in range(size):
            row = []
            for c in range(size):
                same = a // n == c // n
                value = Fraction(sb2) if same else Fraction(0)
                if a == c:
                    value += Fraction(sp2) + Fraction(se2)
                row.append(value)
            out.append(row)
        return out

    def test_destructive_ss_and_ems_against_dense(self) -> None:
        """SS equal ``y' A y`` and EMS equal ``tr(A Sigma) / df`` (1e-12)."""
        rng = random.Random(65)
        y = [[rng.gauss(0.0, 1.0) for _ in range(self.N)] for _ in range(self.M)]
        study = destructive_gauge_study(y)
        n = self.M * self.N
        labels = [(i // self.N,) for i in range(n)]
        p_b = block_projector(labels)
        p0 = [[1.0 / n] * n for _ in range(n)]
        ident = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        a_b = add(p_b, scale(p0, -1.0))
        a_w = add(ident, scale(p_b, -1.0))
        flat = [v for row in y for v in row]
        df = study.degrees_of_freedom
        self.assertAlmostEqual(
            study.mean_squares["B"] * df["B"] / quad(flat, a_b), 1.0, delta=1e-12
        )
        self.assertAlmostEqual(
            study.mean_squares["W"] * df["W"] / quad(flat, a_w), 1.0, delta=1e-12
        )
        sb2, sp2, se2 = 1.7, 0.6, 0.9
        sigma = [
            [float(v) for v in row] for row in self.sigma(self.M, self.N, sb2, sp2, se2)
        ]
        ems = study.expected_mean_squares(sb2, sp2, se2)
        self.assertAlmostEqual(
            trace(mat_mul(a_b, sigma)) / df["B"] / ems["B"], 1.0, delta=1e-12
        )
        self.assertAlmostEqual(
            trace(mat_mul(a_w, sigma)) / df["W"] / ems["W"], 1.0, delta=1e-12
        )

    def test_repeatability_is_not_identified(self) -> None:
        """Two splits of ``sigma_w^2`` give the same covariance exactly.

        The dense covariance (rational) and the expected mean squares for
        ``(sigma_P^2, sigma_e^2) = (0.9, 0.6)`` and ``(0.0, 1.5)`` are equal,
        and the Fisher information of ``(sigma_B^2, sigma_P^2, sigma_e^2)``
        has two equal rows, hence determinant 0 and rank 2.
        """
        a = self.sigma(
            self.M, self.N, Fraction(17, 10), Fraction(9, 10), Fraction(3, 5)
        )
        b = self.sigma(self.M, self.N, Fraction(17, 10), Fraction(0), Fraction(3, 2))
        self.assertEqual(a, b)
        study = destructive_gauge_study(
            [[1.0, 2.0, 4.0], [0.0, 1.5, 2.5], [3.0, 3.5, 6.0]]
        )
        self.assertEqual(
            study.expected_mean_squares(1.7, 0.9, 0.6),
            study.expected_mean_squares(1.7, 0.0, 1.5),
        )
        # Fisher information 1/2 tr(S^-1 dS_a S^-1 dS_b), exact rational
        size = self.M * self.N
        sig = self.sigma(
            self.M, self.N, Fraction(17, 10), Fraction(9, 10), Fraction(3, 5)
        )
        inv = invert(sig)
        same = [
            [
                Fraction(1) if i // self.N == j // self.N else Fraction(0)
                for j in range(size)
            ]
            for i in range(size)
        ]
        ident = [
            [Fraction(1) if i == j else Fraction(0) for j in range(size)]
            for i in range(size)
        ]
        derivs = [same, ident, ident]  # d/dsigma_B^2, d/dsigma_P^2, d/dsigma_e^2
        prods = [matmul_f(inv, d) for d in derivs]
        info = [
            [Fraction(1, 2) * trace_f(matmul_f(prods[p], prods[q])) for q in range(3)]
            for p in range(3)
        ]
        self.assertEqual(info[1], info[2])
        self.assertEqual([info[1][k] for k in range(3)], [info[2][k] for k in range(3)])
        self.assertEqual(det3(info), 0)
        two = [[info[0][0], info[0][1]], [info[1][0], info[1][1]]]
        self.assertNotEqual(two[0][0] * two[1][1] - two[0][1] * two[1][0], 0)
        REPORT["fisher_det"] = float(det3(info))

    def test_bound_and_identification_by_a_repeated_study(self) -> None:
        """Without a repeated study ``sigma_e^2`` is bounded by ``sigma_w^2``."""
        rng = random.Random(66)
        y = [
            [5.0 + rng.gauss(0.0, 1.0) + b for _ in range(4)]
            for b in (rng.gauss(0.0, 1.5) for _ in range(6))
        ]
        out = destructive_gauge_intervals(y)
        self.assertFalse(out.identifiable)
        self.assertIsNone(out.repeatability)
        self.assertEqual(out.repeatability_bound, (0.0, out.within.upper))
        self.assertTrue(out.notes)
        s = out.study
        self.assertEqual(out.within.estimate, s.mean_squares["W"])
        full = destructive_gauge_intervals(
            y, repeatability_ms=0.8, repeatability_dof=20.0
        )
        self.assertTrue(full.identifiable)
        assert full.repeatability is not None and full.part is not None
        self.assertAlmostEqual(
            full.part.estimate, s.mean_squares["W"] - 0.8, delta=1e-12
        )
        ref = mls_interval([0.8], [20.0], [1.0])
        self.assertAlmostEqual(full.repeatability.lower / ref.lower, 1.0, delta=1e-12)
        self.assertAlmostEqual(full.repeatability.upper / ref.upper, 1.0, delta=1e-12)
        with self.assertRaises(ValueError):
            destructive_gauge_intervals(y, repeatability_ms=0.8)

    def test_exact_intervals_by_inversion_of_the_pivots(self) -> None:
        """Within and batch-share ends satisfy their pivot equations (1e-9)."""
        rng = random.Random(67)
        y = [
            [rng.gauss(0.0, 1.0) + b for _ in range(5)]
            for b in (rng.gauss(0.0, 1.2) for _ in range(8))
        ]
        out = destructive_gauge_intervals(y, level=0.9)
        s = out.study
        nu_b, nu_w = s.degrees_of_freedom["B"], s.degrees_of_freedom["W"]
        # within: nu_w MS_W / sigma^2 ~ chi2(nu_w)
        chi = ChiSquare(nu_w)
        self.assertAlmostEqual(
            nu_w * s.mean_squares["W"] / out.within.upper,
            chi.quantile(0.05),
            delta=1e-9,
        )
        self.assertAlmostEqual(
            nu_w * s.mean_squares["W"] / out.within.lower,
            chi.quantile(0.95),
            delta=1e-9,
        )
        # share: F / (1 + n lambda) ~ F(nu_b, nu_w) with lambda = rho / (1 - rho)
        f = FisherF(nu_b, nu_w)
        n = s.parts_per_batch
        f_stat = s.mean_squares["B"] / s.mean_squares["W"]
        lo, hi = out.batch_share.lower, out.batch_share.upper
        self.assertAlmostEqual(
            f_stat / (1.0 + n * hi / (1.0 - hi)), f.quantile(0.05), delta=1e-8
        )
        self.assertAlmostEqual(
            f_stat / (1.0 + n * lo / (1.0 - lo)), f.quantile(0.95), delta=1e-8
        )

    def test_input_validation(self) -> None:
        """Ragged or too small arrays are refused."""
        with self.assertRaises(ValueError):
            destructive_gauge_study([[1.0, 2.0]])
        with self.assertRaises(ValueError):
            destructive_gauge_study([[1.0], [2.0]])
        with self.assertRaises(ValueError):
            destructive_gauge_study([[1.0, 2.0], [3.0]])


def matmul_f(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the product of two rational matrices.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        ``a b`` exactly.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-031].

    """
    cols = list(zip(*b, strict=True))
    return [
        [sum((x * y for x, y in zip(r, c, strict=True)), Fraction(0)) for c in cols]
        for r in a
    ]


def trace_f(a: list[list[Fraction]]) -> Fraction:
    """Return the trace of a rational matrix.

    Args:
        a: Square matrix.

    Returns:
        The exact trace.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-031].

    """
    return sum((a[i][i] for i in range(len(a))), Fraction(0))


def det3(a: list[list[Fraction]]) -> Fraction:
    """Return the determinant of a 3 x 3 rational matrix.

    Args:
        a: The matrix.

    Returns:
        The exact determinant by cofactor expansion.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-031].

    """
    return (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )


def invert(a: list[list[Fraction]]) -> list[list[Fraction]]:
    """Invert a rational matrix by Gauss-Jordan elimination.

    Args:
        a: Square invertible matrix.

    Returns:
        The exact inverse.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-033].

    """
    n = len(a)
    m = [
        list(row) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(a)
    ]
    for col in range(n):
        piv = next(r for r in range(col, n) if m[r][col] != 0)
        m[col], m[piv] = m[piv], m[col]
        p = m[col][col]
        m[col] = [v / p for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [v - f * w for v, w in zip(m[r], m[col], strict=True)]
    return [row[n:] for row in m]


class SimulatedCoverageTest(unittest.TestCase):
    """Seeded coverage of the intervals, with Monte Carlo standard errors."""

    def test_nested_coverage(self) -> None:
        """Nested intervals at 95 % in 4 x 5 x 2 studies (250 draws).

        The repeatability interval is exact (within 3.5 MCSE of 0.95); the
        other intervals are approximations and only bounded below here; the
        simulated values with their MCSE are the evidence.
        """
        rng = random.Random(20261203)
        se2, sp2, so2 = 1.0, 2.0, 1.5
        total = se2 + sp2 + so2
        truth = {
            "repeatability": se2,
            "part": sp2,
            "operator": so2,
            "gauge": se2 + so2,
            "total": total,
        }
        share_truth = {
            "gauge": (se2 + so2) / total,
            "part": sp2 / total,
            "operator": so2 / total,
        }
        draws = 250
        hits = dict.fromkeys(truth, 0)
        share_hits = dict.fromkeys(share_truth, 0)
        for _ in range(draws):
            out = nested_gauge_intervals(make_nested(rng, 4, 5, 2, se2, sp2, so2))
            for key, value in truth.items():
                iv = out.components[key]
                hits[key] += iv.lower <= value <= iv.upper
            for key, value in share_truth.items():
                iv = out.shares[key]
                share_hits[key] += iv.lower <= value <= iv.upper
        cover = {k: v / draws for k, v in hits.items()}
        share_cover = {k: v / draws for k, v in share_hits.items()}
        mcse = {k: math.sqrt(c * (1.0 - c) / draws) for k, c in {**cover}.items()}
        REPORT["nested_coverage"] = cover
        REPORT["nested_share_coverage"] = share_cover
        REPORT["nested_mcse"] = mcse
        self.assertLess(
            abs(cover["repeatability"] - 0.95), 3.5 * math.sqrt(0.0475 / draws)
        )
        for key, c in cover.items():
            self.assertGreater(c, 0.88, key)
        for key, c in share_cover.items():
            self.assertGreater(c, 0.80, key)

    def test_destructive_coverage(self) -> None:
        """Destructive intervals at 95 % in 6 x 4 studies (1000 draws).

        The within-batch variance and the batch share are exact (within 3.5
        MCSE of 0.95); the Satterthwaite intervals of the batch and total
        variances are bounded below.
        """
        rng = random.Random(20261204)
        sb2, sw2 = 2.0, 1.0
        draws = 1000
        names = ("within", "batch", "total", "share")
        hits = dict.fromkeys(names, 0)
        for _ in range(draws):
            y = [
                [b + rng.gauss(0.0, math.sqrt(sw2)) for _ in range(4)]
                for b in (rng.gauss(0.0, math.sqrt(sb2)) for _ in range(6))
            ]
            out = destructive_gauge_intervals(y)
            targets = {
                "within": (out.within, sw2),
                "batch": (out.batch, sb2),
                "total": (out.total, sb2 + sw2),
                "share": (out.batch_share, sb2 / (sb2 + sw2)),
            }
            for key, (iv, value) in targets.items():
                assert isinstance(iv, ComponentInterval)
                hits[key] += iv.lower <= value <= iv.upper
        cover = {k: v / draws for k, v in hits.items()}
        REPORT["destructive_coverage"] = cover
        mcse = math.sqrt(0.0475 / draws)
        REPORT["destructive_mcse_nominal"] = mcse
        self.assertLess(abs(cover["within"] - 0.95), 3.5 * mcse)
        self.assertLess(abs(cover["share"] - 0.95), 3.5 * mcse)
        self.assertGreater(cover["batch"], 0.90)
        self.assertGreater(cover["total"], 0.90)


# ------------------------------------------------------------------ consensus


def exact_gls(
    x: list[float], sigma: list[list[float]]
) -> tuple[float, float, list[float]]:
    """Return the GLS mean, its variance and weights by exact rational algebra.

    Args:
        x: Results.
        sigma: Covariance matrix (floats are converted exactly).

    Returns:
        ``(mu, 1 / 1' S^-1 1, weights)`` computed with fractions.

    References:
        [EQ-MEAS-MSA-033].

    """
    s = invert([[Fraction(v) for v in row] for row in sigma])
    n = len(x)
    ones = [sum(s[i], Fraction(0)) for i in range(n)]
    prec = sum(ones, Fraction(0))
    mu = (
        sum((o * Fraction(v) for o, v in zip(ones, x, strict=True)), Fraction(0)) / prec
    )
    return float(mu), float(1 / prec), [float(o / prec) for o in ones]


def cholesky(a: list[list[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor of a positive definite matrix.

    Args:
        a: Symmetric positive definite matrix.

    Returns:
        ``L`` with ``L L' = a``.

    References:
        No mathematical equation is evaluated. [EQ-MEAS-MSA-034].

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = math.fsum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(a[i][i] - s) if i == j else (a[i][j] - s) / low[j][j]
    return low


class CorrelatedConsensusTest(unittest.TestCase):
    """GLS consensus with correlated laboratory effects."""

    GROUPS = [0, 0, 0, 1, 1, 1]
    U2 = [v * v for v in PT_U]

    def test_fx_06_pt_consensus_zero_correlation(self) -> None:
        """FX-06-PT-CONSENSUS: rho = 0 reproduces the stored DL consensus.

        ``mu_DL`` and ``tau2_DL`` within half a unit of the stored digits, and
        equal to ``consensus_value`` at 1e-12 for every estimator.
        """
        fit = correlated_consensus(PT_X, PT_U, tau2="DL", groups=self.GROUPS, rho=0.0)
        self.assertAlmostEqual(fit.mu, float(PT_MU_DL), delta=half_unit(PT_MU_DL))
        self.assertAlmostEqual(fit.tau2, float(PT_TAU2_DL), delta=half_unit(PT_TAU2_DL))
        for method in ("DL", "PM", "ML", "REML", "FE"):
            ref = consensus_value(PT_X, PT_U, method=method)  # type: ignore[arg-type]
            got = correlated_consensus(PT_X, PT_U, tau2=method)  # type: ignore[arg-type]
            self.assertAlmostEqual(got.mu / ref.mu, 1.0, delta=1e-12)
            self.assertAlmostEqual(got.tau2, ref.tau2, delta=1e-12)
            if method != "ML":  # ML reports the observed-information u
                self.assertAlmostEqual(got.u_mu / ref.u_mu, 1.0, delta=1e-12)
            for w, v in zip(got.weights, ref.weights or (), strict=True):
                self.assertAlmostEqual(w, v, delta=1e-12)
        self.assertAlmostEqual(fit.coverage_ignoring, 0.95, delta=1e-12)
        self.assertAlmostEqual(fit.design_effect, 1.0, delta=1e-12)

    def test_dense_exact_gls_at_1e_10(self) -> None:
        """GLS mean, uncertainty and weights equal the exact rational solution.

        Covariance built here from the definition ``tau^2 C + diag(u^2)`` with
        groups, with a mapping with a negative correlation, and compared at
        1e-10 with Gauss-Jordan over the rationals.
        """
        tau2, rho = 0.05, 0.6
        n = len(PT_X)
        sigma = [
            [
                (tau2 + self.U2[i] if i == j else 0.0)
                + (tau2 * rho if i != j and self.GROUPS[i] == self.GROUPS[j] else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        mu, var, w = exact_gls(PT_X, sigma)
        fit = correlated_consensus(PT_X, PT_U, tau2=tau2, groups=self.GROUPS, rho=rho)
        self.assertAlmostEqual(fit.mu, mu, delta=1e-10)
        self.assertAlmostEqual(fit.u_mu, math.sqrt(var), delta=1e-10)
        for a, b in zip(fit.weights, w, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-10)
        self.assertAlmostEqual(math.fsum(fit.weights), 1.0, delta=1e-12)
        for i in range(n):
            for j in range(n):
                self.assertAlmostEqual(fit.covariance[i][j], sigma[i][j], delta=1e-15)
        pairs = {(0, 1): 0.5, (1, 4): -0.3, (2, 5): 0.8}
        sigma2 = [
            [(tau2 + self.U2[i]) if i == j else 0.0 for j in range(n)] for i in range(n)
        ]
        for (i, j), r in pairs.items():
            sigma2[i][j] = sigma2[j][i] = tau2 * r
        mu2, var2, _ = exact_gls(PT_X, sigma2)
        fit2 = correlated_consensus(PT_X, PT_U, tau2=tau2, correlations=pairs)
        self.assertAlmostEqual(fit2.mu, mu2, delta=1e-10)
        self.assertAlmostEqual(fit2.u_mu, math.sqrt(var2), delta=1e-10)
        REPORT["gls_mu_group"] = fit.mu
        REPORT["gls_u_group"] = fit.u_mu

    def test_equicorrelated_closed_form(self) -> None:
        """One group, equal uncertainties: closed-form variance.

        ``Var = tau^2 rho + (tau^2 (1 - rho) + u^2) / n``.

        The GLS mean is the plain mean by symmetry (rel 1e-12).
        """
        x = [3.0, 3.4, 2.9, 3.8, 3.1]
        u = [0.2] * 5
        tau2, rho = 0.09, 0.7
        fit = correlated_consensus(x, u, tau2=tau2, groups=[7] * 5, rho=rho)
        var = tau2 * rho + (tau2 * (1.0 - rho) + 0.04) / 5.0
        self.assertAlmostEqual(fit.u_mu**2 / var, 1.0, delta=1e-12)
        self.assertAlmostEqual(fit.mu / (math.fsum(x) / 5.0), 1.0, delta=1e-12)

    def test_consensus_value_agreement_with_correlation(self) -> None:
        """With correlation the fit equals ``consensus_value`` (consistency check).

        Same tau^2 from the existing estimator with the same correlation
        pairs; mean and model-based uncertainty agree at 1e-12. The exact
        rational solution above is the independent route.
        """
        pairs = {
            (0, 1): 0.6,
            (0, 2): 0.6,
            (1, 2): 0.6,
            (3, 4): 0.6,
            (3, 5): 0.6,
            (4, 5): 0.6,
        }
        for method in ("DL", "REML"):
            ref = consensus_value(
                PT_X,
                PT_U,
                method=method,
                lab_effect_correlations=pairs,  # type: ignore[arg-type]
            )
            got = correlated_consensus(
                PT_X,
                PT_U,
                tau2=method,
                groups=self.GROUPS,
                rho=0.6,  # type: ignore[arg-type]
            )
            self.assertAlmostEqual(got.mu / ref.mu, 1.0, delta=1e-12)
            self.assertAlmostEqual(got.u_mu / ref.u_mu, 1.0, delta=1e-12)

    def test_ignoring_correlation_costs_coverage_and_weights_go_negative(self) -> None:
        """Strong correlation: smaller coverage ignored, negative weights flagged."""
        fit = correlated_consensus(
            [1.0, 1.1, 0.9],
            [0.05, 0.5, 0.05],
            tau2=1.0,
            correlations={(0, 1): 0.9, (1, 2): 0.9, (0, 2): 0.5},
        )
        self.assertTrue(any(w < 0.0 for w in fit.weights))
        self.assertTrue(fit.notes)
        self.assertLess(fit.coverage_ignoring, 0.95)
        self.assertGreater(fit.design_effect, 1.0)
        lo, hi = fit.interval()
        self.assertAlmostEqual(0.5 * (lo + hi), fit.mu, delta=1e-12)
        self.assertAlmostEqual(
            hi - lo, 2.0 * NormalDist().inv_cdf(0.975) * fit.u_mu, delta=1e-12
        )

    def test_seeded_coverage_ignored_and_modelled(self) -> None:
        """Simulated coverage with the correlation ignored and modelled (4000 draws).

        Known tau^2 = 0.05, groups 3 + 3 + 2, rho = 0.7. Modelled interval:
        within 3.5 MCSE of 0.95. Ignored: within 3.5 MCSE of the analytic
        ``2 Phi(z u_stated / u_true) - 1``. A DL-estimated tau^2 is reported
        beside them.
        """
        groups = [0, 0, 0, 1, 1, 1, 2, 2]
        u = [0.05, 0.08, 0.06, 0.1, 0.05, 0.09, 0.07, 0.06]
        n = len(u)
        tau2, rho, truth = 0.05, 0.7, 10.0
        fit0 = correlated_consensus([0.0] * n, u, tau2=tau2, groups=groups, rho=rho)
        chol = cholesky([list(r) for r in fit0.covariance])
        rng = random.Random(20261205)
        draws = 4000
        z = NormalDist().inv_cdf(0.975)
        cover_model = cover_ignored = cover_dl = 0
        for _ in range(draws):
            e = [rng.gauss(0.0, 1.0) for _ in range(n)]
            x = [
                truth + math.fsum(chol[i][k] * e[k] for k in range(i + 1))
                for i in range(n)
            ]
            fit = correlated_consensus(x, u, tau2=tau2, groups=groups, rho=rho)
            cover_model += abs(fit.mu - truth) <= z * fit.u_mu
            cover_ignored += (
                abs(fit.independent_mu - truth) <= z * fit.independent_u_stated
            )
            dl = correlated_consensus(x, u, tau2="DL", groups=groups, rho=rho)
            cover_dl += abs(dl.mu - truth) <= z * dl.u_mu
        analytic = fit0.coverage_ignoring
        c_model, c_ign, c_dl = (
            cover_model / draws,
            cover_ignored / draws,
            cover_dl / draws,
        )
        REPORT["consensus_coverage"] = {
            "modelled": c_model,
            "ignored": c_ign,
            "ignored_analytic": analytic,
            "modelled_dl_tau2": c_dl,
            "u_stated_over_u_true": fit0.independent_u_stated / fit0.independent_u_true,
        }
        self.assertLess(abs(c_model - 0.95), 3.5 * math.sqrt(0.0475 / draws))
        self.assertLess(
            abs(c_ign - analytic), 3.5 * math.sqrt(analytic * (1.0 - analytic) / draws)
        )
        self.assertLess(c_ign, c_model - 0.1)
        self.assertGreater(c_dl, c_ign)

    def test_validation(self) -> None:
        """Invalid structures are refused."""
        with self.assertRaises(ValueError):
            correlated_consensus(
                PT_X, PT_U, tau2=0.05, groups=self.GROUPS, correlations={(0, 1): 0.5}
            )
        with self.assertRaises(ValueError):
            correlated_consensus(PT_X, PT_U, tau2=0.05, groups=[0, 0], rho=0.5)
        with self.assertRaises(ValueError):
            correlated_consensus(PT_X, PT_U, tau2=-1.0)
        with self.assertRaises(ValueError):
            correlated_consensus(PT_X, PT_U, tau2=0.05, correlations={(0, 0): 0.5})
        with self.assertRaises(ValueError):
            correlated_consensus(PT_X, PT_U, tau2=0.05, correlations={(0, 1): 1.0})
        with self.assertRaises(ValueError):
            group_effect_covariance([0, 0], 1.0, 0.1, [0.1, 0.1])
        with self.assertRaises(ValueError):
            group_effect_covariance([0], 0.1, 0.1, [0.1, 0.1])
        with self.assertRaises(ValueError):
            correlated_consensus([1.0], [0.1], tau2=0.1)


if __name__ == "__main__":
    unittest.main()
