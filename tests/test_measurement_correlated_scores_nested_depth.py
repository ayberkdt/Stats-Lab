"""Tests for correlated proficiency scores and nested REML of any depth (ADR-0287).

Fixture ``FX-06-PT-CONSENSUS`` supplies the stored consensus values and scores
of the diagonal case; ``FX-06-NIST-NESTED`` supplies the stored level-2
standard deviation 0.03617 of the probe-2362 study, which the REML repeatability of
the balanced three-stage layout of daily means must reproduce. Every other
number is recomputed by a route that does not share the code under test:

- the consensus, its weights, the covariance of every result with it and the
  variance of every deviation are compared with exact rational arithmetic
  (``fractions.Fraction``) on the full covariance, the variance of a
  deviation as ``(e_i - w)' S (e_i - w)``;
- the diagonal case is compared with
  :func:`uncertis.measurement.proficiency_scores` and
  :func:`uncertis.measurement.zeta_score`;
- the restricted likelihood, score and information of a nested layout of four
  and five stages are compared with dense ``N x N`` formulas built here from
  the readings' index paths (Cholesky and Gauss-Jordan written in this
  file), the score with central differences, the information with the
  covariance of the score over seeded data sets, the fit with a
  Nelder-Mead maximisation of the dense likelihood and with the balanced
  moment estimators, and the three-stage case with
  :func:`uncertis.measurement.fit_nested_reml`.

Simulation is a check within a few Monte Carlo standard errors and never an
expected value.

References:
    [EQ-MEAS-MSA-070], [EQ-MEAS-MSA-071], [EQ-MEAS-MSA-072],
    [EQ-MEAS-MSA-073], [EQ-MEAS-MSA-074], [EQ-MEAS-MSA-075],
    [EQ-MEAS-MSA-076].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from uncertis.measurement import (
    consensus_value,
    fit_nested_depth_reml,
    fit_nested_reml,
    joint_consensus,
    joint_score_study,
    joint_scores,
    multistage_nested_study,
    nested_depth_reml_study,
    nested_depth_restricted_loglik,
    nested_depth_score_information,
    nested_reml_study,
    nested_restricted_loglik,
    nested_score_information,
    participant_covariance,
    proficiency_scores,
    shared_standard_covariance,
    stated_covariance,
    zeta_score,
)

MPC61 = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "external"
    / "nist"
    / "MPC61.DAT"
)

X = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]  # FX-06-PT-CONSENSUS
U = [0.05, 0.08, 0.06, 0.1, 0.05, 0.09]  # FX-06-PT-CONSENSUS
SIGMA_PT = 0.2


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


def rel(a: float, b: float) -> float:
    """Return ``|a - b| / (1 + |b|)``.

    Args:
        a: Computed value.
        b: Reference value.

    Returns:
        The scaled difference.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    return abs(a - b) / (1.0 + abs(b))


# ------------------------------------------------ exact rational reference


def exact_solve(a: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    """Solve ``a x = b`` by Gauss-Jordan elimination in rational arithmetic.

    Args:
        a: Square matrix of fractions.
        b: Right-hand side.

    Returns:
        The exact solution.

    References:
        [EQ-MEAS-MSA-070]. No mathematical equation is evaluated.

    """
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[piv] = m[piv], m[c]
        inv = 1 / m[c][c]
        m[c] = [v * inv for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return [m[i][n] for i in range(n)]


def exact_gls(
    x: list[float], cov: list[list[float]], tau2: float
) -> tuple[Fraction, Fraction, list[Fraction], list[list[Fraction]]]:
    """Return the exact GLS consensus, its variance, weights and ``S``.

    Args:
        x: Reported values.
        cov: Joint covariance of the stated uncertainties.
        tau2: Dark variance on the diagonal.

    Returns:
        ``(mu, variance, weights, S)`` as fractions.

    References:
        [EQ-MEAS-MSA-070]. No mathematical equation is evaluated.

    """
    n = len(x)
    s = [
        [Fraction(cov[i][j]) + (Fraction(tau2) if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    g = exact_solve(s, [Fraction(1)] * n)
    total = sum(g)
    w = [v / total for v in g]
    mu = sum(wi * Fraction(xi) for wi, xi in zip(w, x, strict=True))
    return mu, 1 / total, w, s


def exact_deviation_variance(
    s: list[list[Fraction]], a: list[Fraction], i: int, dark_removed: Fraction
) -> Fraction:
    """Return ``Var(x_i - a' x)`` as ``(e_i - a)' S (e_i - a)``.

    Args:
        s: Covariance ``S`` of the results.
        a: Weights of the assigned value.
        i: Laboratory.
        dark_removed: Variance to take off the diagonal element ``S_ii``
            (``tau^2`` for the stated-uncertainty convention).

    Returns:
        The exact variance minus ``dark_removed``.

    References:
        [EQ-MEAS-MSA-071]. No mathematical equation is evaluated.

    """
    n = len(a)
    d = [(1 if k == i else 0) - a[k] for k in range(n)]
    q = sum(d[p] * s[p][r] * d[r] for p in range(n) for r in range(n))
    return q - dark_removed


# ----------------------------------------------------- joint covariances

GROUPS = ["A", "A", "A", "B", "B", None]
SHARED = {"A": 0.08, "B": 0.05}
UOWN = [0.05, 0.08, 0.06, 0.1, 0.05, 0.09]
COV_SHARED = [list(r) for r in shared_standard_covariance(UOWN, SHARED, GROUPS)]


class JointConsensusTests(StoredValueMixin):
    """Consensus and scores under a joint covariance."""

    def test_fx_06_pt_consensus_diagonal_weighted_mean(self) -> None:
        """FX-06-PT-CONSENSUS: the diagonal weighted mean 10.15581079."""
        fit = joint_consensus(X, stated_covariance(U))
        self.assertStored(fit.mu, "10.15581079")
        w = [1 / v**2 for v in U]
        self.assertLess(
            rel(fit.mu, sum(a * b for a, b in zip(w, X, strict=True)) / sum(w)), 1e-12
        )
        self.assertLess(rel(fit.u_mu, 1 / math.sqrt(sum(w))), 1e-12)

    def test_fx_06_pt_consensus_diagonal_random_effects_means(self) -> None:
        """FX-06-PT-CONSENSUS: mu_DL 10.24341556 and mu_PM 10.24617279."""
        cov = stated_covariance(U)
        self.assertStored(joint_consensus(X, cov, tau2=0.04568831717).mu, "10.24341556")
        self.assertStored(joint_consensus(X, cov, tau2=0.06190607542).mu, "10.24617279")

    def test_fx_06_pt_consensus_scores_of_the_score_case(self) -> None:
        """FX-06-PT-CONSENSUS: z 1.4, zeta 2.599734734 and E_n 1.299867367."""
        out = joint_scores(
            X,
            stated_covariance(U),
            SIGMA_PT,
            assigned=10.2,
            u_assigned=0.04,
            coverage_factor=2.0,
        )
        s = out.scores[3]
        self.assertLess(rel(s.z, (10.48 - 10.2) / 0.2), 1e-12)
        self.assertStored(s.zeta, "2.599734734")
        self.assertStored(s.e_n, "1.299867367")
        self.assertLess(rel(s.e_n, s.zeta / 2.0), 1e-12)
        self.assertEqual(
            (s.z_decision, s.zeta_decision), ("satisfactory", "questionable")
        )

    def test_diagonal_scores_equal_the_existing_scores_with_participant_covariance(
        self,
    ) -> None:
        """A diagonal covariance gives the scores of ``proficiency_scores``."""
        fit = consensus_value(X, U, method="FE")
        out = joint_scores(X, stated_covariance(U), SIGMA_PT, coverage_factor=2.0)
        worst = 0.0
        for i, s in enumerate(out.scores):
            ref = proficiency_scores(
                X[i],
                U[i],
                fit.mu,
                fit.u_mu,
                SIGMA_PT,
                covariance=participant_covariance(fit, i),
            )
            for a, b in ((s.z, ref.z), (s.zeta, ref.zeta), (s.e_n, ref.e_n)):
                worst = max(worst, abs(a - b) / abs(b))
            self.assertLess(abs(s.covariance - ref.covariance) / ref.covariance, 1e-12)
        self.assertLess(worst, 1e-12)
        self.assertLess(rel(out.assigned, fit.mu), 1e-12)

    def test_diagonal_scores_with_dark_variance_equal_the_existing_scores(self) -> None:
        """With ``tau^2`` the model variance equals the existing one."""
        fit = consensus_value(X, U, method="DL")
        self.assertGreater(fit.tau2, 0.0)
        out = joint_scores(
            X, stated_covariance(U), SIGMA_PT, tau2=fit.tau2, include_dark=True
        )
        self.assertLess(rel(out.assigned, fit.mu), 1e-12)
        for i, s in enumerate(out.scores):
            ref = proficiency_scores(
                X[i],
                math.sqrt(U[i] ** 2 + fit.tau2),
                fit.mu,
                fit.u_mu,
                SIGMA_PT,
                covariance=participant_covariance(fit, i),
            )
            self.assertLess(abs(s.zeta - ref.zeta) / abs(ref.zeta), 1e-12)
            self.assertLess(abs(s.e_n - ref.e_n) / abs(ref.e_n), 1e-12)

    def test_stated_convention_reports_a_variance_that_is_not_positive(self) -> None:
        """With ``tau^2`` above most ``u^2`` the stated variance is not positive."""
        fit = consensus_value(X, U, method="DL")
        out = joint_scores(X, stated_covariance(U), SIGMA_PT, tau2=fit.tau2)
        undefined = [i for i, s in enumerate(out.scores) if math.isnan(s.zeta)]
        self.assertEqual(
            undefined, [0, 1, 2, 4, 5]
        )  # u_i^2 below 1 / sum(1 / (u^2 + tau^2))
        self.assertGreater(out.scores[3].variance, 0.0)  # u = 0.1 is above it
        self.assertEqual(len(out.notes), 5)
        self.assertIsNone(out.scores[0].zeta_decision)
        with self.assertRaises(ValueError):
            proficiency_scores(
                X[0],
                U[0],
                fit.mu,
                fit.u_mu,
                SIGMA_PT,
                covariance=participant_covariance(fit, 0),
            )

    def test_diagonal_zeta_equals_the_zeta_of_the_leave_one_out_consensus(self) -> None:
        """The joint ``zeta`` of a diagonal covariance is the leave-one-out ``zeta``."""
        out = joint_scores(X, stated_covariance(U), SIGMA_PT)
        for i, s in enumerate(out.scores):
            rest = [j for j in range(len(X)) if j != i]
            loo = consensus_value(
                [X[j] for j in rest], [U[j] for j in rest], method="FE"
            )
            ref = zeta_score(X[i], U[i], loo.mu, loo.u_mu)
            self.assertLess(abs(s.zeta - ref.value) / abs(ref.value), 1e-12)

    def test_correlated_consensus_equals_exact_rational_arithmetic(self) -> None:
        """Weights, mean, uncertainty and covariances equal the exact solution."""
        for tau2 in (0.0, 0.02):
            fit = joint_consensus(X, COV_SHARED, tau2=tau2)
            mu, var, w, s = exact_gls(X, COV_SHARED, tau2)
            self.assertLess(rel(fit.mu, float(mu)), 1e-12)
            self.assertLess(rel(fit.u_mu**2, float(var)), 1e-12)
            for a, b in zip(fit.weights, w, strict=True):
                self.assertLess(abs(a - float(b)), 1e-12)
            self.assertLess(abs(sum(fit.weights) - 1.0), 1e-14)
            for i in range(len(X)):
                cov_i = sum(s[i][j] * w[j] for j in range(len(X)))
                self.assertEqual(cov_i, var)  # exact: cov(x_i, mu) = Var(mu)
                self.assertLess(rel(fit.cov_with_results[i], float(cov_i)), 1e-12)

    def test_correlation_leaves_a_negative_weight_when_a_laboratory_is_dominated(
        self,
    ) -> None:
        """A strongly correlated pair gives a negative weight, as the exact one."""
        cov = stated_covariance(
            [1.0, 2.0, 1.5], [[1, 0.95, 0], [0.95, 1, 0], [0, 0, 1]]
        )
        fit = joint_consensus([1.0, 1.2, 0.9], cov)
        _, _, w, _ = exact_gls([1.0, 1.2, 0.9], [list(r) for r in cov], 0.0)
        self.assertTrue(any(v < 0.0 for v in fit.weights))
        for a, b in zip(fit.weights, w, strict=True):
            self.assertLess(abs(a - float(b)), 1e-12)

    def test_scores_equal_the_exact_variance_of_the_deviation(self) -> None:
        """``Var(x_i - mu)`` of the exact quadratic form equals the stated formula."""
        for tau2, dark in ((0.0, False), (0.02, True), (0.02, False)):
            out = joint_scores(
                X,
                COV_SHARED,
                SIGMA_PT,
                tau2=tau2,
                include_dark=dark,
                coverage_factor=2.0,
            )
            mu, _, w, s = exact_gls(X, COV_SHARED, tau2)
            for i, sc in enumerate(out.scores):
                var = exact_deviation_variance(
                    s, w, i, Fraction(0) if dark else Fraction(tau2)
                )
                self.assertLess(rel(sc.variance, float(var)), 1e-12)
                d = X[i] - float(mu)
                self.assertLess(abs(sc.deviation - d), 1e-12)
                if var > 0:
                    self.assertLess(abs(sc.zeta - d / math.sqrt(float(var))), 1e-11)
                    self.assertLess(abs(sc.e_n - sc.zeta / 2.0), 1e-12)
                self.assertLess(abs(sc.z - d / SIGMA_PT), 1e-12)

    def test_the_shared_standard_cancels_from_the_deviation_variance(self) -> None:
        """One shared standard cancels from ``Var(x_i - mu)``."""
        own = [0.05, 0.08, 0.06, 0.1]
        cov = shared_standard_covariance(own, {"S": 0.3}, ["S"] * 4)
        out = joint_scores([1.0, 1.1, 0.9, 1.05], cov, 0.2)
        total = sum(1 / v**2 for v in own)
        for s, u in zip(out.scores, own, strict=True):
            self.assertLess(rel(s.variance, u * u - 1 / total), 1e-12)
        fit = joint_consensus([1.0, 1.1, 0.9, 1.05], cov)
        self.assertLess(rel(fit.u_mu**2, 1 / total + 0.09), 1e-12)

    def test_linear_weights_and_external_assigned_value(self) -> None:
        """Other weights and an external value use ``(S a)_i`` and ``a' S a``."""
        n = len(X)
        a = [Fraction(1, n)] * n
        s = exact_gls(X, COV_SHARED, 0.0)[3]
        out = joint_scores(X, COV_SHARED, SIGMA_PT, weights=[1.0 / n] * n)
        u_pt2 = sum(a[i] * s[i][j] * a[j] for i in range(n) for j in range(n))
        self.assertEqual(out.kind, "weights")
        self.assertLess(rel(out.u_assigned**2, float(u_pt2)), 1e-12)
        self.assertLess(rel(out.assigned, sum(X) / n), 1e-12)
        for i, sc in enumerate(out.scores):
            self.assertLess(
                rel(sc.variance, float(exact_deviation_variance(s, a, i, Fraction(0)))),
                1e-12,
            )
        cov_ref = [0.0, 0.001, 0.0, 0.0, 0.002, 0.0]
        ext = joint_scores(
            X,
            COV_SHARED,
            SIGMA_PT,
            assigned=10.1,
            u_assigned=0.03,
            cov_with_assigned=cov_ref,
        )
        for i, sc in enumerate(ext.scores):
            ref = COV_SHARED[i][i] + 0.03**2 - 2.0 * cov_ref[i]
            self.assertLess(rel(sc.variance, ref), 1e-12)
            self.assertLess(abs(sc.zeta - (X[i] - 10.1) / math.sqrt(ref)), 1e-12)

    def test_builders_and_validation(self) -> None:
        """The builders return ``D R D`` and the shared sums; bad input is refused."""
        r = [[1.0, 0.5, 0.0], [0.5, 1.0, -0.2], [0.0, -0.2, 1.0]]
        u = [0.1, 0.2, 0.3]
        cov = stated_covariance(u, r)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(cov[i][j], u[i] * u[j] * r[i][j], places=15)
        self.assertEqual(COV_SHARED[0][1], 0.08**2)
        self.assertEqual(COV_SHARED[3][4], 0.05**2)
        self.assertEqual(COV_SHARED[0][3], 0.0)
        self.assertEqual(COV_SHARED[5][5], 0.09**2)
        self.assertEqual(COV_SHARED[0][0], 0.05**2 + 0.08**2)
        bad: list[Any] = [
            lambda: stated_covariance([0.1, -0.2]),
            lambda: stated_covariance([0.1, 0.2], [[1, 2], [2, 1]]),
            lambda: stated_covariance([0.1, 0.2], [[1, 0.1], [0.2, 1]]),
            lambda: shared_standard_covariance([0.1, 0.2], {}, ["A", "A"]),
            lambda: joint_consensus([1.0, 2.0], [[1.0, 0.0], [0.5, 1.0]]),
            lambda: joint_consensus([1.0, 2.0], [[1.0, 1.0], [1.0, 1.0]]),
            lambda: joint_consensus([1.0], [[1.0]]),
            lambda: joint_consensus([1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]], tau2=-1.0),
            lambda: joint_scores([1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]], 0.0),
            lambda: joint_scores(
                [1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]], 1.0, assigned=1.0
            ),
            lambda: joint_scores(
                [1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]], 1.0, weights=[0.3, 0.3]
            ),
            lambda: joint_scores(
                [1.0, 2.0],
                [[1.0, 0.0], [0.0, 1.0]],
                1.0,
                weights=[0.5, 0.5],
                assigned=1.0,
                u_assigned=0.1,
            ),
        ]
        for call in bad:
            with self.assertRaises(ValueError):
                call()


class JointScoreCoverageTests(unittest.TestCase):
    """Seeded coverage of ``zeta`` under the joint covariance."""

    def test_joint_zeta_is_standard_normal_and_the_independent_formula_is_not(
        self,
    ) -> None:
        """The coverage of the joint ``zeta`` is nominal; the independent one is not."""
        st = joint_score_study(COV_SHARED, replications=20000, seed=20261203)
        for i in range(len(X)):
            self.assertLess(abs(st.coverage_joint[i] - 0.95), 3.5 * st.se, i)
            self.assertLess(abs(st.mean_zeta_joint[i]), 3.5 / math.sqrt(20000), i)
            self.assertLess(
                abs(st.sd_zeta_joint[i] - 1.0), 3.5 / math.sqrt(2 * 20000), i
            )
        gap = max(abs(c - 0.95) for c in st.coverage_independent)
        self.assertGreater(gap, 10 * st.se)

    def test_a_wrong_assumed_covariance_loses_the_nominal_coverage(self) -> None:
        """Assuming independence when the results share standards misses 95 per cent."""
        diag = [
            [COV_SHARED[i][i] if i == j else 0.0 for j in range(6)] for i in range(6)
        ]
        st = joint_score_study(
            COV_SHARED, assumed_covariance=diag, replications=20000, seed=20261203
        )
        gap = max(abs(c - 0.95) for c in st.coverage_joint)
        self.assertGreater(gap, 10 * st.se)
        with self.assertRaises(ValueError):
            joint_score_study(COV_SHARED, replications=1)
        with self.assertRaises(ValueError):
            joint_score_study(COV_SHARED, assumed_covariance=[[1.0, 0.0], [0.0, 1.0]])


# ------------------------------------------------ dense nested reference


def cell_paths(y: Any) -> list[tuple[tuple[int, ...], float]]:
    """List every reading with the path of its cell.

    Args:
        y: Nested lists of readings.

    Returns:
        ``(path, value)`` pairs in order.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    out: list[tuple[tuple[int, ...], float]] = []

    def walk(node: Any, prefix: tuple[int, ...]) -> None:
        """Visit one unit.

        Args:
            node: The unit.
            prefix: Path of the unit.

        References:
            [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

        """
        if not isinstance(node[0], (list, tuple)):
            out.extend((prefix, v) for v in node)
        else:
            for i, c in enumerate(node):
                walk(c, (*prefix, i))

    for i, g in enumerate(y):
        walk(g, (i,))
    return out


def dense_structures(
    paths: list[tuple[int, ...]], stages: int
) -> list[list[list[float]]]:
    """Return the indicator matrices ``K_1, ..., K_s`` of the stages.

    Args:
        paths: Cell path of each reading.
        stages: Number of stages.

    Returns:
        ``K_l[a][b] = 1`` when readings ``a`` and ``b`` share the first ``l``
        indices of their path; ``K_s`` is the identity.

    References:
        [EQ-MEAS-MSA-074]. No mathematical equation is evaluated.

    """
    n = len(paths)
    ks = [
        [
            [1.0 if paths[a][:lv] == paths[b][:lv] else 0.0 for b in range(n)]
            for a in range(n)
        ]
        for lv in range(1, stages)
    ]
    ks.append([[1.0 if a == b else 0.0 for b in range(n)] for a in range(n)])
    return ks


def dense_cov(ks: list[list[list[float]]], var: list[float]) -> list[list[float]]:
    """Return ``V = sum_k var_k K_k``.

    Args:
        ks: Indicator matrices.
        var: Variances.

    Returns:
        The dense covariance of the readings.

    References:
        [EQ-MEAS-MSA-074]. No mathematical equation is evaluated.

    """
    n = len(ks[0])
    return [
        [sum(v * k[a][b] for v, k in zip(var, ks, strict=True)) for b in range(n)]
        for a in range(n)
    ]


def chol(a: list[list[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor of a dense matrix.

    Args:
        a: Positive-definite matrix.

    Returns:
        ``L`` with ``a = L L'``.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(s) if i == j else s / low[j][j]
    return low


def chol_solve(low: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``L L' x = b``.

    Args:
        low: Lower Cholesky factor.
        b: Right-hand side.

    Returns:
        The solution.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    n = len(b)
    z = [0.0] * n
    for i in range(n):
        z[i] = (b[i] - sum(low[i][k] * z[k] for k in range(i))) / low[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (z[i] - sum(low[k][i] * x[k] for k in range(i + 1, n))) / low[i][i]
    return x


def dense_loglik(vals: list[float], v: list[list[float]]) -> float:
    """Return the dense restricted log-likelihood.

    Args:
        vals: Readings.
        v: Covariance of the readings.

    Returns:
        ``-(N-1)/2 log(2 pi) - (log|V| + log(1'V^-1 1) + r'V^-1 r) / 2``.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    n = len(vals)
    low = chol(v)
    logdet = 2.0 * sum(math.log(low[i][i]) for i in range(n))
    g = chol_solve(low, [1.0] * n)
    h = chol_solve(low, vals)
    s = sum(g)
    mu = sum(h) / s
    r = [y - mu for y in vals]
    q = sum(a * b for a, b in zip(r, chol_solve(low, r), strict=True))
    return -0.5 * (n - 1) * math.log(2 * math.pi) - 0.5 * (logdet + math.log(s) + q)


def dense_score_information(
    vals: list[float], ks: list[list[list[float]]], var: list[float]
) -> tuple[list[float], list[list[float]]]:
    """Return the score and information from the dense matrix ``P``.

    Args:
        vals: Readings.
        ks: Indicator matrices.
        var: Variances.

    Returns:
        ``((y' P K P y - tr(P K)) / 2, tr(P K_k P K_l) / 2)``.

    References:
        [EQ-MEAS-MSA-074]. No mathematical equation is evaluated.

    """
    n = len(vals)
    low = chol(dense_cov(ks, var))
    cols = [
        chol_solve(low, [1.0 if r == c else 0.0 for r in range(n)]) for c in range(n)
    ]
    vinv = [[cols[c][r] for c in range(n)] for r in range(n)]
    g = [sum(row) for row in vinv]
    s = sum(g)
    p = [[vinv[a][b] - g[a] * g[b] / s for b in range(n)] for a in range(n)]
    py = [sum(p[a][b] * vals[b] for b in range(n)) for a in range(n)]
    pk = []
    for k in ks:
        pk.append(
            [
                [sum(p[a][c] * k[c][b] for c in range(n)) for b in range(n)]
                for a in range(n)
            ]
        )
    score = []
    for kk, a in zip(ks, pk, strict=True):
        kpy = [sum(kk[a_][b] * py[b] for b in range(n)) for a_ in range(n)]
        quad = sum(py[i] * kpy[i] for i in range(n))
        score.append(0.5 * (quad - sum(a[i][i] for i in range(n))))
    m = len(ks)
    info = [
        [
            0.5 * sum(pk[i][a][b] * pk[j][b][a] for a in range(n) for b in range(n))
            for j in range(m)
        ]
        for i in range(m)
    ]
    return score, info


def draw(
    shape: Any,
    var: list[float],
    rng: random.Random,
    stage: int = 1,
    parent: float = 0.0,
) -> Any:
    """Draw nested readings of a given shape.

    Args:
        shape: Nested lists whose leaves are the numbers of readings.
        var: True variances, top stage first.
        rng: Random generator.
        stage: Stage of the unit.
        parent: Sum of the effects above.

    Returns:
        The nested readings around the mean 10.

    References:
        [EQ-MEAS-MSA-076]. No mathematical equation is evaluated.

    """
    off = parent + rng.gauss(0.0, math.sqrt(var[stage - 1]))
    if isinstance(shape, int):
        return [10.0 + off + rng.gauss(0.0, math.sqrt(var[-1])) for _ in range(shape)]
    return [draw(c, var, rng, stage + 1, off) for c in shape]


def draw_layout(shape: Any, var: list[float], rng: random.Random) -> Any:
    """Draw a whole layout: one independent draw per group.

    Args:
        shape: List of the shapes of the groups.
        var: True variances, top stage first.
        rng: Random generator.

    Returns:
        The nested readings, one entry per group.

    References:
        [EQ-MEAS-MSA-076]. No mathematical equation is evaluated.

    """
    return [draw(g, var, rng) for g in shape]


def dense_objective(vals: list[float], ks: list[list[list[float]]]) -> Any:
    """Return minus the dense restricted likelihood as a function of ``theta``.

    Args:
        vals: Readings.
        ks: Indicator matrices of the stages.

    Returns:
        A function of ``theta`` evaluating the likelihood at ``v = theta^2``
        with ``1e-9`` added to the repeatability; ``1e12`` if it fails.

    References:
        [EQ-MEAS-MSA-075]. No mathematical equation is evaluated.

    """
    last = len(ks) - 1

    def neg(theta: list[float]) -> float:
        """Return the negative log-likelihood at ``v = theta^2``.

        Args:
            theta: Square roots of the variances.

        Returns:
            The negative restricted log-likelihood.

        References:
            [EQ-MEAS-MSA-075]. No mathematical equation is evaluated.

        """
        v = [t * t + (1e-9 if k == last else 0.0) for k, t in enumerate(theta)]
        try:
            return -dense_loglik(vals, dense_cov(ks, v))
        except (ValueError, ZeroDivisionError):
            return 1e12

    return neg


def nelder_mead(
    f: Any, x0: list[float], steps: float, evals: int
) -> tuple[list[float], float]:
    """Minimise ``f`` by the Nelder-Mead simplex method.

    Args:
        f: Objective.
        x0: Start.
        steps: Initial simplex edge.
        evals: Maximum evaluations.

    Returns:
        The best point and value.

    References:
        [EQ-MEAS-MSA-075]. No mathematical equation is evaluated.

    """
    n = len(x0)
    pts = [list(x0)] + [
        [x0[j] + (steps if j == i else 0.0) for j in range(n)] for i in range(n)
    ]
    vals = [f(p) for p in pts]
    used = n + 1
    while used < evals:
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < 1e-14 and used > 200:
            break
        cen = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        worst = pts[-1]

        def at(t: float, c: list[float] = cen, w: list[float] = worst) -> list[float]:
            """Return the point ``c + t (w - c)``.

            Args:
                t: Coefficient.
                c: Centroid of the better vertices.
                w: Worst vertex.

            Returns:
                The point.

            References:
                [EQ-MEAS-MSA-075]. No mathematical equation is evaluated.

            """
            return [c[j] + t * (w[j] - c[j]) for j in range(n)]

        xr = at(-1.0)
        fr = f(xr)
        used += 1
        if fr < vals[0]:
            xe = at(-2.0)
            fe = f(xe)
            used += 1
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = at(-0.5 if fr < vals[-1] else 0.5)
            fc = f(xc)
            used += 1
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = [
                        pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)
                    ]
                    vals[i] = f(pts[i])
                    used += 1
    best = min(range(n + 1), key=lambda i: vals[i])
    return pts[best], vals[best]


SHAPE4 = [[[2, 2], [2, 1]], [[3, 2], [2, 2]], [[2, 3], [1, 2]], [[2, 2], [3, 1]]]
VAR4 = [2.0, 1.2, 0.9, 0.6]
SHAPE5 = [
    [[[2, 1], [2, 2]], [[1, 2], [2, 2]]],
    [[[2, 2], [1, 2]], [[2, 1], [2, 2]]],
    [[[2, 2], [2, 1]], [[2, 2], [1, 2]]],
]
VAR5 = [1.5, 1.0, 0.8, 0.7, 0.5]
# seeds checked once: the fits below are interior
DATA4 = draw_layout(SHAPE4, VAR4, random.Random(41))
DATA5 = draw_layout(SHAPE5, VAR5, random.Random(55))


class NestedDepthDenseTests(unittest.TestCase):
    """Likelihood, score and information against dense formulas."""

    def setUp(self) -> None:
        """Build the dense structures of the four- and five-stage data."""
        self.cases = []
        for y, stages in ((DATA4, 4), (DATA5, 5)):
            pv = cell_paths(y)
            vals = [v for _, v in pv]
            paths = [p for p, _ in pv]
            self.cases.append((y, stages, vals, dense_structures(paths, stages)))

    def test_restricted_loglik_equals_the_dense_formula(self) -> None:
        """The recursion over the tree equals the ``N x N`` likelihood."""
        sets = {
            4: [VAR4, [0.3, 0.5, 2.0, 0.7], [0.0, 1.0, 0.0, 1.0], [5.0, 0.2, 0.1, 3.0]],
            5: [
                VAR5,
                [0.3, 0.5, 2.0, 0.7, 0.4],
                [0.0, 1.0, 0.0, 0.0, 1.0],
                [5.0, 0.2, 0.1, 3.0, 1.0],
            ],
        }
        for y, stages, vals, ks in self.cases:
            for var in sets[stages]:
                got = nested_depth_restricted_loglik(y, var)
                ref = dense_loglik(vals, dense_cov(ks, var))
                self.assertLess(rel(got, ref), 1e-11, (stages, var))

    def test_score_and_information_equal_the_dense_p_matrix_expressions(self) -> None:
        """Score and information equal ``(y'PKPy - tr PK) / 2`` and ``tr(PKPK) / 2``."""
        for y, stages, vals, ks in self.cases:
            for var in (VAR4 if stages == 4 else VAR5, [0.7] * stages):
                score, info = nested_depth_score_information(y, var)
                rscore, rinfo = dense_score_information(vals, ks, var)
                for a, b in zip(score, rscore, strict=True):
                    self.assertLess(rel(a, b), 1e-10, (stages, a, b))
                for ra, rb in zip(info, rinfo, strict=True):
                    for a, b in zip(ra, rb, strict=True):
                        self.assertLess(rel(a, b), 1e-10, (stages, a, b))

    def test_score_equals_central_differences_of_the_likelihood(self) -> None:
        """The score is the gradient of the restricted likelihood."""
        for y, stages, _, _ in self.cases:
            var = VAR4 if stages == 4 else VAR5
            score, _ = nested_depth_score_information(y, var)
            for k in range(stages):
                h = 1e-5 * var[k]
                up = list(var)
                dn = list(var)
                up[k] += h
                dn[k] -= h
                fd = (
                    nested_depth_restricted_loglik(y, up)
                    - nested_depth_restricted_loglik(y, dn)
                ) / (2.0 * h)
                self.assertLess(rel(score[k], fd), 1e-7, (stages, k, score[k], fd))

    def test_information_is_the_covariance_of_the_score(self) -> None:
        """Over 800 seeded sets the score covariance is the information."""
        rng = random.Random(20261203)
        reps = 800
        rows = []
        info = None
        for _ in range(reps):
            y = draw_layout(SHAPE4, VAR4, rng)
            s, info = nested_depth_score_information(y, VAR4)
            rows.append(s)
        assert info is not None
        k = len(VAR4)
        mean = [sum(r[i] for r in rows) / reps for i in range(k)]
        for i in range(k):
            sd = math.sqrt(info[i][i] / reps)
            self.assertLess(abs(mean[i]) / sd, 4.0, i)
        for i in range(k):
            for j in range(i, k):
                c = sum((r[i] - mean[i]) * (r[j] - mean[j]) for r in rows) / (reps - 1)
                se = math.sqrt((info[i][i] * info[j][j] + info[i][j] ** 2) / reps)
                self.assertLess(abs(c - info[i][j]) / se, 4.0, (i, j))


class NestedDepthFitTests(StoredValueMixin):
    """The fit against other routes."""

    def test_three_stage_layouts_equal_the_existing_fit(self) -> None:
        """Likelihood, score, information and fit equal those of ``fit_nested_reml``."""
        rng = random.Random(7)
        for shape, var in (
            ([[2, 3, 1], [1, 2], [3, 2, 2], [2, 2], [1, 3]], [1.5, 1.0, 0.6]),
            ([[2, 2], [3, 1], [2, 3], [1, 2], [2, 2]], [0.0, 2.0, 0.5]),
            ([[1, 2], [2, 2, 1], [3], [2, 1]], [2.0, 0.0, 1.0]),
        ):
            y = draw_layout(shape, var, rng)
            for v in ([0.9, 1.1, 0.4], [0.0, 1.0, 1.0]):
                self.assertLess(
                    rel(
                        nested_depth_restricted_loglik(y, v),
                        nested_restricted_loglik(y, v),
                    ),
                    1e-10,
                )
                s1, i1 = nested_depth_score_information(y, v)
                s2, i2 = nested_score_information(y, v)
                for a, b in zip(s1, s2, strict=True):
                    self.assertLess(rel(a, b), 1e-10)
                for ra, rb in zip(i1, i2, strict=True):
                    for a, b in zip(ra, rb, strict=True):
                        self.assertLess(rel(a, b), 1e-10)
            a = fit_nested_depth_reml(y)
            b = fit_nested_reml(y)
            for p, q in zip(a.estimates, b.estimates, strict=True):
                # Both fits stop on a criterion that is flat to about 1e-13, so
                # the estimates agree only to about its square root; 1e-10
                # failed on Linux (1.4e-10) while the log-likelihoods agree.
                self.assertLess(rel(p, q), 1e-7, (a.estimates, b.estimates))
            self.assertLess(rel(a.loglik, b.loglik), 1e-10)
            self.assertLess(rel(a.total, b.total), 1e-10)
            self.assertEqual(len(a.boundary), len(b.boundary))
            for p, q in zip(a.lower + a.upper, b.lower + b.upper, strict=True):
                if math.isnan(q):
                    self.assertTrue(math.isnan(p))
                else:
                    self.assertLess(rel(p, q), 1e-8)

    def test_two_stage_layout_equals_the_existing_fit(self) -> None:
        """The two-stage case has the same likelihood and fit."""
        rng = random.Random(3)
        y = draw_layout([3, 2, 4, 1, 3, 2], [1.2, 0.8], rng)
        a = fit_nested_depth_reml(y)
        b = fit_nested_reml(y)
        for p, q in zip(a.estimates, b.estimates, strict=True):
            self.assertLess(rel(p, q), 1e-10)
        self.assertLess(rel(a.loglik, b.loglik), 1e-10)

    def test_fx_06_nist_nested_repeatability_is_the_level_2_standard_deviation(
        self,
    ) -> None:
        """FX-06-NIST-NESTED: REML repeatability of probe 2362 is 0.03617^2."""
        cells: dict[tuple[int, int], list[float]] = defaultdict(list)
        for number, line in enumerate(MPC61.read_text(encoding="ascii").splitlines()):
            f = line.split()
            if number < 50 or len(f) != 9 or int(float(f[2])) != 2362:
                continue
            cells[(int(float(f[1])), int(float(f[0])))].append(float(f[7]))
        wafers = sorted({w for w, _ in cells})
        y = [[cells[(w, run)] for run in (1, 2)] for w in wafers]
        self.assertEqual((len(wafers), {len(v) for v in cells.values()}), (5, {6}))
        fit = fit_nested_depth_reml(y)
        pooled = math.sqrt(
            statistics.fmean(statistics.variance(v) for v in cells.values())
        )
        self.assertStored(math.sqrt(fit.estimates[2]), "0.03617")
        self.assertLess(rel(math.sqrt(fit.estimates[2]), pooled), 1e-9)
        self.assertEqual(fit.boundary, ())
        ref = fit_nested_reml(y)
        for p, q in zip(fit.estimates, ref.estimates, strict=True):
            self.assertLess(rel(p, q), 1e-10)

    def test_balanced_four_and_five_stage_fits_equal_the_moment_estimators(
        self,
    ) -> None:
        """An interior REML fit of a balanced layout equals the ANOVA estimators."""
        rng = random.Random(11)
        for shape, var in (
            ([[[2, 2], [2, 2]]] * 5, [3.0, 2.0, 1.5, 1.0]),
            ([[[[2, 2], [2, 2]], [[2, 2], [2, 2]]]] * 4, [2.0, 1.5, 1.2, 1.0, 0.8]),
        ):
            y = draw_layout(shape, var, rng)
            fit = fit_nested_depth_reml(y)
            moments = multistage_nested_study(y).components
            self.assertEqual(fit.boundary, ())
            for p, q in zip(fit.estimates, moments, strict=True):
                self.assertLess(rel(p, q), 1e-8, (fit.estimates, moments))

    def test_interior_fit_equals_a_dense_nelder_mead_maximum(self) -> None:
        """A separate maximisation of the dense likelihood finds the same maximum."""
        for y, stages in ((DATA4, 4), (DATA5, 5)):
            pv = cell_paths(y)
            vals = [v for _, v in pv]
            ks = dense_structures([p for p, _ in pv], stages)
            fit = fit_nested_depth_reml(y)
            self.assertEqual(fit.boundary, ())
            self.assertTrue(fit.converged)

            neg = dense_objective(vals, ks)

            start = [math.sqrt(statistics.pvariance(vals) / stages)] * stages
            best, value = nelder_mead(neg, start, 0.4, 2500)
            self.assertLessEqual(-value, fit.loglik + 1e-9)
            self.assertLess(fit.loglik + value, 1e-6, (stages, fit.loglik, -value))
            for k in range(stages):
                self.assertLess(
                    abs(best[k] ** 2 - fit.estimates[k]) / fit.estimates[k],
                    2e-3,
                    (stages, k),
                )

    def test_boundary_fit_is_not_beaten_by_a_dense_maximisation(self) -> None:
        """A boundary component is zero and no dense point exceeds the likelihood."""
        y = draw_layout(SHAPE4, [0.0, 0.0, 1.5, 0.8], random.Random(3))
        fit = fit_nested_depth_reml(y)
        self.assertEqual(set(fit.boundary), {"stage 1", "stage 2"})
        pv = cell_paths(y)
        vals = [v for _, v in pv]
        ks = dense_structures([p for p, _ in pv], 4)

        neg = dense_objective(vals, ks)

        _, value = nelder_mead(neg, [0.8] * 4, 0.4, 2500)
        self.assertLessEqual(-value, fit.loglik + 1e-8)
        self.assertLess(fit.loglik + value, 1e-6)
        for name in fit.boundary:
            self.assertEqual(fit.estimates[fit.names.index(name)], 0.0)

    def test_wald_covariance_is_the_inverse_information_and_gives_the_intervals(
        self,
    ) -> None:
        """The covariance is the inverse dense information; intervals are log-normal."""
        fit = fit_nested_depth_reml(DATA4)
        pv = cell_paths(DATA4)
        ks = dense_structures([p for p, _ in pv], 4)
        _, info = dense_score_information([v for _, v in pv], ks, list(fit.estimates))
        # invert by exact solve of the dense information
        n = 4
        inv = [
            [
                float(x)
                for x in exact_solve(
                    [[Fraction(v) for v in row] for row in info],
                    [Fraction(1 if r == c else 0) for r in range(n)],
                )
            ]
            for c in range(n)
        ]
        for i in range(n):
            for j in range(n):
                self.assertLess(rel(fit.covariance[i][j], inv[j][i]), 1e-8)
        z = 1.959963984540054
        for k in range(n):
            se = math.sqrt(inv[k][k]) / fit.estimates[k]
            self.assertLess(rel(fit.log_se[k], se), 1e-8)
            self.assertLess(
                rel(fit.lower[k], fit.estimates[k] * math.exp(-z * se)), 1e-8
            )
            self.assertLess(
                rel(fit.upper[k], fit.estimates[k] * math.exp(z * se)), 1e-8
            )
        var_total = sum(inv[i][j] for i in range(n) for j in range(n))
        half = z * math.sqrt(var_total) / fit.total
        self.assertLess(rel(fit.total_interval[1], fit.total * math.exp(half)), 1e-8)
        self.assertEqual(fit.n_units[0], 4)
        self.assertEqual(fit.n_units[-1], fit.n_readings)

    def test_a_confounded_layout_has_no_interval_and_says_so(self) -> None:
        """When every second-stage unit has one child the stages cannot be separated."""
        rng = random.Random(5)
        y = draw_layout(
            [[[2, 3]], [[2, 2]], [[3, 1]], [[2, 2]]], [1.0, 1.0, 1.0, 1.0], rng
        )
        fit = fit_nested_depth_reml(y)
        self.assertTrue(any("singular" in n for n in fit.notes), fit.notes)
        self.assertTrue(all(math.isnan(v) for v in fit.lower))

    def test_invalid_layouts_are_refused(self) -> None:
        """Ragged depth, empty units, a single group and bad variances raise."""
        bad: list[Any] = [
            lambda: fit_nested_depth_reml([[1.0, 2.0]]),
            lambda: fit_nested_depth_reml([1.0, 2.0, 3.0]),
            lambda: fit_nested_depth_reml([[[1.0, 2.0]], [1.0, 2.0]]),
            lambda: fit_nested_depth_reml([[[1.0, 2.0]], [[1.0], []]]),
            lambda: fit_nested_depth_reml([[[1.0], [2.0]], [[3.0], [4.0]]]),
            lambda: fit_nested_depth_reml(
                [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]]
            ),
            lambda: fit_nested_depth_reml([[[1.0, 2.0]], [[3.0, math.nan]]]),
            lambda: fit_nested_depth_reml([[1.0, 2.0], [3.0, 4.0]], level=1.0),
            lambda: nested_depth_restricted_loglik([[1.0, 2.0], [3.0, 4.0]], [1.0]),
            lambda: nested_depth_restricted_loglik(
                [[1.0, 2.0], [3.0, 4.0]], [1.0, 0.0]
            ),
            lambda: nested_depth_reml_study([[2, 2], 3], [1.0, 1.0, 1.0]),
            lambda: nested_depth_reml_study([[2, 2], [2, 2]], [1.0, 1.0]),
            lambda: nested_depth_reml_study([[2, 0], [2, 2]], [1.0, 1.0, 1.0]),
            lambda: nested_depth_reml_study(
                [[2, 2], [2, 2]], [1.0, 1.0, 1.0], replications=1
            ),
        ]
        for call in bad:
            with self.assertRaises(ValueError):
                call()


class NestedDepthStudyTests(unittest.TestCase):
    """Seeded bias and coverage."""

    def test_four_stage_bias_and_coverage_are_close_to_nominal(self) -> None:
        """Bias within a few standard errors and coverage near 0.95 for four stages."""
        shape = [
            [[2, 3], [2, 2]],
            [[3, 2], [2, 2]],
            [[2, 2], [3, 2]],
            [[2, 3], [2, 1]],
        ] * 2
        st = nested_depth_reml_study(
            shape, [1.5, 1.0, 0.8, 0.7], replications=60, seed=20261203
        )
        self.assertEqual(st.replications, 60)
        for k in range(4):
            self.assertLess(
                abs(st.bias[k]) / st.bias_se[k], 4.0, (k, st.bias, st.bias_se)
            )
            self.assertGreater(st.coverage[k], 0.85, (k, st.coverage))
        self.assertGreater(st.total_coverage, 0.85)

    def test_three_stage_study_equals_the_existing_study(self) -> None:
        """The same seed gives the same data and the same summary at three stages."""
        shape = [[2, 3], [2, 2], [3, 2], [2, 2], [2, 3], [2, 1]]
        var = [1.0, 0.8, 0.7]
        a = nested_depth_reml_study(shape, var, replications=30, seed=1)
        b = nested_reml_study(shape, var, replications=30, seed=1)
        for p, q in zip(
            a.bias + a.coverage + (a.total_coverage,),
            b.bias + b.coverage + (b.total_coverage,),
            strict=True,
        ):
            self.assertLess(rel(p, q), 1e-6)
        self.assertEqual(a.boundary, b.boundary)
        self.assertEqual(a.with_interval, b.with_interval)


if __name__ == "__main__":
    unittest.main()
