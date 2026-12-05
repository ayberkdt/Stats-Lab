"""Tests for the consensus value with an estimated within-group correlation.

No roadmap fixture applies: every expected number is recomputed here by a
different route. The restricted log-likelihood written block by block with the
Sherman-Morrison identity is compared with the dense formula (``solve_spd``
and ``log_det_spd`` of the full covariance) and with the likelihood of
explicit orthonormal contrasts. The maximizer is checked by a brute-force
grid, by a stencil around the optimum and by central differences of the dense
likelihood. The consensus value equals the existing correlated consensus at
the estimated pair, and with the correlation fixed at 0 the REML estimate of
``tau^2`` equals that of ``consensus_value``. Seeded coverage is only an
independent check, never an expected value.

References:
    [EQ-MEAS-MSA-050], [EQ-MEAS-MSA-051].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Hashable, Sequence

from uncertis.measurement import (
    consensus_value,
    correlated_consensus,
    fit_group_correlation_consensus,
    group_effect_covariance,
    group_restricted_loglikelihood,
)
from uncertis.numerics.linalg import log_det_spd, solve_spd

REPORT: dict[str, object] = {}  # numbers of the last run, read by the report script

X = [10.1, 10.3, 9.8, 10.9, 11.0, 10.7, 10.2, 10.4]
U = [0.1, 0.15, 0.12, 0.2, 0.1, 0.1, 0.15, 0.1]
G = [1, 1, 1, 2, 2, 2, 3, 3]


def dense_loglik(
    x: Sequence[float],
    u: Sequence[float],
    groups: Sequence[Hashable],
    tau2: float,
    rho: float,
) -> float:
    """Return the restricted log-likelihood from the dense covariance.

    Args:
        x: Reported values.
        u: Stated standard uncertainties.
        groups: Group labels.
        tau2: Between-laboratory variance.
        rho: Within-group correlation, below 1.

    Returns:
        ``-1/2 [log|Sigma| + log(1' Sigma^-1 1) + r' Sigma^-1 r]``.

    References:
        [EQ-MEAS-MSA-050].

    """
    n = len(x)
    sigma = group_effect_covariance(groups, rho, tau2, [v * v for v in u])
    ones = solve_spd(sigma, (1.0,) * n)
    p = math.fsum(ones)
    mu = math.fsum(a * b for a, b in zip(ones, x, strict=True)) / p
    r = tuple(v - mu for v in x)
    sr = solve_spd(sigma, r)
    quad = math.fsum(a * b for a, b in zip(r, sr, strict=True))
    return -0.5 * (log_det_spd(sigma) + math.log(p) + quad)


def contrast_loglik(
    x: Sequence[float],
    u: Sequence[float],
    groups: Sequence[Hashable],
    tau2: float,
    rho: float,
) -> float:
    """Return the log-likelihood of ``n - 1`` orthonormal (Helmert) contrasts.

    Args:
        x: Reported values.
        u: Stated standard uncertainties.
        groups: Group labels.
        tau2: Between-laboratory variance.
        rho: Within-group correlation, below 1.

    Returns:
        ``-(n-1)/2 log 2 pi - 1/2 log|K' Sigma K| - 1/2 y' (K' Sigma K)^-1 y``
        with ``y = K' x``.

    References:
        [EQ-MEAS-MSA-050].

    """
    n = len(x)
    k = []
    for m in range(1, n):
        row = [0.0] * n
        norm = math.sqrt(m * (m + 1))
        for i in range(m):
            row[i] = 1.0 / norm
        row[m] = -m / norm
        k.append(row)
    sigma = group_effect_covariance(groups, rho, tau2, [v * v for v in u])
    ksk = tuple(
        tuple(
            math.fsum(
                k[a][i] * sigma[i][j] * k[b][j] for i in range(n) for j in range(n)
            )
            for b in range(n - 1)
        )
        for a in range(n - 1)
    )
    y = tuple(math.fsum(k[a][i] * x[i] for i in range(n)) for a in range(n - 1))
    sy = solve_spd(ksk, y)
    quad = math.fsum(a * b for a, b in zip(y, sy, strict=True))
    return -0.5 * ((n - 1) * math.log(2.0 * math.pi) + log_det_spd(ksk) + quad)


class RestrictedLikelihoodTest(unittest.TestCase):
    """The block formula equals the dense and the contrast formulas."""

    PAIRS = ((0.05, 0.7), (0.3, 0.0), (0.2, -0.4), (1.5, 0.95), (0.01, 0.3))

    def test_block_formula_equals_dense_formula(self) -> None:
        """Relative difference of the log-likelihoods is below 1e-12."""
        worst = 0.0
        for tau2, rho in self.PAIRS:
            a = group_restricted_loglikelihood(X, U, G, tau2, rho)
            b = dense_loglik(X, U, G, tau2, rho)
            worst = max(worst, abs(a - b) / (1.0 + abs(b)))
        self.assertLess(worst, 1e-12)
        REPORT["dense"] = worst

    def test_equals_contrast_likelihood_up_to_a_constant(self) -> None:
        """``l_contrast = l + (log n) / 2 - (n - 1) log(2 pi) / 2`` at 1e-11."""
        n = len(X)
        const = 0.5 * math.log(n) - 0.5 * (n - 1) * math.log(2.0 * math.pi)
        worst = 0.0
        for tau2, rho in self.PAIRS:
            a = group_restricted_loglikelihood(X, U, G, tau2, rho) + const
            b = contrast_loglik(X, U, G, tau2, rho)
            worst = max(worst, abs(a - b) / (1.0 + abs(b)))
        self.assertLess(worst, 1e-11)
        REPORT["contrast"] = worst

    def test_ragged_groups_and_singletons(self) -> None:
        """Groups of sizes 4, 1, 2, 1 agree with the dense formula."""
        x = [5.2, 5.0, 5.5, 4.9, 5.4, 5.1, 5.3, 5.6]
        u = [0.2, 0.3, 0.1, 0.2, 0.25, 0.15, 0.2, 0.3]
        g = ["a", "a", "a", "a", "b", "c", "c", "d"]
        for tau2, rho in ((0.1, 0.5), (0.4, -0.3), (0.2, 0.9)):
            a = group_restricted_loglikelihood(x, u, g, tau2, rho)
            b = dense_loglik(x, u, g, tau2, rho)
            self.assertLess(abs(a - b) / (1.0 + abs(b)), 1e-12)

    def test_value_at_rho_one_is_the_limit(self) -> None:
        """The value at ``rho = 1`` is the limit of the dense value."""
        a = group_restricted_loglikelihood(X, U, G, 0.3, 1.0)
        b = dense_loglik(X, U, G, 0.3, 1.0 - 1e-9)
        self.assertLess(abs(a - b), 1e-6)

    def test_tau2_zero_does_not_depend_on_rho(self) -> None:
        """At ``tau^2 = 0`` the correlation has no effect."""
        a = group_restricted_loglikelihood(X, U, G, 0.0, 0.8)
        b = group_restricted_loglikelihood(X, U, G, 0.0, -0.3)
        self.assertEqual(a, b)

    def test_input_validation(self) -> None:
        """Out-of-range values raise ``ValueError``."""
        with self.assertRaises(ValueError):
            group_restricted_loglikelihood(X, U, G, -0.1, 0.5)
        with self.assertRaises(ValueError):
            group_restricted_loglikelihood(X, U, G, 0.1, -0.6)  # below -1/2
        with self.assertRaises(ValueError):
            group_restricted_loglikelihood(X, U, G, 0.1, 1.2)
        with self.assertRaises(ValueError):
            group_restricted_loglikelihood(X, U[:-1], G, 0.1, 0.5)
        with self.assertRaises(ValueError):
            group_restricted_loglikelihood(X, [0.0] + U[1:], G, 0.1, 0.5)
        with self.assertRaises(ValueError):
            fit_group_correlation_consensus(X, U, list(range(len(X))))


class MaximizerTest(unittest.TestCase):
    """The fitted pair maximizes the dense restricted likelihood."""

    def test_fit_is_not_exceeded_by_a_grid_or_a_stencil(self) -> None:
        """A dense 2-d grid and a stencil around the optimum stay below it."""
        fit = fit_group_correlation_consensus(X, U, G)
        self.assertEqual((fit.tau2_method, fit.rho_method), ("REML", "REML"))
        self.assertGreater(fit.tau2, 0.0)
        self.assertLess(fit.rho, 0.999)
        top = dense_loglik(X, U, G, fit.tau2, fit.rho)
        self.assertLess(abs(top - fit.loglik), 1e-12)
        best = -math.inf
        for i in range(60):
            for j in range(48):
                tau2 = 0.002 * 1.17**i
                rho = -0.5 + 1.499 * j / 47
                best = max(best, dense_loglik(X, U, G, tau2, rho))
        self.assertLessEqual(best, top + 1e-12)
        self.assertLess(top - best, 0.05)  # the grid is fine enough to come close
        step = 1e-4
        for dt in (-step, 0.0, step):
            for dr in (-step, 0.0, step):
                v = dense_loglik(X, U, G, fit.tau2 + dt, fit.rho + dr)
                self.assertLessEqual(v, top + 1e-12)
        h = 1e-6
        d_tau = (
            dense_loglik(X, U, G, fit.tau2 + h, fit.rho)
            - dense_loglik(X, U, G, fit.tau2 - h, fit.rho)
        ) / (2 * h)
        d_rho = (
            dense_loglik(X, U, G, fit.tau2, fit.rho + h)
            - dense_loglik(X, U, G, fit.tau2, fit.rho - h)
        ) / (2 * h)
        self.assertLess(abs(d_tau), 1e-5)
        self.assertLess(abs(d_rho), 1e-5)
        REPORT["fit"] = (fit.tau2, fit.rho, fit.loglik, best, d_tau, d_rho)

    def test_fit_beats_a_grid_on_random_layouts(self) -> None:
        """On 40 seeded layouts no point of a 41 x 81 grid beats the fit."""
        rng = random.Random(5)
        worst = -math.inf
        for _ in range(40):
            sizes = [rng.choice([1, 2, 3, 4]) for _ in range(rng.randint(2, 6))]
            if max(sizes) < 2:
                continue
            n = sum(sizes)
            u = [rng.uniform(0.1, 0.6) for _ in range(n)]
            x = draw(
                rng,
                sizes,
                u,
                rng.choice([0.05, 0.5, 2.0]),
                rng.choice([0.0, 0.3, 0.8, 0.95]),
                0.0,
            )
            g = [i for i, m in enumerate(sizes) for _ in range(m)]
            fit = fit_group_correlation_consensus(x, u, g)
            lo = -1.0 / (max(sizes) - 1)
            s = max(math.fsum(v * v for v in x) / (n - 1), 0.01)
            best = max(
                group_restricted_loglikelihood(
                    x,
                    u,
                    g,
                    0.0 if k == 0 else s * 10.0 ** (-5.0 + 7.0 * k / 80),
                    lo + (1.0 - lo) * i / 40,
                )
                for i in range(41)
                for k in range(81)
            )
            worst = max(worst, best - fit.loglik)
        self.assertLessEqual(worst, 1e-9)
        REPORT["random_layouts"] = worst

    def test_independent_maximum_is_the_rho_zero_maximum(self) -> None:
        """``loglik_independent`` is a grid maximum at ``rho = 0``."""
        fit = fit_group_correlation_consensus(X, U, G)
        best = max(dense_loglik(X, U, G, 0.0005 * 1.01**i, 0.0) for i in range(900))
        self.assertLess(abs(best - fit.loglik_independent), 2e-5)
        self.assertLessEqual(best, fit.loglik_independent + 1e-12)
        self.assertAlmostEqual(
            fit.lr_independent, 2.0 * (fit.loglik - fit.loglik_independent), places=12
        )
        self.assertGreater(fit.lr_independent, 0.0)

    def test_one_dimensional_fits_with_a_fixed_parameter(self) -> None:
        """Fixing ``rho`` or ``tau^2`` gives the 1-d maximizer on a fine grid."""
        f_rho = fit_group_correlation_consensus(X, U, G, rho=0.5)
        best = max(dense_loglik(X, U, G, 0.0005 * 1.02**i, 0.5) for i in range(400))
        self.assertLessEqual(best, f_rho.loglik + 1e-12)
        self.assertLess(f_rho.loglik - best, 1e-4)
        self.assertEqual((f_rho.rho, f_rho.rho_method), (0.5, "stated"))
        f_tau = fit_group_correlation_consensus(X, U, G, tau2=0.1)
        best = max(
            dense_loglik(X, U, G, 0.1, -0.5 + 1.499 * j / 400) for j in range(401)
        )
        self.assertLessEqual(best, f_tau.loglik + 1e-12)
        self.assertLess(f_tau.loglik - best, 1e-4)
        self.assertEqual((f_tau.tau2, f_tau.tau2_method), (0.1, "stated"))

    def test_correlated_data_can_have_the_maximum_at_the_upper_bound(self) -> None:
        """Identical laboratories in a group put ``rho`` at 1."""
        x = [10.0, 10.0, 10.0, 12.0, 12.0, 12.0, 8.0, 8.0]
        fit = fit_group_correlation_consensus(x, U, G)
        self.assertAlmostEqual(fit.rho, 1.0, places=5)
        self.assertTrue(any("upper bound" in s for s in fit.notes))
        self.assertGreaterEqual(
            fit.loglik, dense_loglik(x, U, G, fit.tau2, 0.999999) - 1e-6
        )


class ConsensusAgreementTest(unittest.TestCase):
    """The consensus equals the existing fits at the estimated pair."""

    def test_equals_correlated_consensus_at_the_estimated_pair(self) -> None:
        """Value, uncertainty and weights agree with the dense solution."""
        fit = fit_group_correlation_consensus(X, U, G)
        ref = correlated_consensus(X, U, tau2=fit.tau2, groups=G, rho=fit.rho)
        self.assertLess(abs(fit.mu - ref.mu), 1e-11)
        self.assertLess(abs(fit.u_mu - ref.u_mu) / ref.u_mu, 1e-12)
        for a, b in zip(fit.weights, ref.weights, strict=True):
            self.assertLess(abs(a - b), 1e-12)
        self.assertAlmostEqual(math.fsum(fit.weights), 1.0, places=13)
        REPORT["agreement"] = (fit.mu, ref.mu, fit.u_mu, ref.u_mu)

    def test_fixed_pair_equals_correlated_consensus(self) -> None:
        """With both values stated the fit is the existing consensus."""
        fit = fit_group_correlation_consensus(X, U, G, tau2=0.05, rho=0.7)
        ref = correlated_consensus(X, U, tau2=0.05, groups=G, rho=0.7)
        self.assertLess(abs(fit.mu - ref.mu), 1e-12)
        self.assertLess(abs(fit.u_mu - ref.u_mu) / ref.u_mu, 1e-13)
        self.assertEqual((fit.tau2_method, fit.rho_method), ("stated", "stated"))

    def test_rho_zero_equals_the_reml_consensus(self) -> None:
        """With ``rho = 0`` the REML ``tau^2`` equals that of ``consensus_value``."""
        fit = fit_group_correlation_consensus(X, U, G, rho=0.0)
        ref = consensus_value(X, U, method="REML")
        self.assertLess(abs(fit.tau2 - ref.tau2), 1e-6 * (1.0 + ref.tau2))
        self.assertLess(abs(fit.mu - ref.mu), 1e-7)
        REPORT["reml_zero"] = (fit.tau2, ref.tau2, fit.mu, ref.mu)

    def test_zero_tau2_gives_independent_weights(self) -> None:
        """Consistent results give ``tau^2 = 0``, ``rho`` undetermined."""
        x = [10.00, 10.02, 9.99, 10.01, 10.00, 9.98, 10.01, 10.00]
        fit = fit_group_correlation_consensus(x, [0.1] * 8, G)
        self.assertEqual(fit.tau2, 0.0)
        self.assertTrue(math.isnan(fit.rho))
        self.assertTrue(any("undetermined" in s for s in fit.notes))
        self.assertLess(abs(fit.mu - math.fsum(x) / 8), 1e-12)
        self.assertLess(abs(fit.u_mu - 0.1 / math.sqrt(8)), 1e-14)

    def test_negative_correlation_stays_in_range(self) -> None:
        """A group of three allows ``rho >= -1/2``; the fit respects it."""
        x = [10.0, 10.5, 9.5, 11.0, 10.0, 12.0, 11.0, 11.0]
        fit = fit_group_correlation_consensus(x, U, G)
        self.assertGreaterEqual(fit.rho, -0.5)
        self.assertEqual(fit.rho_range, (-0.5, 1.0))


def draw(
    rng: random.Random,
    sizes: Sequence[int],
    u: Sequence[float],
    tau2: float,
    rho: float,
    mu: float,
) -> list[float]:
    """Draw one data set from the equicorrelated random-effects model.

    Args:
        rng: Random generator.
        sizes: Group sizes.
        u: Stated standard uncertainties in group order.
        tau2: Between-laboratory variance.
        rho: Within-group correlation, non-negative.
        mu: Consensus value.

    Returns:
        The results ``mu + shared + own + error``.

    References:
        [EQ-MEAS-MSA-033]. No mathematical equation is evaluated.

    """
    out = []
    k = 0
    for m in sizes:
        shared = rng.gauss(0.0, math.sqrt(tau2 * rho))
        for _ in range(m):
            own = rng.gauss(0.0, math.sqrt(tau2 * (1.0 - rho)))
            out.append(mu + shared + own + rng.gauss(0.0, u[k]))
            k += 1
    return out


class CoverageTest(unittest.TestCase):
    """Seeded coverage with the true and with the estimated pair."""

    SIZES = (3, 3, 2, 2, 3)
    TAU2, RHO, MU = 1.0, 0.6, 20.0

    def run_coverage(self, reps: int, seed: int) -> dict[str, float]:
        """Return coverages and means of the estimates over seeded data sets.

        Args:
            reps: Number of data sets.
            seed: Seed of ``random.Random``.

        Returns:
            Coverage with the true pair and with the estimated pair, and the
            mean estimates.

        References:
            [EQ-MEAS-MSA-051]. No mathematical equation is evaluated.

        """
        rng = random.Random(seed)
        n = sum(self.SIZES)
        u = [0.2 + 0.3 * ((7 * i) % 5) / 4.0 for i in range(n)]
        groups = [g for g, m in enumerate(self.SIZES) for _ in range(m)]
        z = 1.959963984540054
        hit_true = hit_est = 0
        sum_rho = sum_tau = 0.0
        for _ in range(reps):
            x = draw(rng, self.SIZES, u, self.TAU2, self.RHO, self.MU)
            known = fit_group_correlation_consensus(
                x, u, groups, tau2=self.TAU2, rho=self.RHO
            )
            est = fit_group_correlation_consensus(x, u, groups)
            hit_true += abs(known.mu - self.MU) <= z * known.u_mu
            hit_est += abs(est.mu - self.MU) <= z * est.u_mu
            sum_rho += 0.0 if math.isnan(est.rho) else est.rho
            sum_tau += est.tau2
        return {
            "known": hit_true / reps,
            "estimated": hit_est / reps,
            "rho": sum_rho / reps,
            "tau2": sum_tau / reps,
        }

    def test_known_pair_covers_and_estimated_pair_undercovers_a_little(self) -> None:
        """The true pair covers at 0.95 within 3 standard errors."""
        reps = 160
        res = self.run_coverage(reps, 20261203)
        se = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(res["known"] - 0.95), 3.0 * se)
        self.assertGreater(res["estimated"], 0.80)
        self.assertLessEqual(res["estimated"], 1.0)
        REPORT["coverage"] = (res, se)


if __name__ == "__main__":
    unittest.main()
