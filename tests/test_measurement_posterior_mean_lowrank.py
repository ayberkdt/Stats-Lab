"""Tests for the optimal low-rank approximations of the posterior mean.

Work package wp11q of the measurement roadmap has no stored fixture, so no
``FX-`` identifier is used. Every expected number is a closed form recomputed
in the test or comes from an independent dense route:

* ``decomposition``: the Bayes risk of a map ``A`` as
  ``n + tr[P (A - A_ex) C (A - A_ex)']`` with ``A_ex`` from the normal
  equations (dense inverse of ``H + Gamma^-1``), ``P = H + Gamma^-1`` and
  ``C = G Gamma G' + Sigma``; this uses none of the eigenpairs of the module;
* ``simulation``: seeded draws from the prior and the noise, compared within
  a few Monte Carlo standard errors;
* ``search``: seeded random maps of rank ``r`` and seeded perturbations of the
  factors of the optimum, which must not have a lower risk;
* ``existing subspace``: the eigenpairs and the posterior mean of
  :func:`uncertis.measurement.likelihood_informed_subspace_linear`.

Test names start with ``wp11q``.

References:
    [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141], [EQ-MEAS-FUS-142],
    [EQ-MEAS-FUS-143], [EQ-MEAS-FUS-070].

"""

from __future__ import annotations

import math
import random
import time
import unittest
from fractions import Fraction

from uncertis.inverse.gaussian.linear import linear_gaussian_posterior
from uncertis.measurement import (
    LowRankMeanBasis,
    likelihood_informed_subspace_linear,
    posterior_mean_low_rank,
)
from uncertis.numerics.linalg import (
    cholesky,
    inverse_spd,
    matmul,
    matvec,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.linalg.covariance_operators import DenseCovariance
from uncertis.numerics.linalg.dense import Matrix, Vector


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


def forward_matrix(rows: int, cols: int, seed: int) -> Matrix:
    """Return a seeded forward matrix with decaying columns.

    Args:
        rows: Number of readings.
        cols: Number of parameters.
        seed: Seed.

    Returns:
        ``G`` with entry scale ``1 / (1 + j)`` in column ``j``.

    References:
        [EQ-MEAS-FUS-140]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    return tuple(
        tuple(rng.gauss(0.0, 1.0) / (1.0 + j) for j in range(cols)) for _ in range(rows)
    )


def exponential_covariance(size: int, rho: float, scale: float = 1.0) -> Matrix:
    """Return ``scale * rho^|i-j|``.

    Args:
        size: Dimension.
        rho: Correlation.
        scale: Variance.

    Returns:
        The covariance matrix.

    References:
        [EQ-MEAS-FUS-140]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(scale * rho ** abs(i - j) for j in range(size)) for i in range(size)
    )


def problem(name: str) -> tuple[Matrix, Matrix, Matrix]:
    """Return ``(G, Sigma, Gamma)`` of one of the test problems.

    Args:
        name: ``"a"`` (5 parameters, 4 readings), ``"b"`` (4 parameters, 6
            readings, correlated noise) or ``"c"`` (8 parameters, 8 readings).

    Returns:
        The three matrices.

    References:
        [EQ-MEAS-FUS-140]. No mathematical equation is evaluated.

    """
    if name == "a":
        return (
            forward_matrix(4, 5, 5),
            exponential_covariance(4, 0.2, 0.3),
            exponential_covariance(5, 0.7),
        )
    if name == "b":
        return (
            forward_matrix(6, 4, 11),
            exponential_covariance(6, 0.5, 0.2),
            exponential_covariance(4, 0.6, 2.0),
        )
    return (
        forward_matrix(8, 8, 3),
        exponential_covariance(8, 0.3, 0.1),
        exponential_covariance(8, 0.8),
    )


def posterior_precision(g: Matrix, sigma: Matrix, gamma: Matrix) -> Matrix:
    """Return ``H + Gamma^-1`` from dense inverses.

    Args:
        g: ``G``.
        sigma: ``Sigma``.
        gamma: ``Gamma``.

    Returns:
        ``G' Sigma^-1 G + Gamma^-1``.

    References:
        [EQ-MEAS-FUS-142]. The Gaussian posterior precision is classical.

    """
    h = matmul(matmul(transpose(g), inverse_spd(sigma)), g)
    inv = inverse_spd(gamma)
    n = len(gamma)
    return tuple(tuple(h[i][j] + inv[i][j] for j in range(n)) for i in range(n))


def exact_map(g: Matrix, sigma: Matrix, gamma: Matrix) -> Matrix:
    """Return ``(H + Gamma^-1)^-1 G' Sigma^-1`` from the normal equations.

    Args:
        g: ``G``.
        sigma: ``Sigma``.
        gamma: ``Gamma``.

    Returns:
        The exact posterior-mean map.

    References:
        [EQ-MEAS-FUS-142], (2.2) of [REF-SPANTINI-ETAL-2015].

    """
    return matmul(
        inverse_spd(posterior_precision(g, sigma, gamma)),
        matmul(transpose(g), inverse_spd(sigma)),
    )


def decomposition_risk(a: Matrix, g: Matrix, sigma: Matrix, gamma: Matrix) -> float:
    """Return the Bayes risk of ``a`` from the decomposition (4.1).

    Args:
        a: Map applied to the centred data.
        g: ``G``.
        sigma: ``Sigma``.
        gamma: ``Gamma``.

    Returns:
        ``n + tr[P (A - A_ex) C (A - A_ex)']``.

    References:
        [EQ-MEAS-FUS-142], (4.1) of [REF-SPANTINI-ETAL-2015].

    """
    n, m = len(gamma), len(sigma)
    p = posterior_precision(g, sigma, gamma)
    ex = exact_map(g, sigma, gamma)
    gg = matmul(matmul(g, gamma), transpose(g))
    c = tuple(tuple(gg[i][j] + sigma[i][j] for j in range(m)) for i in range(m))
    d = tuple(tuple(a[i][j] - ex[i][j] for j in range(m)) for i in range(n))
    dcd = matmul(matmul(d, c), transpose(d))
    return n + math.fsum(p[i][j] * dcd[j][i] for i in range(n) for j in range(n))


def outer_sum(rows: list[Vector], cols: list[Vector]) -> Matrix:
    """Return ``sum_i rows_i cols_i'``.

    Args:
        rows: Left vectors.
        cols: Right vectors.

    Returns:
        The matrix.

    References:
        [EQ-MEAS-FUS-140]. No mathematical equation is evaluated.

    """
    n, m = len(rows[0]), len(cols[0])
    return tuple(
        tuple(
            math.fsum(r[a] * c[b] for r, c in zip(rows, cols, strict=True))
            for b in range(m)
        )
        for a in range(n)
    )


class DecompositionTests(unittest.TestCase):
    """Closed risks of Theorems 4.1 and 4.2 against an independent route."""

    def test_wp11q_closed_risk_equals_decomposition_risk(self) -> None:
        """(4.5) and (4.8) equal the risk of the built maps at every order.

        The maps come from the module and the risk from the decomposition
        (4.1) with the normal equations; a wrong power of ``delta`` or a wrong
        tail would differ by far more than 1e-9 on these problems.
        """
        for name in ("a", "b", "c"):
            g, sigma, gamma = problem(name)
            basis = posterior_mean_low_rank(g, sigma, gamma)
            for r in range(len(gamma) + 1):
                for kind in ("low_rank", "low_rank_update"):
                    built = decomposition_risk(basis.matrix(kind, r), g, sigma, gamma)
                    closed = basis.bayes_risk(kind, r)
                    self.assertAlmostEqual(
                        built / closed, 1.0, delta=1e-9, msg=f"{name} {kind} {r}"
                    )
                    general = basis.risk_of_matrix(basis.matrix(kind, r))
                    self.assertAlmostEqual(general / closed, 1.0, delta=1e-9)

    def test_wp11q_exact_posterior_mean_has_risk_n(self) -> None:
        """The exact map has the Bayes risk ``n`` (the identity behind (4.5))."""
        for name in ("a", "b", "c"):
            g, sigma, gamma = problem(name)
            basis = posterior_mean_low_rank(g, sigma, gamma)
            n = len(gamma)
            self.assertAlmostEqual(
                basis.risk_of_matrix(basis.exact_matrix()), n, delta=1e-10 * n
            )
            self.assertAlmostEqual(
                decomposition_risk(exact_map(g, sigma, gamma), g, sigma, gamma),
                n,
                delta=1e-12,
            )

    def test_wp11q_risk_difference_formula(self) -> None:
        """``R_A - R_Ahat = sum_(i>r) d^2 (1 + d^2)(1 - d^2)`` as printed."""
        for name in ("a", "b", "c"):
            g, sigma, gamma = problem(name)
            basis = posterior_mean_low_rank(g, sigma, gamma)
            for r in range(len(gamma) + 1):
                d2 = [d * d for d in basis.delta[r:]]
                diff = math.fsum(x * (1 + x) * (1 - x) for x in d2)
                got = basis.bayes_risk("low_rank", r) - basis.bayes_risk(
                    "low_rank_update", r
                )
                self.assertAlmostEqual(got, diff, delta=1e-9 * (1 + abs(diff)))

    def test_wp11q_which_approximation_is_better(self) -> None:
        """On problem a the update is better from order 2 and the map before it.

        This is a property of this problem (``resolved = 2``): the update is
        never worse from the order ``resolved`` on, but below it the map is
        only "tends to be better" in the paper, and a counterexample is in
        ``test_wp11q_under_resolved_update_can_beat_the_map``.
        """
        g, sigma, gamma = problem("a")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        resolved = basis.resolved
        self.assertEqual(resolved, 2)
        for row in basis.risk_table():
            if row.rank >= resolved:
                self.assertLessEqual(row.low_rank_update, row.low_rank + 1e-12)
            elif row.rank >= 1:
                self.assertLess(row.low_rank, row.low_rank_update)
            self.assertEqual(row.under_resolved, row.rank < resolved)


class SimulationTests(unittest.TestCase):
    """Closed risks against seeded Monte Carlo averages."""

    def test_wp11q_monte_carlo_risk_within_mcse(self) -> None:
        """Seeded Monte Carlo losses average to (4.5) and (4.8) within 4 MCSE.

        20000 draws of ``(x, e)`` on problem b with orders 2 and 3. The window
        could fail: the closed risk of the same approximation one order lower
        lies more than 6 Monte Carlo standard errors away from the simulated
        mean, so a formula with a shifted tail would be caught.
        """
        g, sigma, gamma = problem("b")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        n, m = len(gamma), len(sigma)
        lower_g, lower_s = cholesky(gamma), cholesky(sigma)
        p = posterior_precision(g, sigma, gamma)
        rng = random.Random(20261203)
        draws = 20000
        cases = [(k, r) for r in (2, 3) for k in ("low_rank", "low_rank_update")]
        maps = {c: basis.matrix(*c) for c in cases}
        losses: dict[tuple[str, int], list[float]] = {c: [] for c in cases}
        for _ in range(draws):
            x = matvec(lower_g, tuple(rng.gauss(0.0, 1.0) for _ in range(n)))
            e = matvec(lower_s, tuple(rng.gauss(0.0, 1.0) for _ in range(m)))
            y = tuple(a + b for a, b in zip(matvec(g, x), e, strict=True))
            for c in cases:
                est = matvec(maps[c], y)
                err = tuple(u - v for u, v in zip(est, x, strict=True))
                pe = matvec(p, err)
                losses[c].append(math.fsum(a * b for a, b in zip(err, pe, strict=True)))
        for kind, r in cases:
            values = losses[(kind, r)]
            mean = math.fsum(values) / draws
            var = math.fsum((v - mean) ** 2 for v in values) / (draws - 1)
            mcse = math.sqrt(var / draws)
            closed = basis.bayes_risk(kind, r)
            self.assertLess(abs(mean - closed), 4.0 * mcse, msg=f"{kind} {r}")
            self.assertGreater(
                abs(mean - basis.bayes_risk(kind, r - 1)), 6.0 * mcse, msg=f"{kind} {r}"
            )


class OptimalityTests(unittest.TestCase):
    """No rank-``r`` map of either class has a lower risk than the optimum."""

    def test_wp11q_random_rank_r_maps_are_not_better(self) -> None:
        """200 seeded random maps of rank r have risk at least (4.5) per order.

        Random factors ``U V'`` with standard deviation 0.5 per entry (the
        best of them is 1.38 or more times the optimum on this problem, so
        this only excludes a gross error), and the optimum with a random
        rescaling of each direction (log-normal, spread 0.3). A map that beat
        the bound would fail the assertion.
        """
        g, sigma, gamma = problem("a")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        n, m = len(gamma), len(sigma)
        rng = random.Random(77)
        for r in (1, 2, 3):
            floor = basis.bayes_risk("low_rank", r)
            for _ in range(200):
                u = [tuple(rng.gauss(0, 0.5) for _ in range(n)) for _ in range(r)]
                v = [tuple(rng.gauss(0, 0.5) for _ in range(m)) for _ in range(r)]
                self.assertGreaterEqual(
                    basis.risk_of_matrix(outer_sum(u, v)), floor * (1 - 1e-12)
                )
            for _ in range(100):
                scales = [math.exp(rng.gauss(0.0, 0.3)) for _ in range(r)]
                w = [
                    tuple(s * basis.delta[i] / (1 + basis.delta[i] ** 2) * x for x in d)
                    for i, (s, d) in enumerate(
                        zip(scales, basis.prior_directions[:r], strict=True)
                    )
                ]
                a = outer_sum(w, list(basis.data_directions[:r]))
                self.assertGreaterEqual(basis.risk_of_matrix(a), floor * (1 - 1e-12))

    def test_wp11q_factor_perturbations_increase_risk_quadratically(self) -> None:
        """Perturbing the factors of the optimum raises the risk like ``eps^2``.

        With ``A = (P + eps E)(Q + eps F)'`` of rank at most ``r`` the risk is
        a quadratic in ``eps`` whose linear term vanishes at the optimum, so
        the excess at ``eps = 1e-2`` over that at ``eps = 1e-3`` is within
        10 percent of 100. A map that is only a stationary point of another
        kind (or a nonstationary one) would fail the ratio window.
        """
        g, sigma, gamma = problem("a")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        n, m = len(gamma), len(sigma)
        rng = random.Random(4)
        for r in (1, 2, 3):
            floor = basis.bayes_risk("low_rank", r)
            p = [
                tuple(
                    basis.delta[i] / (1 + basis.delta[i] ** 2) * x
                    for x in basis.prior_directions[i]
                )
                for i in range(r)
            ]
            q = list(basis.data_directions[:r])
            for _ in range(5):
                e = [tuple(rng.gauss(0, 1) for _ in range(n)) for _ in range(r)]
                f = [tuple(rng.gauss(0, 1) for _ in range(m)) for _ in range(r)]
                excess = {}
                for eps in (1e-2, 1e-3):
                    pp = [
                        tuple(a + eps * b for a, b in zip(u, w, strict=True))
                        for u, w in zip(p, e, strict=True)
                    ]
                    qq = [
                        tuple(a + eps * b for a, b in zip(u, w, strict=True))
                        for u, w in zip(q, f, strict=True)
                    ]
                    excess[eps] = basis.risk_of_matrix(outer_sum(pp, qq)) - floor
                self.assertGreater(excess[1e-3], 1e-9)
                ratio = excess[1e-2] / excess[1e-3]
                self.assertGreater(ratio, 90.0)
                self.assertLess(ratio, 110.0)

    def test_wp11q_update_class_optimum_beats_random_updates(self) -> None:
        """No ``(Gamma - B) G' Sigma^-1`` with rank ``B <= r`` beats (4.8).

        Seeded random ``B = X Y'`` (not necessarily symmetric) and the factor
        perturbation ``B = (K + eps E)(K + eps F)'`` of the optimal
        ``K K' = Gamma - Gamma_r``; the excess is quadratic in ``eps`` (ratio
        in (90, 110) between 1e-2 and 1e-3).
        """
        g, sigma, gamma = problem("a")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        n = len(gamma)
        gain = basis.information_gain
        rng = random.Random(9)

        def risk_of_b(b: Matrix) -> float:
            """Return the risk of ``(Gamma - B) G' Sigma^-1``.

            Args:
                b: The update ``B``.

            Returns:
                The Bayes risk.

            References:
                [EQ-MEAS-FUS-141], (4.2) of [REF-SPANTINI-ETAL-2015].

            """
            diff = tuple(
                tuple(gamma[i][j] - b[i][j] for j in range(n)) for i in range(n)
            )
            return basis.risk_of_matrix(matmul(diff, gain))

        for r in (1, 2):
            floor = basis.bayes_risk("low_rank_update", r)
            for _ in range(200):
                x = [tuple(rng.gauss(0, 0.7) for _ in range(n)) for _ in range(r)]
                y = [tuple(rng.gauss(0, 0.7) for _ in range(n)) for _ in range(r)]
                self.assertGreaterEqual(risk_of_b(outer_sum(x, y)), floor * (1 - 1e-12))
            k = [
                tuple(
                    math.sqrt(basis.delta[i] ** 2 / (1 + basis.delta[i] ** 2)) * z
                    for z in basis.prior_directions[i]
                )
                for i in range(r)
            ]
            self.assertAlmostEqual(risk_of_b(outer_sum(k, k)) / floor, 1.0, delta=1e-10)
            for _ in range(5):
                e = [tuple(rng.gauss(0, 1) for _ in range(n)) for _ in range(r)]
                f = [tuple(rng.gauss(0, 1) for _ in range(n)) for _ in range(r)]
                excess = {}
                for eps in (1e-2, 1e-3):
                    kl = [
                        tuple(a + eps * b for a, b in zip(u, w, strict=True))
                        for u, w in zip(k, e, strict=True)
                    ]
                    kr = [
                        tuple(a + eps * b for a, b in zip(u, w, strict=True))
                        for u, w in zip(k, f, strict=True)
                    ]
                    excess[eps] = risk_of_b(outer_sum(kl, kr)) - floor
                self.assertGreater(excess[1e-3], 1e-9)
                ratio = excess[1e-2] / excess[1e-3]
                self.assertGreater(ratio, 90.0)
                self.assertLess(ratio, 110.0)


class FullRankTests(unittest.TestCase):
    """Full order reproduces the exact posterior mean."""

    def test_wp11q_full_rank_equals_exact_posterior_mean(self) -> None:
        """Both approximations at order ``n`` equal the exact mean at 1e-12.

        Compared with the data-space mean of
        :func:`uncertis.inverse.gaussian.linear.linear_gaussian_posterior`
        (a nonzero prior mean, seeded data) and with the normal-equation
        map; also for the order ``triplets``.
        """
        for name in ("a", "b", "c"):
            g, sigma, gamma = problem(name)
            n, m = len(gamma), len(sigma)
            rng = random.Random(31)
            mu = tuple(rng.gauss(0, 1) for _ in range(n))
            y = tuple(rng.gauss(0, 2) for _ in range(m))
            basis = posterior_mean_low_rank(g, sigma, gamma, mu)
            ref = linear_gaussian_posterior(
                g,
                y,
                noise=DenseCovariance(sigma),
                prior_mean=mu,
                prior_covariance=DenseCovariance(gamma),
            ).mean
            scale = max(abs(v) for v in ref)
            for kind in ("low_rank", "low_rank_update"):
                for r in (n, basis.triplets):
                    got = basis.posterior_mean(y, kind, r)
                    err = max(abs(a - b) for a, b in zip(got, ref, strict=True))
                    self.assertLess(err, 1e-12 * max(scale, 1.0), msg=f"{name} {kind}")
            ex = exact_map(g, sigma, gamma)
            ours = basis.low_rank_matrix(n)
            err = max(abs(ours[i][j] - ex[i][j]) for i in range(n) for j in range(m))
            self.assertLess(err, 1e-12 * max(abs(v) for row in ex for v in row))

    def test_wp11q_simplified_form_of_the_optimal_map(self) -> None:
        """``A_r = sum (1 + d^2)^-1 w w' G' Sigma^-1`` and ``v = Sigma^-1 G w / d``."""
        g, sigma, gamma = problem("b")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        sinv_g = matmul(inverse_spd(sigma), g)
        for r in range(1, basis.triplets + 1):
            terms = [
                tuple(x / (1 + basis.delta[i] ** 2) for x in basis.prior_directions[i])
                for i in range(r)
            ]
            simple = matmul(
                outer_sum(terms, list(basis.prior_directions[:r])),
                basis.information_gain,
            )
            full = basis.low_rank_matrix(r)
            err = max(
                abs(simple[a][b] - full[a][b])
                for a in range(len(gamma))
                for b in range(len(sigma))
            )
            self.assertLess(err, 1e-12)
        for i in range(basis.triplets):
            expected = tuple(
                x / basis.delta[i] for x in matvec(sinv_g, basis.prior_directions[i])
            )
            for a, b in zip(basis.data_directions[i], expected, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)


class SubspaceAgreementTests(unittest.TestCase):
    """The eigenpairs agree with the existing likelihood-informed subspace."""

    def test_wp11q_eigenpairs_equal_likelihood_informed_subspace(self) -> None:
        """``delta^2`` and ``w_i`` equal those of the existing function.

        The module uses the singular value decomposition of ``B``, the existing
        function the ``n x n`` Gram eigenproblem; eigenvalues agree to 1e-10
        (relative to the largest),
        directions up to sign to 1e-8 (the eigenvalues are distinct), the
        orthonormality ``w' Gamma^-1 w`` and ``v' Sigma v`` to 1e-10 and the
        order-``r`` update covariance and mean equal ``posterior_covariance``
        and ``posterior_mean`` of the existing class to 1e-12.
        """
        for name in ("a", "b", "c"):
            g, sigma, gamma = problem(name)
            n, m = len(gamma), len(sigma)
            rng = random.Random(8)
            y = tuple(rng.gauss(0, 1) for _ in range(m))
            basis = posterior_mean_low_rank(g, sigma, gamma)
            lis = likelihood_informed_subspace_linear(g, sigma, gamma)
            top = lis.eigenvalues[0]
            for i in range(n):
                self.assertAlmostEqual(
                    basis.delta[i] ** 2, lis.eigenvalues[i], delta=1e-10 * top
                )
            inv = inverse_spd(gamma)
            for i in range(basis.triplets):
                w, ref = basis.prior_directions[i], lis.directions[i]
                sign = (
                    1.0 if sum(a * b for a, b in zip(w, ref, strict=True)) > 0 else -1
                )
                for a, b in zip(w, ref, strict=True):
                    self.assertAlmostEqual(a, sign * b, delta=1e-8 * max(1.0, abs(b)))
                self.assertAlmostEqual(
                    sum(a * b for a, b in zip(w, matvec(inv, w), strict=True)),
                    1.0,
                    delta=1e-10,
                )
                v = basis.data_directions[i]
                self.assertAlmostEqual(
                    sum(a * b for a, b in zip(v, matvec(sigma, v), strict=True)),
                    1.0,
                    delta=1e-10,
                )
            for r in range(n + 1):
                cov = basis.update_covariance(r)
                ref_cov = lis.posterior_covariance(r)
                err = max(
                    abs(cov[i][j] - ref_cov[i][j]) for i in range(n) for j in range(n)
                )
                self.assertLess(err, 1e-12 * (1 + top))
                got = basis.posterior_mean(y, "low_rank_update", r)
                ref_mean = lis.posterior_mean(y, r)
                self.assertLess(
                    max(abs(a - b) for a, b in zip(got, ref_mean, strict=True)),
                    1e-11,
                )


class RiskTableTests(unittest.TestCase):
    """A measured table of the risk against the order."""

    STORED = {
        # order: (low-rank risk, low-rank-update risk) of problem c, as
        # printed by one run of the module (a regression record, not an
        # independent oracle; the oracle is the decomposition below).
        0: ("280.1914", "15464908.6583"),
        2: ("16.4077", "251.1779"),
        3: ("10.2028", "12.2904"),
        4: ("8.5839", "8.0476"),
        6: ("8.0365", "8.0000"),
    }

    def test_wp11q_risk_table_on_problem_c(self) -> None:
        """The table of problem c is monotone, ends at ``n`` and matches the maps.

        Every entry equals the risk of the built map from the decomposition
        (independent of the eigenpairs) at 1e-9; both columns fall with the
        order, are at least ``n`` and equal ``n`` from the order ``triplets``.
        """
        g, sigma, gamma = problem("c")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        n = len(gamma)
        table = basis.risk_table()
        self.assertEqual(len(table), n + 1)
        for row in table:
            for kind, value in (
                ("low_rank", row.low_rank),
                ("low_rank_update", row.low_rank_update),
            ):
                built = decomposition_risk(
                    basis.matrix(kind, row.rank), g, sigma, gamma
                )
                self.assertAlmostEqual(built / value, 1.0, delta=1e-9)
                self.assertGreaterEqual(value, n - 1e-12)
        for prev, cur in zip(table, table[1:], strict=False):
            self.assertLessEqual(cur.low_rank, prev.low_rank + 1e-12)
            self.assertLessEqual(cur.low_rank_update, prev.low_rank_update + 1e-9)
        self.assertAlmostEqual(table[-1].low_rank, n, delta=1e-12)
        self.assertAlmostEqual(table[-1].low_rank_update, n, delta=1e-12)
        for order, (low, update) in self.STORED.items():
            self.assertLessEqual(
                abs(table[order].low_rank - float(low)), half_unit(low)
            )
            self.assertLessEqual(
                abs(table[order].low_rank_update - float(update)), half_unit(update)
            )
        subset = basis.risk_table((0, 2, 4))
        self.assertEqual([row.rank for row in subset], [0, 2, 4])
        self.assertEqual(subset[1].low_rank, table[2].low_rank)


def sym_function(matrix: Matrix, function: object) -> Matrix:
    """Return ``Q f(Lambda) Q'`` for a symmetric matrix.

    Args:
        matrix: Symmetric matrix.
        function: Callable applied to each eigenvalue.

    Returns:
        The matrix function.

    References:
        [REF-GOLUB-VANLOAN-2013]. The spectral definition is classical.

    """
    values, vectors = symmetric_eigen(matrix)
    n = len(matrix)
    f = [function(v) for v in values]  # type: ignore[operator]
    return tuple(
        tuple(
            math.fsum(vectors[i][k] * f[k] * vectors[j][k] for k in range(n))
            for j in range(n)
        )
        for i in range(n)
    )


def tail_squares(matrix: Matrix) -> list[float]:
    """Return the squared singular values of ``matrix`` in descending order.

    Args:
        matrix: Rectangular matrix.

    Returns:
        Eigenvalues of ``M M'`` in descending order, rounding negatives to 0.

    References:
        [REF-GOLUB-VANLOAN-2013]. Eckart-Young is classical.

    """
    values, _ = symmetric_eigen(matmul(matrix, transpose(matrix)))
    return sorted((max(v, 0.0) for v in values), reverse=True)


def eckart_young_risks(
    g: Matrix, sigma: Matrix, gamma: Matrix
) -> tuple[list[float], list[float]]:
    """Return the optimal risks of the two classes from dense linear algebra.

    Args:
        g: ``G``.
        sigma: ``Sigma``.
        gamma: ``Gamma``.

    Returns:
        ``(map_risks, update_risks)`` for orders ``0 .. n``. With
        ``P = R' R``, ``C = Q Q'`` and ``A_ex`` the exact map the risk of the
        rank class is ``n + sum`` of the dropped squared singular values of
        ``R A_ex Q``; for the update class it is ``n +`` the same for
        ``R (Gamma - Gamma_post) T`` with ``T^2 = H Gamma H + H``.

    References:
        [EQ-MEAS-FUS-142]. Derived here from the decomposition (4.1) and the
        Eckart-Young theorem (classical, not read); no eigenpair of the
        pencil of the module is used.

    """
    n, m = len(gamma), len(sigma)
    p = posterior_precision(g, sigma, gamma)
    r_mat = transpose(cholesky(p))
    gg = matmul(matmul(g, gamma), transpose(g))
    c = tuple(tuple(gg[i][j] + sigma[i][j] for j in range(m)) for i in range(m))
    q = cholesky(c)
    a_ex = exact_map(g, sigma, gamma)
    map_sq = tail_squares(matmul(matmul(r_mat, a_ex), q))
    post = inverse_spd(p)
    k = tuple(tuple(gamma[i][j] - post[i][j] for j in range(n)) for i in range(n))
    h = matmul(matmul(transpose(g), inverse_spd(sigma)), g)
    t2 = matmul(matmul(h, gamma), h)
    t2 = tuple(tuple(t2[i][j] + h[i][j] for j in range(n)) for i in range(n))
    t_mat = sym_function(
        tuple(tuple(0.5 * (t2[i][j] + t2[j][i]) for j in range(n)) for i in range(n)),
        lambda v: math.sqrt(max(v, 0.0)),
    )
    upd_sq = tail_squares(matmul(matmul(r_mat, k), t_mat))
    return (
        [n + math.fsum(map_sq[r:]) for r in range(n + 1)],
        [n + math.fsum(upd_sq[r:]) for r in range(n + 1)],
    )


def rational_rotation(index: int) -> tuple[tuple[Fraction, ...], ...]:
    """Return one of two exactly orthogonal rational 3 x 3 matrices.

    Args:
        index: 0 or 1.

    Returns:
        The matrix as fractions.

    References:
        [EQ-MEAS-FUS-143]. No mathematical equation is evaluated.

    """
    rows = (
        ((1, 2, 2), (2, 1, -2), (2, -2, 1)),
        ((2, 2, 1), (2, -1, -2), (1, -2, 2)),
    )[index]
    return tuple(tuple(Fraction(v, 3) for v in row) for row in rows)


def orthogonal(size: int, seed: int) -> Matrix:
    """Return a seeded orthogonal matrix by Gram-Schmidt of Gaussian columns.

    Args:
        size: Dimension.
        seed: Seed.

    Returns:
        An orthogonal matrix.

    References:
        [REF-GOLUB-VANLOAN-2013]. Gram-Schmidt is classical.

    """
    rng = random.Random(seed)
    cols: list[list[float]] = []
    for _ in range(size):
        v = [rng.gauss(0.0, 1.0) for _ in range(size)]
        for _ in range(2):
            for c in cols:
                d = math.fsum(a * b for a, b in zip(v, c, strict=True))
                v = [a - d * b for a, b in zip(v, c, strict=True)]
        nrm = math.sqrt(math.fsum(a * a for a in v))
        cols.append([a / nrm for a in v])
    return tuple(tuple(cols[j][i] for j in range(size)) for i in range(size))


class EckartYoungOracleTests(unittest.TestCase):
    """The closed risks equal the optima of an independent dense computation."""

    def test_wp11q_closed_risks_equal_eckart_young_optima(self) -> None:
        """(4.5) and (4.8) equal the Eckart-Young optima at 1e-9 relative.

        The oracle uses the dense normal equations, two Cholesky factors and
        eigenvalues of ``M M'``, never the generalized eigenpairs of the
        module; a wrong optimum (any other rank-``r`` map of the class)
        would have a larger risk than the oracle and a wrong power of
        ``delta`` would differ at once.
        """
        for name in ("a", "b", "c"):
            g, sigma, gamma = problem(name)
            basis = posterior_mean_low_rank(g, sigma, gamma)
            map_risk, update_risk = eckart_young_risks(g, sigma, gamma)
            for r in range(len(gamma) + 1):
                self.assertAlmostEqual(
                    basis.bayes_risk("low_rank", r) / map_risk[r], 1.0, delta=1e-9
                )
                self.assertAlmostEqual(
                    basis.bayes_risk("low_rank_update", r) / update_risk[r],
                    1.0,
                    delta=1e-9,
                    msg=f"{name} {r}",
                )

    def test_wp11q_under_resolved_update_can_beat_the_map(self) -> None:
        """An under-resolved order does not always favour the low-rank map.

        ``G = diag(delta)`` with ``delta^2 = (5, 1.05, 0.9, 0.89, 0.88,
        0.87)`` and ``Sigma = Gamma = I``: ``resolved = 2`` and order 1 is
        flagged under-resolved, yet the update risk 9.931569 is below the map
        risk 10.59 (the paper only says under-resolved approximations "tend
        to be" better with the map). Both values equal the Eckart-Young
        optima and ``risk_of_matrix`` of the built maps.
        """
        d2 = (5.0, 1.05, 0.9, 0.89, 0.88, 0.87)
        n = len(d2)
        g = tuple(
            tuple(math.sqrt(d2[i]) if i == j else 0.0 for j in range(n))
            for i in range(n)
        )
        eye = exponential_covariance(n, 0.0)
        basis = posterior_mean_low_rank(g, eye, eye)
        self.assertEqual(basis.resolved, 2)
        row = basis.risk_table()[1]
        self.assertTrue(row.under_resolved)
        self.assertAlmostEqual(row.low_rank, 10.59, delta=1e-12)
        self.assertAlmostEqual(
            row.low_rank_update, 6 + math.fsum(x**3 for x in d2[1:]), delta=1e-12
        )
        self.assertAlmostEqual(row.low_rank_update, 9.931569, delta=5e-7)
        self.assertLess(row.low_rank_update, row.low_rank)
        for kind, value in (
            ("low_rank", row.low_rank),
            ("low_rank_update", row.low_rank_update),
        ):
            self.assertAlmostEqual(
                basis.risk_of_matrix(basis.matrix(kind, 1)) / value, 1.0, delta=1e-12
            )
        map_risk, update_risk = eckart_young_risks(g, eye, eye)
        self.assertAlmostEqual(map_risk[1], row.low_rank, delta=1e-9)
        self.assertAlmostEqual(update_risk[1], row.low_rank_update, delta=1e-9)

    def test_wp11q_risk_at_a_tie_does_not_depend_on_the_split(self) -> None:
        """A rank that splits an eigenvalue tie has the same risk for any split.

        ``G = diag(3, 2, 2, 0.5, 0.1)``, ``Sigma = Gamma = I``: at order 2 the
        optimum is ``e1`` plus any unit vector in ``span(e2, e3)``. The risk
        of the module's map and of the maps with the vector at angles 0, 0.7
        and pi/2 equals 9.26 within 1e-12; the module's map has a rank-one
        block of trace 0.4 on the tie; and the same direction with the
        opposite sign in the data vector (a wrong pairing) is not optimal.
        """
        d = (3.0, 2.0, 2.0, 0.5, 0.1)
        n = len(d)
        g = tuple(tuple(d[i] if i == j else 0.0 for j in range(n)) for i in range(n))
        eye = exponential_covariance(n, 0.0)
        basis = posterior_mean_low_rank(g, eye, eye)
        closed = basis.bayes_risk("low_rank", 2)
        self.assertAlmostEqual(closed, 9.26, delta=1e-12)
        mod = basis.low_rank_matrix(2)
        self.assertAlmostEqual(basis.risk_of_matrix(mod), closed, delta=1e-12)
        block = ((mod[1][1], mod[1][2]), (mod[2][1], mod[2][2]))
        self.assertAlmostEqual(block[0][0] + block[1][1], 0.4, delta=1e-12)
        self.assertAlmostEqual(
            block[0][0] * block[1][1] - block[0][1] * block[1][0], 0.0, delta=1e-12
        )

        def split_map(angle: float, sign: float) -> Matrix:
            """Return the order-2 map with the tie direction at ``angle``.

            Args:
                angle: Angle in the plane of ``e2`` and ``e3``.
                sign: Sign of the data vector against the parameter vector.

            Returns:
                The ``5 x 5`` map.

            References:
                [EQ-MEAS-FUS-140]. The map is built from its definition.

            """
            w = (0.0, math.cos(angle), math.sin(angle), 0.0, 0.0)
            a = [[0.0] * n for _ in range(n)]
            a[0][0] = 3.0 / 10.0
            for i in range(n):
                for j in range(n):
                    a[i][j] += sign * 0.4 * w[i] * w[j]
            return tuple(tuple(row) for row in a)

        for angle in (0.0, 0.7, math.pi / 2):
            self.assertAlmostEqual(
                basis.risk_of_matrix(split_map(angle, 1.0)), closed, delta=1e-12
            )
        self.assertGreater(basis.risk_of_matrix(split_map(0.7, -1.0)), closed + 1.0)


class IllConditionedTests(unittest.TestCase):
    """Large singular values must not hide resolvable directions."""

    def test_wp11q_large_delta_keeps_small_directions_diagonal(self) -> None:
        """``G = diag(1e6, 0.7, 0.3)``: full order is the exact mean.

        The exact mean of ``y = (1, 1, 1)`` is ``(1e6 / (1 + 1e12), 0.7 /
        1.49, 0.3 / 1.09)``. A threshold relative to ``delta_1`` (the first
        version of the module used 1e-12) kept one direction and returned
        ``(1e-6, 0, 0)``, an error of 0.47 in the second entry, which the window
        1e-13 excludes (the measured error is below 1e-16). The closed risk 3.58 at
        order 1 equals the risk of the built map within 1e-10 and the update
        risk at order 1 equals ``3 + 0.49^3 + 0.09^3``.
        """
        g = ((1e6, 0.0, 0.0), (0.0, 0.7, 0.0), (0.0, 0.0, 0.3))
        eye = exponential_covariance(3, 0.0)
        basis = posterior_mean_low_rank(g, eye, eye)
        expected = (1e6 / (1 + 1e12), 0.7 / 1.49, 0.3 / 1.09)
        y = (1.0, 1.0, 1.0)
        for kind in ("low_rank", "low_rank_update"):
            got = basis.posterior_mean(y, kind, 3)
            for a, b in zip(got, expected, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-13)
        self.assertAlmostEqual(basis.bayes_risk("low_rank", 1), 3.58, delta=1e-12)
        self.assertAlmostEqual(
            basis.risk_of_matrix(basis.low_rank_matrix(1)), 3.58, delta=1e-10
        )
        upd = 3.0 + 0.49**3 + 0.09**3
        self.assertAlmostEqual(basis.bayes_risk("low_rank_update", 1), upd, delta=1e-9)
        self.assertAlmostEqual(
            basis.risk_of_matrix(basis.low_rank_update_matrix(1)) / upd,
            1.0,
            delta=1e-10,
        )

    def test_wp11q_large_delta_keeps_small_directions_rotated(self) -> None:
        """``G = Q1 diag(1e6, 0.7, 0.3) Q2'`` with exact rational rotations.

        The exact map is ``Q2 diag(d / (1 + d^2)) Q1'`` in rational
        arithmetic (``Sigma = Gamma = I``). The map of order 3 of either
        class equals it within 1e-9 (measured 7.8e-12; the entries of ``G`` are
        rounded to floats, perturbing the small singular values by at most
        about 2e-11). The
        reported risk at order 1 is within 1e-5 of 3.58 and the risk of the
        built map within a relative 1e-4: evaluating the risk of a map in the
        standard basis has an absolute error of about ``eps (1 + delta_1^2)``
        (here 7.8e-5 measured against 3.58), and the first version of the
        module was off by 0.58.
        """
        q1, q2 = rational_rotation(0), rational_rotation(1)
        d = (Fraction(10**6), Fraction(7, 10), Fraction(3, 10))
        g_exact = [
            [sum(q1[i][k] * d[k] * q2[j][k] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
        a_exact = [
            [
                sum(q2[i][k] * d[k] / (1 + d[k] ** 2) * q1[j][k] for k in range(3))
                for j in range(3)
            ]
            for i in range(3)
        ]
        g = tuple(tuple(float(v) for v in row) for row in g_exact)
        eye = exponential_covariance(3, 0.0)
        basis = posterior_mean_low_rank(g, eye, eye)
        for kind in ("low_rank", "low_rank_update"):
            built = basis.matrix(kind, 3)
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(
                        built[i][j], float(a_exact[i][j]), delta=1e-9, msg=kind
                    )
        self.assertAlmostEqual(basis.bayes_risk("low_rank", 1), 3.58, delta=1e-5)
        self.assertAlmostEqual(
            basis.risk_of_matrix(basis.low_rank_matrix(1)) / 3.58, 1.0, delta=1e-4
        )

    def test_wp11q_risk_never_below_the_minimum(self) -> None:
        """The risk of a map is not below ``n`` beyond rounding.

        Six parameters and readings with ``delta = (1e4, 1e2, 1, 1e-2, 1e-7,
        1e-9)`` built from seeded orthogonal factors, diagonal ``Sigma`` and
        ``Gamma`` of condition number 10. The cancelling form
        ``tr[P (A C A' - A G Gamma - Gamma G' A' + Gamma)]`` returned a value
        below 6 here (the test asserts that this form is more than 1e-9 off,
        so that the window can fail); the whitened form of
        ``risk_of_matrix`` gives at least ``6 (1 - 1e-8)`` for the exact
        map and agrees with the closed form for the order-4 map within 1e-9
        relative.
        """
        n = 6
        sig_d = (1.0, 2.0, 3.0, 5.0, 8.0, 10.0)
        gam_d = (10.0, 7.0, 5.0, 3.0, 2.0, 1.0)
        sigma = tuple(
            tuple(sig_d[i] if i == j else 0.0 for j in range(n)) for i in range(n)
        )
        gamma = tuple(
            tuple(gam_d[i] if i == j else 0.0 for j in range(n)) for i in range(n)
        )
        delta = (1e4, 1e2, 1.0, 1e-2, 1e-7, 1e-9)
        u, v = orthogonal(n, 11), orthogonal(n, 12)
        b = tuple(
            tuple(
                math.fsum(u[i][k] * delta[k] * v[j][k] for k in range(n))
                for j in range(n)
            )
            for i in range(n)
        )
        # G = S B L^-1 with S, L diagonal square roots: B = S^-1 G L.
        g = tuple(
            tuple(math.sqrt(sig_d[i]) * b[i][j] / math.sqrt(gam_d[j]) for j in range(n))
            for i in range(n)
        )
        basis = posterior_mean_low_rank(g, sigma, gamma)
        for a, e in zip(basis.delta, delta, strict=True):
            self.assertAlmostEqual(a / e, 1.0, delta=1e-5 if e > 1e-8 else 1.0)
        exact = basis.risk_of_matrix(basis.exact_matrix())
        self.assertGreaterEqual(exact, n * (1 - 1e-8))
        for kind in ("low_rank", "low_rank_update"):
            for r in (1, 4):
                built = basis.risk_of_matrix(basis.matrix(kind, r))
                closed = basis.bayes_risk(kind, r)
                self.assertGreaterEqual(built, n * (1 - 1e-8))
                self.assertAlmostEqual(built / closed, 1.0, delta=1e-9, msg=kind)
        a4 = basis.low_rank_matrix(4)
        old = cancelling_risk(a4, g, sigma, gamma)
        self.assertGreater(abs(old / basis.bayes_risk("low_rank", 4) - 1.0), 1e-9)


def cancelling_risk(a: Matrix, g: Matrix, sigma: Matrix, gamma: Matrix) -> float:
    """Return the risk by the form that subtracts large terms.

    Args:
        a: Map.
        g: ``G``.
        sigma: ``Sigma``.
        gamma: ``Gamma``.

    Returns:
        ``tr[P (A C A' - A G Gamma - Gamma G' A' + Gamma)]``.

    References:
        [EQ-MEAS-FUS-142]. This is the first form of the record, kept in the
        test to show where it cancels.

    """
    n, m = len(gamma), len(sigma)
    p = posterior_precision(g, sigma, gamma)
    gg = matmul(matmul(g, gamma), transpose(g))
    c = tuple(tuple(gg[i][j] + sigma[i][j] for j in range(m)) for i in range(m))
    aca = matmul(matmul(a, c), transpose(a))
    cross = matmul(a, matmul(g, gamma))
    return math.fsum(
        p[i][j] * (aca[i][j] - cross[i][j] - cross[j][i] + gamma[i][j])
        for i in range(n)
        for j in range(n)
    )


class RouteTests(unittest.TestCase):
    """The decomposition of the smaller side and the Gram-matrix routes agree."""

    def test_wp11q_tall_and_wide_agree_with_both_gram_routes(self) -> None:
        """``delta^2`` equals the eigenvalues of ``B B'`` and of ``B' B``.

        One tall (40 readings, 3 parameters) and one wide (3 readings, 40
        parameters) seeded problem; the module's values agree with the
        dense Jacobi eigenvalues of both Gram matrices within 1e-9 of the
        largest, and the ``n x n`` route of
        ``likelihood_informed_subspace_linear`` for the wide case.
        """
        for m, n in ((40, 3), (3, 40)):
            g = forward_matrix(m, n, 5 + m)
            sigma = exponential_covariance(m, 0.3, 0.5)
            gamma = exponential_covariance(n, 0.6)
            basis = posterior_mean_low_rank(g, sigma, gamma)
            b = basis.whitened_forward
            small, big = (m, n) if m < n else (n, m)
            for gram in (
                matmul(b, transpose(b)),
                matmul(transpose(b), b),
            ):
                values, _ = symmetric_eigen(gram)
                top = sorted(values, reverse=True)[:small]
                for i in range(small):
                    self.assertAlmostEqual(
                        basis.delta[i] ** 2, top[i], delta=1e-9 * top[0]
                    )
            self.assertEqual(basis.triplets, small)
            self.assertEqual(len(basis.delta), n)
            self.assertEqual(max(m, n), big)
            lis = likelihood_informed_subspace_linear(g, sigma, gamma)
            for i in range(n):
                self.assertAlmostEqual(
                    basis.delta[i] ** 2, lis.eigenvalues[i], delta=1e-9 * top[0]
                )

    def test_wp11q_many_readings_few_parameters_is_fast(self) -> None:
        """150 readings and 2 parameters take well under a second.

        The first version diagonalized the ``m x m`` problem and took 14.5 s
        on this machine; the bound here (5 s) is loose so the test does not
        depend on the machine, and the result equals the dense posterior.
        """
        g = forward_matrix(150, 2, 9)
        eye_m = exponential_covariance(150, 0.0)
        eye_n = exponential_covariance(2, 0.0)
        start = time.perf_counter()
        basis = posterior_mean_low_rank(g, eye_m, eye_n)
        self.assertLess(time.perf_counter() - start, 5.0)
        err = max(
            abs(a - b)
            for ra, rb in zip(
                basis.low_rank_matrix(2), exact_map(g, eye_m, eye_n), strict=True
            )
            for a, b in zip(ra, rb, strict=True)
        )
        self.assertLess(err, 1e-12)


class ValidationTests(unittest.TestCase):
    """Argument checks, limits and the zero map."""

    def test_wp11q_zero_forward_map_keeps_the_prior(self) -> None:
        """With ``G = 0`` every ``delta`` is zero and every map is zero."""
        n = 3
        basis = posterior_mean_low_rank(
            ((0.0,) * n, (0.0,) * n),
            ((1.0, 0.0), (0.0, 1.0)),
            exponential_covariance(n, 0.5),
        )
        self.assertEqual(basis.triplets, 2)
        self.assertEqual(basis.delta, (0.0,) * n)
        for kind in ("low_rank", "low_rank_update"):
            for r in range(n + 1):
                self.assertEqual(basis.bayes_risk(kind, r), float(n))
        self.assertEqual(basis.posterior_mean((1.0, 2.0)), (0.0,) * n)

    def test_wp11q_arguments_are_checked(self) -> None:
        """Bad shapes, orders, kinds and matrices raise ``ValueError``."""
        g, sigma, gamma = problem("a")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        with self.assertRaises(ValueError):
            posterior_mean_low_rank(g, sigma, exponential_covariance(4, 0.2))
        with self.assertRaises(ValueError):
            posterior_mean_low_rank(g, ((1.0, 2.0), (2.0, 1.0)), gamma)
        with self.assertRaises(ValueError):
            posterior_mean_low_rank(g, sigma, gamma, prior_mean=(0.0,))
        with self.assertRaises(ValueError):
            posterior_mean_low_rank(((1.0,) * 201,), ((1.0,),), ((1.0,),) * 201)
        with self.assertRaises(ValueError):
            posterior_mean_low_rank(((1.0,),) * 201, ((1.0,),) * 201, ((1.0,),))
        with self.assertRaises(ValueError):
            posterior_mean_low_rank((), sigma, gamma)
        with self.assertRaises(ValueError):
            basis.low_rank_matrix(6)
        with self.assertRaises(ValueError):
            basis.low_rank_matrix(-1)
        with self.assertRaises(ValueError):
            basis.bayes_risk("exact", 1)
        with self.assertRaises(ValueError):
            basis.matrix("other", 1)
        with self.assertRaises(ValueError):
            basis.posterior_mean((1.0,), "low_rank", 1)
        with self.assertRaises(ValueError):
            basis.posterior_mean((1.0, 2.0, float("nan"), 0.0), "low_rank", 1)
        with self.assertRaises(ValueError):
            basis.risk_of_matrix(((1.0,),))

    def test_wp11q_basis_is_a_frozen_dataclass(self) -> None:
        """The result is immutable and exposes the sizes."""
        g, sigma, gamma = problem("a")
        basis = posterior_mean_low_rank(g, sigma, gamma)
        self.assertIsInstance(basis, LowRankMeanBasis)
        self.assertEqual(basis.dimension, 5)
        self.assertEqual(basis.triplets, 4)
        with self.assertRaises(AttributeError):
            basis.delta = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
