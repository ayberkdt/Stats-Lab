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
  :func:`probstat.measurement.likelihood_informed_subspace_linear`.

Test names start with ``wp11q``.

References:
    [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141], [EQ-MEAS-FUS-142],
    [EQ-MEAS-FUS-143], [EQ-MEAS-FUS-070].

"""

from __future__ import annotations

import math
import random
import unittest

from probstat.inverse.linear_gaussian import linear_gaussian_posterior
from probstat.linalg import cholesky, inverse_spd, matmul, matvec, transpose
from probstat.linalg.covariance_operators import DenseCovariance
from probstat.linalg.dense import Matrix, Vector
from probstat.measurement import (
    LowRankMeanBasis,
    likelihood_informed_subspace_linear,
    posterior_mean_low_rank,
)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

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
        """The update wins from the order ``#{delta^2 > 1}``, the map before it."""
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

        Random factors ``U V'`` with the scale of the optimum, and the
        optimum with a random rescaling of each direction. A map that beat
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
        :func:`probstat.inverse.linear_gaussian.linear_gaussian_posterior`
        (a nonzero prior mean, seeded data) and with the normal-equation
        map; also for the order ``kept``.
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
                for r in (n, basis.kept):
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
        for r in range(1, basis.kept + 1):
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
        for i in range(basis.kept):
            expected = tuple(
                x / basis.delta[i] for x in matvec(sinv_g, basis.prior_directions[i])
            )
            for a, b in zip(basis.data_directions[i], expected, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)


class SubspaceAgreementTests(unittest.TestCase):
    """The eigenpairs agree with the existing likelihood-informed subspace."""

    def test_wp11q_eigenpairs_equal_likelihood_informed_subspace(self) -> None:
        """``delta^2`` and ``w_i`` equal those of the existing function.

        The module uses the ``m x m`` eigenproblem, the existing function the
        ``n x n`` one; eigenvalues agree to 1e-10 (relative to the largest),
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
            for i in range(basis.kept):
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
        order, are at least ``n`` and equal ``n`` from the order ``kept``.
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


class ValidationTests(unittest.TestCase):
    """Argument checks, limits and the zero map."""

    def test_wp11q_zero_forward_map_keeps_the_prior(self) -> None:
        """With ``G = 0`` there are no directions and every map is zero."""
        n = 3
        basis = posterior_mean_low_rank(
            ((0.0,) * n, (0.0,) * n),
            ((1.0, 0.0), (0.0, 1.0)),
            exponential_covariance(n, 0.5),
        )
        self.assertEqual(basis.kept, 0)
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
        self.assertEqual(basis.kept, 4)
        with self.assertRaises(AttributeError):
            basis.delta = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
