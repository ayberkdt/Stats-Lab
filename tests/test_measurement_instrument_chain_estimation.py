"""Tests for the aging smoother, the estimated variances and fits from codes.

No roadmap fixture carries these numbers (work package 04 asks for the
features without values), so no test name has an ``FX-`` prefix. The oracles
are recomputed in the tests by routes that are independent of the code under
test:

- the smoother is compared with the dense Gaussian conditioning of the
  stacked states (prior covariance from explicit sums of transition
  products, solved by Gaussian elimination); a prior of rank one exercises the
  pseudo-inverse branch, and the zero-process-variance limit is compared
  with the closed-form Bayesian regression;
- the innovations log-likelihood is compared with the dense log marginal
  likelihood, and the maximum with a three-dimensional grid of the
  likelihood, a closed form (known state, only the noise variance free), a
  profile over a fixed rate variance and a finite-difference Hessian of the
  dense log-likelihood; bias and coverage are seeded diagnostics judged
  against their Monte Carlo standard errors;
- the likelihood of codes is compared with differences of the normal
  distribution function of the standard library, with numerical integration
  of the density over a cell, with the midpoint expansion of the cell
  probability, and the fit with the continuous fit as the step goes to zero,
  with a grid whose level means are maximized by golden-section search and
  with a seeded study of the bias.

References:
    [EQ-MEAS-INST-030], [EQ-MEAS-INST-031], [EQ-MEAS-INST-032],
    [EQ-MEAS-INST-033], [EQ-MEAS-INST-034].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from statistics import NormalDist

from probstat.measurement import (
    AgingModel,
    StateProcess,
    aging_filter,
    aging_smoother,
    aging_variance_intervals,
    aging_variance_study,
    code_log_likelihood,
    code_profile_log_likelihood,
    fit_aging_variances,
    fit_variance_from_codes,
    fit_variance_function,
    level_statistics,
    quantization_bias_study,
    quantize_readings,
    simulate_aging_record,
    simulate_level_readings,
)

Matrix = list[list[float]]
NORMAL = NormalDist()


def matmul(a: Matrix, b: Matrix) -> Matrix:
    """Return the matrix product.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        ``a b``.

    References:
        [EQ-MEAS-INST-030].

    """
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def transpose(a: Matrix) -> Matrix:
    """Return the transpose.

    Args:
        a: Matrix.

    Returns:
        ``a'``.

    References:
        [EQ-MEAS-INST-030].

    """
    return [list(r) for r in zip(*a, strict=True)]


def solve(a: Matrix, b: Matrix) -> Matrix:
    """Solve ``a x = b`` by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand sides.

    Returns:
        ``x``.

    References:
        [EQ-MEAS-INST-030].

    """
    n = len(a)
    m = [list(a[i]) + list(b[i]) for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r, c=c: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [u - f * v for u, v in zip(m[r], m[c], strict=True)]
    return [[v / m[i][i] for v in m[i][n:]] for i in range(n)]


def logdet(a: Matrix) -> float:
    """Return ``log det`` of a positive definite matrix by elimination.

    Args:
        a: Matrix.

    Returns:
        The log-determinant.

    References:
        [EQ-MEAS-INST-031].

    """
    n = len(a)
    m = [list(r) for r in a]
    out = 0.0
    for c in range(n):
        out += math.log(m[c][c])
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [u - f * v for u, v in zip(m[r], m[c], strict=True)]
    return out


def dense_prior(
    model: AgingModel, times: Sequence[float], m0: tuple[float, float], p0: Matrix
) -> tuple[list[float], Matrix]:
    """Return the prior mean and covariance of all stacked states.

    Built from explicit sums of products of transition matrices
    ``z_k = Phi_k0 z_0 + sum_j Phi_kj (c_j + w_j)``, with the steps written out
    here (``math.exp`` for the mean-reverting component).

    Args:
        model: Aging model.
        times: Times.
        m0: Prior mean at the first time.
        p0: Prior covariance at the first time.

    Returns:
        Mean of length ``2 n`` and covariance ``2 n x 2 n``.

    References:
        [EQ-MEAS-INST-030].

    """
    n = len(times)
    steps = []
    for k in range(1, n):
        dt = times[k] - times[k - 1]
        parts = []
        for proc in (model.sensitivity, model.rate):
            if proc.tau is None:
                parts.append((1.0, 0.0, proc.variance * dt))
            else:
                phi = math.exp(-dt / proc.tau)
                parts.append(
                    (phi, (1 - phi) * proc.mean, proc.variance * (1 - phi * phi))
                )
        (psi, cs, qs), (phi, cr, qr) = parts
        steps.append(([[psi, dt], [0.0, phi]], [cs, cr], [[qs, 0.0], [0.0, qr]]))
    eye = [[1.0, 0.0], [0.0, 1.0]]

    def phi_kj(k: int, j: int) -> Matrix:
        """Return the product of the transition matrices from ``j`` to ``k``.

        Args:
            k: Later index.
            j: Earlier index.

        Returns:
            ``F_k ... F_(j+1)``.

        References:
            [EQ-MEAS-INST-030].

        """
        out = eye
        for i in range(j + 1, k + 1):
            out = matmul(steps[i - 1][0], out)
        return out

    means: list[list[float]] = []
    marg: list[Matrix] = []
    for k in range(n):
        f0 = phi_kj(k, 0)
        mean = [sum(f0[r][c] * m0[c] for c in range(2)) for r in range(2)]
        cov = matmul(matmul(f0, p0), transpose(f0))
        for j in range(1, k + 1):
            fj = phi_kj(k, j)
            cj = steps[j - 1][1]
            mean = [mean[r] + sum(fj[r][c] * cj[c] for c in range(2)) for r in range(2)]
            add = matmul(matmul(fj, steps[j - 1][2]), transpose(fj))
            cov = [[cov[r][c] + add[r][c] for c in range(2)] for r in range(2)]
        means.append(mean)
        marg.append(cov)
    big = [[0.0] * (2 * n) for _ in range(2 * n)]
    for k in range(n):
        for ell in range(k + 1):
            blk = marg[ell] if k == ell else matmul(phi_kj(k, ell), marg[ell])
            for r in range(2):
                for c in range(2):
                    big[2 * k + r][2 * ell + c] = blk[r][c]
                    big[2 * ell + c][2 * k + r] = blk[r][c]
    return [v for m in means for v in m], big


def dense_posterior(
    model: AgingModel,
    times: Sequence[float],
    xs: Sequence[float],
    ys: Sequence[float],
    m0: tuple[float, float],
    p0: Matrix,
) -> tuple[list[float], Matrix, float]:
    """Condition the stacked Gaussian states on all the readings.

    Args:
        model: Aging model.
        times: Times.
        xs: Inputs.
        ys: Readings.
        m0: Prior mean.
        p0: Prior covariance.

    Returns:
        Posterior mean and covariance of all states and the log marginal
        likelihood of the readings.

    References:
        [EQ-MEAS-INST-030].

    """
    n = len(times)
    mu, sig = dense_prior(model, times, m0, p0)
    h = [[0.0] * (2 * n) for _ in range(n)]
    for k in range(n):
        h[k][2 * k] = xs[k]
    sh = matmul(sig, transpose(h))
    s = matmul(h, sh)
    for k in range(n):
        s[k][k] += model.noise_sd**2
    resid = [[ys[k] - sum(h[k][i] * mu[i] for i in range(2 * n))] for k in range(n)]
    w = solve(s, resid)
    post_mean = [
        mu[i] + sum(sh[i][k] * w[k][0] for k in range(n)) for i in range(2 * n)
    ]
    gain = solve(s, transpose(sh))
    corr = matmul(sh, gain)
    post_cov = [[sig[i][j] - corr[i][j] for j in range(2 * n)] for i in range(2 * n)]
    quad = sum(resid[k][0] * w[k][0] for k in range(n))
    ll = -0.5 * (n * math.log(2 * math.pi) + logdet(s) + quad)
    return post_mean, post_cov, ll


TIMES = (0.0, 0.7, 1.5, 2.0, 3.2, 4.1, 5.0)
XS = (1.0, 0.5, 2.0, 1.5, 0.8, 1.2, 1.0)
YS = (1.02, 0.55, 2.1, 1.49, 0.9, 1.31, 1.18)
M0 = (1.0, 0.02)
P0 = ((0.04, 0.003), (0.003, 0.01))
COV0 = (0.04, 0.003, 0.01)


def p0_matrix() -> Matrix:
    """Return the prior covariance as a list matrix.

    Returns:
        ``[[0.04, 0.003], [0.003, 0.01]]``.

    References:
        [EQ-MEAS-INST-030]. No mathematical equation is evaluated.

    """
    return [list(r) for r in P0]


def aging_models() -> list[AgingModel]:
    """Return random-walk, mean-reverting and mixed aging models.

    Returns:
        Three models.

    References:
        [EQ-MEAS-INST-030]. No mathematical equation is evaluated.

    """
    return [
        AgingModel(StateProcess(0.002), StateProcess(0.0005), 0.05),
        AgingModel(
            StateProcess(0.01, tau=3.0, mean=1.0),
            StateProcess(0.0004, tau=2.0, mean=0.0),
            0.08,
        ),
        AgingModel(StateProcess(0.0), StateProcess(0.0004, tau=6.0, mean=0.01), 0.05),
    ]


class AgingSmootherTests(unittest.TestCase):
    """The Rauch-Tung-Striebel smoother of the aging state."""

    def max_difference(
        self,
        model: AgingModel,
        times: Sequence[float],
        xs: Sequence[float],
        ys: Sequence[float],
        m0: tuple[float, float],
        cov0: tuple[float, float, float],
        p0: Matrix,
    ) -> tuple[float, float]:
        """Return the largest mean and covariance differences to the dense solution.

        Args:
            model: Aging model.
            times: Times.
            xs: Inputs.
            ys: Readings.
            m0: Prior mean.
            cov0: Prior covariance.
            p0: Prior covariance as a matrix.

        Returns:
            ``(max |mean diff|, max |cov diff|)`` over all times and entries.

        References:
            [EQ-MEAS-INST-030].

        """
        sm = aging_smoother(aging_filter(times, xs, ys, model, m0, cov0))
        pm, pc, _ = dense_posterior(model, times, xs, ys, m0, p0)
        dm = dc = 0.0
        for k in range(len(times)):
            for got, ref in zip(sm.means[k], pm[2 * k : 2 * k + 2], strict=True):
                dm = max(dm, abs(got - ref))
            blk = (pc[2 * k][2 * k], pc[2 * k][2 * k + 1], pc[2 * k + 1][2 * k + 1])
            for got, ref in zip(sm.covariances[k], blk, strict=True):
                dc = max(dc, abs(got - ref))
        return dm, dc

    def test_smoother_equals_dense_gaussian_conditioning(self) -> None:
        """Every smoothed state equals the dense solution to 1e-10."""
        for model in aging_models():
            for n in (1, 2, 4, 7):
                dm, dc = self.max_difference(
                    model, TIMES[:n], XS[:n], YS[:n], M0, COV0, p0_matrix()
                )
                self.assertLess(dm, 1e-10)
                self.assertLess(dc, 1e-10)

    def test_smoother_with_blind_readings(self) -> None:
        """A reading at input 0 is interpolated like a missing value."""
        xs = (1.0, 0.0, 2.0, 0.0, 0.0, 1.2, 1.0)
        for model in aging_models():
            dm, dc = self.max_difference(model, TIMES, xs, YS, M0, COV0, p0_matrix())
            self.assertLess(dm, 1e-10)
            self.assertLess(dc, 1e-10)

    def test_rank_one_prior_uses_the_pseudo_inverse(self) -> None:
        """A known rate and no rate noise make the predicted covariance singular."""
        model = AgingModel(StateProcess(0.002), StateProcess(0.0), 0.05)
        cov0 = (0.04, 0.0, 0.0)
        dm, dc = self.max_difference(
            model, TIMES, XS, YS, M0, cov0, [[0.04, 0.0], [0.0, 0.0]]
        )
        self.assertLess(dm, 1e-10)
        self.assertLess(dc, 1e-10)
        # a prior of zero covariance and no process noise: the state is known
        known = AgingModel(StateProcess(0.0), StateProcess(0.0), 0.05)
        sm = aging_smoother(aging_filter(TIMES, XS, YS, known, M0, (0.0, 0.0, 0.0)))
        for t, mean, cov in zip(TIMES, sm.means, sm.covariances, strict=True):
            self.assertAlmostEqual(mean[0], M0[0] + M0[1] * (t - TIMES[0]), delta=1e-12)
            self.assertEqual(cov, (0.0, 0.0, 0.0))

    def test_last_state_is_filtered_and_smoothing_never_adds_variance(self) -> None:
        """P^s <= P (diagonal) everywhere and the last state is unchanged."""
        for model in aging_models():
            res = aging_filter(TIMES, XS, YS, model, M0, COV0)
            sm = aging_smoother(res)
            self.assertEqual(sm.means[-1], res.means[-1])
            self.assertEqual(sm.covariances[-1], res.covariances[-1])
            for fc, sc in zip(res.covariances, sm.covariances, strict=True):
                self.assertLessEqual(sc[0], fc[0] + 1e-15)
                self.assertLessEqual(sc[2], fc[2] + 1e-15)
        mean, sd = sm.sensitivity(0)
        self.assertEqual(mean, sm.means[0][0])
        self.assertEqual(sd, math.sqrt(sm.covariances[0][0]))

    def test_zero_process_variance_is_bayesian_regression_at_every_time(self) -> None:
        """With q = 0 the smoothed state at t_k is theta_0 + theta_1 (t_k - t_0)."""
        model = AgingModel(StateProcess(0.0), StateProcess(0.0), 0.05)
        sm = aging_smoother(aging_filter(TIMES, XS, YS, model, M0, COV0))
        det0 = P0[0][0] * P0[1][1] - P0[0][1] ** 2
        prec = [
            [P0[1][1] / det0, -P0[0][1] / det0],
            [-P0[0][1] / det0, P0[0][0] / det0],
        ]
        rhs = [sum(prec[i][j] * M0[j] for j in range(2)) for i in range(2)]
        for t, x, y in zip(TIMES, XS, YS, strict=True):
            row = (x, x * (t - TIMES[0]))
            for i in range(2):
                rhs[i] += row[i] * y / model.noise_sd**2
                for j in range(2):
                    prec[i][j] += row[i] * row[j] / model.noise_sd**2
        cov = solve(prec, [[1.0, 0.0], [0.0, 1.0]])
        theta = [sum(cov[i][j] * rhs[j] for j in range(2)) for i in range(2)]
        for t, mean, sc in zip(TIMES, sm.means, sm.covariances, strict=True):
            tau = t - TIMES[0]
            s_k = theta[0] + theta[1] * tau
            var_k = cov[0][0] + 2 * tau * cov[0][1] + tau * tau * cov[1][1]
            self.assertAlmostEqual(mean[0], s_k, delta=1e-11 * abs(s_k))
            self.assertAlmostEqual(sc[0], var_k, delta=1e-10 * var_k)
            self.assertAlmostEqual(mean[1], theta[1], delta=1e-11)

    def test_seeded_smoothing_errors_are_standardized(self) -> None:
        """Standardized errors of the smoothed sensitivity at the middle time."""
        times = tuple(0.5 * k for k in range(1, 13))
        xs = tuple(1.0 + 0.2 * (k % 3) for k in range(12))
        zq = NORMAL.inv_cdf(0.95)
        for model in aging_models():
            rng = random.Random(77)
            reps = 1500
            zs = []
            hits = 0
            for _ in range(reps):
                states, ys = simulate_aging_record(times, xs, model, M0, COV0, rng)
                sm = aging_smoother(aging_filter(times, xs, ys, model, M0, COV0))
                mean, sd = sm.sensitivity(5)
                z = (states[5][0] - mean) / sd
                zs.append(z)
                hits += abs(z) <= zq
            m = sum(zs) / reps
            var = sum((z - m) ** 2 for z in zs) / (reps - 1)
            self.assertLess(abs(m), 4.0 / math.sqrt(reps))
            self.assertLess(abs(var - 1.0), 4.0 * math.sqrt(2.0 / reps))
            self.assertLess(abs(hits / reps - 0.9), 4.0 * math.sqrt(0.09 / reps))


# ------------------------------------------------- estimated variances


def aging_design(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return regular times and a cycling input.

    Args:
        n: Number of readings.

    Returns:
        ``(0, 1, ..., n - 1)`` and ``1 + 0.25 (k mod 4)``.

    References:
        [EQ-MEAS-INST-031]. No mathematical equation is evaluated.

    """
    return (
        tuple(float(k) for k in range(n)),
        tuple(1.0 + 0.25 * (k % 4) for k in range(n)),
    )


class EstimatedVarianceTests(unittest.TestCase):
    """Maximum likelihood of the process variances and the noise variance."""

    m0 = (1.0, 0.0)
    cov0 = (0.01, 0.0, 1e-4)

    def record(
        self, n: int, qs: float, qr: float, sd: float, seed: int
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Simulate an aging record.

        Args:
            n: Number of readings.
            qs: Sensitivity process variance per unit time.
            qr: Rate process variance per unit time.
            sd: Noise standard deviation.
            seed: Seed.

        Returns:
            Times, inputs and readings.

        References:
            [EQ-MEAS-INST-031].

        """
        times, xs = aging_design(n)
        truth = AgingModel(StateProcess(qs), StateProcess(qr), sd)
        _, ys = simulate_aging_record(
            times, xs, truth, self.m0, self.cov0, random.Random(seed)
        )
        return times, xs, ys

    def test_innovations_likelihood_equals_dense_marginal_likelihood(self) -> None:
        """The maximized log-likelihood is the dense log marginal likelihood."""
        times, xs, ys = self.record(14, 4e-4, 2e-5, 0.05, 3)
        start = AgingModel(StateProcess(1e-3), StateProcess(1e-4), 0.1)
        fit = fit_aging_variances(times, xs, ys, start, self.m0, self.cov0)
        p0 = [[0.01, 0.0], [0.0, 1e-4]]
        _, _, ll = dense_posterior(fit.model, times, xs, ys, self.m0, p0)
        self.assertAlmostEqual(fit.log_likelihood, ll, delta=1e-10 * (1 + abs(ll)))

    def test_maximum_against_a_three_dimensional_grid(self) -> None:
        """No grid point beats the fit and the best one is its neighbour."""
        times, xs, ys = self.record(40, 4e-4, 3e-5, 0.05, 3)
        start = AgingModel(StateProcess(1e-3), StateProcess(1e-4), 0.1)
        fit = fit_aging_variances(times, xs, ys, start, self.m0, self.cov0)
        self.assertEqual(fit.boundary, ())
        best = (-math.inf, (0, 0, 0))
        hat = fit.variances()
        for i in range(-6, 7):
            for j in range(-6, 7):
                for k in range(-6, 7):
                    model = AgingModel(
                        StateProcess(hat["sensitivity"] * 2 ** (i / 2)),
                        StateProcess(hat["rate"] * 2 ** (j / 2)),
                        math.sqrt(hat["noise"] * 2 ** (k / 2)),
                    )
                    ll = aging_filter(
                        times, xs, ys, model, self.m0, self.cov0
                    ).log_likelihood
                    if ll > best[0]:
                        best = (ll, (i, j, k))
        self.assertLessEqual(best[0], fit.log_likelihood + 1e-9)
        self.assertEqual(best[1], (0, 0, 0))
        # the score in the log variances vanishes at the fit
        for name in ("sensitivity", "rate", "noise"):
            plus = dict(hat)
            minus = dict(hat)
            plus[name] *= math.exp(1e-4)
            minus[name] *= math.exp(-1e-4)
            lls = []
            for v in (plus, minus):
                model = AgingModel(
                    StateProcess(v["sensitivity"]),
                    StateProcess(v["rate"]),
                    math.sqrt(v["noise"]),
                )
                lls.append(
                    aging_filter(
                        times, xs, ys, model, self.m0, self.cov0
                    ).log_likelihood
                )
            self.assertLess(abs(lls[0] - lls[1]) / 2e-4, 1e-6)

    def test_known_state_noise_variance_closed_form(self) -> None:
        """With a known state only the noise variance is free: mean square."""
        times, xs, ys = self.record(30, 0.0, 0.0, 0.07, 9)
        known = AgingModel(StateProcess(0.0), StateProcess(0.0), 0.2)
        zero = (0.0, 0.0, 0.0)
        fit = fit_aging_variances(times, xs, ys, known, self.m0, zero, free=("noise",))
        rss = sum(
            (y - x * (self.m0[0] + self.m0[1] * (t - times[0]))) ** 2
            for t, x, y in zip(times, xs, ys, strict=True)
        )
        ref = rss / len(times)
        self.assertAlmostEqual(fit.noise_variance, ref, delta=1e-6 * ref)
        self.assertEqual(fit.boundary, ())

    def test_boundary_estimate_is_not_beaten_by_a_positive_rate_variance(self) -> None:
        """A zero rate variance is reported and the profile over it falls."""
        times, xs, ys = self.record(40, 4e-4, 0.0, 0.05, 2)
        start = AgingModel(StateProcess(1e-3), StateProcess(1e-4), 0.1)
        fit = fit_aging_variances(times, xs, ys, start, self.m0, self.cov0)
        self.assertEqual(fit.boundary, ("rate",))
        self.assertEqual(fit.rate_variance, 0.0)
        profile = []
        for q in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            at_q = AgingModel(StateProcess(1e-3), StateProcess(q), 0.1)
            other = fit_aging_variances(
                times, xs, ys, at_q, self.m0, self.cov0, free=("sensitivity", "noise")
            )
            profile.append(other.log_likelihood)
        self.assertLessEqual(max(profile), fit.log_likelihood + 1e-8)
        self.assertGreater(profile[0], profile[-1])
        with self.assertRaises(KeyError):
            _ = {iv.parameter: iv for iv in aging_variance_intervals(fit)}["rate"]

    def test_wald_intervals_against_a_dense_finite_difference_hessian(self) -> None:
        """The log standard errors equal those of the dense log-likelihood."""
        times, xs, ys = self.record(16, 4e-4, 3e-5, 0.05, 5)
        start = AgingModel(StateProcess(1e-3), StateProcess(1e-4), 0.1)
        fit = fit_aging_variances(times, xs, ys, start, self.m0, self.cov0)
        self.assertEqual(fit.boundary, ())
        ivs = aging_variance_intervals(fit, 0.9)
        hat = fit.variances()
        names = ("sensitivity", "rate", "noise")
        p0 = [[0.01, 0.0], [0.0, 1e-4]]

        def dense_ll(eta: Sequence[float]) -> float:
            """Return the dense log marginal likelihood at log variances ``eta``.

            Args:
                eta: Offsets of the log variances.

            Returns:
                The log marginal likelihood.

            References:
                [EQ-MEAS-INST-032].

            """
            model = AgingModel(
                StateProcess(hat["sensitivity"] * math.exp(eta[0])),
                StateProcess(hat["rate"] * math.exp(eta[1])),
                math.sqrt(hat["noise"] * math.exp(eta[2])),
            )
            return dense_posterior(model, times, xs, ys, self.m0, p0)[2]

        d = 0.004
        f0 = dense_ll([0.0, 0.0, 0.0])
        info = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            up = [d if a == i else 0.0 for a in range(3)]
            dn = [-d if a == i else 0.0 for a in range(3)]
            info[i][i] = -(dense_ll(up) - 2 * f0 + dense_ll(dn)) / d**2
            for j in range(i):
                pp = [d * ((a == i) + (a == j)) for a in range(3)]
                mm = [-d * ((a == i) + (a == j)) for a in range(3)]
                pm = [d * ((a == i) - (a == j)) for a in range(3)]
                mp = [-d * ((a == i) - (a == j)) for a in range(3)]
                hij = (dense_ll(pp) - dense_ll(pm) - dense_ll(mp) + dense_ll(mm)) / (
                    4 * d * d
                )
                info[i][j] = info[j][i] = -hij
        cov = solve(
            info, [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        )
        z = NORMAL.inv_cdf(0.95)
        self.assertEqual(tuple(iv.parameter for iv in ivs), names)
        for i, iv in enumerate(ivs):
            se = math.sqrt(cov[i][i])
            self.assertAlmostEqual(iv.log_se, se, delta=1e-4 * se)
            self.assertAlmostEqual(
                iv.lower, hat[names[i]] * math.exp(-z * iv.log_se), delta=1e-14
            )
            self.assertAlmostEqual(
                iv.upper, hat[names[i]] * math.exp(z * iv.log_se), delta=1e-14
            )
            self.assertTrue(iv.contains(hat[names[i]]))

    def test_seeded_bias_and_coverage(self) -> None:
        """Bias and coverage over 30 seeded records, within their MCSE."""
        times, xs = aging_design(60)
        truth = AgingModel(StateProcess(4e-4), StateProcess(2e-5), 0.05)
        start = AgingModel(StateProcess(8e-4), StateProcess(4e-5), 0.075)
        study = aging_variance_study(
            times,
            xs,
            truth,
            self.m0,
            self.cov0,
            start,
            replications=30,
            seed=11,
            level=0.9,
        )
        self.assertEqual(study.parameters, ("sensitivity", "rate", "noise"))
        for i in range(3):
            self.assertLess(abs(study.bias[i]), 4.0 * study.bias_mcse[i])
            self.assertGreater(study.interval_counts[i], 15)
            cov, n = study.coverage[i], study.interval_counts[i]
            self.assertLess(abs(cov - 0.9), 4.0 * math.sqrt(0.09 / n))

    def test_refusals(self) -> None:
        """Bad inputs are refused."""
        times, xs, ys = self.record(8, 4e-4, 2e-5, 0.05, 1)
        start = AgingModel(StateProcess(1e-3), StateProcess(1e-4), 0.1)
        for free in ((), ("noise", "noise"), ("gain",)):
            with self.assertRaises(ValueError):
                fit_aging_variances(times, xs, ys, start, self.m0, self.cov0, free=free)
        with self.assertRaises(ValueError):
            fit_aging_variances(times, xs, ys[:-1], start, self.m0, self.cov0)
        fit = fit_aging_variances(times, xs, ys, start, self.m0, self.cov0)
        with self.assertRaises(ValueError):
            aging_variance_intervals(fit, 1.0)
        with self.assertRaises(ValueError):
            aging_variance_study(
                times,
                xs,
                start,
                self.m0,
                self.cov0,
                start,
                replications=1,
                seed=1,
            )


# ------------------------------------------------ variance fit from codes


def golden_max(f: Callable[[float], float], lo: float, hi: float) -> float:
    """Return the maximum of a unimodal ``f`` on ``[lo, hi]``.

    Args:
        f: Callable of one variable.
        lo: Left end.
        hi: Right end.

    Returns:
        The maximal value found by golden-section search.

    References:
        [EQ-MEAS-INST-033].

    """
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(100):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = f(d)
    return max(fc, fd)


def cdf_log_likelihood(
    xs: Sequence[float],
    codes: Sequence[Sequence[int]],
    step: float,
    a: float,
    b: float,
    means: Sequence[float],
) -> float:
    """Return the log-likelihood of codes from differences of ``NormalDist.cdf``.

    Args:
        xs: Levels.
        codes: Codes per level.
        step: Code step.
        a: Offset.
        b: Slope.
        means: Level means.

    Returns:
        ``sum log [F(((c + 1/2) h - mu) / s) - F(((c - 1/2) h - mu) / s)]``.

    References:
        [EQ-MEAS-INST-033].

    """
    total = 0.0
    for x, g, m in zip(xs, codes, means, strict=True):
        sd = math.sqrt(a + b * x * x)
        for c in g:
            hi = NORMAL.cdf(((c + 0.5) * step - m) / sd)
            lo = NORMAL.cdf(((c - 0.5) * step - m) / sd)
            total += math.log(hi - lo)
    return total


def cdf_profile(
    xs: Sequence[float],
    codes: Sequence[Sequence[int]],
    step: float,
    a: float,
    b: float,
) -> float:
    """Return the log-likelihood maximized over each level mean by golden search.

    Args:
        xs: Levels.
        codes: Codes per level.
        step: Code step.
        a: Offset.
        b: Slope.

    Returns:
        The profile log-likelihood.

    References:
        [EQ-MEAS-INST-033].

    """
    total = 0.0
    for x, g in zip(xs, codes, strict=True):
        lo, hi = (min(g) - 0.5) * step, (max(g) + 0.5) * step
        total += golden_max(
            lambda m, x=x, g=g: cdf_log_likelihood([x], [g], step, a, b, [m]),
            lo,
            hi,
        )
    return total


class CodeLikelihoodTests(unittest.TestCase):
    """The likelihood of readings rounded to a code step."""

    levels = (0.5, 1.0, 1.5, 2.0, 2.5)
    counts = (12, 12, 12, 12, 12)

    def raw(self, seed: int) -> tuple[tuple[float, ...], ...]:
        """Draw readings with ``a = 0.04`` and ``b = 0.02``.

        Args:
            seed: Seed.

        Returns:
            Readings per level.

        References:
            [EQ-MEAS-INST-033].

        """
        return simulate_level_readings(
            self.levels, self.counts, 0.04, 0.02, random.Random(seed)
        )

    def test_quantize_readings_rounds_to_the_nearest_code(self) -> None:
        """A reading is mapped to ``floor(y / h + 1/2)``."""
        codes = quantize_readings([[0.04, 0.06, -0.06, 0.05], [1.0]], 0.1)
        self.assertEqual(codes, ((0, 1, -1, 1), (10,)))

    def test_likelihood_equals_differences_of_the_distribution_function(self) -> None:
        """The cell log-likelihood equals the sum of log F differences."""
        codes = quantize_readings(self.raw(3), 0.3)
        means = (0.45, 1.1, 1.4, 2.05, 2.6)
        ours = code_log_likelihood(self.levels, codes, 0.3, 0.04, 0.02, means)
        ref = cdf_log_likelihood(self.levels, codes, 0.3, 0.04, 0.02, means)
        self.assertAlmostEqual(ours, ref, delta=1e-12 * abs(ref))

    def test_tail_cells_are_mirror_symmetric_and_match_integration(self) -> None:
        """A cell far in the tail agrees with the mirrored cell and Simpson."""
        step, sd = 0.5, 0.2
        for code in (-12, -9, -4, 0, 4, 9, 12):
            ours = code_log_likelihood([1.0], [[code]], step, sd * sd, 0.0, [0.0])
            mirror = code_log_likelihood([1.0], [[-code]], step, sd * sd, 0.0, [0.0])
            self.assertAlmostEqual(ours, mirror, delta=1e-12 * abs(ours) + 1e-14)
            lo, hi = (code - 0.5) * step, (code + 0.5) * step
            panels = 2000
            hh = (hi - lo) / panels
            acc = 0.0
            for i in range(panels + 1):
                w = 1 if i in (0, panels) else (4 if i % 2 else 2)
                u = (lo + i * hh) / sd
                acc += w * math.exp(-0.5 * u * u) / (sd * math.sqrt(2 * math.pi))
            self.assertAlmostEqual(
                ours, math.log(acc * hh / 3.0), delta=1e-9 * abs(ours) + 1e-12
            )

    def test_cell_probabilities_sum_to_one(self) -> None:
        """The probabilities of all codes add to one."""
        total = math.fsum(
            math.exp(code_log_likelihood([1.0], [[c]], 0.2, 0.09, 0.0, [0.13]))
            for c in range(-80, 81)
        )
        self.assertAlmostEqual(total, 1.0, delta=1e-12)

    def test_midpoint_expansion_of_the_cell_probability(self) -> None:
        """The midpoint expansion of a cell probability has an O(h^4) remainder."""
        xs = self.levels
        a, b = 0.04, 0.02
        raw = self.raw(8)
        means = tuple(sum(g) / len(g) for g in raw)
        errors = []
        for h in (0.2, 0.1, 0.05):
            codes = quantize_readings(raw, h)
            exact = code_log_likelihood(xs, codes, h, a, b, means)
            density = 0.0
            first = 0.0
            for x, g, m in zip(xs, codes, means, strict=True):
                v = a + b * x * x
                for c in g:
                    y = h * c
                    density += (
                        math.log(h)
                        - 0.5 * math.log(2 * math.pi * v)
                        - (y - m) ** 2 / (2 * v)
                    )
                    first += h * h / 24.0 * ((y - m) ** 2 / v**2 - 1.0 / v)
            errors.append(abs(exact - density - first))
        # the remainder is O(h^4): it falls by about 16 when h is halved
        self.assertGreater(errors[0] / errors[1], 10.0)
        self.assertGreater(errors[1] / errors[2], 10.0)
        self.assertLess(errors[2], 5e-4)

    def test_fit_tends_to_the_continuous_fit_as_the_step_goes_to_zero(self) -> None:
        """The offset differs from the fit of the rounded values by O(h^2)."""
        raw = self.raw(4)
        diffs = []
        for h in (1e-2, 1e-3, 1e-4):
            codes = quantize_readings(raw, h)
            fit = fit_variance_from_codes(self.levels, codes, h)
            cont = fit_variance_function(
                level_statistics(self.levels, [[h * c for c in g] for g in codes])
            )
            self.assertEqual(fit.boundary, "none")
            diffs.append(abs(fit.offset - cont.offset) / cont.offset)
            self.assertLess(abs(fit.slope - cont.slope) / cont.slope, 1e-5)
            for m, g in zip(fit.means, codes, strict=True):
                self.assertAlmostEqual(m, h * sum(g) / len(g), delta=2.0 * h)
        self.assertGreater(diffs[0] / diffs[1], 30.0)
        self.assertLess(diffs[1], 1e-5)
        self.assertLess(diffs[2], 1e-6)
        # and the continuous fit of the unrounded readings is within O(h)
        plain = fit_variance_function(level_statistics(self.levels, raw))
        h = 1e-4
        fit = fit_variance_from_codes(self.levels, quantize_readings(raw, h), h)
        self.assertLess(abs(fit.offset - plain.offset) / plain.offset, 1e-3)
        self.assertLess(abs(fit.slope - plain.slope) / plain.slope, 1e-3)

    def test_fit_against_a_grid_with_golden_section_means(self) -> None:
        """The profile equals an independent one and no grid point beats it."""
        h = 0.4
        codes = quantize_readings(self.raw(12), h)
        fit = fit_variance_from_codes(self.levels, codes, h)
        self.assertEqual(fit.boundary, "none")
        ll, mus = code_profile_log_likelihood(
            self.levels, codes, h, fit.offset, fit.slope
        )
        self.assertAlmostEqual(ll, fit.log_likelihood, delta=1e-12)
        ref = cdf_profile(self.levels, codes, h, fit.offset, fit.slope)
        self.assertAlmostEqual(ll, ref, delta=1e-9)
        at_means = cdf_log_likelihood(self.levels, codes, h, fit.offset, fit.slope, mus)
        self.assertAlmostEqual(ll, at_means, delta=1e-10)
        best = (-math.inf, (0, 0))
        for i in range(-4, 5):
            for j in range(-4, 5):
                a, b = fit.offset * 1.3**i, fit.slope * 1.3**j
                val = cdf_profile(self.levels, codes, h, a, b)
                if val > best[0]:
                    best = (val, (i, j))
        self.assertLessEqual(best[0], fit.log_likelihood + 1e-9)
        self.assertEqual(best[1], (0, 0))

    def test_boundary_estimate_when_the_spread_falls_with_the_level(self) -> None:
        """Wide codes at a small level and narrow ones at a large level: b = 0."""
        levels = (1.0, 2.0, 3.0)
        codes = (
            (-3, -2, -1, 0, 1, 2, 3, -2, 2, 0),
            (-1, 0, 1, 0, -1, 1, 0, 0, 1, -1),
            (0, 0, 1, 0, -1, 0, 0, 0, 0, 0),
        )
        h = 0.5
        fit = fit_variance_from_codes(levels, codes, h)
        self.assertEqual(fit.boundary, "slope")
        self.assertEqual(fit.slope, 0.0)
        for slope in (1e-6, 1e-4, 1e-2, 1e-1):
            val = cdf_profile(levels, codes, h, fit.offset, slope)
            self.assertLess(val, fit.log_likelihood + 1e-9)
        for scale in (0.9, 1.1):
            val = cdf_profile(levels, codes, h, fit.offset * scale, 0.0)
            self.assertLess(val, fit.log_likelihood + 1e-9)

    def test_seeded_bias_with_and_without_the_quantization_term(self) -> None:
        """Rounded values inflate a by about h^2 / 12; the code likelihood does not."""
        h = 0.6
        study = quantization_bias_study(
            self.levels, self.counts, 0.04, 0.02, h, replications=24, seed=3
        )
        unrounded, codes, naive = study.summaries
        self.assertEqual((unrounded.name, codes.name), ("unrounded", "codes"))
        self.assertEqual(unrounded.paired_offset, 0.0)
        self.assertLess(abs(codes.paired_offset), 4.0 * codes.paired_offset_mcse)
        self.assertLess(abs(codes.paired_slope), 4.0 * codes.paired_slope_mcse)
        self.assertGreater(naive.paired_offset, 4.0 * naive.paired_offset_mcse)
        # classical allowance h^2 / 12 for the variance of a rounded reading
        self.assertLess(
            abs(naive.paired_offset - h * h / 12.0), 4.0 * naive.paired_offset_mcse
        )
        self.assertLess(abs(naive.paired_slope), 4.0 * naive.paired_slope_mcse)

    def test_refusals(self) -> None:
        """Bad inputs are refused."""
        codes = quantize_readings(self.raw(1), 0.4)
        with self.assertRaises(ValueError):
            quantize_readings([[1.0]], 0.0)
        with self.assertRaises(ValueError):
            fit_variance_from_codes(self.levels[:1], codes[:1], 0.4)
        with self.assertRaises(ValueError):
            fit_variance_from_codes((1.0, 1.0, -1.0), codes[:3], 0.4)
        with self.assertRaises(ValueError):
            fit_variance_from_codes((1.0, 2.0), ((3,), (5, 5)), 0.4)
        with self.assertRaises(ValueError):
            code_log_likelihood(self.levels, codes, 0.4, 0.04, 0.02, (0.0,))
        with self.assertRaises(ValueError):
            quantization_bias_study(
                self.levels, self.counts, 0.04, 0.02, 0.4, replications=1, seed=1
            )
        self.assertEqual(
            code_log_likelihood(self.levels, codes, 0.4, 0.0, 0.0, (0.0,) * 5),
            -math.inf,
        )


if __name__ == "__main__":
    unittest.main()
