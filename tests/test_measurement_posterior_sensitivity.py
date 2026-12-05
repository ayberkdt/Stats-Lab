"""Tests of the local posterior sensitivity for vector parameters (wp11k).

No roadmap fixture covers this package, so no ``FX-`` identifier is used. Every
expected number is a closed form or comes from an independent route:

* ``exact power``: a normal prior and a linear-Gaussian likelihood raised to
  powers ``a`` and ``c`` have a normal posterior in closed form (precision
  ``a S0^-1 + c A' R^-1 A``); central differences with a Richardson step give
  the derivatives of its mean and covariance;
* ``exact mixture``: a prior ``(1 - e) N(m0, S0) + e N(m1, S1)`` with a
  linear-Gaussian likelihood has a posterior that is a mixture of normals in
  closed form, with weights proportional to the marginal likelihoods;
* ``direct quadrature``: for Student-t cases the perturbed posterior is
  evaluated on a grid by code in this file (not by the module), and
  differenced in the perturbation;
* ``scalar``: the existing one-dimensional results of
  ``measurement.inference_vector`` on the same draws and its closed form;
* seeded draws, only as a check within a few Monte Carlo standard errors.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.measurement import (
    PosteriorSensitivity,
    contaminated_moments,
    contamination_sensitivity,
    perturbation_sensitivity,
    perturbed_moments,
    power_scaled_moments,
    power_scaled_normal_posterior,
    power_scaling_importance,
    power_scaling_sensitivity,
    product_grid,
    weighted_moments,
)
from uncertis.numerics.linalg import inverse_spd, matmul, matvec, transpose
from uncertis.numerics.linalg.dense import Matrix, Vector

M0: Vector = (0.5, -1.0)
S0: Matrix = ((2.0, 0.6), (0.6, 1.5))
A_MAT: Matrix = ((1.0, 0.5), (0.2, 1.0), (0.7, -0.4))
R_DIAG = (0.5, 0.8, 0.6)
Y_DATA: Vector = (1.3, 0.2, 0.9)


def gauss_posterior(a: float, c: float) -> tuple[Vector, Matrix]:
    """Return the posterior of ``p^a L^c`` for the normal model, in closed form.

    Args:
        a: Power of the prior.
        c: Power of the likelihood.

    Returns:
        The mean and the covariance.

    References:
        [EQ-MEAS-FUS-080].

    """
    s0i = inverse_spd(S0)
    rinv = tuple(
        tuple(1.0 / R_DIAG[i] if i == j else 0.0 for j in range(3)) for i in range(3)
    )
    at = transpose(A_MAT)
    h = matmul(matmul(at, rinv), A_MAT)
    prec = tuple(tuple(a * s0i[i][j] + c * h[i][j] for j in range(2)) for i in range(2))
    cov = inverse_spd(prec)
    rhs = tuple(
        a * u + c * v
        for u, v in zip(matvec(s0i, M0), matvec(matmul(at, rinv), Y_DATA), strict=True)
    )
    return matvec(cov, rhs), cov


def richardson(fun: Callable[[float], float], h: float = 1e-3) -> float:
    """Return the derivative of ``fun`` at 0 by central differences.

    Args:
        fun: The function of a perturbation.
        h: The base step.

    Returns:
        The Richardson-extrapolated derivative (error of order ``h^4``).

    References:
        No mathematical equation is evaluated.

    """
    d1 = (fun(h) - fun(-h)) / (2.0 * h)
    d2 = (fun(h / 2.0) - fun(-h / 2.0)) / h
    return (4.0 * d2 - d1) / 3.0


def exact_derivatives(which: str) -> tuple[Vector, Matrix]:
    """Return the derivative of the exact mean and covariance in a power.

    Args:
        which: ``"prior"`` for ``a`` at 1 or ``"likelihood"`` for ``c`` at 1.

    Returns:
        The derivatives of the mean and of the covariance.

    References:
        [EQ-MEAS-FUS-080].

    """

    def at(delta: float) -> tuple[Vector, Matrix]:
        if which == "prior":
            return gauss_posterior(1.0 + delta, 1.0)
        return gauss_posterior(1.0, 1.0 + delta)

    dm = tuple(richardson(lambda d, k=k: at(d)[0][k]) for k in range(2))
    dc = tuple(
        tuple(richardson(lambda d, i=i, j=j: at(d)[1][i][j]) for j in range(2))
        for i in range(2)
    )
    return dm, dc


def log_normal_prior(theta: Vector) -> float:
    """Return ``log N(theta; M0, S0)`` up to nothing (constants included).

    Args:
        theta: A point.

    Returns:
        The log density.

    References:
        [EQ-MEAS-FUS-080].

    """
    s0i = inverse_spd(S0)
    d = tuple(t - m for t, m in zip(theta, M0, strict=True))
    q = sum(a * b for a, b in zip(d, matvec(s0i, d), strict=True))
    det = S0[0][0] * S0[1][1] - S0[0][1] ** 2
    return -0.5 * q - 0.5 * math.log(det) - math.log(2.0 * math.pi)


def log_normal_likelihood(theta: Vector) -> float:
    """Return the log likelihood of ``Y_DATA`` at ``theta``.

    Args:
        theta: A point.

    Returns:
        ``-0.5 sum ((y - A theta)_i / sd_i)^2 - 0.5 sum log(2 pi R_i)``.

    References:
        [EQ-MEAS-FUS-080].

    """
    pred = matvec(A_MAT, theta)
    return math.fsum(
        -0.5 * (y - p) ** 2 / r - 0.5 * math.log(2.0 * math.pi * r)
        for y, p, r in zip(Y_DATA, pred, R_DIAG, strict=True)
    )


def chol2(cov: Matrix) -> Matrix:
    """Return the lower Cholesky factor of a 2 x 2 matrix.

    Args:
        cov: A symmetric positive definite matrix.

    Returns:
        ``L`` with ``L L' = cov``.

    References:
        No mathematical equation is evaluated.

    """
    l11 = math.sqrt(cov[0][0])
    l21 = cov[1][0] / l11
    l22 = math.sqrt(cov[1][1] - l21 * l21)
    return ((l11, 0.0), (l21, l22))


def draw(mean: Vector, cov: Matrix, n: int, seed: int) -> list[Vector]:
    """Return ``n`` seeded normal draws.

    Args:
        mean: Mean.
        cov: Covariance.
        n: Count.
        seed: Seed.

    Returns:
        The draws.

    References:
        No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    lo = chol2(cov)
    out: list[Vector] = []
    for _ in range(n):
        z = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))
        out.append(
            (
                mean[0] + lo[0][0] * z[0],
                mean[1] + lo[1][0] * z[0] + lo[1][1] * z[1],
            )
        )
    return out


def posterior_grid(
    count: int = 121, width: float = 9.0
) -> tuple[list[Vector], list[float]]:
    """Return trapezoid nodes and posterior weights of the normal model.

    Args:
        count: Nodes per axis.
        width: Half-width of the box in posterior standard deviations.

    Returns:
        The nodes and the weights ``h_i p(theta_i) L(theta_i)``.

    References:
        [EQ-MEAS-FUS-080].

    """
    mean, cov = gauss_posterior(1.0, 1.0)
    lo = [mean[k] - width * math.sqrt(cov[k][k]) for k in range(2)]
    hi = [mean[k] + width * math.sqrt(cov[k][k]) for k in range(2)]
    nodes, wts = product_grid(lo, hi, [count, count])
    dens = [
        h * math.exp(log_normal_prior(p) + log_normal_likelihood(p))
        for p, h in zip(nodes, wts, strict=True)
    ]
    return nodes, dens


def direct_grid_moments(
    nodes: Sequence[Vector], grid_w: Sequence[float], logdens: Callable[[Vector], float]
) -> tuple[Vector, Matrix]:
    """Return mean and covariance of a log density on a quadrature grid.

    Independent of the module: plain loops.

    Args:
        nodes: Grid nodes.
        grid_w: Quadrature weights of the nodes.
        logdens: Unnormalized log density.

    Returns:
        The mean and the covariance.

    References:
        No mathematical equation is evaluated.

    """
    ld = [logdens(p) for p in nodes]
    top = max(ld)
    w = [g * math.exp(v - top) for g, v in zip(grid_w, ld, strict=True)]
    z = sum(w)
    dim = len(nodes[0])
    mean = tuple(
        sum(wi * p[k] for wi, p in zip(w, nodes, strict=True)) / z for k in range(dim)
    )
    cov = tuple(
        tuple(
            sum(
                wi * (p[a] - mean[a]) * (p[b] - mean[b])
                for wi, p in zip(w, nodes, strict=True)
            )
            / z
            for b in range(dim)
        )
        for a in range(dim)
    )
    return mean, cov


def student_logpdf(x: float, nu: float, loc: float, scale: float) -> float:
    """Return the log density of a location-scale Student t.

    Args:
        x: Argument.
        nu: Degrees of freedom.
        loc: Location.
        scale: Scale.

    Returns:
        ``log t_nu((x - loc) / scale) - log scale``.

    References:
        No mathematical equation is evaluated.

    """
    z = (x - loc) / scale
    return (
        math.lgamma((nu + 1.0) / 2.0)
        - math.lgamma(nu / 2.0)
        - 0.5 * math.log(nu * math.pi)
        - math.log(scale)
        - (nu + 1.0) / 2.0 * math.log1p(z * z / nu)
    )


def check_gaussian_close(
    case: unittest.TestCase,
    sens: PosteriorSensitivity,
    dm: Vector,
    dc: Matrix,
    tol: float,
) -> None:
    """Assert a sensitivity equals exact derivatives within ``tol``.

    Args:
        case: The running test case.
        sens: A ``PosteriorSensitivity``.
        dm: Exact derivative of the mean.
        dc: Exact derivative of the covariance.
        tol: Absolute tolerance.

    References:
        [EQ-MEAS-FUS-080].

    """
    for k in range(2):
        case.assertLess(abs(sens.dmean[k] - dm[k]), tol)
        for ell in range(2):
            case.assertLess(
                abs(sens.dcovariance[k][ell] - dc[k][ell]),
                tol,
            )


class GaussianVectorTests(unittest.TestCase):
    """Conjugate normal model in two dimensions."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the quadrature grid once."""
        cls.nodes, cls.weights = posterior_grid()
        cls.lp = [log_normal_prior(p) for p in cls.nodes]
        cls.ll = [log_normal_likelihood(p) for p in cls.nodes]

    def test_gaussian_quadrature_baseline_moments(self) -> None:
        """Grid moments equal the closed-form posterior to 1e-10."""
        mom = weighted_moments(self.nodes, self.weights)
        mean, cov = gauss_posterior(1.0, 1.0)
        for k in range(2):
            self.assertLess(abs(mom.mean[k] - mean[k]), 1e-10)
            for ell in range(2):
                self.assertLess(abs(mom.covariance[k][ell] - cov[k][ell]), 1e-10)

    def test_gaussian_power_scaling_derivatives_by_quadrature(self) -> None:
        """Derivatives in a and c equal central differences of the exact law."""
        sens = power_scaling_sensitivity(self.nodes, self.lp, self.ll, self.weights)
        for which, got in (("prior", sens.prior), ("likelihood", sens.likelihood)):
            dm, dc = exact_derivatives(which)
            check_gaussian_close(self, got, dm, dc, 1e-8)
            self.assertAlmostEqual(
                got.dcovariance[0][1], got.dcovariance[1][0], places=14
            )
        # Cov(f, log p + log L) = Cov(f, log posterior) = 0 for a normal
        # posterior (odd against even about the mean), so the two mean
        # derivatives are equal and opposite.
        for k in range(2):
            self.assertLess(abs(sens.prior.dmean[k] + sens.likelihood.dmean[k]), 1e-12)

    def test_gaussian_prior_derivative_has_the_closed_form_sign(self) -> None:
        """More weight on the prior shrinks the covariance and pulls the mean."""
        sens = power_scaling_sensitivity(self.nodes, self.lp, self.ll, self.weights)
        mean, _ = gauss_posterior(1.0, 1.0)
        # d cov / d a is negative definite for the prior power (precision grows).
        self.assertLess(sens.prior.dcovariance[0][0], 0.0)
        self.assertLess(sens.prior.dcovariance[1][1], 0.0)
        # d mean / d a points from the posterior mean toward the prior mean
        # along the covariance-weighted direction: closed form (m0 - mu).
        s0i = inverse_spd(S0)
        _, cov = gauss_posterior(1.0, 1.0)
        pull = matvec(
            cov, matvec(s0i, tuple(m - u for m, u in zip(M0, mean, strict=True)))
        )
        for k in range(2):
            self.assertLess(abs(sens.prior.dmean[k] - pull[k]), 1e-9)

    def test_gaussian_iid_draws_within_monte_carlo_error(self) -> None:
        """Seeded exact draws: every derivative within 4.5 standard errors."""
        mean, cov = gauss_posterior(1.0, 1.0)
        pts = draw(mean, cov, 6000, 1234)
        lp = [log_normal_prior(p) for p in pts]
        ll = [log_normal_likelihood(p) for p in pts]
        sens = power_scaling_sensitivity(pts, lp, ll)
        z2: list[float] = []
        for which, got in (("prior", sens.prior), ("likelihood", sens.likelihood)):
            dm, dc = exact_derivatives(which)
            for k in range(2):
                z = (got.dmean[k] - dm[k]) / got.dmean_mcse[k]
                self.assertLess(abs(z), 4.5)
                z2.append(z * z)
                for ell in range(k, 2):
                    z = (got.dcovariance[k][ell] - dc[k][ell]) / got.dcovariance_mcse[
                        k
                    ][ell]
                    self.assertLess(abs(z), 4.5)
                    z2.append(z * z)
        # The standard errors are not wildly too large either.
        self.assertGreater(sum(z2) / len(z2), 0.05)

    def test_gaussian_weighted_draws_use_the_weights(self) -> None:
        """Prior draws weighted by the likelihood estimate the same derivatives."""
        rng_pts = draw(M0, S0, 20000, 99)
        w = [math.exp(log_normal_likelihood(p)) for p in rng_pts]
        lp = [log_normal_prior(p) for p in rng_pts]
        ll = [log_normal_likelihood(p) for p in rng_pts]
        sens = power_scaling_sensitivity(rng_pts, lp, ll, w)
        self.assertGreater(sens.prior.ess, 500.0)
        for which, got in (("prior", sens.prior), ("likelihood", sens.likelihood)):
            dm, _ = exact_derivatives(which)
            for k in range(2):
                z = (got.dmean[k] - dm[k]) / got.dmean_mcse[k]
                self.assertLess(abs(z), 4.5)

    def test_gaussian_reweighting_finite_difference_identity(self) -> None:
        """On the same draws the derivative is the difference of reweightings."""
        pts = draw(*gauss_posterior(1.0, 1.0), 800, 5)
        lp = [log_normal_prior(p) for p in pts]
        ll = [log_normal_likelihood(p) for p in pts]
        sens = power_scaling_sensitivity(pts, lp, ll)
        h = 1e-4
        for which, got in (("prior", sens.prior), ("likelihood", sens.likelihood)):

            def at(d: float, which: str = which) -> tuple[Vector, Matrix]:
                kw = (
                    {"prior_power": 1.0 + d}
                    if which == "prior"
                    else {"likelihood_power": 1.0 + d}
                )
                m = power_scaled_moments(pts, lp, ll, **kw)
                return m.mean, m.covariance

            for k in range(2):
                fd = richardson(lambda d, k=k: at(d)[0][k], h)
                self.assertLess(abs(got.dmean[k] - fd), 1e-9)
                for ell in range(2):
                    fd = richardson(lambda d, k=k, ell=ell: at(d)[1][k][ell], h)
                    self.assertLess(abs(got.dcovariance[k][ell] - fd), 1e-9)

    def test_gaussian_finite_power_by_reweighting(self) -> None:
        """Reweighting the grid to a = 2, c = 0.5 equals the closed form."""
        mom = power_scaled_moments(
            self.nodes,
            self.lp,
            self.ll,
            prior_power=2.0,
            likelihood_power=0.5,
            weights=self.weights,
        )
        mean, cov = gauss_posterior(2.0, 0.5)
        for k in range(2):
            self.assertLess(abs(mom.mean[k] - mean[k]), 1e-9)
            for ell in range(2):
                self.assertLess(abs(mom.covariance[k][ell] - cov[k][ell]), 1e-9)

    def test_gaussian_unit_powers_reproduce_the_baseline(self) -> None:
        """A = c = 1 and a constant direction leave the moments unchanged."""
        base = weighted_moments(self.nodes, self.weights)
        same = power_scaled_moments(self.nodes, self.lp, self.ll, weights=self.weights)
        for k in range(2):
            self.assertLess(abs(base.mean[k] - same.mean[k]), 1e-14)
        flat = perturbation_sensitivity(
            self.nodes, [3.0] * len(self.nodes), self.weights
        )
        for k in range(2):
            self.assertLess(abs(flat.dmean[k]), 1e-13)
            for ell in range(2):
                self.assertLess(abs(flat.dcovariance[k][ell]), 1e-13)

    def test_gaussian_standard_errors_are_calibrated(self) -> None:
        """Over 150 seeded one-dimensional runs the z-scores have variance near 1."""
        t0, s, n_obs, ybar = 1.5, 1.0, 4, 0.8
        exact = power_scaled_normal_posterior(
            prior_mean=0.0,
            prior_sd=t0,
            noise_sd=s,
            observations=n_obs,
            data_mean=ybar,
        )
        d_var = 2.0 * exact.sd * exact.dsd
        prec = 1.0 / t0**2 + n_obs / s**2
        z_mean: list[float] = []
        z_var: list[float] = []
        for rep in range(150):
            rng = random.Random(40_000 + rep)
            pts = [rng.gauss(exact.mean, exact.sd) for _ in range(2000)]
            u = [-0.5 * p * p / t0**2 for p in pts]
            got = perturbation_sensitivity(pts, u)
            z_mean.append((got.dmean[0] - exact.dmean) / got.dmean_mcse[0])
            z_var.append((got.dcovariance[0][0] - d_var) / got.dcovariance_mcse[0][0])
        self.assertGreater(prec, 0.0)
        for z in (z_mean, z_var):
            second = sum(v * v for v in z) / len(z)
            self.assertGreater(second, 0.65)
            self.assertLess(second, 1.4)
            self.assertLess(abs(sum(z) / len(z)), 4.0 / math.sqrt(len(z)))


class OneDimensionTests(unittest.TestCase):
    """The scalar results of inference_vector in one dimension."""

    def test_scalar_derivatives_equal_the_existing_importance_results(self) -> None:
        """Same draws: dmean and dsd equal power_scaling_importance at 1e-12."""
        t0, s, n_obs, ybar = 1.5, 1.0, 4, 0.8
        exact = power_scaled_normal_posterior(
            prior_mean=0.0,
            prior_sd=t0,
            noise_sd=s,
            observations=n_obs,
            data_mean=ybar,
        )
        rng = random.Random(77)
        pts = [rng.gauss(exact.mean, exact.sd) for _ in range(3000)]
        log_prior = lambda v: -0.5 * v * v / t0**2  # noqa: E731
        old = power_scaling_importance(pts, log_prior, power=1.0)
        new = perturbation_sensitivity(pts, [log_prior(v) for v in pts])
        self.assertLess(abs(new.dmean[0] - old.dmean), 1e-12)
        self.assertLess(abs(new.dsd()[0] - old.dsd), 1e-12)
        # The old error divides by n - 1, the influence-function error by n.
        self.assertLess(
            abs(new.dmean_mcse[0] - old.dmean_mcse * math.sqrt(2999.0 / 3000.0)),
            1e-12,
        )

    def test_scalar_derivatives_equal_the_closed_form_by_quadrature(self) -> None:
        """Grid weights of the normal model reproduce dmean and dsd at 1e-9."""
        t0, s, n_obs, ybar = 1.5, 1.0, 4, 0.8
        exact = power_scaled_normal_posterior(
            prior_mean=0.0,
            prior_sd=t0,
            noise_sd=s,
            observations=n_obs,
            data_mean=ybar,
        )
        nodes, wts = product_grid([-8.0], [9.0], [4001])
        lp = [-0.5 * p[0] ** 2 / t0**2 for p in nodes]
        ll = [-0.5 * n_obs * (ybar - p[0]) ** 2 / s**2 for p in nodes]
        w = [g * math.exp(a + b) for g, a, b in zip(wts, lp, ll, strict=True)]
        sens = power_scaling_sensitivity(nodes, lp, ll, w)
        self.assertLess(abs(sens.prior.dmean[0] - exact.dmean), 1e-9)
        self.assertLess(abs(sens.prior.dsd()[0] - exact.dsd), 1e-9)
        # A plain-number list of points is the same as one-element vectors.
        flat = power_scaling_sensitivity([p[0] for p in nodes], lp, ll, w)
        self.assertEqual(flat.prior.dmean, sens.prior.dmean)
        self.assertLess(
            abs(sens.prior.standardized_dmean()[0] - exact.dmean / exact.sd), 1e-9
        )


class NonNormalTests(unittest.TestCase):
    """Student t likelihood and prior by direct quadrature."""

    NU = 3.0
    READINGS = (0.4, 1.7, 0.9, -0.2, 2.6)

    def log_like(self, theta: float) -> float:
        """Return the Student-t log likelihood of the readings.

        Args:
            theta: Location.

        Returns:
            The log likelihood.

        References:
            [EQ-MEAS-FUS-080].

        """
        return math.fsum(student_logpdf(y, self.NU, theta, 0.8) for y in self.READINGS)

    def test_student_likelihood_power_scaling_one_dimension(self) -> None:
        """Derivatives for a t likelihood and a normal prior vs differences."""
        nodes, gw = product_grid([-12.0], [14.0], [6001])
        pts = [p[0] for p in nodes]
        lp = [-0.5 * (p - 0.3) ** 2 / 4.0 for p in pts]
        ll = [self.log_like(p) for p in pts]
        base_w = [g * math.exp(a + b) for g, a, b in zip(gw, lp, ll, strict=True)]
        sens = power_scaling_sensitivity(pts, lp, ll, base_w)
        for which, got in (("prior", sens.prior), ("likelihood", sens.likelihood)):

            def at(d: float, which: str = which) -> tuple[Vector, Matrix]:
                a = 1.0 + d if which == "prior" else 1.0
                c = 1.0 + d if which == "likelihood" else 1.0
                return direct_grid_moments(
                    nodes,
                    gw,
                    lambda p: (
                        a * -0.5 * (p[0] - 0.3) ** 2 / 4.0 + c * self.log_like(p[0])
                    ),
                )

            fd_m = richardson(lambda d: at(d)[0][0])
            fd_v = richardson(lambda d: at(d)[1][0][0])
            self.assertLess(abs(got.dmean[0] - fd_m), 1e-8)
            self.assertLess(abs(got.dcovariance[0][0] - fd_v), 1e-8)

    def test_student_prior_contamination_and_finite_reweighting(self) -> None:
        """A t(2) contamination of a normal prior: derivative and e = 0.35."""
        nodes, gw = product_grid([-14.0], [16.0], [6001])
        pts = [p[0] for p in nodes]

        def log_p(x: float) -> float:
            return -0.5 * (x - 0.3) ** 2 / 4.0 - 0.5 * math.log(2.0 * math.pi * 4.0)

        def log_q(x: float) -> float:
            return student_logpdf(x, 2.0, 2.5, 1.2)

        ll = [self.log_like(p) for p in pts]
        base_w = [
            g * math.exp(log_p(p) + b) for g, p, b in zip(gw, pts, ll, strict=True)
        ]
        ratio = [math.exp(log_q(p) - log_p(p)) for p in pts]
        sens = contamination_sensitivity(pts, ratio, base_w)

        def contaminated(e: float) -> tuple[Vector, Matrix]:
            return direct_grid_moments(
                nodes,
                gw,
                lambda p: (
                    math.log(
                        (1.0 - e) * math.exp(log_p(p[0])) + e * math.exp(log_q(p[0]))
                    )
                    + self.log_like(p[0])
                ),
            )

        # One-sided second-order difference from e = 0, 1e-3, 2e-3.
        fd_m = (
            -3.0 * contaminated(0.0)[0][0]
            + 4.0 * contaminated(1e-3)[0][0]
            - contaminated(2e-3)[0][0]
        ) / 2e-3
        fd_v = (
            -3.0 * contaminated(0.0)[1][0][0]
            + 4.0 * contaminated(1e-3)[1][0][0]
            - contaminated(2e-3)[1][0][0]
        ) / 2e-3
        self.assertLess(abs(sens.dmean[0] - fd_m), 1e-6)
        self.assertLess(abs(sens.dcovariance[0][0] - fd_v), 1e-6)
        mom = contaminated_moments(pts, ratio, 0.35, base_w)
        mean, cov = contaminated(0.35)
        self.assertLess(abs(mom.mean[0] - mean[0]), 1e-9)
        self.assertLess(abs(mom.covariance[0][0] - cov[0][0]), 1e-9)

    def test_student_likelihood_contamination(self) -> None:
        """A wide-t contamination of the likelihood: derivative vs differences."""
        nodes, gw = product_grid([-12.0], [14.0], [6001])
        pts = [p[0] for p in nodes]

        def log_lq(x: float) -> float:
            return math.fsum(student_logpdf(y, 1.0, x, 2.0) for y in self.READINGS)

        lp = [-0.5 * (p - 0.3) ** 2 / 4.0 for p in pts]
        ll = [self.log_like(p) for p in pts]
        base_w = [g * math.exp(a + b) for g, a, b in zip(gw, lp, ll, strict=True)]
        ratio = [math.exp(log_lq(p) - b) for p, b in zip(pts, ll, strict=True)]
        sens = contamination_sensitivity(pts, ratio, base_w)

        def at(e: float) -> tuple[Vector, Matrix]:
            return direct_grid_moments(
                nodes,
                gw,
                lambda p: (
                    -0.5 * (p[0] - 0.3) ** 2 / 4.0
                    + math.log(
                        (1.0 - e) * math.exp(self.log_like(p[0]))
                        + e * math.exp(log_lq(p[0]))
                    )
                ),
            )

        fd_m = (-3.0 * at(0.0)[0][0] + 4.0 * at(1e-3)[0][0] - at(2e-3)[0][0]) / 2e-3
        self.assertLess(abs(sens.dmean[0] - fd_m), 1e-6)

    def test_student_prior_two_dimensional_power_scaling(self) -> None:
        """A product of t(4) priors with the normal likelihood in 2-D."""
        nodes, gw = product_grid([-6.0, -6.0], [6.0, 6.0], [61, 61])

        def log_p(p: Vector) -> float:
            return student_logpdf(p[0], 4.0, M0[0], 1.1) + student_logpdf(
                p[1], 4.0, M0[1], 0.9
            )

        lp = [log_p(p) for p in nodes]
        ll = [log_normal_likelihood(p) for p in nodes]
        base_w = [g * math.exp(a + b) for g, a, b in zip(gw, lp, ll, strict=True)]
        sens = power_scaling_sensitivity(nodes, lp, ll, base_w)
        for which, got in (("prior", sens.prior), ("likelihood", sens.likelihood)):

            def at(d: float, which: str = which) -> tuple[Vector, Matrix]:
                a = 1.0 + d if which == "prior" else 1.0
                c = 1.0 + d if which == "likelihood" else 1.0
                return direct_grid_moments(
                    nodes, gw, lambda p: a * log_p(p) + c * log_normal_likelihood(p)
                )

            for k in range(2):
                self.assertLess(
                    abs(got.dmean[k] - richardson(lambda d, k=k: at(d)[0][k])), 1e-7
                )
                for ell in range(2):
                    fd = richardson(lambda d, k=k, ell=ell: at(d)[1][k][ell])
                    self.assertLess(abs(got.dcovariance[k][ell] - fd), 1e-7)


class ContaminationTests(unittest.TestCase):
    """Prior contamination of the normal model against the exact mixture."""

    M1: Vector = (2.5, 1.0)
    S1: Matrix = ((1.0, -0.3), (-0.3, 3.0))

    def mixture_posterior(self, e: float) -> tuple[Vector, Matrix]:
        """Return the posterior mean and covariance of the contaminated prior.

        Args:
            e: Contamination.

        Returns:
            The moments of the posterior mixture of normals.

        References:
            [EQ-MEAS-FUS-081].

        """
        rmat = tuple(
            tuple(R_DIAG[i] if i == j else 0.0 for j in range(3)) for i in range(3)
        )
        comps = []
        for weight, m, s in ((1.0 - e, M0, S0), (e, self.M1, self.S1)):
            pred = matvec(A_MAT, m)
            smat = tuple(
                tuple(
                    sum(
                        A_MAT[i][a] * s[a][b] * A_MAT[j][b]
                        for a in range(2)
                        for b in range(2)
                    )
                    + rmat[i][j]
                    for j in range(3)
                )
                for i in range(3)
            )
            sinv = inverse_spd(smat)
            resid = tuple(y - p for y, p in zip(Y_DATA, pred, strict=True))
            quad = sum(a * b for a, b in zip(resid, matvec(sinv, resid), strict=True))
            det = (
                smat[0][0] * (smat[1][1] * smat[2][2] - smat[1][2] * smat[2][1])
                - smat[0][1] * (smat[1][0] * smat[2][2] - smat[1][2] * smat[2][0])
                + smat[0][2] * (smat[1][0] * smat[2][1] - smat[1][1] * smat[2][0])
            )
            marg = math.exp(-0.5 * quad) / math.sqrt((2.0 * math.pi) ** 3 * det)
            gain = matmul(matmul(s, transpose(A_MAT)), sinv)
            pm = tuple(a + b for a, b in zip(m, matvec(gain, resid), strict=True))
            ga = matmul(gain, A_MAT)
            pc = tuple(
                tuple(
                    s[i][j] - sum(ga[i][k] * s[k][j] for k in range(2))
                    for j in range(2)
                )
                for i in range(2)
            )
            comps.append((weight * marg, pm, pc))
        total = sum(c[0] for c in comps)
        mean = tuple(sum(c[0] * c[1][k] for c in comps) / total for k in range(2))
        cov = tuple(
            tuple(
                sum(
                    c[0] * (c[2][i][j] + (c[1][i] - mean[i]) * (c[1][j] - mean[j]))
                    for c in comps
                )
                / total
                for j in range(2)
            )
            for i in range(2)
        )
        return mean, cov

    @staticmethod
    def log_normal(theta: Vector, m: Vector, s: Matrix) -> float:
        """Return a bivariate normal log density.

        Args:
            theta: Point.
            m: Mean.
            s: Covariance.

        Returns:
            The log density.

        References:
            No mathematical equation is evaluated.

        """
        si = inverse_spd(s)
        d = tuple(t - u for t, u in zip(theta, m, strict=True))
        q = sum(a * b for a, b in zip(d, matvec(si, d), strict=True))
        det = s[0][0] * s[1][1] - s[0][1] ** 2
        return -0.5 * q - 0.5 * math.log(det) - math.log(2.0 * math.pi)

    def test_contamination_derivative_by_quadrature(self) -> None:
        """d/de of the exact mixture posterior equals the derivative formula."""
        nodes, wts = posterior_grid(101, 9.0)
        ratio = [
            math.exp(self.log_normal(p, self.M1, self.S1) - log_normal_prior(p))
            for p in nodes
        ]
        sens = contamination_sensitivity(nodes, ratio, wts)

        def fd(fun: Callable[[float], float]) -> float:
            # One-sided formula of order two from e = 0, 1e-3, 2e-3.
            return (-3.0 * fun(0.0) + 4.0 * fun(1e-3) - fun(2e-3)) / 2e-3

        for k in range(2):
            d_mean = fd(lambda e, k=k: self.mixture_posterior(e)[0][k])
            self.assertLess(abs(sens.dmean[k] - d_mean), 5e-6)
            for ell in range(2):
                d_cov = fd(lambda e, k=k, ell=ell: self.mixture_posterior(e)[1][k][ell])
                self.assertLess(abs(sens.dcovariance[k][ell] - d_cov), 5e-6)

    def test_contamination_finite_epsilon_equals_the_exact_mixture(self) -> None:
        """Reweighting to e = 0.2 equals the closed-form mixture posterior."""
        nodes, wts = posterior_grid(101, 9.0)
        ratio = [
            math.exp(self.log_normal(p, self.M1, self.S1) - log_normal_prior(p))
            for p in nodes
        ]
        mean, cov = self.mixture_posterior(0.2)
        mom = contaminated_moments(nodes, ratio, 0.2, wts)
        for k in range(2):
            self.assertLess(abs(mom.mean[k] - mean[k]), 1e-8)
            for ell in range(2):
                self.assertLess(abs(mom.covariance[k][ell] - cov[k][ell]), 1e-8)
        # e = 0 and e = 1 are the baseline and the contaminating prior.
        base = contaminated_moments(nodes, ratio, 0.0, wts)
        self.assertLess(abs(base.mean[0] - gauss_posterior(1.0, 1.0)[0][0]), 1e-8)
        full = contaminated_moments(nodes, ratio, 1.0, wts)
        pure = self.mixture_posterior(1.0)
        self.assertLess(abs(full.mean[0] - pure[0][0]), 1e-7)

    def test_contamination_draws_within_monte_carlo_error(self) -> None:
        """Seeded exact posterior draws: derivative within 4.5 standard errors."""
        pts = draw(*gauss_posterior(1.0, 1.0), 6000, 31)
        ratio = [
            math.exp(self.log_normal(p, self.M1, self.S1) - log_normal_prior(p))
            for p in pts
        ]
        sens = contamination_sensitivity(pts, ratio)
        for k in range(2):
            d_mean = (
                -3.0 * self.mixture_posterior(0.0)[0][k]
                + 4.0 * self.mixture_posterior(1e-3)[0][k]
                - self.mixture_posterior(2e-3)[0][k]
            ) / 2e-3
            z = (sens.dmean[k] - d_mean) / sens.dmean_mcse[k]
            self.assertLess(abs(z), 4.5)


class ArgumentTests(unittest.TestCase):
    """Invalid arguments are rejected."""

    def test_invalid_arguments(self) -> None:
        """Bad points, weights, directions, powers and epsilons."""
        pts = [(0.0, 1.0), (1.0, 0.0), (0.5, 0.5)]
        with self.assertRaises(ValueError):
            weighted_moments([(0.0, 1.0)])
        with self.assertRaises(ValueError):
            weighted_moments([(0.0, 1.0), (1.0,)])
        with self.assertRaises(ValueError):
            weighted_moments(pts, [1.0, 2.0])
        with self.assertRaises(ValueError):
            weighted_moments(pts, [1.0, -1.0, 1.0])
        with self.assertRaises(ValueError):
            weighted_moments(pts, [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            weighted_moments([(0.0, float("nan")), (1.0, 0.0)])
        with self.assertRaises(ValueError):
            perturbation_sensitivity(pts, [1.0, 2.0])
        with self.assertRaises(ValueError):
            contamination_sensitivity(pts, [1.0, -2.0, 1.0])
        with self.assertRaises(ValueError):
            contaminated_moments(pts, [1.0, 1.0, 1.0], 1.5)
        with self.assertRaises(ValueError):
            power_scaled_moments(pts, [0.0] * 3, [0.0] * 3, prior_power=-1.0)
        with self.assertRaises(ValueError):
            perturbed_moments(pts, [1.0, -1.0, 1.0])
        with self.assertRaises(ValueError):
            product_grid([0.0], [0.0], [5])
        with self.assertRaises(ValueError):
            product_grid([0.0], [1.0], [1])
        with self.assertRaises(ValueError):
            product_grid([0.0, 0.0], [1.0], [5, 5])

    def test_product_grid_integrates_polynomials(self) -> None:
        """Trapezoid weights sum to the volume and integrate x^2 to O(h^2)."""
        nodes, w = product_grid([0.0, -1.0], [2.0, 1.0], [201, 101])
        self.assertLess(abs(sum(w) - 4.0), 1e-12)
        integral = sum(wi * p[0] ** 2 for wi, p in zip(w, nodes, strict=True))
        self.assertLess(abs(integral - 8.0 / 3.0 * 2.0), 2e-4)


if __name__ == "__main__":
    unittest.main()
