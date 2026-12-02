"""Tests for the structural standard errors and the Bayesian EIV line.

Expected numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the fixture
ID in the test name: FX-05-DEMING (straight-line data with the stored Deming
slope and intercept). The standard errors, the Gibbs conditionals and the
coverage studies are derived here, so each is checked by an independent route:
the delta-method covariance against the inverse Fisher information written out
from the analytic derivatives of the bivariate normal law, every full
conditional against brute-force normalisation of the log joint density on a
grid, and the sampler as a whole against a prior-draw coverage study (whose
coverage is exact for a correct sampler). Closed forms are recomputed at
relative 1e-12 where the arithmetic is exact; Monte Carlo is only a check
within a few standard errors with a fixed seed.

References:
    [EQ-MEAS-CAL-030], [EQ-MEAS-CAL-031], [EQ-MEAS-CAL-032],
    [EQ-MEAS-CAL-033], [EQ-MEAS-CAL-024], [REF-FULLER-1987].

"""

from __future__ import annotations

import math
import random
import unittest

from probstat.measurement import (
    ConditionalLaw,
    EivPrior,
    EivState,
    bayesian_eiv_coverage_study,
    bayesian_eiv_line,
    effective_sample_size,
    eiv_full_conditional,
    eiv_log_joint,
    structural_bootstrap,
    structural_line_fit,
    structural_se_study,
    structural_standard_errors,
)

# FX-05-DEMING inputs
DEMING_X = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9]
DEMING_Y = [1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1]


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


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def solve(matrix: list[list[float]]) -> list[list[float]]:
    """Invert a small matrix by Gauss-Jordan elimination with pivoting.

    Args:
        matrix: Square matrix as nested lists.

    Returns:
        Its inverse.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated
        beyond the elimination.

    """
    m = len(matrix)
    aug = [
        row[:] + [1.0 if i == j else 0.0 for j in range(m)]
        for i, row in enumerate(matrix)
    ]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        aug[col] = [v / d for v in aug[col]]
        for r in range(m):
            if r != col:
                f = aug[r][col]
                aug[r] = [u - f * v for u, v in zip(aug[r], aug[col], strict=True)]
    return [row[m:] for row in aug]


def fisher_covariance(
    n: int,
    a: float,
    mu_val: float,
    s: float,
    vx: float,
    vz: float,
    free_vx: bool,
    lam: float,
) -> list[list[float]]:
    """Return the inverse Fisher information of the bivariate normal model.

    The parameters are ``(a, b, mu, s)`` and, when ``free_vx`` is true,
    ``vx`` (with ``vz = lam vx``). Derivatives of the mean ``(mu, a mu + b)``
    and of ``Sigma = [[s + vx, a s], [a s, a^2 s + vz]]`` are written out by
    hand: ``I_jk = n (dmu_j' Sigma^-1 dmu_k + tr(Sigma^-1 dS_j Sigma^-1 dS_k) / 2)``.

    Args:
        n: Number of pairs.
        a: Slope.
        mu_val: Mean of the true values.
        s: Variance of the true values.
        vx: Variance of the reference error.
        vz: Variance of the indication error.
        free_vx: Whether ``vx`` is a parameter.
        lam: Ratio ``vz / vx`` used for the derivative in ``vx``.

    Returns:
        The inverse information matrix (nested lists).

    References:
        [EQ-MEAS-CAL-030]. The Fisher information of a bivariate normal law is
        textbook; it is the independent route for the delta method.

    """
    sig = [[s + vx, a * s], [a * s, a * a * s + vz]]
    det = sig[0][0] * sig[1][1] - sig[0][1] ** 2
    inv = [[sig[1][1] / det, -sig[0][1] / det], [-sig[1][0] / det, sig[0][0] / det]]
    zero = [[0.0, 0.0], [0.0, 0.0]]
    d_mu = [[0.0, mu_val], [0.0, 1.0], [1.0, a], [0.0, 0.0]]
    d_sig = [
        [[0.0, s], [s, 2.0 * a * s]],
        zero,
        zero,
        [[1.0, a], [a, a * a]],
    ]
    if free_vx:
        d_mu.append([0.0, 0.0])
        d_sig.append([[1.0, 0.0], [0.0, lam]])

    def mm(p: list[list[float]], q: list[list[float]]) -> list[list[float]]:
        """Multiply two 2 x 2 matrices.

        Args:
            p: Left factor.
            q: Right factor.

        Returns:
            The product.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        return [
            [sum(p[i][k] * q[k][j] for k in range(2)) for j in range(2)]
            for i in range(2)
        ]

    m = len(d_mu)
    info = [[0.0] * m for _ in range(m)]
    for j in range(m):
        for k in range(m):
            quad = sum(
                d_mu[j][p] * inv[p][q] * d_mu[k][q] for p in range(2) for q in range(2)
            )
            prod = mm(mm(inv, d_sig[j]), mm(inv, d_sig[k]))
            tr = prod[0][0] + prod[1][1]
            info[j][k] = n * (quad + 0.5 * tr)
    return solve(info)


class StructuralStandardErrorTests(StoredValueMixin):
    """Delta-method covariance of the structural estimates."""

    def test_fx_05_deming_estimates_equal_the_stored_fit(self) -> None:
        """FX-05-DEMING: slope 0.9730548324 and intercept 0.1594268835."""
        res = structural_standard_errors(DEMING_X, DEMING_Y, variance_ratio=1.0)
        self.assertStored(res.estimates[0], "0.9730548324")
        self.assertStored(res.estimates[1], "0.1594268835")
        fit = structural_line_fit(DEMING_X, DEMING_Y, variance_ratio=1.0)
        self.assertAlmostEqual(res.estimates[3], fit.variance_true, delta=1e-12)
        self.assertAlmostEqual(res.estimates[4], fit.variance_x_error, delta=1e-12)
        self.assertAlmostEqual(res.estimates[5], fit.variance_z_error, delta=1e-12)
        self.assertEqual(res.n, 8)

    def test_fx_05_deming_known_ratio_matches_inverse_fisher_information(self) -> None:
        """FX-05-DEMING data: delta covariance equals the inverse information."""
        res = structural_standard_errors(DEMING_X, DEMING_Y, variance_ratio=1.0)
        fit = res.fit
        cov = fisher_covariance(
            8, fit.slope, fit.mean_true, fit.variance_true, fit.variance_x_error,
            fit.variance_z_error, True, 1.0,
        )  # fmt: skip
        # parameter order of the fit: a, b, mu, s, vx
        order = [0, 1, 2, 3, 4]
        for i in order:
            for j in order:
                scale = math.sqrt(cov[i][i] * cov[j][j])
                self.assertAlmostEqual(
                    res.covariance[i][j] / scale, cov[i][j] / scale, delta=2e-6
                )
        # vz = lambda vx, so its row and column are lambda times those of vx
        for j in range(6):
            self.assertAlmostEqual(
                res.covariance[5][j], 1.0 * res.covariance[4][j], delta=1e-12
            )

    def test_fx_05_deming_known_variances_match_inverse_fisher_information(
        self,
    ) -> None:
        """FX-05-DEMING data: the same identity with stated variances."""
        res = structural_standard_errors(DEMING_X, DEMING_Y, u_x=0.3, u_z=0.3)
        fit = res.fit
        cov = fisher_covariance(
            8, fit.slope, fit.mean_true, fit.variance_true, 0.09, 0.09, False, 1.0
        )  # fmt: skip
        for i in range(4):
            for j in range(4):
                scale = math.sqrt(cov[i][i] * cov[j][j])
                self.assertAlmostEqual(
                    res.covariance[i][j] / scale, cov[i][j] / scale, delta=2e-6
                )
        for j in range(6):
            self.assertEqual(res.covariance[4][j], 0.0)
            self.assertEqual(res.covariance[5][j], 0.0)
        self.assertAlmostEqual(res.estimates[4], 0.09, delta=1e-15)

    def test_wald_interval_is_symmetric_about_the_estimate(self) -> None:
        """FX-05-DEMING data: estimate +- 1.959964 se at 95 percent."""
        res = structural_standard_errors(DEMING_X, DEMING_Y, variance_ratio=1.0)
        lo, hi = res.wald_interval("slope")
        self.assertAlmostEqual(0.5 * (lo + hi), res.estimates[0], delta=1e-14)
        self.assertAlmostEqual(
            hi - lo, 2.0 * 1.959963984540054 * res.std_error("slope"), delta=1e-12
        )
        with self.assertRaises(ValueError):
            res.std_error("nope")
        with self.assertRaises(ValueError):
            res.wald_interval("slope", 1.0)

    def test_options_are_validated(self) -> None:
        """FX-05-DEMING data: the options of the fit are refused as before."""
        with self.assertRaises(ValueError):
            structural_standard_errors(DEMING_X, DEMING_Y)
        with self.assertRaises(ValueError):
            structural_standard_errors(
                DEMING_X, DEMING_Y, variance_ratio=1.0, u_x=0.3, u_z=0.3
            )
        with self.assertRaises(ValueError):
            structural_standard_errors(DEMING_X, DEMING_Y, u_x=4.0, u_z=4.0)


class StructuralBootstrapTests(unittest.TestCase):
    """Pairs bootstrap and the simulated comparison."""

    def test_fx_05_deming_bootstrap_is_reproducible_and_counts_failures(self) -> None:
        """FX-05-DEMING data: one seed gives one result; the point estimate is kept."""
        a = structural_bootstrap(
            DEMING_X, DEMING_Y, variance_ratio=1.0, replications=200, seed=4
        )
        b = structural_bootstrap(
            DEMING_X, DEMING_Y, variance_ratio=1.0, replications=200, seed=4
        )
        self.assertEqual(a.draws, b.draws)
        fit = structural_line_fit(DEMING_X, DEMING_Y, variance_ratio=1.0)
        self.assertAlmostEqual(a.estimates[0], fit.slope, delta=1e-14)
        self.assertEqual(a.replications, 200)
        self.assertEqual(len(a.draws) + a.failed, 200)
        lo, hi = a.percentile_interval("slope", 0.9)
        self.assertLess(lo, hi)
        wlo, whi = a.wald_interval("slope", 0.9)
        self.assertAlmostEqual(0.5 * (wlo + whi), a.estimates[0], delta=1e-13)
        with self.assertRaises(ValueError):
            a.percentile_interval("nope")
        with self.assertRaises(ValueError):
            structural_bootstrap(DEMING_X, DEMING_Y, variance_ratio=1.0, replications=5)

    def test_bootstrap_se_agrees_with_delta_se_for_large_n(self) -> None:
        """FX-05-DEMING model, n = 300: bootstrap and delta standard errors agree."""
        rng = random.Random(21)
        xi = [rng.gauss(2.0, 2.0) for _ in range(300)]
        x = [v + 0.5 * rng.gauss(0, 1) for v in xi]
        z = [1.5 * v + 0.5 + 0.5 * rng.gauss(0, 1) for v in xi]
        delta = structural_standard_errors(x, z, u_x=0.5, u_z=0.5)
        boot = structural_bootstrap(x, z, u_x=0.5, u_z=0.5, replications=400, seed=8)
        ratio = boot.std_errors[0] / delta.std_errors[0]
        # the sd of a bootstrap sd of 400 draws has relative error about 0.035
        self.assertAlmostEqual(ratio, 1.0, delta=0.15)
        self.assertLess(abs(boot.bias[0]), 3.0 * boot.std_errors[0])

    def test_se_study_large_n_coverage_within_mcse_of_nominal(self) -> None:
        """FX-05-DEMING model: delta Wald coverage at n = 300, known variances."""
        study = structural_se_study(
            300,
            slope=1.5,
            intercept=0.5,
            mean_true=2.0,
            variance_true=4.0,
            u_x=0.5,
            u_z=0.5,
            replications=600,
            seed=11,
        )
        row = study.rows[0]
        self.assertEqual(row.method, "delta-wald")
        self.assertEqual(row.replications + study.failed_fits, 600)
        self.assertLess(abs(row.z_score), 3.0, msg=str(row))
        self.assertAlmostEqual(row.mcse, math.sqrt(0.95 * 0.05 / 600), delta=0.003)
        # the mean standard error estimates the sd of the estimates
        mcse_sd = 1.0 / math.sqrt(2.0 * 600)
        assert row.se_ratio is not None
        self.assertAlmostEqual(row.se_ratio, 1.0, delta=4.0 * mcse_sd + 0.01)
        self.assertEqual(study.seed, 11)

    def test_se_study_small_n_with_bootstrap_is_reported(self) -> None:
        """FX-05-DEMING model: n = 20 with a known ratio, bootstrap rows present."""
        study = structural_se_study(
            20,
            slope=1.5,
            intercept=0.5,
            mean_true=2.0,
            variance_true=4.0,
            u_x=0.5,
            u_z=0.5,
            known="ratio",
            replications=300,
            bootstrap_replications=99,
            bootstrap_studies=80,
            seed=5,
        )
        methods = [r.method for r in study.rows]
        self.assertEqual(
            methods,
            [
                "delta-wald",
                "delta-wald (bootstrap sets)",
                "bootstrap-wald",
                "bootstrap-percentile",
            ],
        )
        for r in study.rows:
            self.assertGreater(r.coverage, 0.80, msg=str(r))
            self.assertLessEqual(r.coverage, 1.0)
            self.assertEqual(r.covered, round(r.coverage * r.replications))
        self.assertEqual(study.rows[2].replications, 80)
        again = structural_se_study(
            20,
            slope=1.5,
            intercept=0.5,
            mean_true=2.0,
            variance_true=4.0,
            u_x=0.5,
            u_z=0.5,
            known="ratio",
            replications=300,
            bootstrap_replications=99,
            bootstrap_studies=80,
            seed=5,
        )
        self.assertEqual(study.rows, again.rows)

    def test_se_study_validates(self) -> None:
        """FX-05-DEMING model: invalid options are refused."""
        kw = {
            "slope": 1.0,
            "intercept": 0.0,
            "mean_true": 0.0,
            "variance_true": 1.0,
            "u_x": 0.5,
            "u_z": 0.5,
        }
        with self.assertRaises(ValueError):
            structural_se_study(20, replications=30, bootstrap_studies=5, **kw)
        with self.assertRaises(ValueError):
            structural_se_study(20, replications=30, known="both", **kw)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            structural_se_study(3, replications=30, **kw)


# ---------------------------------------------------- Bayesian EIV line

PRIOR = EivPrior(10.0, 10.0, 0.0, 10.0, 1.0, 1.0)
STATE = EivState((1.1, 2.0, 2.8, 4.3, 5.0, 5.9, 7.1, 8.0), 0.95, 0.2, 4.5, 5.0)


def trapezoid_moments(
    grid: list[float], log_density: list[float]
) -> tuple[float, float]:
    """Return mean and variance of a density known up to a constant on a grid.

    Args:
        grid: Equally spaced points.
        log_density: Log density at the points, up to a constant.

    Returns:
        ``(mean, variance)`` by the trapezoid rule.

    References:
        [REF-PROBSTAT-VALIDATION]. Trapezoid quadrature of a density; no other
        equation is evaluated.

    """
    top = max(log_density)
    w = [math.exp(v - top) for v in log_density]
    h = grid[1] - grid[0]

    def integral(f: list[float]) -> float:
        """Integrate by the trapezoid rule.

        Args:
            f: Values on the grid.

        Returns:
            The integral.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated
            beyond the trapezoid rule.

        """
        return h * (math.fsum(f) - 0.5 * (f[0] + f[-1]))

    z0 = integral(w)
    mean = integral([g * v for g, v in zip(grid, w, strict=True)]) / z0
    var = integral([(g - mean) ** 2 * v for g, v in zip(grid, w, strict=True)]) / z0
    return mean, var


def with_state(**changes: float | tuple[float, ...]) -> EivState:
    """Return ``STATE`` with some fields replaced.

    Args:
        **changes: Field values to replace.

    Returns:
        The new state.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    fields = {
        "xi": STATE.xi,
        "slope": STATE.slope,
        "intercept": STATE.intercept,
        "mean_true": STATE.mean_true,
        "variance_true": STATE.variance_true,
    }
    fields.update(changes)
    return EivState(**fields)  # type: ignore[arg-type]


class FullConditionalTests(unittest.TestCase):
    """Each conjugate conditional against normalisation of the log joint."""

    def joint(self, state: EivState) -> float:
        """Return the log joint at ``state`` for the FX-05-DEMING data.

        Args:
            state: Parameter values.

        Returns:
            The unnormalised log joint density.

        References:
            [EQ-MEAS-CAL-032].

        """
        return eiv_log_joint(DEMING_X, DEMING_Y, 0.3, 0.4, state, PRIOR)

    def law(self, target: str) -> ConditionalLaw:
        """Return the full conditional of ``target`` at ``STATE``.

        Args:
            target: Block name.

        Returns:
            The conditional law.

        References:
            [EQ-MEAS-CAL-032].

        """
        return eiv_full_conditional(DEMING_X, DEMING_Y, 0.3, 0.4, STATE, PRIOR, target)

    def test_fx_05_deming_latent_value_conditional_by_grid(self) -> None:
        """FX-05-DEMING data: xi_3 conditional equals the normalised log joint."""
        law = self.law("xi:3")
        mean, var = law.mean[0], law.covariance[0][0]
        sd = math.sqrt(var)
        grid = [mean + sd * (-9.0 + 18.0 * k / 4000) for k in range(4001)]
        logs = []
        for g in grid:
            xi = list(STATE.xi)
            xi[3] = g
            logs.append(self.joint(with_state(xi=tuple(xi))))
        gm, gv = trapezoid_moments(grid, logs)
        self.assertAlmostEqual(gm, mean, delta=1e-9 * max(1.0, abs(mean)))
        self.assertAlmostEqual(gv, var, delta=1e-8 * var)

    def test_fx_05_deming_mean_true_conditional_by_grid(self) -> None:
        """FX-05-DEMING data: the mu conditional equals the normalised log joint."""
        law = self.law("mean_true")
        mean, var = law.mean[0], law.covariance[0][0]
        sd = math.sqrt(var)
        grid = [mean + sd * (-9.0 + 18.0 * k / 4000) for k in range(4001)]
        logs = [self.joint(with_state(mean_true=g)) for g in grid]
        gm, gv = trapezoid_moments(grid, logs)
        self.assertAlmostEqual(gm, mean, delta=1e-9 * max(1.0, abs(mean)))
        self.assertAlmostEqual(gv, var, delta=1e-8 * var)

    def test_fx_05_deming_variance_conditional_by_grid(self) -> None:
        """FX-05-DEMING data: the 1 / s conditional is gamma on a grid."""
        law = self.law("variance_true")
        assert law.shape is not None and law.scale is not None
        self.assertEqual(law.family, "inverse-gamma")
        a, beta = law.shape, law.scale
        # tau = 1 / s is Gamma(a, rate beta): the density of tau is that of s
        # times s^2, so the log joint gets + 2 ln s = - 2 ln tau.
        mean, var = a / beta, a / beta**2
        sd = math.sqrt(var)
        grid = [1e-4 + (mean + 10.0 * sd - 1e-4) * k / 6000 for k in range(6001)]
        logs = [
            self.joint(with_state(variance_true=1.0 / g)) - 2.0 * math.log(g)
            for g in grid
        ]
        gm, gv = trapezoid_moments(grid, logs)
        self.assertAlmostEqual(gm, mean, delta=1e-6 * mean)
        self.assertAlmostEqual(gv, var, delta=1e-5 * var)

    def test_fx_05_deming_line_conditional_by_two_dimensional_grid(self) -> None:
        """FX-05-DEMING data: the (a, b) conditional equals the normalised log joint."""
        law = self.law("line")
        self.assertEqual(law.family, "bivariate-normal")
        (c11, c12), (_, c22) = law.covariance
        m1, m2 = law.mean
        s1, s2 = math.sqrt(c11), math.sqrt(c22)
        m = 160
        g1 = [m1 + s1 * (-8.0 + 16.0 * k / m) for k in range(m + 1)]
        g2 = [m2 + s2 * (-8.0 + 16.0 * k / m) for k in range(m + 1)]
        logs = [[self.joint(with_state(slope=p, intercept=q)) for q in g2] for p in g1]
        top = max(max(r) for r in logs)
        w = [[math.exp(v - top) for v in r] for r in logs]
        h1, h2 = g1[1] - g1[0], g2[1] - g2[0]

        def trap(vals: list[list[float]]) -> float:
            """Integrate a grid of values by the two-dimensional trapezoid rule.

            Args:
                vals: Values at ``(g1[i], g2[j])``.

            Returns:
                The integral.

            References:
                [REF-PROBSTAT-VALIDATION]. No mathematical equation is
                evaluated beyond the trapezoid rule.

            """
            total = 0.0
            for i, row in enumerate(vals):
                wi = 0.5 if i in (0, m) else 1.0
                total += wi * (math.fsum(row) - 0.5 * (row[0] + row[-1]))
            return total * h1 * h2

        z0 = trap(w)
        e1 = trap([[g1[i] * w[i][j] for j in range(m + 1)] for i in range(m + 1)]) / z0
        e2 = trap([[g2[j] * w[i][j] for j in range(m + 1)] for i in range(m + 1)]) / z0
        v11 = (
            trap(
                [
                    [(g1[i] - e1) ** 2 * w[i][j] for j in range(m + 1)]
                    for i in range(m + 1)
                ]
            )
            / z0
        )
        v12 = (
            trap(
                [
                    [(g1[i] - e1) * (g2[j] - e2) * w[i][j] for j in range(m + 1)]
                    for i in range(m + 1)
                ]
            )
            / z0
        )
        self.assertAlmostEqual(e1, m1, delta=1e-8 * s1)
        self.assertAlmostEqual(e2, m2, delta=1e-8 * s2)
        self.assertAlmostEqual(v11, c11, delta=1e-6 * c11)
        self.assertAlmostEqual(v12, c12, delta=1e-5 * math.sqrt(c11 * c22))

    def test_fx_05_deming_conditional_density_ratios_equal_joint_ratios(self) -> None:
        """FX-05-DEMING data: log joint and log conditional differences agree."""
        law = self.law("xi:0")
        m, v = law.mean[0], law.covariance[0][0]
        pts = [m - 0.3, m + 0.1, m + 0.45]
        base = list(STATE.xi)

        def j(value: float) -> float:
            """Return the log joint with ``xi_0`` set to ``value``.

            Args:
                value: New first latent value.

            Returns:
                The log joint.

            References:
                [EQ-MEAS-CAL-032].

            """
            base[0] = value
            return self.joint(with_state(xi=tuple(base)))

        def lc(value: float) -> float:
            """Return the normal log density up to a constant.

            Args:
                value: Argument.

            Returns:
                ``-(value - m)^2 / (2 v)``.

            References:
                [EQ-MEAS-CAL-032].

            """
            return -((value - m) ** 2) / (2.0 * v)

        for p, q in ((0, 1), (1, 2), (0, 2)):
            self.assertAlmostEqual(
                j(pts[p]) - j(pts[q]), lc(pts[p]) - lc(pts[q]), delta=1e-10
            )

    def test_validation(self) -> None:
        """FX-05-DEMING data: bad states and targets are refused."""
        with self.assertRaises(ValueError):
            self.law("nope")
        with self.assertRaises(ValueError):
            self.law("xi:99")
        with self.assertRaises(ValueError):
            eiv_log_joint(DEMING_X, DEMING_Y, 0.3, 0.4, with_state(xi=(1.0,)), PRIOR)
        with self.assertRaises(ValueError):
            eiv_log_joint(
                DEMING_X, DEMING_Y, 0.3, 0.4, with_state(variance_true=-1.0), PRIOR
            )
        with self.assertRaises(ValueError):
            EivPrior(0.0, 1.0, 0.0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            EivPrior(1.0, 1.0, 0.0, 1.0, 1.0, -1.0)
        self.assertIn("InvGamma(1, 1)", PRIOR.describe())


class GibbsSamplerTests(unittest.TestCase):
    """The sampler: reproducibility, agreement with the ML fit and coverage."""

    def test_fx_05_deming_posterior_is_near_the_ml_fit(self) -> None:
        """FX-05-DEMING data: posterior slope near the structural ML slope."""
        post = bayesian_eiv_line(
            DEMING_X, DEMING_Y, 0.3, 0.3, PRIOR, iterations=5000, burn_in=500, seed=3
        )
        fit = structural_line_fit(DEMING_X, DEMING_Y, u_x=0.3, u_z=0.3)
        se = structural_standard_errors(DEMING_X, DEMING_Y, u_x=0.3, u_z=0.3)
        s = post.summary("slope")
        self.assertLess(abs(s.mean - fit.slope), 2.0 * se.std_errors[0])
        self.assertAlmostEqual(s.sd / se.std_errors[0], 1.0, delta=0.25)
        self.assertGreater(s.ess, 300.0)
        self.assertLess(s.lower, s.median)
        self.assertLess(s.median, s.upper)
        self.assertAlmostEqual(s.mcse, s.sd / math.sqrt(s.ess), delta=1e-15)
        m = post.summary("mean_true")
        self.assertAlmostEqual(m.mean, 4.525, delta=4.0 * m.mcse + 0.3)
        self.assertEqual(len(post.xi_mean), 8)
        # latent values are shrunk towards the line, so stay near the data
        for xi, xo in zip(post.xi_mean, DEMING_X, strict=True):
            self.assertLess(abs(xi - xo), 0.6)
        self.assertEqual(len(post.slope), 5000)

    def test_seed_reproducibility_and_thinning(self) -> None:
        """FX-05-DEMING data: one seed gives one chain; thinning keeps every kth."""
        a = bayesian_eiv_line(
            DEMING_X, DEMING_Y, 0.3, 0.3, PRIOR, iterations=60, burn_in=20, seed=9
        )
        b = bayesian_eiv_line(
            DEMING_X, DEMING_Y, 0.3, 0.3, PRIOR, iterations=60, burn_in=20, seed=9
        )
        c = bayesian_eiv_line(
            DEMING_X, DEMING_Y, 0.3, 0.3, PRIOR, iterations=60, burn_in=20, thin=3,
            seed=9,
        )  # fmt: skip
        self.assertEqual(a.slope, b.slope)
        self.assertEqual(c.slope, a.slope[::3])
        self.assertEqual(c.thin, 3)

    def test_prior_draw_coverage_is_exact_for_a_correct_sampler(self) -> None:
        """FX-05-DEMING model: truth drawn from the prior is covered at the level."""
        prior = EivPrior(2.0, 2.0, 0.0, 3.0, 3.0, 6.0)
        rng = random.Random(1)
        reps, covered, used = 50, 0, 0
        for r in range(reps):
            a = rng.gauss(0.0, 2.0)
            b = rng.gauss(0.0, 2.0)
            mu = rng.gauss(0.0, 3.0)
            s = 6.0 / rng.gammavariate(3.0, 1.0)
            xi = [rng.gauss(mu, math.sqrt(s)) for _ in range(10)]
            x = [v + 0.5 * rng.gauss(0, 1) for v in xi]
            z = [a * v + b + 0.5 * rng.gauss(0, 1) for v in xi]
            post = bayesian_eiv_line(
                x, z, 0.5, 0.5, prior, iterations=400, burn_in=100, seed=r
            )
            sm = post.summary("slope")
            covered += int(sm.lower <= a <= sm.upper)
            used += 1
        p = covered / used
        mcse = math.sqrt(0.95 * 0.05 / used)
        self.assertLess(abs(p - 0.95), 3.5 * mcse, msg=f"{covered}/{used}")

    def test_coverage_study_at_a_fixed_truth(self) -> None:
        """FX-05-DEMING model: the coverage study reports share and its MCSE."""
        study = bayesian_eiv_coverage_study(
            20,
            slope=1.5,
            intercept=0.5,
            mean_true=2.0,
            variance_true=4.0,
            u_x=0.5,
            u_z=0.5,
            prior=PRIOR,
            replications=30,
            iterations=300,
            burn_in=100,
            seed=5,
        )
        self.assertEqual(study.replications, 30)
        self.assertEqual(study.covered, round(study.coverage * 30))
        self.assertAlmostEqual(
            study.mcse,
            math.sqrt(study.coverage * (1.0 - study.coverage) / 30),
            delta=1e-15,
        )
        self.assertAlmostEqual(
            study.z_score,
            (study.coverage - 0.95) / math.sqrt(0.95 * 0.05 / 30),
            delta=1e-12,
        )
        self.assertLess(abs(study.z_score), 3.5)
        self.assertGreater(study.mean_length, 0.0)
        self.assertGreater(study.mean_ess, 20.0)
        again = bayesian_eiv_coverage_study(
            20,
            slope=1.5,
            intercept=0.5,
            mean_true=2.0,
            variance_true=4.0,
            u_x=0.5,
            u_z=0.5,
            prior=PRIOR,
            replications=30,
            iterations=300,
            burn_in=100,
            seed=5,
        )
        self.assertEqual(study, again)

    def test_validation(self) -> None:
        """FX-05-DEMING data: invalid inputs are refused."""
        with self.assertRaises(ValueError):
            bayesian_eiv_line(DEMING_X, DEMING_Y, 0.0, 0.3, PRIOR)
        with self.assertRaises(ValueError):
            bayesian_eiv_line(DEMING_X, DEMING_Y, 0.3, 0.3, PRIOR, iterations=2)
        with self.assertRaises(ValueError):
            bayesian_eiv_line(DEMING_X[:2], DEMING_Y[:2], 0.3, 0.3, PRIOR)
        post = bayesian_eiv_line(
            DEMING_X, DEMING_Y, 0.3, 0.3, PRIOR, iterations=50, burn_in=10, seed=1
        )
        with self.assertRaises(ValueError):
            post.summary("nope")
        with self.assertRaises(ValueError):
            bayesian_eiv_coverage_study(
                20,
                slope=0.0,
                intercept=0.0,
                mean_true=0.0,
                variance_true=1.0,
                u_x=0.5,
                u_z=0.5,
                prior=PRIOR,
            )


class EffectiveSampleSizeTests(unittest.TestCase):
    """The initial-positive-sequence estimate."""

    def test_independent_draws_have_full_size(self) -> None:
        """FX-05-DEMING model: iid draws give ESS near N."""
        rng = random.Random(2)
        chain = [rng.gauss(0, 1) for _ in range(4000)]
        ess = effective_sample_size(chain)
        self.assertGreater(ess, 0.6 * 4000)
        self.assertLessEqual(ess, 4000.0)

    def test_ar1_chain_matches_the_closed_form(self) -> None:
        """FX-05-DEMING model: AR(1), phi = 0.8, has ESS = N (1 - phi) / (1 + phi)."""
        rng = random.Random(3)
        phi, n = 0.8, 20000
        x, chain = 0.0, []
        for _ in range(n):
            x = phi * x + math.sqrt(1 - phi * phi) * rng.gauss(0, 1)
            chain.append(x)
        expected = n * (1 - phi) / (1 + phi)
        self.assertAlmostEqual(effective_sample_size(chain) / expected, 1.0, delta=0.25)

    def test_constant_chain_and_short_chain(self) -> None:
        """FX-05-DEMING model: a constant chain gives 1; fewer than four draws fail."""
        self.assertEqual(effective_sample_size([2.0] * 10), 1.0)
        with self.assertRaises(ValueError):
            effective_sample_size([1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
