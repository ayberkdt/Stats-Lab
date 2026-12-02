"""Tests for unknown error variances and uncertain or shared references.

Expected numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the fixture
ID in the test name: FX-05-DEMING (straight-line data; the replicate readings
below are the fixture values minus, at and plus a fixed offset, so every point
mean is the fixture value). The sampler with unknown variances, the line with a
slope-dependent reference variance and the shared reference are derived here,
so each is checked by an independent route: every full conditional against
brute-force normalisation of the log joint on a grid, the conditionals of a
concentrated prior against the existing known-variance conditionals, the
log-likelihood against a dense covariance matrix inverted by elimination, the
variance of the indications against a direct simulation of the reference
errors, and bias and coverage against seeded simulations within their Monte
Carlo standard errors. Closed forms are recomputed at relative 1e-12 where the
arithmetic is exact.

References:
    [EQ-MEAS-CAL-050], [EQ-MEAS-CAL-051], [EQ-MEAS-CAL-052],
    [EQ-MEAS-CAL-053], [EQ-MEAS-CAL-054], [EQ-MEAS-CAL-032],
    [EQ-MEAS-CAL-041].

"""

from __future__ import annotations

import math
import random
import unittest

from probstat.measurement import (
    ConditionalLaw,
    EivPrior,
    EivReplicateState,
    EivState,
    EivVariancePrior,
    bayesian_eiv_line,
    bayesian_eiv_line_replicates,
    consensus_value,
    consensus_with_reference_uncertainty,
    consensus_with_shared_reference,
    eiv_full_conditional,
    eiv_replicate_coverage_study,
    eiv_replicate_full_conditional,
    eiv_replicate_log_joint,
    shared_reference_study,
    uncertain_reference_line,
    uncertain_reference_log_likelihood,
    uncertain_reference_study,
    york_line,
)

# FX-05-DEMING inputs
DEMING_X = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9]
DEMING_Y = [1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1]
# readings per point: counts 2, 3 or 4 (unbalanced), means equal the fixture
OFFSETS_X = [(-0.2, 0.2), (-0.3, 0.0, 0.3), (-0.2, 0.2), (-0.4, -0.1, 0.1, 0.4)]
OFFSETS_Z = [(-0.3, 0.3), (-0.2, 0.0, 0.2), (-0.1, 0.1), (-0.6, -0.2, 0.2, 0.6)]
X_READINGS = [[v + o for o in OFFSETS_X[i % 4]] for i, v in enumerate(DEMING_X)]
Z_READINGS = [[v + o for o in OFFSETS_Z[(i + 1) % 4]] for i, v in enumerate(DEMING_Y)]

LINE_PRIOR = EivPrior(10.0, 10.0, 0.0, 10.0, 1.0, 1.0)
PRIOR = EivVariancePrior(LINE_PRIOR, 3.0, 0.4, 3.0, 0.4)
STATE = EivReplicateState(
    (1.1, 2.0, 2.8, 4.3, 5.0, 5.9, 7.1, 8.0), 0.95, 0.2, 4.5, 5.0, 0.12, 0.2
)


def moments_of_v(log_v: list[float], log_density: list[float]) -> tuple[float, float]:
    """Return mean and variance of ``v`` for a density in ``v`` on a log grid.

    Args:
        log_v: Equally spaced values of ``ln v``.
        log_density: Log density of ``v`` at ``exp(log_v)``, up to a constant.

    Returns:
        ``(mean, variance)`` of ``v`` by the trapezoid rule in ``ln v``, which
        carries the Jacobian ``v``.

    References:
        [REF-PROBSTAT-VALIDATION]. Trapezoid quadrature of a density; no other
        equation is evaluated.

    """
    v = [math.exp(t) for t in log_v]
    logs = [d + t for d, t in zip(log_density, log_v, strict=True)]
    top = max(logs)
    w = [math.exp(t - top) for t in logs]
    h = log_v[1] - log_v[0]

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
    mean = integral([a * b for a, b in zip(v, w, strict=True)]) / z0
    var = integral([(a - mean) ** 2 * b for a, b in zip(v, w, strict=True)]) / z0
    return mean, var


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


def with_state(**changes: float | tuple[float, ...]) -> EivReplicateState:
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
        "variance_x": STATE.variance_x,
        "variance_z": STATE.variance_z,
    }
    fields.update(changes)
    return EivReplicateState(**fields)  # type: ignore[arg-type]


def ig_log_density(shape: float, scale: float, v: float) -> float:
    """Return the log density of an inverse-gamma law.

    Args:
        shape: Shape.
        scale: Scale.
        v: Argument.

    Returns:
        ``-(shape + 1) ln v - scale / v`` (the normalising constant omitted).

    References:
        [EQ-MEAS-CAL-050].

    """
    return -(shape + 1.0) * math.log(v) - scale / v


class ReplicateConditionalTests(unittest.TestCase):
    """Each full conditional against normalisation of the log joint."""

    def joint(self, state: EivReplicateState) -> float:
        """Return the log joint at ``state`` for the replicate data.

        Args:
            state: Parameter values.

        Returns:
            The unnormalised log joint density.

        References:
            [EQ-MEAS-CAL-050].

        """
        return eiv_replicate_log_joint(X_READINGS, Z_READINGS, state, PRIOR)

    def law(self, target: str) -> ConditionalLaw:
        """Return the full conditional of ``target`` at ``STATE``.

        Args:
            target: Block name.

        Returns:
            The conditional law.

        References:
            [EQ-MEAS-CAL-050].

        """
        return eiv_replicate_full_conditional(
            X_READINGS, Z_READINGS, STATE, PRIOR, target
        )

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

    def inverse_gamma_check(self, target: str, field: str) -> None:
        """Check an inverse-gamma conditional by normalisation on a log grid.

        Args:
            target: Block name.
            field: Name of the state field of that block.

        References:
            [EQ-MEAS-CAL-050].

        """
        law = self.law(target)
        assert law.shape is not None and law.scale is not None
        self.assertEqual(law.family, "inverse-gamma")
        a, beta = law.shape, law.scale
        mean = beta / (a - 1.0)
        var = beta**2 / ((a - 1.0) ** 2 * (a - 2.0))
        lo, hi = math.log(mean) - 5.0, math.log(mean) + 6.0
        grid = [lo + (hi - lo) * k / 6000 for k in range(6001)]
        logs = [self.joint(with_state(**{field: math.exp(t)})) for t in grid]
        gm, gv = moments_of_v(grid, logs)
        self.assertAlmostEqual(gm, mean, delta=1e-5 * mean)
        self.assertAlmostEqual(gv, var, delta=1e-4 * var)

    def test_fx_05_deming_variance_true_conditional_by_grid(self) -> None:
        """FX-05-DEMING data: the s conditional is inverse-gamma on a grid."""
        self.inverse_gamma_check("variance_true", "variance_true")

    def test_fx_05_deming_variance_x_conditional_by_grid(self) -> None:
        """FX-05-DEMING data: the vx conditional equals the normalised joint."""
        self.inverse_gamma_check("variance_x", "variance_x")
        law = self.law("variance_x")
        n_x = sum(len(r) for r in X_READINGS)
        self.assertEqual(law.shape, PRIOR.x_shape + 0.5 * n_x)

    def test_fx_05_deming_variance_z_conditional_by_grid(self) -> None:
        """FX-05-DEMING data: the vz conditional equals the normalised joint."""
        self.inverse_gamma_check("variance_z", "variance_z")
        law = self.law("variance_z")
        n_z = sum(len(r) for r in Z_READINGS)
        self.assertEqual(law.shape, PRIOR.z_shape + 0.5 * n_z)

    def test_fx_05_deming_line_conditional_by_two_dimensional_grid(self) -> None:
        """FX-05-DEMING data: the (a, b) conditional equals the normalised joint."""
        law = self.law("line")
        self.assertEqual(law.family, "bivariate-normal")
        (c11, c12), (_, c22) = law.covariance
        sa, sb = math.sqrt(c11), math.sqrt(c22)
        m = 120
        ga = [law.mean[0] + sa * (-7.0 + 14.0 * i / m) for i in range(m + 1)]
        gb = [law.mean[1] + sb * (-7.0 + 14.0 * j / m) for j in range(m + 1)]
        logs = [[self.joint(with_state(slope=a, intercept=b)) for b in gb] for a in ga]
        top = max(max(row) for row in logs)
        w = [[math.exp(v - top) for v in row] for row in logs]
        ha, hb = ga[1] - ga[0], gb[1] - gb[0]

        def weight(i: int, j: int) -> float:
            """Return the trapezoid weight of grid cell ``(i, j)``.

            Args:
                i: Index on the slope grid.
                j: Index on the intercept grid.

            Returns:
                The product of the one-dimensional trapezoid weights.

            References:
                [REF-PROBSTAT-VALIDATION]. No mathematical equation is
                evaluated beyond the trapezoid rule.

            """
            wi = 0.5 if i in (0, m) else 1.0
            wj = 0.5 if j in (0, m) else 1.0
            return wi * wj * ha * hb

        z0 = math.fsum(
            weight(i, j) * w[i][j] for i in range(m + 1) for j in range(m + 1)
        )
        ma = (
            math.fsum(
                weight(i, j) * w[i][j] * ga[i]
                for i in range(m + 1)
                for j in range(m + 1)
            )
            / z0
        )
        mb = (
            math.fsum(
                weight(i, j) * w[i][j] * gb[j]
                for i in range(m + 1)
                for j in range(m + 1)
            )
            / z0
        )
        cov_ab = (
            math.fsum(
                weight(i, j) * w[i][j] * (ga[i] - ma) * (gb[j] - mb)
                for i in range(m + 1)
                for j in range(m + 1)
            )
            / z0
        )
        self.assertAlmostEqual(ma, law.mean[0], delta=1e-8 * max(1.0, abs(ma)))
        self.assertAlmostEqual(mb, law.mean[1], delta=1e-8 * max(1.0, abs(mb)))
        self.assertAlmostEqual(cov_ab, c12, delta=1e-6 * math.sqrt(c11 * c22))

    def test_fx_05_deming_density_ratios_equal_joint_ratios(self) -> None:
        """FX-05-DEMING data: log-density differences of the new blocks match."""
        law = self.law("variance_x")
        assert law.shape is not None and law.scale is not None
        for v1, v2 in ((0.05, 0.4), (0.12, 0.9)):
            lhs = self.joint(with_state(variance_x=v1)) - self.joint(
                with_state(variance_x=v2)
            )
            rhs = ig_log_density(law.shape, law.scale, v1) - ig_log_density(
                law.shape, law.scale, v2
            )
            self.assertAlmostEqual(lhs, rhs, delta=1e-10)
        law = self.law("variance_z")
        assert law.shape is not None and law.scale is not None
        lhs = self.joint(with_state(variance_z=0.07)) - self.joint(
            with_state(variance_z=0.6)
        )
        rhs = ig_log_density(law.shape, law.scale, 0.07) - ig_log_density(
            law.shape, law.scale, 0.6
        )
        self.assertAlmostEqual(lhs, rhs, delta=1e-10)
        law = self.law("xi:5")
        mean, var = law.mean[0], law.covariance[0][0]

        def logs(g: float) -> float:
            """Return the log joint with ``xi_5`` set to ``g``.

            Args:
                g: Value of the latent reference.

            Returns:
                The log joint.

            References:
                [EQ-MEAS-CAL-050].

            """
            xi = list(STATE.xi)
            xi[5] = g
            return self.joint(with_state(xi=tuple(xi)))

        lhs = logs(mean + 0.3) - logs(mean - 0.1)
        rhs = -0.5 * ((0.3) ** 2 - (0.1) ** 2) / var
        self.assertAlmostEqual(lhs, rhs, delta=1e-9)

    def test_concentrated_prior_conditionals_are_the_known_variance_ones(
        self,
    ) -> None:
        """FX-05-DEMING data: with vx and vz fixed the conditionals are the old ones."""
        vx, vz = 0.12, 0.2
        state = with_state(variance_x=vx, variance_z=vz)
        m = [len(r) for r in X_READINGS]
        k = [len(r) for r in Z_READINGS]
        xbar = [math.fsum(r) / len(r) for r in X_READINGS]
        zbar = [math.fsum(r) / len(r) for r in Z_READINGS]
        ux = [math.sqrt(vx / c) for c in m]
        uz = [math.sqrt(vz / c) for c in k]
        old_state = EivState(
            state.xi,
            state.slope,
            state.intercept,
            state.mean_true,
            state.variance_true,
        )
        for target in ("xi:0", "xi:3", "xi:7", "line", "mean_true", "variance_true"):
            new = eiv_replicate_full_conditional(
                X_READINGS, Z_READINGS, state, PRIOR, target
            )
            old = eiv_full_conditional(
                xbar, zbar, ux, uz, old_state, LINE_PRIOR, target
            )
            self.assertEqual(new.family, old.family)
            for p, q in zip(new.mean, old.mean, strict=True):
                self.assertAlmostEqual(p, q, delta=1e-12 * max(1.0, abs(q)))
            for row_p, row_q in zip(new.covariance, old.covariance, strict=True):
                for p, q in zip(row_p, row_q, strict=True):
                    self.assertAlmostEqual(p, q, delta=1e-12 * max(abs(q), 1e-3))
            if new.shape is not None:
                assert old.shape is not None and new.scale is not None
                self.assertAlmostEqual(new.shape, old.shape, delta=1e-12)
                self.assertAlmostEqual(new.scale, old.scale, delta=1e-12 * old.scale)

    def test_validation(self) -> None:
        """FX-05-DEMING data: invalid inputs are refused."""
        with self.assertRaises(ValueError):
            self.law("nope")
        with self.assertRaises(ValueError):
            self.law("xi:99")
        with self.assertRaises(ValueError):
            eiv_replicate_full_conditional(
                X_READINGS, Z_READINGS, with_state(variance_x=0.0), PRIOR, "line"
            )
        with self.assertRaises(ValueError):
            eiv_replicate_log_joint(
                X_READINGS, Z_READINGS, with_state(xi=(1.0, 2.0)), PRIOR
            )
        single = [[v] for v in DEMING_X]
        with self.assertRaises(ValueError):
            eiv_replicate_full_conditional(single, Z_READINGS, STATE, PRIOR, "line")
        with self.assertRaises(ValueError):
            eiv_replicate_full_conditional(
                X_READINGS, [[v] for v in DEMING_Y], STATE, PRIOR, "line"
            )
        with self.assertRaises(ValueError):
            eiv_replicate_full_conditional(
                X_READINGS[:2], Z_READINGS[:2], STATE, PRIOR, "line"
            )
        with self.assertRaises(ValueError):
            eiv_replicate_full_conditional(
                [[]] + X_READINGS[1:], Z_READINGS, STATE, PRIOR, "line"
            )
        with self.assertRaises(ValueError):
            EivVariancePrior(LINE_PRIOR, 0.0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            EivVariancePrior(LINE_PRIOR, 1.0, 1.0, 1.0, -1.0)
        self.assertIn("vx ~ InvGamma(3, 0.4)", PRIOR.describe())


def concentrated(value: float, shape: float = 1.0e7) -> tuple[float, float]:
    """Return shape and scale of an inverse-gamma law concentrated at ``value``.

    Args:
        value: Mean of the law.
        shape: Shape (large for a concentrated law).

    Returns:
        ``(shape, scale)`` with ``scale = (shape - 1) value``.

    References:
        [EQ-MEAS-CAL-050].

    """
    return shape, (shape - 1.0) * value


class ReplicateSamplerTests(unittest.TestCase):
    """The sampler: reproducibility, the known-variance limit and coverage."""

    def test_fx_05_deming_concentrated_prior_matches_known_variance_sampler(
        self,
    ) -> None:
        """FX-05-DEMING data: concentrated prior gives the known-variance posterior."""
        vx, vz = 0.12, 0.2
        sx, bx = concentrated(vx)
        sz, bz = concentrated(vz)
        prior = EivVariancePrior(LINE_PRIOR, sx, bx, sz, bz)
        post = bayesian_eiv_line_replicates(
            X_READINGS, Z_READINGS, prior, iterations=10000, burn_in=500, seed=11
        )
        m = [len(r) for r in X_READINGS]
        k = [len(r) for r in Z_READINGS]
        xbar = [math.fsum(r) / len(r) for r in X_READINGS]
        zbar = [math.fsum(r) / len(r) for r in Z_READINGS]
        ux = [math.sqrt(vx / c) for c in m]
        uz = [math.sqrt(vz / c) for c in k]
        old = bayesian_eiv_line(
            xbar, zbar, ux, uz, LINE_PRIOR, iterations=10000, burn_in=500, seed=12
        )
        for name in ("slope", "intercept", "mean_true", "variance_true"):
            a, b = post.summary(name), old.summary(name)
            tol = 4.0 * math.hypot(a.mcse, b.mcse)
            self.assertLess(abs(a.mean - b.mean), tol, msg=name)
            self.assertAlmostEqual(a.sd / b.sd, 1.0, delta=0.08, msg=name)
        # the variance draws sit at the concentrated value
        self.assertAlmostEqual(post.summary("variance_x").mean, vx, delta=1e-3 * vx)
        self.assertAlmostEqual(post.summary("variance_z").mean, vz, delta=1e-3 * vz)
        self.assertLess(post.summary("variance_x").sd, 1e-3 * vx)

    def test_unknown_variances_are_learned_from_replicates(self) -> None:
        """FX-05-DEMING data: the posterior of vx and vz centres near the pooled one."""
        post = bayesian_eiv_line_replicates(
            X_READINGS, Z_READINGS, PRIOR, iterations=6000, burn_in=500, seed=3
        )
        pooled_x = math.fsum(
            (v - math.fsum(r) / len(r)) ** 2 for r in X_READINGS for v in r
        ) / (sum(len(r) for r in X_READINGS) - len(X_READINGS))
        pooled_z = math.fsum(
            (v - math.fsum(r) / len(r)) ** 2 for r in Z_READINGS for v in r
        ) / (sum(len(r) for r in Z_READINGS) - len(Z_READINGS))
        sx = post.summary("variance_x")
        sz = post.summary("variance_z")
        # the prior (mean 0.2) pulls the posterior mean a little; the pooled
        # value lies inside the 95 % interval
        self.assertLess(sx.lower, pooled_x)
        self.assertGreater(sx.upper, pooled_x)
        self.assertLess(sz.lower, pooled_z)
        self.assertGreater(sz.upper, pooled_z)
        self.assertGreater(sx.ess, 300.0)
        self.assertEqual(len(post.variance_x), 6000)
        self.assertEqual(len(post.xi_mean), 8)

    def test_seed_reproducibility_and_thinning(self) -> None:
        """FX-05-DEMING data: one seed gives one chain; thinning keeps every kth."""
        kw = {"iterations": 60, "burn_in": 20, "seed": 9}
        a = bayesian_eiv_line_replicates(X_READINGS, Z_READINGS, PRIOR, **kw)
        b = bayesian_eiv_line_replicates(X_READINGS, Z_READINGS, PRIOR, **kw)
        c = bayesian_eiv_line_replicates(
            X_READINGS,
            Z_READINGS,
            PRIOR,
            thin=3,
            **kw,  # type: ignore[arg-type]
        )
        self.assertEqual(a.slope, b.slope)
        self.assertEqual(c.variance_z, a.variance_z[::3])
        self.assertEqual(c.thin, 3)

    def test_prior_draw_coverage_is_exact_for_a_correct_sampler(self) -> None:
        """FX-05-DEMING model: truth drawn from the prior is covered at the level."""
        line = EivPrior(2.0, 2.0, 0.0, 3.0, 3.0, 6.0)
        prior = EivVariancePrior(line, 3.0, 1.0, 3.0, 1.0)
        rng = random.Random(21)
        reps, cov_a, cov_x, cov_z = 100, 0, 0, 0
        for r in range(reps):
            a = rng.gauss(0.0, 2.0)
            b = rng.gauss(0.0, 2.0)
            mu = rng.gauss(0.0, 3.0)
            s = 6.0 / rng.gammavariate(3.0, 1.0)
            vx = 1.0 / rng.gammavariate(3.0, 1.0)
            vz = 1.0 / rng.gammavariate(3.0, 1.0)
            xi = [rng.gauss(mu, math.sqrt(s)) for _ in range(6)]
            x = [[v + math.sqrt(vx) * rng.gauss(0, 1) for _ in range(3)] for v in xi]
            z = [
                [a * v + b + math.sqrt(vz) * rng.gauss(0, 1) for _ in range(3)]
                for v in xi
            ]
            post = bayesian_eiv_line_replicates(
                x, z, prior, iterations=300, burn_in=80, seed=r
            )
            sm = post.summary("slope")
            cov_a += int(sm.lower <= a <= sm.upper)
            sx = post.summary("variance_x")
            cov_x += int(sx.lower <= vx <= sx.upper)
            sz = post.summary("variance_z")
            cov_z += int(sz.lower <= vz <= sz.upper)
        mcse = math.sqrt(0.95 * 0.05 / reps)
        for name, covered in (("slope", cov_a), ("vx", cov_x), ("vz", cov_z)):
            self.assertLess(
                abs(covered / reps - 0.95), 3.5 * mcse, msg=f"{name}: {covered}/{reps}"
            )

    def test_coverage_study_at_a_fixed_truth(self) -> None:
        """FX-05-DEMING model: the coverage study reports shares and their MCSE."""
        kw = {
            "x_replicates": 3,
            "z_replicates": 3,
            "slope": 1.5,
            "intercept": 0.5,
            "mean_true": 2.0,
            "variance_true": 4.0,
            "variance_x": 0.25,
            "variance_z": 0.25,
            "prior": PRIOR,
            "replications": 30,
            "iterations": 300,
            "burn_in": 100,
            "seed": 5,
        }
        study = eiv_replicate_coverage_study(12, **kw)  # type: ignore[arg-type]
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
        for share in (study.variance_x_coverage, study.variance_z_coverage):
            self.assertLess(abs(share - 0.95), 3.5 * math.sqrt(0.95 * 0.05 / 30))
        self.assertGreater(study.mean_length, 0.0)
        self.assertGreater(study.mean_ess, 20.0)
        again = eiv_replicate_coverage_study(12, **kw)  # type: ignore[arg-type]
        self.assertEqual(study, again)

    def test_validation(self) -> None:
        """FX-05-DEMING data: invalid inputs are refused."""
        with self.assertRaises(ValueError):
            bayesian_eiv_line_replicates(X_READINGS, Z_READINGS, PRIOR, iterations=2)
        post = bayesian_eiv_line_replicates(
            X_READINGS, Z_READINGS, PRIOR, iterations=50, burn_in=10, seed=1
        )
        with self.assertRaises(ValueError):
            post.summary("nope")
        with self.assertRaises(ValueError):
            post.summary("slope", level=1.5)
        with self.assertRaises(ValueError):
            eiv_replicate_coverage_study(
                12,
                x_replicates=1,
                z_replicates=3,
                slope=1.0,
                intercept=0.0,
                mean_true=0.0,
                variance_true=1.0,
                variance_x=0.1,
                variance_z=0.1,
                prior=PRIOR,
            )
        with self.assertRaises(ValueError):
            eiv_replicate_coverage_study(
                12,
                x_replicates=3,
                z_replicates=3,
                slope=0.0,
                intercept=0.0,
                mean_true=0.0,
                variance_true=1.0,
                variance_x=0.1,
                variance_z=0.1,
                prior=PRIOR,
            )


# ------------------------------------------- uncertain and shared references


def dense_log_likelihood(
    x: list[float],
    z: list[float],
    u_z: list[float],
    u_ref: list[float],
    slope: float,
    intercept: float,
    shared: float,
) -> float:
    """Return the log-likelihood from the dense covariance matrix.

    ``Sigma = diag(uz^2 + b^2 r^2) + b^2 s^2 1 1'`` is factorised by Gaussian
    elimination, independently of the Sherman-Morrison form in the module.

    Args:
        x: Stated reference values.
        z: Indications.
        u_z: Standard uncertainties of the indications.
        u_ref: Standard uncertainties of the references.
        slope: Slope.
        intercept: Intercept.
        shared: Standard uncertainty of the shared reference.

    Returns:
        ``-(1/2) (n ln 2 pi + ln |Sigma| + r' Sigma^-1 r)``.

    References:
        [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053].

    """
    n = len(x)
    sigma = [
        [
            (u_z[i] ** 2 + slope**2 * u_ref[i] ** 2 if i == j else 0.0)
            + slope**2 * shared**2
            for j in range(n)
        ]
        for i in range(n)
    ]
    res = [z[i] - intercept - slope * x[i] for i in range(n)]
    aug = [row[:] + [res[i]] for i, row in enumerate(sigma)]
    logdet = 0.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        logdet += math.log(d)
        for r in range(col + 1, n):
            f = aug[r][col] / d
            aug[r] = [u - f * v for u, v in zip(aug[r], aug[col], strict=True)]
    sol = [0.0] * n
    for i in range(n - 1, -1, -1):
        sol[i] = (
            aug[i][n] - math.fsum(aug[i][j] * sol[j] for j in range(i + 1, n))
        ) / aug[i][i]
    quad = math.fsum(r * s for r, s in zip(res, sol, strict=True))
    return -0.5 * (n * math.log(2.0 * math.pi) + logdet + quad)


LINE_X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
LINE_Z = [3.1, 4.8, 7.3, 8.9, 11.2, 12.8, 15.3, 16.9]
LINE_UZ = [0.3, 0.25, 0.4, 0.3, 0.35, 0.3, 0.4, 0.3]
LINE_UR = [0.2, 0.3, 0.1, 0.25, 0.2, 0.15, 0.3, 0.2]


class UncertainReferenceTests(unittest.TestCase):
    """The line with slope-dependent reference variance and a shared term."""

    def test_log_likelihood_equals_the_dense_covariance_form(self) -> None:
        """Sherman-Morrison log-likelihood equals the dense matrix at 1e-12."""
        for slope, intercept, shared in (
            (2.0, 1.1, 0.0),
            (1.7, 0.4, 0.6),
            (-1.3, 2.0, 1.5),
        ):
            fast = uncertain_reference_log_likelihood(
                LINE_X, LINE_Z, LINE_UZ, LINE_UR, slope, intercept, shared
            )
            dense = dense_log_likelihood(
                LINE_X, LINE_Z, LINE_UZ, LINE_UR, slope, intercept, shared
            )
            self.assertAlmostEqual(fast, dense, delta=1e-12 * abs(dense))

    def test_variance_of_an_indication_is_uz2_plus_slope2_ref2(self) -> None:
        """The simulated variance of an indication is uz^2 + b^2 r^2 (+ b^2 s^2)."""
        rng = random.Random(4)
        b, uz, ur, s = 1.8, 0.3, 0.5, 0.7
        n = 200000
        d0 = [s * rng.gauss(0, 1) for _ in range(n)]
        e = [b * (ur * rng.gauss(0, 1) + d) + uz * rng.gauss(0, 1) for d in d0]
        mean = math.fsum(e) / n
        var = math.fsum((v - mean) ** 2 for v in e) / (n - 1)
        expected = uz**2 + b**2 * ur**2 + b**2 * s**2
        se = expected * math.sqrt(2.0 / n)
        self.assertLess(abs(var - expected), 4.0 * se)
        # the independent part alone, without the shared draw
        e2 = [b * ur * rng.gauss(0, 1) + uz * rng.gauss(0, 1) for _ in range(n)]
        m2 = math.fsum(e2) / n
        v2 = math.fsum((v - m2) ** 2 for v in e2) / (n - 1)
        exp2 = uz**2 + b**2 * ur**2
        self.assertLess(abs(v2 - exp2), 4.0 * exp2 * math.sqrt(2.0 / n))

    def test_zero_reference_uncertainty_is_the_weighted_line(self) -> None:
        """At zero reference uncertainty the fit is york_line with zero u_x."""
        zeros = [0.0] * len(LINE_X)
        ref = york_line(LINE_X, LINE_Z, zeros, LINE_UZ)
        for restricted in (False, True):
            fit = uncertain_reference_line(
                LINE_X, LINE_Z, LINE_UZ, 0.0, restricted=restricted
            )
            self.assertTrue(fit.closed_form)
            self.assertAlmostEqual(fit.slope, ref.slope, delta=1e-12 * abs(ref.slope))
            self.assertAlmostEqual(
                fit.intercept, ref.intercept, delta=1e-12 * abs(ref.intercept)
            )
            assert ref.covariance is not None
            for i in range(2):
                for j in range(2):
                    self.assertAlmostEqual(
                        fit.covariance[i][j],
                        ref.covariance[i][j],
                        delta=1e-12 * abs(ref.covariance[i][j]),
                    )
            self.assertEqual(fit.slope, fit.slope_baseline)
            self.assertEqual(fit.covariance, fit.covariance_baseline)

    def test_numerical_path_joins_the_weighted_line_as_reference_vanishes(
        self,
    ) -> None:
        """A reference uncertainty of 1e-9 gives the weighted line to 1e-6."""
        ref = uncertain_reference_line(LINE_X, LINE_Z, LINE_UZ, 0.0)
        tiny = uncertain_reference_line(LINE_X, LINE_Z, LINE_UZ, 1e-9)
        self.assertFalse(tiny.closed_form)
        self.assertAlmostEqual(tiny.slope, ref.slope, delta=1e-6 * abs(ref.slope))
        self.assertAlmostEqual(
            tiny.intercept, ref.intercept, delta=1e-6 * abs(ref.intercept)
        )
        self.assertAlmostEqual(tiny.u_slope, ref.u_slope, delta=1e-4 * ref.u_slope)

    def test_estimate_maximises_the_dense_likelihood(self) -> None:
        """The fitted (a, b) beats every neighbour of the dense log-likelihood."""
        for restricted in (False, True):
            fit = uncertain_reference_line(
                LINE_X, LINE_Z, LINE_UZ, LINE_UR, shared_uncertainty=0.0,
                restricted=restricted,
            )  # fmt: skip
            if not restricted:
                best = dense_log_likelihood(
                    LINE_X, LINE_Z, LINE_UZ, LINE_UR, fit.slope, fit.intercept, 0.0
                )
                self.assertAlmostEqual(best, fit.log_likelihood, delta=1e-10)
                for da in (-1e-3, 1e-3):
                    for db in (-1e-3, 1e-3):
                        other = dense_log_likelihood(
                            LINE_X,
                            LINE_Z,
                            LINE_UZ,
                            LINE_UR,
                            fit.slope + db,
                            fit.intercept + da,
                            0.0,
                        )
                        self.assertLess(other, best)
            self.assertGreater(fit.u_slope, fit.u_slope_baseline)
            self.assertGreater(fit.u_intercept, 0.0)

    def test_restricted_estimate_does_not_depend_on_the_shared_term(self) -> None:
        """The rank-one term leaves the restricted slope and intercept unchanged."""
        base = uncertain_reference_line(
            LINE_X, LINE_Z, LINE_UZ, LINE_UR, restricted=True
        )
        shared = uncertain_reference_line(
            LINE_X, LINE_Z, LINE_UZ, LINE_UR, shared_uncertainty=0.8, restricted=True
        )
        self.assertAlmostEqual(shared.slope, base.slope, delta=1e-9 * abs(base.slope))
        self.assertAlmostEqual(
            shared.intercept, base.intercept, delta=1e-9 * abs(base.intercept)
        )
        # the maximum-likelihood slope does move with the shared term
        ml0 = uncertain_reference_line(LINE_X, LINE_Z, LINE_UZ, LINE_UR)
        ml1 = uncertain_reference_line(
            LINE_X, LINE_Z, LINE_UZ, LINE_UR, shared_uncertainty=0.8
        )
        self.assertGreater(abs(ml1.slope - ml0.slope), 1e-6)
        self.assertGreater(shared.u_intercept, base.u_intercept)

    def test_shared_reference_adds_b2_s2_to_the_intercept_variance(self) -> None:
        """Without independent references the covariance is the dense GLS one."""
        shared_u = 0.9
        fit = uncertain_reference_line(
            LINE_X, LINE_Z, LINE_UZ, 0.0, shared_uncertainty=shared_u, restricted=True
        )
        self.assertTrue(fit.closed_form)
        b = fit.slope
        n = len(LINE_X)
        # dense (X' Sigma^-1 X)^-1 at the fitted slope
        sigma = [
            [
                (LINE_UZ[i] ** 2 if i == j else 0.0) + b * b * shared_u**2
                for j in range(n)
            ]
            for i in range(n)
        ]
        inv = invert(sigma)
        cols = [LINE_X, [1.0] * n]
        info = [
            [
                math.fsum(
                    cols[p][i] * inv[i][j] * cols[q][j]
                    for i in range(n)
                    for j in range(n)
                )
                for q in range(2)
            ]
            for p in range(2)
        ]
        det = info[0][0] * info[1][1] - info[0][1] * info[1][0]
        cov = [
            [info[1][1] / det, -info[0][1] / det],
            [-info[1][0] / det, info[0][0] / det],
        ]
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    fit.covariance[i][j], cov[i][j], delta=1e-10 * abs(cov[i][j])
                )
        plain = uncertain_reference_line(LINE_X, LINE_Z, LINE_UZ, 0.0)
        self.assertAlmostEqual(
            fit.covariance[1][1] - plain.covariance[1][1],
            b * b * shared_u**2,
            delta=1e-12,
        )
        self.assertAlmostEqual(
            fit.covariance[0][0], plain.covariance[0][0], delta=1e-14
        )

    def test_study_bias_and_coverage(self) -> None:
        """Seeded study: coverage near nominal, the weighted line far below."""
        x = [float(i) for i in range(1, 9)]
        study = uncertain_reference_study(
            x,
            slope=2.0,
            intercept=1.0,
            u_z=0.3,
            u_ref=0.5,
            shared_uncertainty=1.0,
            replications=200,
            restricted=True,
            seed=7,
        )
        self.assertEqual(study.replications + study.failed, 200)
        self.assertLess(abs(study.bias_slope), 4.0 * study.bias_slope_mcse)
        self.assertLess(abs(study.coverage_slope - 0.95), 3.5 * 0.0126 + 0.02)
        self.assertLess(abs(study.coverage_intercept - 0.95), 3.5 * 0.0126 + 0.02)
        # the interval that ignores the reference uncertainty is far too narrow
        self.assertLess(study.coverage_slope_baseline, 0.6)
        self.assertLess(study.coverage_intercept_baseline, 0.6)
        self.assertAlmostEqual(
            study.coverage_slope_mcse,
            math.sqrt(
                study.coverage_slope * (1.0 - study.coverage_slope) / study.replications
            ),
            delta=1e-15,
        )
        again = uncertain_reference_study(
            x,
            slope=2.0,
            intercept=1.0,
            u_z=0.3,
            u_ref=0.5,
            shared_uncertainty=1.0,
            replications=200,
            restricted=True,
            seed=7,
        )
        self.assertEqual(study, again)

    def test_study_without_reference_uncertainty_equals_the_baseline(self) -> None:
        """At zero reference uncertainty the study's two intervals are the same."""
        x = [float(i) for i in range(1, 9)]
        study = uncertain_reference_study(
            x, slope=2.0, intercept=1.0, u_z=0.3, u_ref=0.0, replications=200, seed=2
        )
        self.assertEqual(study.coverage_slope, study.coverage_slope_baseline)
        self.assertEqual(study.coverage_intercept, study.coverage_intercept_baseline)
        self.assertEqual(study.bias_slope, study.bias_slope_baseline)

    def test_validation(self) -> None:
        """Invalid inputs are refused."""
        with self.assertRaises(ValueError):
            uncertain_reference_line(LINE_X, LINE_Z, LINE_UZ, -0.1)
        with self.assertRaises(ValueError):
            uncertain_reference_line(LINE_X, LINE_Z, LINE_UZ, [0.1, 0.2])
        with self.assertRaises(ValueError):
            uncertain_reference_line(
                LINE_X, LINE_Z, LINE_UZ, 0.1, shared_uncertainty=-1.0
            )
        with self.assertRaises(ValueError):
            uncertain_reference_line(LINE_X, LINE_Z, 0.0, 0.1)
        with self.assertRaises(ValueError):
            uncertain_reference_log_likelihood(
                LINE_X, LINE_Z, LINE_UZ, LINE_UR, 1.0, 0.0, -0.5
            )
        with self.assertRaises(ValueError):
            uncertain_reference_study(
                LINE_X, slope=0.0, intercept=0.0, u_z=0.3, u_ref=0.1
            )
        with self.assertRaises(ValueError):
            uncertain_reference_study(
                LINE_X[:2], slope=1.0, intercept=0.0, u_z=0.3, u_ref=0.1
            )


def invert(matrix: list[list[float]]) -> list[list[float]]:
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


LAB_X = [10.2, 9.1, 11.4, 10.0, 12.3, 8.7, 10.9]
LAB_U = [0.3, 0.5, 0.4, 0.6, 0.45, 0.35, 0.5]


class SharedReferenceConsensusTests(unittest.TestCase):
    """The consensus of laboratories with one shared reference value."""

    def test_zero_shared_uncertainty_is_the_existing_fit(self) -> None:
        """At s = 0 the fit is the existing consensus_with_reference_uncertainty."""
        for method in ("DL", "PM", "REML", "FE"):
            for r in (0.0, 0.3):
                res = consensus_with_shared_reference(LAB_X, LAB_U, r, method=method)
                ref = consensus_with_reference_uncertainty(
                    LAB_X,
                    LAB_U,
                    r,
                    method=method,  # type: ignore[arg-type]
                )
                self.assertEqual(res.fit, ref)
                self.assertEqual(res.u_mu, ref.u_mu)
                self.assertEqual(res.mu, ref.mu)
        plain = consensus_with_shared_reference(LAB_X, LAB_U, method="REML")
        self.assertEqual(plain.fit, consensus_value(LAB_X, LAB_U, method="REML"))

    def test_dense_gls_with_the_rank_one_term(self) -> None:
        """GLS mean and variance with a dense Sigma equal the rank-one formula."""
        s = 0.8
        for method in ("DL", "REML"):
            res = consensus_with_shared_reference(
                LAB_X, LAB_U, shared_uncertainty=s, method=method
            )
            n = len(LAB_X)
            tau2 = res.tau2
            sigma = [
                [(LAB_U[i] ** 2 + tau2 if i == j else 0.0) + s * s for j in range(n)]
                for i in range(n)
            ]
            inv = invert(sigma)
            ones = [1.0] * n
            col = [math.fsum(inv[i][j] for j in range(n)) for i in range(n)]
            denom = math.fsum(col)
            mu = math.fsum(c * x for c, x in zip(col, LAB_X, strict=True)) / denom
            self.assertAlmostEqual(res.mu, mu, delta=1e-12 * abs(mu))
            self.assertAlmostEqual(res.u_mu**2, 1.0 / denom, delta=1e-12 / denom)
            self.assertEqual(len(ones), n)
            self.assertAlmostEqual(res.u_mu**2, res.fit.u_mu**2 + s * s, delta=1e-14)

    def test_estimates_do_not_depend_on_the_shared_term(self) -> None:
        """The consensus value and tau^2 are the same with and without s."""
        a = consensus_with_shared_reference(LAB_X, LAB_U, 0.2, method="REML")
        b = consensus_with_shared_reference(
            LAB_X, LAB_U, 0.2, shared_uncertainty=1.3, method="REML"
        )
        self.assertEqual(a.mu, b.mu)
        self.assertEqual(a.tau2, b.tau2)
        self.assertGreater(b.u_mu, a.u_mu)
        lo, hi = b.interval(0.95)
        self.assertAlmostEqual(hi - lo, 2.0 * 1.959963984540054 * b.u_mu, delta=1e-12)

    def test_study_bias_and_coverage(self) -> None:
        """Seeded study: coverage near nominal with s, far below when s is ignored."""
        study = shared_reference_study(
            [0.4] * 20,
            mu=0.5,
            tau=0.3,
            shared_uncertainty=1.5,
            replications=1500,
            seed=3,
        )
        self.assertLess(abs(study.bias_mu), 4.0 * study.bias_mu_mcse)
        self.assertLess(abs(study.bias_tau2), 4.0 * study.bias_tau2_mcse)
        self.assertLess(abs(study.coverage - 0.95), 3.5 * study.coverage_mcse + 0.01)
        self.assertLess(study.coverage_ignoring, 0.3)
        none = shared_reference_study(
            [0.4] * 20,
            mu=0.5,
            tau=0.3,
            shared_uncertainty=0.0,
            replications=1500,
            seed=3,
        )
        self.assertEqual(none.coverage, none.coverage_ignoring)
        # the same laboratory effects: tau^2 estimates do not depend on s
        self.assertAlmostEqual(none.bias_tau2, study.bias_tau2, delta=1e-9)

    def test_validation(self) -> None:
        """Invalid inputs and the maximum-likelihood estimator are refused."""
        with self.assertRaises(ValueError):
            consensus_with_shared_reference(LAB_X, LAB_U, method="ML")
        with self.assertRaises(ValueError):
            consensus_with_shared_reference(LAB_X, LAB_U, shared_uncertainty=-0.1)
        with self.assertRaises(ValueError):
            consensus_with_shared_reference(LAB_X, LAB_U[:3])
        with self.assertRaises(ValueError):
            shared_reference_study([0.4, 0.4], mu=0.0, tau=0.1, shared_uncertainty=0.1)
        with self.assertRaises(ValueError):
            shared_reference_study([0.4] * 5, mu=0.0, tau=-0.1, shared_uncertainty=0.1)


if __name__ == "__main__":
    unittest.main()
