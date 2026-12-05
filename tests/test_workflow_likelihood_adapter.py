"""Tests for the likelihood adapter shared by inverse studies and design.

No roadmap fixture carries numbers for the adapter (work packages 01, 04 and
11 ask for agreement, not values), so the oracles are closed forms recomputed
in the tests: the linear-Gaussian posterior precision
``diag(1/t^2) + A' Gamma^-1 A`` and the expected information gain
``1/2 log det(I + Sigma0 A' Gamma^-1 A)``; the normalized Gaussian
log-likelihood with its log-determinant term; and, for white noise with a
standard deviation among the parameters, the ordinary-least-squares MAP
under a flat prior with observed information ``2 m / s^2`` for ``s`` (and
``2 m`` for ``log s``). FX-02-SHARED-REF supplies the two-channel covariance
``[[5, 4], [4, 5]]`` (scaled by 0.01 here). Monte Carlo appears only as the
seeded coverage study, whose expected value is the nominal level and whose
tolerance is a multiple of its own standard error.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    AffineResponse,
    ClipStage,
    CrossChannelNoiseStage,
    HeteroscedasticNoiseStage,
    HysteresisStage,
    MeasurementChain,
    NoiseStage,
    OutlierMixtureNoiseStage,
    ResponseStage,
    WhiteNoise,
    as_extended,
)
from uncertis.measurement.design import MeasurementAwareDesignProblem
from uncertis.workflow import (
    CoverageStudy,
    LikelihoodAdapter,
    NoiseInferenceProblem,
    coverage_study,
)

STEP = 1e-3
SIGMA = 0.5
Q = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
PRIOR_MEAN = (1.8, 0.2)
PRIOR_SD = (0.5, 0.3)
TRUTH = (2.0, 0.5)
POINT = (1.7, 0.1)
COV = ((0.05, 0.04), (0.04, 0.05))


def affine_builder(theta: Sequence[float]) -> MeasurementChain:
    """Return the chain ``z = g q + b + N(0, SIGMA^2)``."""
    return MeasurementChain(
        [
            ResponseStage(AffineResponse(theta[0], theta[1])),
            NoiseStage(WhiteNoise(SIGMA)),
        ]
    )


def cross_builder(theta: Sequence[float]) -> MeasurementChain:
    """Return the two-channel chain with the declared covariance."""
    return MeasurementChain(
        [
            ResponseStage(AffineResponse(theta[0], theta[1])),
            CrossChannelNoiseStage(COV),
        ]
    )


def logdet_2x2(a: float, b: float, d: float) -> float:
    """Return ``log det [[a, b], [b, d]]`` by the closed form."""
    return math.log(a * d - b * b)


def eig_closed_form(rows: list[tuple[float, float]], gamma_inv: list[list[float]]):
    """Return ``1/2 log det(I + Sigma0 A' Gamma^-1 A)`` for ``n = 2``."""
    m = len(rows)
    info = [[0.0, 0.0], [0.0, 0.0]]
    for k in range(m):
        for ell in range(m):
            for i in range(2):
                for j in range(2):
                    info[i][j] += rows[k][i] * gamma_inv[k][ell] * rows[ell][j]
    # I + Sigma0 info, Sigma0 = diag(t^2): determinant of a 2x2 matrix.
    a = 1.0 + PRIOR_SD[0] ** 2 * info[0][0]
    b = PRIOR_SD[0] ** 2 * info[0][1]
    c = PRIOR_SD[1] ** 2 * info[1][0]
    d = 1.0 + PRIOR_SD[1] ** 2 * info[1][1]
    return 0.5 * math.log(a * d - b * c)


class TestSameJacobianAndCovariance(unittest.TestCase):
    """Both sides read one Jacobian and one covariance at a point."""

    def setUp(self) -> None:
        """Build the adapter and the inverse problem it hands over."""
        self.adapter = LikelihoodAdapter(
            affine_builder, Q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD, step=STEP
        )
        data = self.adapter.simulate(TRUTH, random.Random(17))
        self.inverse = self.adapter.inverse_problem(data)
        self.design = self.adapter.design_problem(POINT)

    def test_design_basis_is_the_inverse_jacobian(self) -> None:
        """Basis rows equal the forward model's Jacobian and ``(q, 1)``."""
        fwd = self.inverse.forward
        rows = fwd.jacobian(POINT)
        for k, q in enumerate(Q):
            row = self.design.basis((float(k),))
            for a, b, c in zip(row, rows[k], (q, 1.0), strict=True):
                self.assertEqual(a, b)
                self.assertLessEqual(abs(a - c), 1e-9)
        # the same matrix that the Jacobian-vector product applies
        for v in ((1.0, 0.0), (0.3, -0.7)):
            jv = fwd.jvp(POINT, v)
            for k in range(len(Q)):
                want = sum(a * b for a, b in zip(rows[k], v, strict=True))
                self.assertLessEqual(abs(jv[k] - want), 1e-12)

    def test_design_variance_is_the_inverse_noise_covariance(self) -> None:
        """The noise factor of the study and the design variance coincide."""
        noise = self.inverse.noise
        m = len(Q)
        for j in range(m):
            unit = [0.0] * m
            unit[j] = 1.0
            column = noise.unwhiten(noise.unwhiten_transpose(unit))  # type: ignore[attr-defined]
            for i in range(m):
                want = self.adapter.noise_matrix[i][j]
                self.assertLessEqual(abs(column[i] - want), 1e-14)
            self.assertLessEqual(
                abs(self.design.variance_at((float(j),)) - SIGMA**2), 1e-15
            )
        self.assertLessEqual(
            abs(noise.log_det() - m * math.log(SIGMA**2)),  # type: ignore[attr-defined]
            1e-12,
        )

    def test_design_problem_type_and_cross_channel_refusal(self) -> None:
        """A design problem is typed; correlated noise has no diagonal form."""
        self.assertIsInstance(self.design, MeasurementAwareDesignProblem)
        cross = LikelihoodAdapter(
            cross_builder,
            [-2.0, -2.0, 0.0, 0.0, 2.0, 2.0],
            prior_mean=PRIOR_MEAN,
            prior_sd=PRIOR_SD,
            step=STEP,
        )
        self.assertIsNone(cross.noise_variances())
        with self.assertRaises(ValueError):
            cross.design_problem()


class TestDesignGainEqualsLaplaceInformation(unittest.TestCase):
    """EIG of the design equals the information of the Laplace posterior."""

    def laplace_gain(self, adapter: LikelihoodAdapter, seed: int) -> float:
        """Return the Laplace information on simulated data."""
        data = adapter.simulate(TRUTH, random.Random(seed))
        study = adapter.inverse_problem(data).study(seed=seed)
        study.map()
        study.laplace(threshold=1e-10)
        return adapter.laplace_information_gain(study)

    def test_white_noise_gain_matches_closed_form_and_laplace(self) -> None:
        """Three routes give the same gain to ``1e-10`` (observed ~1e-14)."""
        adapter = LikelihoodAdapter(
            affine_builder, Q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD, step=STEP
        )
        rows = [(q, 1.0) for q in Q]
        gamma_inv = [
            [(1.0 / SIGMA**2 if i == j else 0.0) for j in range(len(Q))]
            for i in range(len(Q))
        ]
        want = eig_closed_form(rows, gamma_inv)
        via_design = adapter.design_information_gain(POINT)
        via_dense = adapter.expected_information_gain(POINT)
        via_laplace = self.laplace_gain(adapter, 3)
        for got in (via_design, via_dense, via_laplace):
            self.assertLessEqual(abs(got - want), 1e-10 * want)
        # the Laplace covariance does not depend on the data (linear map)
        self.assertLessEqual(
            abs(self.laplace_gain(adapter, 11) - via_laplace), 1e-10 * want
        )

    def test_cross_channel_gain_matches_closed_form_and_laplace(self) -> None:
        """With the FX-02-SHARED-REF covariance the dense route agrees."""
        q = [-2.0, -2.0, 0.0, 0.0, 2.0, 2.0, 3.0, 3.0]
        adapter = LikelihoodAdapter(
            cross_builder, q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD, step=STEP
        )
        det = COV[0][0] * COV[1][1] - COV[0][1] ** 2
        block = [
            [COV[1][1] / det, -COV[0][1] / det],
            [-COV[1][0] / det, COV[0][0] / det],
        ]
        m = len(q)
        gamma_inv = [[0.0] * m for _ in range(m)]
        for s in range(m // 2):
            for i in range(2):
                for j in range(2):
                    gamma_inv[2 * s + i][2 * s + j] = block[i][j]
        want = eig_closed_form([(v, 1.0) for v in q], gamma_inv)
        got = adapter.expected_information_gain(POINT)
        self.assertLessEqual(abs(got - want), 1e-10 * want)
        data = adapter.simulate(TRUTH, random.Random(9))
        study = adapter.inverse_problem(data).study(seed=2)
        study.map()
        study.laplace(threshold=1e-10)
        lap = adapter.laplace_information_gain(study)
        self.assertLessEqual(abs(lap - want), 1e-10 * want)
        with self.assertRaises(ValueError):
            adapter.design_information_gain(POINT)

    def test_prior_covariance_and_laplace_covariance_shape(self) -> None:
        """The Laplace covariance is the inverse of the posterior precision."""
        adapter = LikelihoodAdapter(
            affine_builder, Q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD, step=STEP
        )
        data = adapter.simulate(TRUTH, random.Random(1))
        study = adapter.inverse_problem(data).study(seed=1)
        study.map()
        study.laplace(threshold=1e-10)
        cov = adapter.laplace_covariance(study)
        lam = [[0.0, 0.0], [0.0, 0.0]]
        for i in range(2):
            lam[i][i] += 1.0 / PRIOR_SD[i] ** 2
        for q in Q:
            row = (q, 1.0)
            for i in range(2):
                for j in range(2):
                    lam[i][j] += row[i] * row[j] / SIGMA**2
        det = lam[0][0] * lam[1][1] - lam[0][1] ** 2
        want = (
            (lam[1][1] / det, -lam[0][1] / det),
            (-lam[0][1] / det, lam[0][0] / det),
        )
        for i in range(2):
            for j in range(2):
                self.assertLessEqual(
                    abs(cov[i][j] - want[i][j]), 1e-10 * abs(want[i][i])
                )


class TestNoiseParametersAsInferenceVariables(unittest.TestCase):
    """The covariance depends on the parameters and the log-det term counts."""

    q = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -1.5, 0.5, 2.5, 1.5]

    @staticmethod
    def sigma_builder(theta: Sequence[float]) -> MeasurementChain:
        """Return the chain with the standard deviation ``theta[2]``."""
        return MeasurementChain(
            [
                ResponseStage(AffineResponse(theta[0], theta[1])),
                NoiseStage(WhiteNoise(theta[2])),
            ]
        )

    @staticmethod
    def log_sigma_builder(theta: Sequence[float]) -> MeasurementChain:
        """Return the chain with the standard deviation ``exp(theta[2])``."""
        return TestNoiseParametersAsInferenceVariables.sigma_builder(
            (theta[0], theta[1], math.exp(theta[2]))
        )

    def setUp(self) -> None:
        """Simulate data and compute the least-squares closed form."""
        self.data = list(
            self.sigma_builder((2.0, 0.5, 0.4))
            .simulate(self.q, 1.0, random.Random(3))
            .output
        )
        m = len(self.q)
        sx, sy = sum(self.q), sum(self.data)
        sxx = sum(x * x for x in self.q)
        sxy = sum(x * y for x, y in zip(self.q, self.data, strict=True))
        self.g = (m * sxy - sx * sy) / (m * sxx - sx * sx)
        self.b = (sy - self.g * sx) / m
        self.rss = sum(
            (y - self.g * x - self.b) ** 2
            for x, y in zip(self.q, self.data, strict=True)
        )
        self.s = math.sqrt(self.rss / m)
        self.sxx_c = sum((x - sx / m) ** 2 for x in self.q)

    def test_log_likelihood_closed_form_including_log_det(self) -> None:
        """``-m log s - RSS / (2 s^2) - (m/2) log 2 pi`` at any ``s``."""
        problem = NoiseInferenceProblem(
            self.sigma_builder,
            self.q,
            self.data,
            prior_mean=(1.0, 0.0, 0.5),
            prior_sd=(10.0, 10.0, 10.0),
            step=STEP,
        )
        m = len(self.q)
        for s in (0.2, 0.33, 0.9):
            rss = sum(
                (y - 1.9 * x - 0.4) ** 2 for x, y in zip(self.q, self.data, strict=True)
            )
            want = (
                -m * math.log(s) - rss / (2.0 * s * s) - 0.5 * m * math.log(2 * math.pi)
            )
            got = problem.log_likelihood((1.9, 0.4, s))
            self.assertLessEqual(abs(got - want), 1e-12 * abs(want))
        # without the log-determinant the maximum in s would sit at zero:
        # at the closed-form optimum the value is -m/2 (log(2 pi s^2) + 1)
        at_opt = problem.log_likelihood((self.g, self.b, self.s))
        want_opt = -0.5 * m * (math.log(2 * math.pi * self.s**2) + 1.0)
        self.assertLessEqual(abs(at_opt - want_opt), 1e-12 * abs(want_opt))

    def test_cross_channel_scale_log_determinant(self) -> None:
        """``Gamma = s^2 C`` gives ``log det Gamma = k (2 log s^2 + log det C)``."""

        def build(theta: Sequence[float]) -> MeasurementChain:
            """Return the two-channel chain with covariance ``s^2 C``."""
            s2 = theta[2] ** 2
            cov = tuple(tuple(s2 * v for v in row) for row in COV)
            return MeasurementChain(
                [
                    ResponseStage(AffineResponse(theta[0], theta[1])),
                    CrossChannelNoiseStage(cov),
                ]
            )

        q = [-2.0, -2.0, 0.0, 0.0, 2.0, 2.0]
        data = list(build((2.0, 0.5, 1.5)).simulate(q, 1.0, random.Random(8)).output)
        problem = NoiseInferenceProblem(
            build,
            q,
            data,
            prior_mean=(1.0, 0.0, 1.0),
            prior_sd=(10.0, 10.0, 10.0),
            step=STEP,
        )
        theta = (1.9, 0.4, 1.3)
        s2 = theta[2] ** 2
        det = COV[0][0] * COV[1][1] - COV[0][1] ** 2
        quad = 0.0
        for k in range(len(q) // 2):
            r = [
                data[2 * k + i] - (theta[0] * q[2 * k + i] + theta[1]) for i in range(2)
            ]
            inv = [[COV[1][1], -COV[0][1]], [-COV[0][1], COV[0][0]]]
            quad += sum(r[i] * inv[i][j] * r[j] for i in range(2) for j in range(2)) / (
                det * s2
            )
        blocks = len(q) // 2
        log_det = blocks * (
            2.0 * math.log(s2) + logdet_2x2(COV[0][0], COV[0][1], COV[1][1])
        )
        want = -0.5 * (quad + log_det + len(q) * math.log(2 * math.pi))
        got = problem.log_likelihood(theta)
        self.assertLessEqual(abs(got - want), 1e-12 * abs(want))

    def test_map_and_laplace_equal_least_squares_closed_form(self) -> None:
        """Flat prior: MAP is OLS with ``s^2 = RSS/m``; information ``2m/s^2``."""
        m = len(self.q)
        for builder, start, param in (
            (self.sigma_builder, (1.0, 0.0, 0.5), self.s),
            (self.log_sigma_builder, (1.0, 0.0, math.log(0.5)), math.log(self.s)),
        ):
            problem = NoiseInferenceProblem(
                builder,
                self.q,
                self.data,
                prior_mean=start,
                prior_sd=(1e6, 1e6, 1e6),
                step=STEP,
            )
            est = problem.map()
            self.assertTrue(est.converged)
            tol = 1e-6
            self.assertLessEqual(abs(est.theta[0] - self.g), tol * abs(self.g))
            self.assertLessEqual(abs(est.theta[1] - self.b), tol * abs(self.b))
            self.assertLessEqual(abs(est.theta[2] - param), tol * abs(param))
            sd = est.standard_deviations()
            want_sd = (
                self.s / math.sqrt(self.sxx_c),
                self.s * math.sqrt(sum(x * x for x in self.q) / (m * self.sxx_c)),
                self.s / math.sqrt(2.0 * m)
                if builder is self.sigma_builder
                else 1.0 / math.sqrt(2.0 * m),
            )
            for got, want in zip(sd, want_sd, strict=True):
                self.assertLessEqual(abs(got - want), 1e-5 * want)
            lo, hi = est.intervals(0.95)[2]
            self.assertLess(lo, est.theta[2])
            self.assertGreater(hi, est.theta[2])

    def test_bad_arguments_raise(self) -> None:
        """Lengths, levels and priors are validated."""
        with self.assertRaises(ValueError):
            NoiseInferenceProblem(
                self.sigma_builder,
                self.q,
                self.data[:-1],
                prior_mean=(1.0, 0.0, 0.5),
                prior_sd=(1.0, 1.0, 1.0),
            )
        problem = NoiseInferenceProblem(
            self.sigma_builder,
            self.q,
            self.data,
            prior_mean=(1.0, 0.0, 0.5),
            prior_sd=(1.0, 1.0, 1.0),
        )
        with self.assertRaises(ValueError):
            problem.map((1.0, 0.0))
        with self.assertRaises(ValueError):
            problem.map((1.0, 0.0, -1.0))
        with self.assertRaises(ValueError):
            problem.map().intervals(1.0)

    def test_fixed_noise_adapter_refuses_a_noise_parameter(self) -> None:
        """A parameter that moves the covariance belongs to the other class."""
        with self.assertRaises(ValueError) as ctx:
            LikelihoodAdapter(
                self.sigma_builder,
                self.q,
                prior_mean=(1.0, 0.0, 0.5),
                prior_sd=(1.0, 1.0, 0.1),
            )
        self.assertIn("NoiseInferenceProblem", str(ctx.exception))


class TestCalibrationCoverage(unittest.TestCase):
    """Coverage of the Laplace intervals on repeated synthetic data."""

    def setUp(self) -> None:
        """Build the adapter of the affine calibration."""
        self.adapter = LikelihoodAdapter(
            affine_builder, Q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD, step=STEP
        )

    def test_prior_truth_coverage_is_nominal_within_mcse(self) -> None:
        """Seeded study: coverage within three nominal MCSE of the level."""
        study = coverage_study(self.adapter, replications=60, level=0.9, seed=5)
        self.assertIsInstance(study, CoverageStudy)
        self.assertEqual(study.truth, "prior")
        self.assertEqual(study.unconverged, 0)
        self.assertLessEqual(abs(study.nominal_mcse - math.sqrt(0.9 * 0.1 / 60)), 1e-15)
        for cov, mcse, z in zip(
            study.coverage, study.mcse, study.z_scores, strict=True
        ):
            self.assertLessEqual(abs(cov - 0.9), 3.0 * study.nominal_mcse)
            self.assertLessEqual(abs(z), 3.0)
            self.assertLessEqual(abs(mcse - math.sqrt(cov * (1 - cov) / 60)), 1e-15)

    def test_interval_width_equals_closed_form(self) -> None:
        """The width does not depend on the data for a linear response."""
        study = coverage_study(self.adapter, replications=5, level=0.9, seed=1)
        lam = [[0.0, 0.0], [0.0, 0.0]]
        for i in range(2):
            lam[i][i] += 1.0 / PRIOR_SD[i] ** 2
        for q in Q:
            row = (q, 1.0)
            for i in range(2):
                for j in range(2):
                    lam[i][j] += row[i] * row[j] / SIGMA**2
        det = lam[0][0] * lam[1][1] - lam[0][1] ** 2
        var = (lam[1][1] / det, lam[0][0] / det)
        z = 1.6448536269514722  # inverse normal CDF at 0.95
        for width, v in zip(study.mean_width, var, strict=True):
            want = 2.0 * z * math.sqrt(v)
            self.assertLessEqual(abs(width - want), 1e-8 * want)

    def test_reproducible_and_fixed_truth(self) -> None:
        """The same seed repeats; a fixed truth is recorded as such."""
        a = coverage_study(self.adapter, replications=8, level=0.8, seed=2)
        b = coverage_study(self.adapter, replications=8, level=0.8, seed=2)
        self.assertEqual(a, b)
        fixed = coverage_study(
            self.adapter, replications=8, level=0.8, seed=2, truth=TRUTH
        )
        self.assertEqual(fixed.truth, "fixed")
        with self.assertRaises(ValueError):
            coverage_study(self.adapter, replications=1)
        with self.assertRaises(ValueError):
            coverage_study(self.adapter, replications=4, level=1.0)
        with self.assertRaises(ValueError):
            coverage_study(self.adapter, replications=4, truth=(1.0,))


class TestRefusals(unittest.TestCase):
    """Hysteresis and heteroscedastic stages stay refused."""

    def test_hysteresis_is_refused_with_its_likelihood_status(self) -> None:
        """A noise-then-hysteresis chain has no exact likelihood; refused."""

        def build(theta: Sequence[float]) -> MeasurementChain:
            """Return noise followed by a hysteresis."""
            return MeasurementChain(
                [
                    ResponseStage(AffineResponse(theta[0], theta[1])),
                    NoiseStage(WhiteNoise(SIGMA)),
                    HysteresisStage(0.2, 0.0),
                ]
            )

        status = as_extended(build(PRIOR_MEAN)).likelihood_status()
        self.assertFalse(status.available)
        with self.assertRaises(ValueError) as ctx:
            LikelihoodAdapter(build, Q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD)
        self.assertIn("hysteresis", str(ctx.exception))
        with self.assertRaises(ValueError):
            NoiseInferenceProblem(build, Q, Q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD)

    def test_heteroscedastic_noise_is_refused_though_exact(self) -> None:
        """The likelihood is exact, but the covariance is not a fixed one."""

        def build(theta: Sequence[float]) -> MeasurementChain:
            """Return a response with heteroscedastic noise last."""
            return MeasurementChain(
                [
                    ResponseStage(AffineResponse(theta[0], theta[1])),
                    HeteroscedasticNoiseStage(0.1, 0.1),
                ]
            )

        self.assertTrue(as_extended(build(PRIOR_MEAN)).likelihood_status().available)
        with self.assertRaises(ValueError) as ctx:
            LikelihoodAdapter(build, Q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD)
        self.assertIn("heteroscedastic", str(ctx.exception))
        with self.assertRaises(ValueError):
            NoiseInferenceProblem(build, Q, Q, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD)

    def test_other_unsupported_chains_are_refused(self) -> None:
        """Clipping and an outlier mixture are refused as before."""
        resp = ResponseStage(AffineResponse(1.0, 0.0))
        for stages in (
            [resp, ClipStage(-1.0, 1.0), NoiseStage(WhiteNoise(SIGMA))],
            [resp, OutlierMixtureNoiseStage(0.5, 0.1, 4.0)],
        ):
            with self.assertRaises(ValueError):
                LikelihoodAdapter(
                    lambda _t, s=stages: MeasurementChain(list(s)),
                    Q,
                    prior_mean=PRIOR_MEAN,
                    prior_sd=PRIOR_SD,
                )

    def test_invalid_prior_raises(self) -> None:
        """A non-positive prior standard deviation is refused."""
        with self.assertRaises(ValueError):
            LikelihoodAdapter(
                affine_builder, Q, prior_mean=PRIOR_MEAN, prior_sd=(0.5, 0.0)
            )
        with self.assertRaises(ValueError):
            LikelihoodAdapter(affine_builder, Q, prior_mean=PRIOR_MEAN, prior_sd=(0.5,))


if __name__ == "__main__":
    unittest.main()
