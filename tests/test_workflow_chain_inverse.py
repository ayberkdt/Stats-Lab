"""Tests for the measurement-chain adapter to ``InverseStudy``.

The oracle is the closed-form linear-Gaussian posterior recomputed in the
test: for ``y = A theta + c + e`` with ``e ~ N(0, Gamma)`` and prior
``theta ~ N(m0, diag(t^2))`` the posterior precision is
``diag(1 / t^2) + A' Gamma^-1 A`` and the mean solves
``Lambda m = A' Gamma^-1 (y - c) + diag(1 / t^2) m0``. No roadmap fixture
carries these numbers (work package 04 asks for the adapter without values);
FX-02-SHARED-REF supplies the two-channel covariance ``[[5, 4], [4, 5]]``
used for the cross-channel case (scaled by 0.01 to keep the data informative).
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.inverse import LinearInverseProblem
from uncertis.measurement import (
    AffineResponse,
    ClipStage,
    CrossChannelNoiseStage,
    HeteroscedasticNoiseStage,
    HysteresisStage,
    MeasurementChain,
    NoiseStage,
    OutlierMixtureNoiseStage,
    Quantizer,
    QuantizeStage,
    ResponseStage,
    TemperatureResponseStage,
    WhiteNoise,
)
from uncertis.numerics.linalg import DenseOperator, DiagonalCovariance
from uncertis.workflow import (
    ChainForwardModel,
    InverseStudy,
    chain_inverse_problem,
    chain_noise_covariance,
)

STEP = 1e-3
SIGMA = 0.5
Q = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
PRIOR_MEAN = (1.8, 0.2)
PRIOR_SD = (0.5, 0.3)
TRUTH = (2.0, 0.5)


def affine_builder(theta: Sequence[float]) -> MeasurementChain:
    """Return the chain ``z = g q + b + N(0, SIGMA^2)``."""
    return MeasurementChain(
        [
            ResponseStage(AffineResponse(theta[0], theta[1])),
            NoiseStage(WhiteNoise(SIGMA)),
        ]
    )


def posterior_2x2(
    rows: list[tuple[float, float]],
    y: list[float],
    gamma_inv: list[list[float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the posterior mean and marginal variances of ``(g, b)``.

    ``rows`` are the rows of ``A``, ``gamma_inv`` is ``Gamma^-1`` (full).
    """
    m = len(rows)
    lam = [[0.0, 0.0], [0.0, 0.0]]
    rhs = [0.0, 0.0]
    for i in range(2):
        lam[i][i] += 1.0 / PRIOR_SD[i] ** 2
        rhs[i] += PRIOR_MEAN[i] / PRIOR_SD[i] ** 2
    for k in range(m):
        for l in range(m):  # noqa: E741
            w = gamma_inv[k][l]
            for i in range(2):
                rhs[i] += rows[k][i] * w * y[l]
                for j in range(2):
                    lam[i][j] += rows[k][i] * w * rows[l][j]
    det = lam[0][0] * lam[1][1] - lam[0][1] * lam[1][0]
    cov = [[lam[1][1] / det, -lam[0][1] / det], [-lam[1][0] / det, lam[0][0] / det]]
    mean = (
        cov[0][0] * rhs[0] + cov[0][1] * rhs[1],
        cov[1][0] * rhs[0] + cov[1][1] * rhs[1],
    )
    return mean, (cov[0][0], cov[1][1])


def identity_inverse(m: int, var: float) -> list[list[float]]:
    """Return ``Gamma^-1`` for ``Gamma = var I``."""
    return [[(1.0 / var if i == j else 0.0) for j in range(m)] for i in range(m)]


def marginal_variances(study: InverseStudy) -> tuple[float, float]:
    """Return the Laplace marginal variances from the covariance action."""
    laplace = study.latest("laplace").result
    out = []
    for i in range(2):
        e = [0.0, 0.0]
        e[i] = 1.0
        out.append(laplace.covariance_action(e)[i])
    return out[0], out[1]


class TestLinearGaussianCalibration(unittest.TestCase):
    """Affine calibration of ``(g, b)`` against the closed-form posterior."""

    def setUp(self) -> None:
        """Simulate data from the chain itself and build the problem."""
        truth_chain = affine_builder(TRUTH)
        self.data = list(truth_chain.simulate(Q, 1.0, random.Random(17)).output)
        self.problem = chain_inverse_problem(
            affine_builder,
            Q,
            self.data,
            prior_mean=PRIOR_MEAN,
            prior_sd=PRIOR_SD,
            step=STEP,
        )
        self.rows = [(q, 1.0) for q in Q]
        self.mean, self.var = posterior_2x2(
            self.rows, self.data, identity_inverse(len(Q), SIGMA**2)
        )

    def test_map_equals_closed_form_posterior_mean(self) -> None:
        """MAP of the adapter equals the linear-Gaussian posterior mean."""
        study = self.problem.study(seed=1)
        study.map()
        m = study.latest("map").result
        self.assertTrue(m.converged)
        for got, want in zip(m.physical, self.mean, strict=True):
            self.assertLessEqual(abs(got - want), 1e-6 * abs(want))

    def test_laplace_variances_equal_closed_form(self) -> None:
        """The Laplace covariance is exact for a linear forward map."""
        study = self.problem.study(seed=1)
        study.map()
        study.laplace(threshold=1e-10)
        var = marginal_variances(study)
        for got, want in zip(var, self.var, strict=True):
            self.assertLessEqual(abs(got - want), 1e-6 * want)

    def test_agrees_with_the_linear_problem_route(self) -> None:
        """The same problem posed as ``LinearInverseProblem`` gives the same MAP."""
        linear = LinearInverseProblem.create(
            self.rows,
            self.data,
            noise=DiagonalCovariance([SIGMA**2] * len(Q)),
            reference=PRIOR_MEAN,
        )
        ref = InverseStudy(
            linear,
            seed=1,
            prior_factor=DenseOperator(((PRIOR_SD[0], 0.0), (0.0, PRIOR_SD[1]))),
            prior_mean=PRIOR_MEAN,
        )
        ref.map()
        adapted = self.problem.study(seed=1)
        adapted.map()
        a = ref.latest("map").result.physical
        b = adapted.latest("map").result.physical
        for x, y in zip(a, b, strict=True):
            self.assertLessEqual(abs(x - y), 1e-6 * abs(x))

    def test_jacobian_is_exact_and_adjoint_pairs(self) -> None:
        """For a linear response the finite difference equals ``A``; dot test."""
        fwd = self.problem.forward
        self.assertIsInstance(fwd, ChainForwardModel)
        x = (1.7, 0.1)
        for v in ((1.0, 0.0), (0.0, 1.0), (0.3, -0.7)):
            jv = fwd.jvp(x, v)
            for k, q in enumerate(Q):
                want = q * v[0] + v[1]
                self.assertLessEqual(abs(jv[k] - want), 1e-9)
        w = [0.3 * (k - 2) for k in range(len(Q))]
        v = (0.4, -0.9)
        lhs = math.fsum(a * b for a, b in zip(fwd.jvp(x, v), w, strict=True))
        rhs = math.fsum(a * b for a, b in zip(v, fwd.vjp(x, w), strict=True))
        self.assertLessEqual(abs(lhs - rhs), 1e-12)

    def test_likelihood_is_the_chain_density(self) -> None:
        """Normalized log-likelihood = unnormalized misfit + constant."""
        theta = (1.9, 0.3)
        z = [(t - m) / s for t, m, s in zip(theta, PRIOR_MEAN, PRIOR_SD, strict=True)]
        prob = self.problem.problem
        want = prob.log_likelihood(z) + prob.log_likelihood_constant
        got = self.problem.log_likelihood(theta)
        self.assertLessEqual(abs(got - want), 1e-12 * abs(want))
        direct = math.fsum(
            -0.5 * math.log(2 * math.pi * SIGMA**2)
            - (y - (theta[0] * q + theta[1])) ** 2 / (2 * SIGMA**2)
            for y, q in zip(self.data, Q, strict=True)
        )
        self.assertLessEqual(abs(got - direct), 1e-12 * abs(direct))

    def test_report_is_reproducible(self) -> None:
        """Two studies with the same seed give the same report text."""
        reports = []
        for _ in range(2):
            study = self.problem.study(seed=5)
            study.map()
            reports.append(study.report())
        self.assertEqual(reports[0], reports[1])


class TestCrossChannelCalibration(unittest.TestCase):
    """Correlated two-channel noise: GLS closed form, white assumption differs."""

    cov = ((0.05, 0.04), (0.04, 0.05))

    def build(self, theta: Sequence[float]) -> MeasurementChain:
        """Return the chain with the declared channel covariance."""
        return MeasurementChain(
            [
                ResponseStage(AffineResponse(theta[0], theta[1])),
                CrossChannelNoiseStage(self.cov),
            ]
        )

    def test_gls_posterior_mean(self) -> None:
        """MAP equals the posterior mean with the block-diagonal covariance."""
        q = [-2.0, -2.0, 0.0, 0.0, 2.0, 2.0, 3.0, 3.0]
        data = list(self.build(TRUTH).simulate(q, 1.0, random.Random(9)).output)
        problem = chain_inverse_problem(
            self.build, q, data, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD, step=STEP
        )
        det = 0.05 * 0.05 - 0.04 * 0.04
        block = [[0.05 / det, -0.04 / det], [-0.04 / det, 0.05 / det]]
        m = len(q)
        ginv = [[0.0] * m for _ in range(m)]
        for s in range(m // 2):
            for i in range(2):
                for j in range(2):
                    ginv[2 * s + i][2 * s + j] = block[i][j]
        mean, _ = posterior_2x2([(v, 1.0) for v in q], data, ginv)
        study = problem.study(seed=2)
        study.map()
        got = study.latest("map").result.physical
        for g, w in zip(got, mean, strict=True):
            self.assertLessEqual(abs(g - w), 1e-6 * abs(w))
        white_mean, _ = posterior_2x2(
            [(v, 1.0) for v in q], data, identity_inverse(m, 0.05)
        )
        self.assertGreater(abs(white_mean[1] - mean[1]), 1e-4)

    def test_covariance_factor_dimension(self) -> None:
        """The block covariance has the record dimension; bad lengths refuse."""
        chain = self.build(TRUTH)
        self.assertEqual(chain_noise_covariance(chain, 6).dimension, 6)
        with self.assertRaises(ValueError):
            chain_noise_covariance(chain, 5)


class TestTemperatureCalibration(unittest.TestCase):
    """Temperature-dependent response with known temperature inputs."""

    temps = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 40.0]
    q = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 1.0, -1.0]
    g1, b1, tref, sigma = 0.02, -0.05, 20.0, 0.05

    def build(self, theta: Sequence[float]) -> MeasurementChain:
        """Return the chain with the known temperature coefficients."""
        return MeasurementChain(
            [
                TemperatureResponseStage(
                    theta[0], theta[1], self.g1, self.b1, self.tref, self.temps
                ),
                NoiseStage(WhiteNoise(self.sigma)),
            ]
        )

    def naive(self, theta: Sequence[float]) -> MeasurementChain:
        """Return the chain that ignores the temperature."""
        return MeasurementChain(
            [
                ResponseStage(AffineResponse(theta[0], theta[1])),
                NoiseStage(WhiteNoise(self.sigma)),
            ]
        )

    def test_matches_shifted_linear_posterior_and_beats_naive(self) -> None:
        """Closed form with the temperature shift; the naive fit is biased."""
        data = list(self.build(TRUTH).simulate(self.q, 1.0, random.Random(3)).output)
        kwargs = {"prior_mean": PRIOR_MEAN, "prior_sd": PRIOR_SD, "step": STEP}
        good = chain_inverse_problem(self.build, self.q, data, **kwargs)
        bad = chain_inverse_problem(self.naive, self.q, data, **kwargs)
        shift = [
            (t - self.tref) * (self.g1 * q + self.b1)
            for t, q in zip(self.temps, self.q, strict=True)
        ]
        shifted = [y - c for y, c in zip(data, shift, strict=True)]
        m = len(self.q)
        mean, _ = posterior_2x2(
            [(q, 1.0) for q in self.q], shifted, identity_inverse(m, self.sigma**2)
        )
        estimates = []
        for problem in (good, bad):
            study = problem.study(seed=4)
            study.map()
            estimates.append(study.latest("map").result.physical)
        for g, w in zip(estimates[0], mean, strict=True):
            self.assertLessEqual(abs(g - w), 1e-6 * abs(w))
        err_good = math.dist(estimates[0], TRUTH)
        err_naive = math.dist(estimates[1], TRUTH)
        self.assertLess(err_good, 0.1)
        self.assertGreater(err_naive, 3.0 * err_good)


class TestRefusals(unittest.TestCase):
    """Chains without a fixed Gaussian smooth model are refused."""

    def make(self, *stages: object) -> MeasurementChain:
        """Return a chain of the given stages."""
        return MeasurementChain(list(stages))  # type: ignore[arg-type]

    def test_unsupported_noise(self) -> None:
        """Heteroscedastic, mixture and missing noise cannot be adapted."""
        resp = ResponseStage(AffineResponse(1.0, 0.0))
        for noise in (
            HeteroscedasticNoiseStage(0.1, 0.1),
            OutlierMixtureNoiseStage(0.5, 0.1, 4.0),
        ):
            with self.assertRaises(ValueError):
                chain_noise_covariance(self.make(resp, noise), 3)
        with self.assertRaises(ValueError):
            chain_noise_covariance(self.make(resp), 3)

    def test_unsmooth_chains(self) -> None:
        """Clipping, quantization and hysteresis make the forward map non-smooth."""
        noise = NoiseStage(WhiteNoise(0.5))
        resp = ResponseStage(AffineResponse(1.0, 0.0))
        cases = [
            [resp, ClipStage(-1.0, 1.0), noise],
            [resp, noise, QuantizeStage(Quantizer(1.0))],
            [HysteresisStage(1.0, 0.0), resp, noise],
        ]
        for stages in cases:
            with self.assertRaises(ValueError):
                ChainForwardModel(lambda th, s=stages: MeasurementChain(s), 2, Q)

    def test_input_validation(self) -> None:
        """Length mismatches and a bad prior are refused."""
        with self.assertRaises(ValueError):
            chain_inverse_problem(
                affine_builder, Q, [0.0] * 3, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
            )
        with self.assertRaises(ValueError):
            chain_inverse_problem(
                affine_builder,
                Q,
                [0.0] * len(Q),
                prior_mean=PRIOR_MEAN,
                prior_sd=(0.5,),
            )
        with self.assertRaises(ValueError):
            chain_inverse_problem(
                affine_builder,
                Q,
                [0.0] * len(Q),
                prior_mean=PRIOR_MEAN,
                prior_sd=(0.5, -1.0),
            )


if __name__ == "__main__":
    unittest.main()
