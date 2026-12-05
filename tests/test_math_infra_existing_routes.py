"""Acceptance tests of existing routes that an earlier audit marked verified.

Wave M4, package m40 (ADR-0448). The rows MR-08-06, MR-08-09, MR-10-01,
MR-10-07, MR-11-05, MR-12-06 and MR-13-02 of the requirement ledger point to
code that already exists and has its own tests. Each class below checks one
row against the contract of the specification with a reference computed by an
independent route: exact ``Fraction`` arithmetic, a closed form, a hand
table, or a recomputation of a digest with ``hashlib``. Every value
assertion has an independent reference; the expected values are not read from
the module under test. Two checks restate a documented formula or a
bookkeeping count of the module and are marked as pins in their docstrings,
and one test checks a helper of this file (marked as such).

References:
    [REF-UNCERTIS-REPORTING]. The formulas are named in the docstrings of the
    tests; classical results are cited in ADR-0448.

"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

import math_infra_oracles as oracles
from test_campaign_manifest_ingest import (
    csv_rows,
    csv_text,
    make_manifest,
    planned_campaign,
)
from test_experimental_design import (
    LINE_DESIGN,
    LINE_JACOBIAN,
    LINE_PRIOR_COVARIANCE,
    line_problem,
)
from test_workflow_campaign import drive, fresh

from uncertis.core import (
    CheckpointError,
    derive_seed,
    run_blocks,
)
from uncertis.core.parallel_executor import BlockRunCancelled
from uncertis.engineering.reliability import (
    scenario_confidence,
    scenario_posterior_violation_bound,
    scenario_sample_size,
    scenario_violation_bound,
)
from uncertis.inverse import (
    ExpansionData,
    ExpansionInferenceProblem,
    ModelSpec,
    WhitenedGaussianPriorTarget,
    laplace_fit,
)
from uncertis.inverse.assimilation import (
    four_dimensional_variational,
    incremental_four_dimensional_variational,
    weak_constraint_four_dimensional_variational,
)
from uncertis.inverse.nonlinear.gauss_newton import CallbackForward
from uncertis.inverse.sampling.laplace import NonlinearBayesProblem
from uncertis.inverse.sampling.laplace import (
    laplace_approximation as inverse_laplace_approximation,
)
from uncertis.measurement import (
    DatasetManifest,
    ManifestVerificationError,
    RawFile,
    derived_cache_key,
)
from uncertis.measurement.design import (
    empirical_bernstein_confidence_sequence,
    hedged_capital_confidence_sequence,
    hoeffding_confidence_sequence,
    laplace_information_gain,
)
from uncertis.numerics import performance_profile
from uncertis.numerics.linalg import DenseCovariance, DenseOperator, DiagonalCovariance
from uncertis.numerics.optimize import adam_minimize
from uncertis.stats.inference import laplace_approximation
from uncertis.workflow import (
    CampaignInputError,
    CampaignIntegrityError,
    ExperimentCampaign,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import harness, methods, problems  # noqa: E402

F = Fraction


def _mat(rows: Any) -> Any:
    """Return rows as a matrix of exact fractions."""
    return oracles.mat(rows)


def _frac_log(value: Fraction) -> float:
    """Return ``ln`` of a positive fraction without a float overflow."""
    return math.log(value.numerator) - math.log(value.denominator)


# ---------------------------------------------------------------------------
# MR-08-06: Laplace approximation, exact in the linear Gaussian case
# ---------------------------------------------------------------------------


class _LinearIntegrator:
    """Stand-in for the cosmology integrator: ``moduli(theta) = A theta``."""

    def __init__(self, design: tuple[tuple[float, ...], ...]) -> None:
        self._design = design

    def moduli(
        self, theta: tuple[float, ...], jacobian: bool
    ) -> tuple[tuple[float, ...], list[tuple[float, ...]]]:
        """Return ``(A theta, rows of A)``."""
        values = tuple(
            math.fsum(a * t for a, t in zip(row, theta, strict=True))
            for row in self._design
        )
        return values, [tuple(row) for row in self._design] if jacobian else []


def _linear_problem(
    design: tuple[tuple[float, ...], ...],
    noise: tuple[tuple[float, ...], ...],
    prior_mean: tuple[float, ...],
    prior_sd: tuple[float, ...],
    data: tuple[float, ...],
) -> ExpansionInferenceProblem:
    """Return a problem with a linear forward map and a Gaussian prior.

    ``laplace_fit`` accepts only an ``ExpansionInferenceProblem`` (it raises
    ``TypeError`` for anything else). The record is therefore built directly,
    and its private ``_integrator`` field is filled with a stub
    (``# type: ignore[arg-type]``) so that ``laplace_fit`` runs unchanged on a
    model whose posterior is known in closed form. Only the model-name
    dimension map of the benchmark (``"cpl"`` has two parameters, ``"wcdm"``
    one) is used by the tests, which makes them depend on that map.
    """
    n = len(prior_mean)
    m = len(design)
    spec = ModelSpec(
        "linear", "cpl", False, 0.3, 0.0, 70.0, 0.0, prior_mean, prior_sd, 1.0
    )
    sample = ExpansionData(
        "lcdm",
        tuple(0.1 * (i + 1) for i in range(m)),
        data,
        data,
        1.0,
        0.0,
        0.3,
        70.0,
        0,
        False,
        "SYNTHETIC",
    )
    integrator = _LinearIntegrator(design)

    def value(theta: tuple[float, ...]) -> tuple[float, ...]:
        return integrator.moduli(theta, False)[0]

    def jacobian(theta: tuple[float, ...]) -> list[tuple[float, ...]]:
        return integrator.moduli(theta, True)[1]

    forward = CallbackForward(n, m, value, jacobian=jacobian)
    covariance = DenseCovariance(noise)
    target = WhitenedGaussianPriorTarget(
        forward,
        data,
        noise=covariance,
        prior_mean=prior_mean,
        prior_factor=DiagonalCovariance([s * s for s in prior_sd]),
    )
    return ExpansionInferenceProblem(
        spec,
        sample,
        forward,
        covariance,
        target,
        math.nan,
        integrator,  # type: ignore[arg-type]
    )


def _linear_gaussian_exact(
    a_rows: Any, s_rows: Any, m0_rows: Any, sd_rows: Any, y_rows: Any
) -> dict[str, Any]:
    """Return the exact linear Gaussian posterior and evidence in ``Fraction``.

    Model ``y = A theta + e``, ``e ~ N(0, S)``, ``theta ~ N(m0, diag(sd)^2)``.
    """
    a = _mat(a_rows)
    s = _mat(s_rows)
    p = oracles.diag([F(v) ** 2 for v in sd_rows])
    s_inv = oracles.inverse(s)
    p_inv = oracles.inverse(p)
    at = oracles.transpose(a)
    precision = [
        [
            p_inv[i][j] + oracles.mat_mul(oracles.mat_mul(at, s_inv), a)[i][j]
            for j in range(2)
        ]
        for i in range(2)
    ]
    cov = oracles.inverse(precision)
    y = oracles.vec(y_rows)
    m0 = oracles.vec(m0_rows)
    rhs = [
        oracles.mat_vec(p_inv, m0)[i]
        + oracles.mat_vec(oracles.mat_mul(at, s_inv), y)[i]
        for i in range(2)
    ]
    mean = oracles.mat_vec(cov, rhs)
    # whitened Hessian H = S_sd A' S^-1 A S_sd + I
    sd = oracles.diag(sd_rows)
    h = oracles.mat_mul(
        sd, oracles.mat_mul(oracles.mat_mul(at, s_inv), oracles.mat_mul(a, sd))
    )
    h = [[h[i][j] + (1 if i == j else 0) for j in range(2)] for i in range(2)]
    # evidence: N(y; A m0, A P A' + S)
    marginal = [
        [oracles.mat_mul(a, oracles.mat_mul(p, at))[i][j] + s[i][j] for j in range(3)]
        for i in range(3)
    ]
    resid = [y[i] - oracles.mat_vec(a, m0)[i] for i in range(3)]
    quad = oracles.dot(resid, oracles.mat_vec(oracles.inverse(marginal), resid))
    log_evidence = (
        -0.5 * 3 * math.log(2.0 * math.pi)
        - 0.5 * _frac_log(oracles.determinant(marginal))
        - 0.5 * float(quad)
    )
    return {
        "cov": cov,
        "mean": mean,
        "h": h,
        "h_inv": oracles.inverse(h),
        "det_h": oracles.determinant(h),
        "log_evidence": log_evidence,
    }


class LaplaceLinearGaussianTests(unittest.TestCase):
    """MR-08-06: ``inverse.benchmark_inference.laplace_fit`` is exact when linear.

    Scope: the row names ``inference.laplace_fit``; the function audited is
    ``uncertis.inverse.benchmarks.inference_comparison.laplace_fit`` (the benchmark fit
    of the expansion-history problem, dense Gauss-Newton Hessian). The general routes
    ``inference.laplace_approximation`` and ``inverse.laplace_approximation`` are
    separate functions, audited in ``InverseLaplaceApproximationTests`` and
    ``InferenceLaplaceApproximationTests`` below.


    With ``y = A theta + e``, ``e ~ N(0, S)`` and ``theta ~ N(m0, P)`` the
    posterior is ``N(m, C)`` with ``C = (P^-1 + A' S^-1 A)^-1`` and
    ``m = C (P^-1 m0 + A' S^-1 y)``, and the evidence is
    ``N(y; A m0, A P A' + S)``. The Laplace fit must return these exactly up
    to rounding, because the log posterior is quadratic. The references are
    computed here in ``Fraction``.
    """

    A = ((1.0, 0.5), (0.0, 2.0), (1.0, -1.0))
    S = ((1.0, 0.5, 0.0), (0.5, 2.0, 0.25), (0.0, 0.25, 1.0))
    M0 = (0.5, -1.0)
    SD = (2.0, 3.0)
    Y = (1.0, -0.5, 2.0)

    @classmethod
    def exact(cls) -> dict[str, Any]:
        """Return the exact posterior and evidence in ``Fraction``."""
        return _linear_gaussian_exact(cls.A, cls.S, cls.M0, cls.SD, cls.Y)

    def test_posterior_mean_covariance_and_evidence_are_exact(self) -> None:
        """MAP, covariance, whitened Hessian and evidence equal the closed form."""
        problem = _linear_problem(self.A, self.S, self.M0, self.SD, self.Y)
        fit = laplace_fit(problem)
        ref = self.exact()
        self.assertTrue(fit.converged, fit.message)
        for i in range(2):
            self.assertAlmostEqual(fit.theta_map[i], float(ref["mean"][i]), places=9)
            for j in range(2):
                self.assertAlmostEqual(
                    fit.covariance[i][j], float(ref["cov"][i][j]), places=10
                )
        self.assertAlmostEqual(fit.log_det_hessian, _frac_log(ref["det_h"]), places=10)
        for i in range(2):
            self.assertAlmostEqual(
                fit.z_sd[i], math.sqrt(float(ref["h_inv"][i][i])), places=10
            )
            self.assertAlmostEqual(
                fit.sd[i], math.sqrt(float(ref["cov"][i][i])), places=10
            )
        self.assertAlmostEqual(fit.log_evidence, ref["log_evidence"], places=9)

    def test_map_maps_back_through_the_prior_scaling(self) -> None:
        """``theta = m0 + sd z`` and the covariance is ``sd sd' (H^-1)``."""
        fit = laplace_fit(_linear_problem(self.A, self.S, self.M0, self.SD, self.Y))
        for i in range(2):
            self.assertAlmostEqual(
                fit.theta_map[i], self.M0[i] + self.SD[i] * fit.z_map[i], places=12
            )
        ref = self.exact()
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    fit.covariance[i][j],
                    self.SD[i] * self.SD[j] * float(ref["h_inv"][i][j]),
                    places=10,
                )

    def test_wrong_noise_scaling_is_detected(self) -> None:
        """Negative control: scaling the noise changes the exact posterior.

        A fit that ignored the noise covariance would return the same answer
        for both noise levels; the exact references differ clearly.
        """
        loud = tuple(tuple(2.0 * v for v in row) for row in self.S)
        base = laplace_fit(_linear_problem(self.A, self.S, self.M0, self.SD, self.Y))
        other = laplace_fit(_linear_problem(self.A, loud, self.M0, self.SD, self.Y))
        self.assertGreater(abs(base.covariance[0][0] - other.covariance[0][0]), 1e-3)
        self.assertGreater(abs(base.log_evidence - other.log_evidence), 1e-2)

    def test_nonlinear_hessian_is_gauss_newton_and_map_is_stationary(self) -> None:
        """A nonlinear scalar case: stationarity and the Gauss-Newton Hessian.

        ``G(theta) = theta + 0.3 theta^2``, prior ``N(0, 1)``, one datum with
        unit noise. At the returned MAP the whitened gradient
        ``J (G - y) + z`` vanishes, and the reported ``log det H`` is
        ``log(J^2 + 1)`` with ``J = 1 + 0.6 theta``: the residual-curvature
        term ``(G - y) 0.6`` is omitted, as the docstring states.
        """
        a = 0.3
        y = 0.8
        spec = ModelSpec("nl", "wcdm", False, 0.3, 0.0, 70.0, 0.0, (0.0,), (1.0,), 1.0)
        sample = ExpansionData(
            "lcdm", (0.1,), (y,), (y,), 1.0, 0.0, 0.3, 70.0, 0, False, "SYNTHETIC"
        )

        class _Integrator:
            def moduli(self, theta: tuple[float, ...], jacobian: bool) -> Any:
                t = theta[0]
                return (t + a * t * t,), ([(1.0 + 2.0 * a * t,)] if jacobian else [])

        integrator = _Integrator()
        forward = CallbackForward(
            1,
            1,
            lambda th: integrator.moduli(th, False)[0],
            jacobian=lambda th: integrator.moduli(th, True)[1],
        )
        noise = DenseCovariance(((1.0,),))
        target = WhitenedGaussianPriorTarget(
            forward,
            (y,),
            noise=noise,
            prior_mean=(0.0,),
            prior_factor=DiagonalCovariance([1.0]),
        )
        problem = ExpansionInferenceProblem(
            spec,
            sample,
            forward,
            noise,
            target,
            math.nan,
            integrator,  # type: ignore[arg-type]
        )
        fit = laplace_fit(problem)
        self.assertTrue(fit.converged)
        z = F(fit.z_map[0])
        g = z + F(3, 10) * z * z
        jac = 1 + F(6, 10) * z
        gradient = jac * (g - F(y)) + z
        self.assertLess(abs(float(gradient)), 1e-8)
        self.assertAlmostEqual(
            fit.log_det_hessian, math.log(float(jac * jac + 1)), places=9
        )
        exact_hessian = jac * jac + 1 + (g - F(y)) * F(6, 10)
        self.assertGreater(abs(float(exact_hessian - (jac * jac + 1))), 1e-3)


class LaplaceInformationGainTests(unittest.TestCase):
    """MR-08-06: ``design.laplace_information_gain`` against exact ``Fraction`` values.

    For a linear model with a Gaussian prior the expected information gain is
    ``1/2 ln det(I + P A' S^-1 A)``. The line model ``a + b x`` with prior
    ``N(0, 1) x N(0, 4)`` and noise standard deviation 3/2 is evaluated here in
    ``Fraction``. The same quantity is half the log-determinant of the
    whitened Hessian of ``laplace_fit`` on the same linear problem, which ties
    the two Laplace routes of the row together.
    """

    SD = 1.5

    def test_gain_equals_the_exact_half_log_determinant(self) -> None:
        """Estimate, linearized value and ``laplace_fit`` agree with the exact gain."""
        jac = _mat(LINE_JACOBIAN)
        prior = _mat(LINE_PRIOR_COVARIANCE)
        gram = oracles.mat_mul(oracles.transpose(jac), jac)
        product = oracles.mat_mul(prior, gram)
        sd2 = F(self.SD) ** 2
        shifted = _mat(
            [
                [product[i][j] / sd2 + (1 if i == j else 0) for j in range(2)]
                for i in range(2)
            ]
        )
        exact = 0.5 * _frac_log(oracles.determinant(shifted))
        problem = line_problem(self.SD)
        estimate = laplace_information_gain(problem, LINE_DESIGN, samples=5, seed=3)
        self.assertAlmostEqual(estimate.value, exact, places=9)
        # Not asserted: ``estimate.model_evaluations``. Its value (60 here) is
        # the module's own bookkeeping, not an independent reference.
        noise = tuple(tuple(sd2 if i == j else 0.0 for j in range(3)) for i in range(3))
        fit = laplace_fit(
            _linear_problem(
                LINE_JACOBIAN, noise, (0.0, 0.0), (1.0, 2.0), (0.3, -0.2, 0.9)
            )
        )
        self.assertAlmostEqual(0.5 * fit.log_det_hessian, exact, places=9)

    def test_more_noise_means_less_information(self) -> None:
        """The gain is strictly decreasing in the noise standard deviation."""
        values = [
            laplace_information_gain(
                line_problem(sd), LINE_DESIGN, samples=2, seed=1
            ).value
            for sd in (0.5, 1.0, 2.0, 4.0)
        ]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertGreater(values[0] - values[-1], 0.5)


class InverseLaplaceApproximationTests(unittest.TestCase):
    """MR-08-06: ``inverse.laplace_approximation`` on a linear Gaussian problem.

    The matrix-free Gauss-Newton Laplace route of document 08 has the exact
    posterior ``N(m, C)`` when the forward map is linear, provided every
    direction with a positive eigenvalue is kept (all of them here, because the
    whitened Hessian ``P' A' S^-1 A P`` has two eigenvalues far above the
    default threshold). The references are the same ``Fraction`` formulas as
    for ``laplace_fit``: posterior mean and covariance, evidence
    ``N(y; A m0, A P A' + S)``, and the variance of a goal functional
    ``g' C g``. The prior factor is ``diag(2, 3)`` (covariance ``diag(4, 9)``)
    and the noise is diagonal, because the route takes a diagonal, dense or
    factor noise object.
    """

    A = LaplaceLinearGaussianTests.A
    VARIANCES = (1.0, 2.0, 1.5)
    S = tuple(
        tuple(v if i == j else 0.0 for j in range(3)) for i, v in enumerate(VARIANCES)
    )
    M0 = LaplaceLinearGaussianTests.M0
    SD = (2.0, 3.0)
    Y = LaplaceLinearGaussianTests.Y

    def _approximation(self) -> Any:
        a = self.A
        forward = CallbackForward(
            2,
            3,
            lambda x: tuple(
                math.fsum(c * v for c, v in zip(row, x, strict=True)) for row in a
            ),
            jacobian=lambda x: [tuple(row) for row in a],
        )
        problem = NonlinearBayesProblem(
            forward,
            self.Y,
            noise=DiagonalCovariance(list(self.VARIANCES)),
            prior_factor=DenseOperator(((2.0, 0.0), (0.0, 3.0))),
            prior_mean=self.M0,
        )
        return inverse_laplace_approximation(problem)

    def test_mean_covariance_goal_variance_and_evidence_are_exact(self) -> None:
        """Every output equals the closed form to rounding error."""
        exact = _linear_gaussian_exact(self.A, self.S, self.M0, self.SD, self.Y)
        approx = self._approximation()
        self.assertTrue(approx.converged)
        self.assertEqual(approx.rank, 2)
        for got, want in zip(approx.mean, exact["mean"], strict=True):
            self.assertAlmostEqual(got, float(want), places=9)
        for j, column in enumerate(((1.0, 0.0), (0.0, 1.0))):
            action = approx.covariance_action(column)
            for i in range(2):
                self.assertAlmostEqual(
                    action[i], float(exact["cov"][i][j]), places=9, msg=(i, j)
                )
        goal = (1.0, -2.0)
        cov_goal = oracles.mat_vec(exact["cov"], oracles.vec(goal))
        variance = oracles.dot(oracles.vec(goal), cov_goal)
        got_goal = approx.covariance_action(goal)
        self.assertAlmostEqual(
            math.fsum(g * v for g, v in zip(goal, got_goal, strict=True)),
            float(variance),
            places=9,
        )
        self.assertAlmostEqual(approx.log_evidence, exact["log_evidence"], places=8)

    def test_identity_forward_map_matches_the_hand_values(self) -> None:
        """``G = I``, prior ``diag(4, 9)``, unit noise, ``y = (1, -2)``.

        Posterior variances ``4/5`` and ``9/10``, mean ``(4/5, -9/5)``, and
        evidence ``N(y; 0, diag(5, 10))`` with
        ``ln = -1/2 (1/5 + 4/10) - 1/2 ln(50) - ln(2 pi)``; all by hand.
        """
        problem = NonlinearBayesProblem(
            CallbackForward(
                2, 2, lambda x: tuple(x), jacobian=lambda x: [(1.0, 0.0), (0.0, 1.0)]
            ),
            (1.0, -2.0),
            noise=DiagonalCovariance([1.0, 1.0]),
            prior_factor=DenseOperator(((2.0, 0.0), (0.0, 3.0))),
        )
        approx = inverse_laplace_approximation(problem)
        self.assertAlmostEqual(approx.mean[0], 0.8, places=10)
        self.assertAlmostEqual(approx.mean[1], -1.8, places=10)
        self.assertAlmostEqual(approx.covariance_action((1.0, 0.0))[0], 0.8, places=10)
        self.assertAlmostEqual(approx.covariance_action((0.0, 1.0))[1], 0.9, places=10)
        self.assertAlmostEqual(approx.covariance_action((1.0, 0.0))[1], 0.0, places=10)
        expected = (
            -0.5 * (1.0 / 5.0 + 4.0 / 10.0)
            - 0.5 * math.log(50.0)
            - math.log(2.0 * math.pi)
        )
        self.assertAlmostEqual(approx.log_evidence, expected, places=10)
        self.assertAlmostEqual(approx.log_evidence, -4.093888569123418, places=10)

    def test_wrong_noise_scaling_is_detected(self) -> None:
        """Doubling the noise variances moves the covariance far outside tolerance."""
        exact = _linear_gaussian_exact(self.A, self.S, self.M0, self.SD, self.Y)
        wrong = _linear_gaussian_exact(
            self.A,
            tuple(tuple(2.0 * v for v in row) for row in self.S),
            self.M0,
            self.SD,
            self.Y,
        )
        gap = abs(float(exact["cov"][0][0]) - float(wrong["cov"][0][0]))
        self.assertGreater(gap, 1e-2)
        approx = self._approximation()
        self.assertLess(
            abs(approx.covariance_action((1.0, 0.0))[0] - float(exact["cov"][0][0])),
            gap / 1e6,
        )


class InferenceLaplaceApproximationTests(unittest.TestCase):
    """MR-08-06: ``inference.laplace_approximation`` on a Gaussian-shaped target.

    The general route (mode by BFGS, exact Hessian by automatic
    differentiation) is exact for a Gaussian target: for
    ``log p(x) = -1/2 (x - m)' Q (x - m)`` the mode is ``m``, the covariance
    ``Q^-1`` and ``log Z = (d/2) ln(2 pi) + 1/2 ln det Q^-1``. The mean ``m``
    and the covariance are the exact posterior of the linear Gaussian problem
    of ``LaplaceLinearGaussianTests`` (``Fraction``), so that the target has a
    correlated, unequally scaled shape.
    """

    def test_gaussian_target_is_reproduced(self) -> None:
        """Mode, covariance and normalizer equal the exact values."""
        exact = LaplaceLinearGaussianTests.exact()
        m = [float(v) for v in exact["mean"]]
        q = [[float(v) for v in row] for row in oracles.inverse(exact["cov"])]

        def log_density(x: Any) -> Any:
            d0, d1 = x[0] - m[0], x[1] - m[1]
            return -0.5 * (
                q[0][0] * d0 * d0 + 2.0 * q[0][1] * d0 * d1 + q[1][1] * d1 * d1
            )

        result = laplace_approximation(log_density, (0.0, 0.0))
        self.assertTrue(result.converged)
        self.assertEqual(result.hessian_method, "autodiff")
        for got, want in zip(result.mode, m, strict=True):
            self.assertAlmostEqual(got, want, places=9)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    result.covariance[i][j], float(exact["cov"][i][j]), places=12
                )
        expected = math.log(2.0 * math.pi) + 0.5 * _frac_log(
            oracles.determinant(exact["cov"])
        )
        self.assertAlmostEqual(result.log_normalizer, expected, places=12)


# ---------------------------------------------------------------------------
# MR-08-09: structured Gaussian source model and 4D-Var covariances
# ---------------------------------------------------------------------------


class StructuredSourceModelTests(unittest.TestCase):
    """MR-08-09 (part 1): ``uq.LinearSourceModel`` against a dense Fraction model.

    The error covariance is ``R = D + u_b^2 f f'`` (independent noise
    ``D = diag((a_i u_n)^2)`` plus one shared offset with loadings ``f``).
    The posterior ``N(m, C)`` with ``C = (S0^-1 + H' R^-1 H)^-1``, the log
    evidence ``N(y; H m0, R + H S0 H')`` and the goal gain
    ``1/2 ln(det C0 S0 C0' / det C0 C C0')`` are recomputed here from the
    dense ``R`` in ``Fraction``; the module never forms ``R``.
    """

    U_B = 0.5
    U_N = 0.5
    F_LOAD = (1.0, 1.0, 2.0)
    A_LOAD = (1.0, 2.0, 1.0)
    H = ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    M0 = (0.0, 0.5)
    S0 = ((1.0, 0.25), (0.25, 2.0))
    Y = (0.5, 1.0, 0.25)
    GOAL = ((1.0, 2.0), (0.0, 1.0))

    @classmethod
    def model(cls) -> Any:
        """Return the structured model."""
        from uncertis.uq import (
            LinearSourceModel,
            MeasurementSource,
            SourceGraph,
            SourceObservation,
            SourceScope,
        )

        sources = (
            MeasurementSource("offset", cls.U_B, scope=SourceScope.CAMPAIGN),
            MeasurementSource("noise", cls.U_N, scope=SourceScope.OBSERVATION),
        )
        observations = tuple(
            SourceObservation(
                f"o{i}", {"offset": cls.F_LOAD[i], "noise": cls.A_LOAD[i]}
            )
            for i in range(3)
        )
        return LinearSourceModel(
            SourceGraph(sources, observations),
            cls.H,
            prior_mean=cls.M0,
            prior_covariance=cls.S0,
        )

    @classmethod
    def dense_reference(cls) -> dict[str, Any]:
        """Return the posterior, evidence and goal gain from the dense ``R``."""
        ub2 = F(cls.U_B) ** 2
        un2 = F(cls.U_N) ** 2
        f = oracles.vec(cls.F_LOAD)
        r = [
            [
                (F(cls.A_LOAD[i]) ** 2 * un2 if i == j else F(0)) + ub2 * f[i] * f[j]
                for j in range(3)
            ]
            for i in range(3)
        ]
        h = _mat(cls.H)
        ht = oracles.transpose(h)
        s0 = _mat(cls.S0)
        r_inv = oracles.inverse(_mat(r))
        gram = oracles.mat_mul(ht, oracles.mat_mul(r_inv, h))
        s0_inv = oracles.inverse(s0)
        precision = _mat(
            [[s0_inv[i][j] + gram[i][j] for j in range(2)] for i in range(2)]
        )
        cov = oracles.inverse(precision)
        y = oracles.vec(cls.Y)
        m0 = oracles.vec(cls.M0)
        rhs = [
            oracles.mat_vec(s0_inv, m0)[i]
            + oracles.mat_vec(ht, oracles.mat_vec(r_inv, y))[i]
            for i in range(2)
        ]
        mean = oracles.mat_vec(cov, rhs)
        marginal = [
            [
                oracles.mat_mul(h, oracles.mat_mul(s0, ht))[i][j] + r[i][j]
                for j in range(3)
            ]
            for i in range(3)
        ]
        resid = [y[i] - oracles.mat_vec(h, m0)[i] for i in range(3)]
        quad = oracles.dot(
            resid, oracles.mat_vec(oracles.inverse(_mat(marginal)), resid)
        )
        log_evidence = (
            -1.5 * math.log(2.0 * math.pi)
            - 0.5 * _frac_log(oracles.determinant(_mat(marginal)))
            - 0.5 * float(quad)
        )
        c = _mat(cls.GOAL)
        ct = oracles.transpose(c)
        prior_goal = oracles.mat_mul(c, oracles.mat_mul(s0, ct))
        post_goal = oracles.mat_mul(c, oracles.mat_mul(_mat(cov), ct))
        gain = 0.5 * (
            _frac_log(oracles.determinant(prior_goal))
            - _frac_log(oracles.determinant(post_goal))
        )
        return {
            "r": r,
            "mean": mean,
            "cov": cov,
            "log_evidence": log_evidence,
            "post_goal": post_goal,
            "gain": gain,
        }

    def test_posterior_and_evidence_equal_the_dense_model(self) -> None:
        """Mean, covariance, precision and log evidence match the dense route."""
        from uncertis.uq.sources.linear_model import SourceData

        model = self.model()
        ref = self.dense_reference()
        post = model.posterior(SourceData(model.observation_ids, self.Y))
        for i in range(2):
            self.assertAlmostEqual(post.mean[i], float(ref["mean"][i]), places=11)
            for j in range(2):
                self.assertAlmostEqual(
                    post.covariance[i][j], float(ref["cov"][i][j]), places=11
                )
        self.assertAlmostEqual(post.log_evidence, ref["log_evidence"], places=9)

    def test_goal_information_gain_and_goal_covariance(self) -> None:
        """The goal covariance ``C S C'`` and the gain match the dense values."""
        model = self.model()
        ref = self.dense_reference()
        info = model.expected_information_gain(self.GOAL)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    info.posterior_covariance[i][j],
                    float(ref["post_goal"][i][j]),
                    places=11,
                )
        self.assertAlmostEqual(info.expected_information_gain, ref["gain"], places=9)
        self.assertGreater(info.expected_information_gain, 0.0)

    def test_shared_offset_makes_the_error_covariance_non_diagonal(self) -> None:
        """Negative control: a diagonal ``R`` would give another posterior.

        Dropping the shared-offset term changes the exact posterior mean by
        more than the test tolerance, so a model that lost the off-diagonal
        part of ``R`` could not pass the comparison above.
        """
        ref = self.dense_reference()
        r_diag = [
            [ref["r"][i][j] if i == j else F(0) for j in range(3)] for i in range(3)
        ]
        h = _mat(self.H)
        ht = oracles.transpose(h)
        r_inv = oracles.inverse(_mat(r_diag))
        gram = oracles.mat_mul(ht, oracles.mat_mul(r_inv, h))
        s0_inv = oracles.inverse(_mat(self.S0))
        cov = oracles.inverse(
            _mat([[s0_inv[i][j] + gram[i][j] for j in range(2)] for i in range(2)])
        )
        self.assertGreater(abs(float(cov[0][0] - ref["cov"][0][0])), 1e-2)


class FourDimensionalVariationalLinearTests(unittest.TestCase):
    """MR-08-09 (part 2): 4D-Var with Gauss-Newton covariances, linear case.

    For ``x_(k+1) = A x_k`` and ``y_k = H x_k + e_k`` the cost is quadratic.
    With ``G_k = H A^k`` the precision is ``L = B^-1 + sum G_k' R^-1 G_k``,
    the analysis is ``x_b + L^-1 sum G_k' R^-1 (y_k - G_k x_b)``, the
    analysis covariance is ``L^-1`` and the covariance of ``x_k`` is
    ``A^k L^-1 (A^k)'``. All of it is recomputed in ``Fraction``.
    """

    A = ((1.0, 0.5), (-0.25, 1.0))
    H = ((1.0, 0.0),)
    B = ((1.0, 0.25), (0.25, 2.0))
    R = ((0.5,),)
    XB = (0.5, -1.0)
    Y: tuple[Any, ...] = ((1.0,), (0.5,), None, (-0.75,))

    @classmethod
    def reference(cls) -> dict[str, Any]:
        """Return the exact analysis and covariances."""
        a = _mat(cls.A)
        h = _mat(cls.H)
        b_inv = oracles.inverse(_mat(cls.B))
        r_inv = oracles.inverse(_mat(cls.R))
        power = oracles.identity(2)
        powers = [power]
        for _ in range(len(cls.Y)):
            power = oracles.mat_mul(a, power)
            powers.append(power)
        precision = [list(row) for row in b_inv]
        rhs = [F(0), F(0)]
        xb = oracles.vec(cls.XB)
        for k, obs in enumerate(cls.Y, start=1):
            if obs is None:
                continue
            g = oracles.mat_mul(h, powers[k])
            gt = oracles.transpose(g)
            weight = oracles.mat_mul(gt, oracles.mat_mul(r_inv, g))
            for i in range(2):
                for j in range(2):
                    precision[i][j] += weight[i][j]
            innovation = [F(obs[0]) - oracles.mat_vec(g, xb)[0]]
            contribution = oracles.mat_vec(gt, oracles.mat_vec(r_inv, innovation))
            for i in range(2):
                rhs[i] += contribution[i]
        cov = oracles.inverse(_mat(precision))
        step = oracles.mat_vec(cov, rhs)
        analysis = [xb[i] + step[i] for i in range(2)]
        trajectory = [
            oracles.mat_mul(p, oracles.mat_mul(cov, oracles.transpose(p)))
            for p in powers[: len(cls.Y) + 1]
        ]
        return {"analysis": analysis, "cov": cov, "trajectory": trajectory}

    def _check(self, result: Any, places: int) -> None:
        ref = self.reference()
        for i in range(2):
            self.assertAlmostEqual(
                result.analysis[i], float(ref["analysis"][i]), places=places
            )
            for j in range(2):
                self.assertAlmostEqual(
                    result.analysis_covariance[i][j], float(ref["cov"][i][j]), places=10
                )
        self.assertEqual(len(result.trajectory_covariances), len(self.Y) + 1)
        for k, block in enumerate(result.trajectory_covariances):
            for i in range(2):
                for j in range(2):
                    self.assertAlmostEqual(
                        block[i][j], float(ref["trajectory"][k][i][j]), places=10
                    )

    def _args(self) -> tuple[Any, ...]:
        a = self.A

        def transition(x: Any) -> tuple[float, float]:
            return (
                a[0][0] * x[0] + a[0][1] * x[1],
                a[1][0] * x[0] + a[1][1] * x[1],
            )

        def observe(x: Any) -> tuple[float]:
            return (x[0],)

        return (self.XB, self.B, self.Y, transition, observe, self.R)

    def test_strong_constraint_bfgs_matches_the_closed_form(self) -> None:
        """BFGS analysis and Gauss-Newton covariances equal the exact ones."""
        result = four_dimensional_variational(
            *self._args(), observation_jacobian=lambda x: ((1.0, 0.0),)
        )
        self.assertTrue(result.converged, result.message)
        self._check(result, places=7)

    def test_incremental_form_solves_a_linear_problem_in_one_loop(self) -> None:
        """The Gauss-Newton increment is exact for a linear model."""
        result = incremental_four_dimensional_variational(*self._args())
        self.assertTrue(result.converged, result.message)
        self._check(result, places=11)

    Q = ((0.25, 0.0), (0.0, 0.5))

    def test_weak_constraint_joint_precision_matches_the_closed_form(self) -> None:
        """Weak form: the trajectory mean and block covariances, in ``Fraction``.

        The control is ``z = (x_0, ..., x_K)`` and the cost is quadratic with
        precision ``L = E_0' B^-1 E_0 + sum_k D_k' Q^-1 D_k + sum_k E_k' H'
        R^-1 H E_k`` (``E_k`` selects ``x_k``, ``D_k = E_k - A E_(k-1)``,
        missing observations left out) and right-hand side ``E_0' B^-1 x_b +
        sum_k E_k' H' R^-1 y_k``. The mean is ``L^-1 rhs`` and the covariance
        of ``x_k`` is the ``k``-th diagonal block of ``L^-1``.
        """
        steps = len(self.Y)
        size = 2 * (steps + 1)
        a = _mat(self.A)
        h = _mat(self.H)
        b_inv = oracles.inverse(_mat(self.B))
        q_inv = oracles.inverse(_mat(self.Q))
        r_inv = oracles.inverse(_mat(self.R))
        precision = [[F(0)] * size for _ in range(size)]
        rhs = [F(0)] * size

        def add_block(rows: int, cols: int, block: Any) -> None:
            for i in range(2):
                for j in range(2):
                    precision[2 * rows + i][2 * cols + j] += block[i][j]

        xb = oracles.vec(self.XB)
        add_block(0, 0, b_inv)
        for i, value in enumerate(oracles.mat_vec(b_inv, xb)):
            rhs[i] += value
        at = oracles.transpose(a)
        for k in range(1, steps + 1):
            qa = oracles.mat_mul(q_inv, a)
            add_block(k, k, q_inv)
            add_block(k - 1, k - 1, oracles.mat_mul(at, qa))
            cross = oracles.mat_mul(at, q_inv)
            add_block(k - 1, k, [[-v for v in row] for row in cross])
            add_block(k, k - 1, [[-v for v in row] for row in oracles.transpose(cross)])
            obs = self.Y[k - 1]
            if obs is None:
                continue
            ht = oracles.transpose(h)
            add_block(k, k, oracles.mat_mul(ht, oracles.mat_mul(r_inv, h)))
            contribution = oracles.mat_vec(ht, oracles.mat_vec(r_inv, [F(obs[0])]))
            for i in range(2):
                rhs[2 * k + i] += contribution[i]
        covariance = oracles.inverse(_mat(precision))
        mean = oracles.mat_vec(covariance, rhs)
        result = weak_constraint_four_dimensional_variational(
            *self._args(), self.Q, observation_jacobian=lambda x: ((1.0, 0.0),)
        )
        self.assertTrue(result.converged, result.message)
        self.assertEqual(result.formulation, "weak")
        for k in range(steps + 1):
            for i in range(2):
                self.assertAlmostEqual(
                    result.trajectory[k][i], float(mean[2 * k + i]), places=6
                )
                for j in range(2):
                    self.assertAlmostEqual(
                        result.trajectory_covariances[k][i][j],
                        float(covariance[2 * k + i][2 * k + j]),
                        places=9,
                    )
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    result.analysis_covariance[i][j], float(covariance[i][j]), places=9
                )

    def test_missing_observation_changes_the_covariance(self) -> None:
        """Negative control: ignoring the ``None`` slot would change ``L``."""
        ref = self.reference()
        full = list(self.Y)
        full[2] = (0.1,)
        args = list(self._args())
        args[2] = tuple(full)
        result = incremental_four_dimensional_variational(*args)
        self.assertGreater(
            abs(result.analysis_covariance[0][0] - float(ref["cov"][0][0])), 1e-4
        )


# ---------------------------------------------------------------------------
# MR-10-01: Adam, the update replayed in Fraction
# ---------------------------------------------------------------------------


def _fraction_sqrt(value: Fraction, digits: int = 60) -> Fraction:
    """Return ``sqrt(value)`` to ``digits`` decimal places (integer square root)."""
    if value < 0:
        raise ValueError("negative")
    scale = 10**digits
    root = math.isqrt(value.numerator * scale * scale // value.denominator)
    return Fraction(root, scale)


def _adam_replay(
    x0: tuple[Fraction, ...],
    gradients: list[tuple[Fraction, ...]],
    *,
    lr: Fraction,
    beta1: Fraction,
    beta2: Fraction,
    eps: Fraction,
    bias_correction: bool = True,
) -> list[tuple[Fraction, ...]]:
    """Replay Adam (Kingma and Ba 2015, Algorithm 1) on recorded gradients.

    Returns the iterates ``x_1 .. x_T``. ``m_t = b1 m + (1-b1) g``,
    ``v_t = b2 v + (1-b2) g^2``, ``x_t = x_(t-1) - lr mhat / (sqrt(vhat) + eps)``
    with ``mhat = m / (1 - b1^t)`` and ``vhat = v / (1 - b2^t)``.
    """
    n = len(x0)
    x = list(x0)
    m = [Fraction(0)] * n
    v = [Fraction(0)] * n
    out = []
    for t, g in enumerate(gradients, start=1):
        c1 = 1 - beta1**t if bias_correction else Fraction(1)
        c2 = 1 - beta2**t if bias_correction else Fraction(1)
        for i in range(n):
            m[i] = beta1 * m[i] + (1 - beta1) * g[i]
            v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i]
            x[i] -= lr * (m[i] / c1) / (_fraction_sqrt(v[i] / c2) + eps)
        out.append(tuple(x))
    return out


class AdamReplayTests(unittest.TestCase):
    """MR-10-01: ``optimization.adam_minimize`` against an exact replay.

    The update of Algorithm 1 of Kingma and Ba (2015) is replayed in
    ``Fraction`` (the square root to 60 digits by an integer root) on the
    gradients the objective actually returned, so the stochastic part of the
    run is taken from the run and the arithmetic of the update is checked.
    """

    LR = 0.0625
    B1 = 0.5
    B2 = 0.75
    EPS = 0.03125
    C = (1.0, 4.0)

    def _run(
        self, iterations: int, tail: float = 0.0, x0: tuple[float, ...] = (2.0, -1.0)
    ) -> tuple[Any, list[tuple[Fraction, ...]], list[Any]]:
        gradients: list[tuple[Fraction, ...]] = []
        self._gradients = gradients
        streams: list[Any] = []

        def objective(
            x: tuple[float, ...], stream: Any
        ) -> tuple[float, tuple[float, ...]]:
            # f(x) = 1/2 sum c_i x_i^2 plus a dyadic noise taken from the stream
            noise = tuple(
                stream.generator().randrange(-8, 9) / 16.0 for _ in range(len(x))
            )
            grad = tuple(self.C[i] * x[i] + noise[i] for i in range(len(x)))
            gradients.append(tuple(Fraction(g) for g in grad))
            streams.append(stream)
            return 0.5 * sum(self.C[i] * x[i] * x[i] for i in range(len(x))), grad

        result = adam_minimize(
            objective,
            x0,
            iterations=iterations,
            learning_rate=self.LR,
            beta1=self.B1,
            beta2=self.B2,
            epsilon=self.EPS,
            tail_fraction=tail,
            seed=11,
        )
        replay = _adam_replay(
            tuple(Fraction(v) for v in x0),
            gradients,
            lr=Fraction(self.LR),
            beta1=Fraction(self.B1),
            beta2=Fraction(self.B2),
            eps=Fraction(self.EPS),
        )
        return result, replay, streams

    def test_every_iterate_matches_the_exact_replay(self) -> None:
        """For T = 1..8 the final iterate equals the replayed iterate."""
        for steps in range(1, 9):
            result, replay, _ = self._run(steps)
            for i in range(2):
                self.assertAlmostEqual(
                    result.final_iterate[i], float(replay[-1][i]), places=12, msg=steps
                )
            self.assertEqual(result.iterations, steps)
            self.assertEqual(result.gradient_evaluations, steps)

    def test_first_step_is_the_signed_learning_rate_fraction(self) -> None:
        """Bias correction: step 1 is ``lr g / (|g| + eps)`` for any betas.

        With ``m_1 = (1 - b1) g`` and ``v_1 = (1 - b2) g^2`` the corrected
        moments are ``g`` and ``g^2``, so the first step is independent of
        both decay rates. Without the correction the first step would be
        ``lr (1 - b1) g / (sqrt(1 - b2) |g| + eps)``. For ``eps -> 0`` its ratio
        to the corrected step is ``(1 - b1) / sqrt(1 - b2)``, which is 3.16, 1
        and 1.41 for the three pairs below (only the pair ``(0.5, 0.75)`` has
        the factor 1). With ``epsilon = 0.5`` and ``g = 3`` the uncorrected
        step is 0.504, 0.75 and 1.144 times ``lr``, against 0.857 times ``lr``
        for the corrected one (computed by hand), so all three pairs separate
        the two forms, the second one only through ``eps``.
        """
        for b1, b2 in ((0.9, 0.999), (0.5, 0.75), (0.0, 0.5)):

            def objective(
                x: tuple[float, ...], stream: Any
            ) -> tuple[float, tuple[float, ...]]:
                return 0.0, (3.0,)

            result = adam_minimize(
                objective,
                (1.0,),
                iterations=1,
                learning_rate=0.25,
                beta1=b1,
                beta2=b2,
                epsilon=0.5,
            )
            expected = 1.0 - 0.25 * 3.0 / (3.0 + 0.5)
            self.assertAlmostEqual(result.final_iterate[0], expected, places=14)

    def test_constant_gradient_travels_a_closed_form_distance(self) -> None:
        """A constant gradient ``g`` gives ``x_T = x_0 - T lr g / (|g| + eps)``."""
        g = 2.0
        result = adam_minimize(
            lambda x, s: (0.0, (g,)),
            (10.0,),
            iterations=25,
            learning_rate=0.125,
            beta1=0.9,
            beta2=0.99,
            epsilon=0.25,
        )
        self.assertAlmostEqual(
            result.final_iterate[0], 10.0 - 25 * 0.125 * g / (abs(g) + 0.25), places=11
        )

    def test_without_bias_correction_the_replay_differs(self) -> None:
        """Negative control: the uncorrected replay misses the result by far.

        The correct replay agrees to 1e-12; the same recorded gradients
        replayed without the two bias corrections end more than 1e-3 away, so
        the comparison above would catch an implementation that dropped them.
        """
        result, replay, _ = self._run(4)
        recorded = self._gradients
        wrong = _adam_replay(
            (Fraction(2), Fraction(-1)),
            recorded,
            lr=Fraction(self.LR),
            beta1=Fraction(self.B1),
            beta2=Fraction(self.B2),
            eps=Fraction(self.EPS),
            bias_correction=False,
        )
        gap = max(abs(result.final_iterate[i] - float(wrong[-1][i])) for i in range(2))
        self.assertGreater(gap, 1e-3)
        good = max(
            abs(result.final_iterate[i] - float(replay[-1][i])) for i in range(2)
        )
        self.assertLess(good, 1e-12)

    def test_tail_average_is_the_mean_of_the_last_iterates(self) -> None:
        """``tail_fraction = 0.5`` over 6 steps averages iterates 4, 5 and 6."""
        result, replay, _ = self._run(6, tail=0.5)
        self.assertEqual(result.averaged_over, 3)
        for i in range(2):
            mean = sum((replay[t][i] for t in (3, 4, 5)), Fraction(0)) / 3
            self.assertAlmostEqual(result.x[i], float(mean), places=12)
            self.assertAlmostEqual(
                result.final_iterate[i], float(replay[5][i]), places=12
            )

    def test_losses_are_evaluated_before_each_update(self) -> None:
        """``losses[t]`` is the objective at the iterate that entered step t."""
        result, replay, _ = self._run(5)
        iterates = [(Fraction(2), Fraction(-1)), *replay]
        for t in range(5):
            expected = (
                sum((F(self.C[i]) * iterates[t][i] ** 2 for i in range(2)), Fraction(0))
                / 2
            )
            self.assertAlmostEqual(result.losses[t], float(expected), places=12)

    def test_block_streams_are_deterministic_and_distinct(self) -> None:
        """Step ``t`` draws from ``RandomStream(seed).child('adam', t)``."""
        from uncertis.core import RandomStream

        _, _, streams = self._run(5)
        root = RandomStream(11)
        expected = [root.child("adam", t).seed for t in range(1, 6)]
        self.assertEqual([s.seed for s in streams], expected)
        self.assertEqual(len(set(expected)), 5)

    def test_refusals(self) -> None:
        """Invalid settings and non-finite gradients are refused, not repaired."""

        def good(x: tuple[float, ...], s: Any) -> tuple[float, tuple[float, ...]]:
            return 0.0, (1.0,)

        for kwargs in (
            {"iterations": 0},
            {"learning_rate": 0.0},
            {"epsilon": -1.0},
            {"beta1": 1.0},
            {"beta2": -0.1},
            {"tail_fraction": 1.0},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                adam_minimize(good, (0.0,), **kwargs)
        with self.assertRaises(ValueError):
            adam_minimize(lambda x, s: (0.0, (math.nan,)), (0.0,), iterations=2)
        with self.assertRaises(ValueError):
            adam_minimize(lambda x, s: (0.0, (1.0, 2.0)), (0.0,), iterations=2)
        with self.assertRaises(ValueError):
            adam_minimize(good, (math.inf,), iterations=2)


# ---------------------------------------------------------------------------
# MR-10-07: bounded confidence sequences, time-uniform coverage
# ---------------------------------------------------------------------------


def _binomial_upper_count(n: int, p: Fraction, level: Fraction) -> int:
    """Return the smallest ``k`` with ``P(Binomial(n, p) > k) <= level`` exactly."""
    pmf = [Fraction(math.comb(n, i)) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
    tail = Fraction(1)
    for k in range(n + 1):
        tail -= pmf[k]
        if tail <= level:
            return k
    return n


class BoundedConfidenceSequenceTests(unittest.TestCase):
    """MR-10-07: time-uniform coverage of the betting confidence sequences.

    Role of this class. The formula evidence for the row is the existing
    ``tests/test_design_betting_sequences.py``: ``BetsTests`` and
    ``ClosedFormTests`` recompute the bets and the closed-form intervals
    (Theorem 2, Proposition 1), ``SupermartingaleTests`` enumerates every
    Bernoulli path to show the null expectations (at most 1 for the
    empirical-Bernstein process, exactly 1 for the hedged mixture), and
    ``HedgedCapitalTests.test_grid_hull_contains_and_tracks_the_exact_set``
    checks the grid inversion. The simulations below are a coverage sanity
    check of the whole route, with the limited power stated further down.

    Stated simulation. Law: Bernoulli(0.3) and Uniform(0, 1) (means 0.3 and
    0.5), level ``alpha = 0.1``. For every replication a path of ``n``
    observations is drawn from ``random.Random(20261205)`` and the sequence
    counts as a miss if the true mean leaves the interval at ANY time
    ``t <= n``. A valid ``(1 - alpha)`` confidence sequence has a miss
    probability at most ``alpha`` for the whole path, so the number of misses
    over ``N`` replications is stochastically below ``Binomial(N, alpha)``.
    The test asserts that the count does not exceed the exact upper
    ``1e-6`` quantile of ``Binomial(N, alpha)`` (computed in ``Fraction``): a
    sequence of true miss probability ``alpha`` fails with probability at most
    ``1e-6`` for a random seed, and the seed is fixed.

    Replications: 500 paths of length 60 for the closed-form sequences (band
    85) and 200 paths of length 30 for the hedged one (band 43; document 10
    asks for at least 200). The 200 is that minimum, raised from 150 after the
    review of the first version. The count was not fixed in advance by the
    power calculation below: the band was placed with the counts already
    observed in view (largest valid-case count 9), and the power calculation
    states what the chosen counts can detect.

    Power, computed in ``test_power_of_the_band_is_the_stated_one`` from the
    binomial distribution. A sequence whose true miss probability is ``q``
    passes the band with probability ``P(Binomial(N, q) <= band)``: for
    ``N = 500`` it is 0.53 at ``q = 0.17``, 0.05 at ``0.20`` and 0.003 at
    ``0.22``; for ``N = 200`` it is 0.96 at ``0.17``, 0.74 at ``0.20``, 0.47
    at ``0.22`` and 0.14 at ``0.25``. The test therefore catches a sequence
    whose miss probability is above about ``0.2`` (``N = 500``) or ``0.25``
    (``N = 200``), that is, about twice the level.

    Controls (measured with this seed; counts out of ``N``, band in
    parentheses). The same intervals with the radius multiplied by a factor
    and the same paths:

    ====================  =====  =====  =====  =====  ==========
    sequence, law         x 1    x 0.75 x 0.5  x 0.25 level 2a
    ====================  =====  =====  =====  =====  ==========
    Hoeffding, Bernoulli  9      52     182    500    25   (85)
    Hoeffding, uniform    0      1      47     280    0    (85)
    Bernstein, Bernoulli  3      29     129    500    17   (85)
    Bernstein, uniform    0      8      63     324    4    (85)
    hedged, Bernoulli     3      19     66     200    9    (43)
    hedged, uniform       0      9      51     169    1    (43)
    ====================  =====  =====  =====  =====  ==========

    So a radius too small by a factor 0.75, and a procedure run at level
    ``2 alpha``, are NOT detected; a factor 0.5 is detected on the Bernoulli
    law for all three sequences (and on the uniform law for the hedged one),
    and a factor 0.25 everywhere. The two laws use the same uniform stream, so
    the six rows are not independent evidence. On these tests alone the
    status of the row is partial; with the existing exact tests it is
    verified.
    """

    ALPHA = 0.1
    SEED = 20261205

    LAWS = (
        ("bernoulli-0.3", 0.3, lambda r: 1.0 if r.random() < 0.3 else 0.0),
        ("uniform", 0.5, lambda r: r.random()),
    )

    def _misses(
        self,
        build: Any,
        replications: int,
        horizon: int,
        law: Any,
        mean: float,
        shrink: float = 1.0,
    ) -> tuple[int, float]:
        rng = random.Random(self.SEED)
        misses = 0
        width = 0.0
        for _ in range(replications):
            sample = [law(rng) for _ in range(horizon)]
            sequence = build(sample)
            width += sequence.upper[-1] - sequence.lower[-1]
            ok = True
            for lo, up in zip(sequence.lower, sequence.upper, strict=True):
                centre = 0.5 * (lo + up)
                radius = 0.5 * (up - lo) * shrink
                if not centre - radius <= mean <= centre + radius:
                    ok = False
                    break
            misses += not ok
        return misses, width / replications

    def _check(self, build: Any, replications: int, horizon: int) -> None:
        band = _binomial_upper_count(replications, F(1, 10), F(1, 10**6))
        for label, mean, law in self.LAWS:
            misses, width = self._misses(build, replications, horizon, law, mean)
            self.assertLessEqual(misses, band, (label, misses, band))
            self.assertLess(width, 0.6, (label, width))
            shrunk, _ = self._misses(build, replications, horizon, law, mean, 0.25)
            self.assertGreater(shrunk, band, (label, "quarter", shrunk, band))
        # half the radius: detected on the Bernoulli law (see the table above)
        label, mean, law = self.LAWS[0]
        half, _ = self._misses(build, replications, horizon, law, mean, 0.5)
        self.assertGreater(half, band, (label, "half", half, band))

    def test_hoeffding_sequence_covers_at_every_time(self) -> None:
        """Predictable plug-in Hoeffding sequence (Proposition 1)."""
        self._check(lambda x: hoeffding_confidence_sequence(x, self.ALPHA), 500, 60)

    def test_empirical_bernstein_sequence_covers_at_every_time(self) -> None:
        """Predictable plug-in empirical-Bernstein sequence (Theorem 2)."""
        self._check(
            lambda x: empirical_bernstein_confidence_sequence(x, self.ALPHA), 500, 60
        )

    def test_hedged_capital_sequence_covers_at_every_time(self) -> None:
        """Hedged capital sequence on a grid (Theorem 3)."""
        self._check(
            lambda x: hedged_capital_confidence_sequence(x, self.ALPHA, grid_size=40),
            200,
            30,
        )

    def test_power_of_the_band_is_the_stated_one(self) -> None:
        """The probability that the band accepts a sequence of miss rate ``q``.

        ``P(Binomial(N, q) <= band)`` by a float sum of the mass function
        (``lgamma``); the values quoted in the class docstring.
        """

        def passes(n: int, q: float, band: int) -> float:
            return math.fsum(
                math.exp(
                    math.lgamma(n + 1)
                    - math.lgamma(i + 1)
                    - math.lgamma(n - i + 1)
                    + i * math.log(q)
                    + (n - i) * math.log1p(-q)
                )
                for i in range(band + 1)
            )

        self.assertEqual(_binomial_upper_count(500, F(1, 10), F(1, 10**6)), 85)
        self.assertEqual(_binomial_upper_count(200, F(1, 10), F(1, 10**6)), 43)
        self.assertAlmostEqual(passes(500, 0.17, 85), 0.53, delta=0.005)
        self.assertAlmostEqual(passes(500, 0.20, 85), 0.05, delta=0.005)
        self.assertLess(passes(500, 0.22, 85), 0.005)
        self.assertAlmostEqual(passes(200, 0.17, 43), 0.96, delta=0.005)
        self.assertAlmostEqual(passes(200, 0.20, 43), 0.74, delta=0.005)
        self.assertAlmostEqual(passes(200, 0.22, 43), 0.47, delta=0.005)
        self.assertAlmostEqual(passes(200, 0.25, 43), 0.14, delta=0.005)
        # a valid procedure at the nominal level passes with probability near 1
        self.assertGreater(passes(500, 0.10, 85), 1 - 2e-6)
        self.assertGreater(passes(200, 0.10, 43), 1 - 2e-6)

    def test_band_is_the_exact_binomial_quantile(self) -> None:
        """The band helper agrees with a direct sum on a hand case.

        ``Binomial(4, 1/2)``: ``P(X > 3) = 1/16`` and ``P(X > 2) = 5/16``.
        """
        self.assertEqual(_binomial_upper_count(4, F(1, 2), F(1, 16)), 3)
        self.assertEqual(_binomial_upper_count(4, F(1, 2), F(5, 16)), 2)
        self.assertEqual(_binomial_upper_count(4, F(1, 2), F(1, 32)), 4)

    def test_hoeffding_interval_is_the_closed_form_in_its_bets(self) -> None:
        """Proposition 1: the interval recomputed from the reported bets.

        The interval after ``t`` observations is ``sum lambda X / sum lambda
        +- (ln(2/alpha) + sum lambda^2 / 8) / sum lambda``. The bets are taken
        from the result (they are data independent and predictable); only the
        interval formula is recomputed here.
        """
        x = (0.2, 0.9, 0.5, 0.0)
        alpha = 0.1
        level = math.log(2.0 / alpha)
        sequence = hoeffding_confidence_sequence(x, alpha, running_intersection=False)
        bets = sequence.bets
        other = hoeffding_confidence_sequence((0.7, 0.1, 0.3, 1.0), alpha)
        self.assertEqual(bets, other.bets)
        self.assertTrue(all(0.0 < b <= 1.0 for b in bets))
        for t in range(1, len(x) + 1):
            s = math.fsum(bets[:t])
            centre = math.fsum(b * v for b, v in zip(bets[:t], x[:t], strict=True)) / s
            radius = (level + math.fsum(b * b / 8.0 for b in bets[:t])) / s
            self.assertAlmostEqual(sequence.lower[t - 1], centre - radius, places=12)
            self.assertAlmostEqual(sequence.upper[t - 1], centre + radius, places=12)

    def test_hoeffding_penalty_dominates_the_exact_bernoulli_cumulant(self) -> None:
        """The penalty ``lambda^2 / 8`` bounds the exact log-mgf of a Bernoulli.

        For ``X ~ Bernoulli(p)`` the exact value is
        ``ln E exp(lambda (X - p)) = ln((1 - p) e^(-lambda p) + p e^(lambda (1 - p)))``;
        Hoeffding's lemma says it is at most ``lambda^2 / 8``. Evaluated at the
        bets of the module and on a grid of ``p``, this is the inequality the
        time-uniform guarantee rests on, checked without the module.
        """
        bets = hoeffding_confidence_sequence((0.5,) * 20, 0.05).bets
        for lam in bets:
            for k in range(1, 40):
                p = k / 40.0
                cumulant = math.log(
                    (1 - p) * math.exp(-lam * p) + p * math.exp(lam * (1 - p))
                )
                self.assertLessEqual(cumulant, lam * lam / 8.0 + 1e-15)


# ---------------------------------------------------------------------------
# MR-11-05: scenario approach, the binomial bound in Fraction
# ---------------------------------------------------------------------------


def _scenario_tail(n: int, d: int, eps: Fraction) -> Fraction:
    """Return ``sum_{i<d} C(n, i) eps^i (1 - eps)^(n - i)`` exactly."""
    return sum(
        (
            Fraction(math.comb(n, i)) * eps**i * (1 - eps) ** (n - i)
            for i in range(min(d, n + 1))
        ),
        Fraction(0),
    )


class ScenarioApproachTests(unittest.TestCase):
    """MR-11-05: ``reliability`` scenario bounds against exact binomial tails.

    For a convex scenario program in ``d`` variables with ``N`` independent
    samples, the a-priori bound of Campi and Garatti (2008, Theorem 2.4) is
    ``P{V > eps} <= beta(N) = sum_{i<d} C(N, i) eps^i (1 - eps)^(N - i)``. The
    sum is evaluated here in ``Fraction`` on the exact value of the float
    ``eps`` passed to the module.
    """

    def test_confidence_equals_one_minus_the_exact_tail(self) -> None:
        """``scenario_confidence`` on a grid of ``(N, d, eps)``."""
        for n, d, eps in (
            (59, 1, 0.05),
            (100, 3, 0.05),
            (500, 10, 0.02),
            (30, 5, 0.25),
            (7, 7, 0.5),
            (1000, 20, 0.0625),
        ):
            expected = 1 - _scenario_tail(n, d, Fraction(eps))
            self.assertAlmostEqual(
                scenario_confidence(n, d, eps),
                float(expected),
                places=12,
                msg=(n, d, eps),
            )

    def test_sample_size_is_the_smallest_with_tail_below_beta(self) -> None:
        """``size`` meets the bound and ``size - 1`` does not, in ``Fraction``."""
        for eps, conf, d in (
            (0.05, 0.95, 1),
            (0.05, 0.99, 3),
            (0.1, 0.9, 5),
            (0.02, 0.999, 10),
            (0.25, 0.5, 2),
        ):
            result = scenario_sample_size(eps, conf, d)
            beta = 1 - Fraction(conf)
            e = Fraction(eps)
            self.assertLessEqual(
                _scenario_tail(result.size, d, e), beta, (eps, conf, d)
            )
            if result.size > d:
                self.assertGreater(
                    _scenario_tail(result.size - 1, d, e), beta, (eps, conf, d)
                )
            self.assertGreaterEqual(result.explicit_size, result.size)
            self.assertLessEqual(_scenario_tail(result.explicit_size, d, e), beta)
            self.assertGreaterEqual(result.achieved_confidence, conf - 1e-12)

    def test_explicit_size_pin_restates_the_documented_formula(self) -> None:
        """Pin, not an oracle: ``explicit_size`` is the module's own formula.

        The documented explicit size is ``ceil(2/eps (d - 1 + ln 1/beta))``,
        raised to the exact size when that is larger. This restates it. The
        independent evidence that it is sufficient is the exact tail check in
        ``test_sample_size_is_the_smallest_with_tail_below_beta``.
        """
        for eps, conf, d in ((0.05, 0.95, 1), (0.1, 0.9, 5), (0.02, 0.999, 10)):
            result = scenario_sample_size(eps, conf, d)
            self.assertEqual(
                result.explicit_size,
                max(
                    math.ceil(2.0 / eps * (d - 1 + math.log(1.0 / (1.0 - conf)))),
                    result.size,
                ),
            )

    def test_one_variable_case_is_the_classical_59_samples(self) -> None:
        """``d = 1``, ``eps = beta = 0.05``: ``0.95^59 < 0.05 < 0.95^58``.

        With one variable the tail is ``(1 - eps)^N``; the smallest ``N`` is
        ``ceil(ln beta / ln(1 - eps)) = 59``, the first-order distribution-free
        sample size for 95 % coverage at 95 % confidence.
        """
        self.assertLess(Fraction(95, 100) ** 59, Fraction(5, 100))
        self.assertGreater(Fraction(95, 100) ** 58, Fraction(5, 100))
        self.assertEqual(scenario_sample_size(0.05, 0.95, 1).size, 59)

    def test_violation_bound_inverts_the_tail(self) -> None:
        """``scenario_violation_bound`` returns the ``eps`` with tail ``= beta``."""
        for n, d, conf in (
            (100, 3, 0.95),
            (500, 10, 0.99),
            (59, 1, 0.95),
            (20, 4, 0.5),
        ):
            eps = scenario_violation_bound(n, d, conf)
            beta = 1 - Fraction(conf)
            tail = _scenario_tail(n, d, Fraction(eps))
            self.assertAlmostEqual(float(tail), float(beta), places=9, msg=(n, d, conf))
            # strictly monotone: a smaller level is not guaranteed
            smaller = _scenario_tail(n, d, Fraction(eps * (1 - 1e-6)))
            self.assertGreater(smaller, tail)
        self.assertEqual(scenario_violation_bound(3, 4, 0.9), 1.0)

    def test_helper_reproduces_the_derived_closed_forms(self) -> None:
        """Self-check of the helper ``_scenario_tail`` plus a derivation.

        This test calls no library function; it is evidence about the oracle
        used in this file, not about the module. Derived here: ``d = 1``,
        minimize ``x`` subject to ``x >= xi_i`` with ``xi ~ U(0, 1)``; the
        solution is ``max xi_i`` and ``V = 1 - max``, so ``P(V > eps) =
        (1 - eps)^N``. ``d = 2``: the shortest interval ``[lo, hi]`` containing
        all samples, ``V = 1 - (max - min)``; the range of ``N`` uniforms has
        ``P(R < r) = N r^(N-1) - (N - 1) r^N``. The helper must return those
        two expressions (tail ``P(Binomial(N, eps) <= d - 1)``); the identities
        are evaluated here at 4 values of ``N`` and 3 values of ``eps``, and
        the simulations below run the two programs.
        """
        for n in (2, 5, 17, 59):
            for eps in (Fraction(1, 20), Fraction(1, 4), Fraction(3, 5)):
                r = 1 - eps
                self.assertEqual(_scenario_tail(n, 1, eps), r**n)
                if n >= 2:
                    self.assertEqual(
                        _scenario_tail(n, 2, eps), n * r ** (n - 1) - (n - 1) * r**n
                    )

    @staticmethod
    def _central_band(reps: int, q: float) -> tuple[int, int]:
        """Return the central band of ``Binomial(reps, q)``, ``1e-6`` per tail.

        The total failure probability of a count that follows the law is at
        most ``2e-6``. The mass function is summed in floats through ``lgamma``.
        """

        def pmf(i: int) -> float:
            return math.exp(
                math.lgamma(reps + 1)
                - math.lgamma(i + 1)
                - math.lgamma(reps - i + 1)
                + i * math.log(q)
                + (reps - i) * math.log1p(-q)
            )

        low, acc = 0, 0.0
        while acc + pmf(low) <= 1e-6:
            acc += pmf(low)
            low += 1
        high, acc = reps, 0.0
        while acc + pmf(high) <= 1e-6:
            acc += pmf(high)
            high -= 1
        return low, high

    def test_simulated_violation_probability_matches_the_tail(self) -> None:
        """Seeded simulation of the one-variable program against the exact tail.

        ``N = 59``, ``eps = 0.05``, 4000 replications of ``max`` of 59
        uniforms: the count with ``1 - max > eps`` is ``Binomial(4000, q)``
        with ``q = 0.95^59`` (about 0.0485). It must lie inside the central
        band that leaves at most ``1e-6`` in each tail (up to ``2e-6`` in
        total for a random seed; the seed is fixed).
        """
        n, reps = 59, 4000
        q = 0.95**n
        rng = random.Random(20261205)
        count = sum(
            1 for _ in range(reps) if 1.0 - max(rng.random() for _ in range(n)) > 0.05
        )
        low, high = self._central_band(reps, q)
        self.assertTrue(low <= count <= high, (count, low, high))
        # the a-priori guarantee holds: the tail is below beta = 0.05
        self.assertLess(q, 0.05)

    def test_simulated_two_variable_program_matches_the_tail(self) -> None:
        """Seeded simulation of the interval program (``d = 2``) against the tail.

        ``N = 20`` uniforms, the shortest interval has ``V = 1 - (max - min)``;
        the count of ``V > 0.15`` in 4000 replications is
        ``Binomial(4000, q)`` with ``q`` the exact tail
        ``P(Binomial(20, 0.15) <= 1)``, in the same central band as above.
        """
        n, reps, eps = 20, 4000, Fraction(3, 20)
        q = float(_scenario_tail(n, 2, eps))
        rng = random.Random(20261206)
        count = 0
        for _ in range(reps):
            sample = [rng.random() for _ in range(n)]
            count += 1.0 - (max(sample) - min(sample)) > float(eps)
        low, high = self._central_band(reps, q)
        self.assertTrue(low <= count <= high, (count, low, high))
        self.assertAlmostEqual(
            scenario_confidence(n, 2, float(eps)), 1.0 - q, places=12
        )

    def test_wait_and_judge_root_satisfies_its_equation(self) -> None:
        """Campi and Garatti (2018, Theorem 2): the defining equation in Fraction.

        ``t = 1 - eps(k)`` is the root of ``beta / (N + 1) sum_{m=k}^{N}
        C(m, k) t^(m - k) - C(N, k) t^(N - k) = 0``. The residual is evaluated
        at the returned level (as an exact rational) relative to the size of
        the second term; ``eps(k)`` also increases with ``k``.
        """
        n, d, conf = 60, 4, 0.95
        beta = 1 - Fraction(conf)
        levels = []
        for k in range(d + 1):
            eps = scenario_posterior_violation_bound(n, k, d, conf)
            levels.append(eps)
            t = 1 - Fraction(eps)
            first = (
                beta
                / (n + 1)
                * sum(
                    (Fraction(math.comb(m, k)) * t ** (m - k) for m in range(k, n + 1)),
                    Fraction(0),
                )
            )
            second = Fraction(math.comb(n, k)) * t ** (n - k)
            self.assertLess(abs(float((first - second) / second)), 1e-9, k)
        self.assertEqual(levels, sorted(levels))
        self.assertTrue(all(0.0 < v < 1.0 for v in levels))

    def test_refusals(self) -> None:
        """Out-of-range counts and levels are refused."""
        with self.assertRaises(ValueError):
            scenario_confidence(0, 1, 0.1)
        with self.assertRaises(ValueError):
            scenario_confidence(10, 1, 1.0)
        with self.assertRaises(TypeError):
            scenario_confidence(10.0, 1, 0.1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            scenario_sample_size(0.1, 1.0, 2)
        with self.assertRaises(ValueError):
            scenario_posterior_violation_bound(10, 3, 2, 0.9)


# ---------------------------------------------------------------------------
# MR-12-06: benchmark harness records and the Dolan-More performance profile
# ---------------------------------------------------------------------------


def _dolan_more(costs: dict[str, list[Any]]) -> dict[str, list[Fraction | None]]:
    """Return the ratios ``r_(p,s) = t_(p,s) / min_s t_(p,s)`` from the definition.

    ``None`` stands for a failure and for a problem nobody solved (ratio
    infinity, written ``None`` here).
    """
    names = list(costs)
    count = len(costs[names[0]])
    out: dict[str, list[Fraction | None]] = {n: [] for n in names}
    for p in range(count):
        solved = [Fraction(costs[n][p]) for n in names if costs[n][p] is not None]
        best = min(solved) if solved else None
        for n in names:
            value = costs[n][p]
            out[n].append(
                None if value is None or best is None else Fraction(value) / best
            )
    return out


def _rho(ratios: list[Fraction | None], tau: Fraction) -> Fraction:
    """Return ``rho_s(tau) = |{p : r_(p,s) <= tau}| / n_p``."""
    return Fraction(sum(1 for r in ratios if r is not None and r <= tau), len(ratios))


class PerformanceProfileTests(unittest.TestCase):
    """MR-12-06 (part 1): ``numerics.performance_profile`` on a hand table.

    Definition of Dolan and More (2002): ``r_(p,s) = t_(p,s) / min_s t_(p,s)``
    and ``rho_s(tau) = |{p : r_(p,s) <= tau}| / n_p``; a failure has ratio
    infinity, so it never counts as solved at any ``tau``.

    The hand table (rows are solvers, columns problems, ``None`` a failure)::

        A: 1  2  4  -  3
        B: 2  2  2  5  9
        C: 4  1  8  10 3

    The best costs per problem are 1, 1, 2, 5, 3, so the ratios are
    A = (1, 2, 2, inf, 1), B = (2, 2, 1, 1, 3), C = (4, 1, 4, 2, 1).
    """

    TABLE: dict[str, list[Any]] = {
        "A": [1, 2, 4, None, 3],
        "B": [2, 2, 2, 5, 9],
        "C": [4, 1, 8, 10, 3],
    }

    def test_ratios_are_those_of_the_hand_table(self) -> None:
        """The ratio vectors equal the ones derived by hand."""
        profile = performance_profile(self.TABLE)
        expected = {
            "A": (1.0, 2.0, 2.0, math.inf, 1.0),
            "B": (2.0, 2.0, 1.0, 1.0, 3.0),
            "C": (4.0, 1.0, 4.0, 2.0, 1.0),
        }
        for index, solver in enumerate(profile.solvers):
            self.assertEqual(profile.ratios[index], expected[solver], solver)

    def test_profile_values_on_the_hand_table(self) -> None:
        """``rho_s(tau)`` at the breakpoints, from the hand table."""
        profile = performance_profile(self.TABLE)
        hand = {
            "A": {1: 2 / 5, 2: 4 / 5, 4: 4 / 5, 1000: 4 / 5},
            "B": {1: 2 / 5, 2: 4 / 5, 3: 1.0},
            "C": {1: 2 / 5, 2: 3 / 5, 3: 3 / 5, 4: 1.0},
        }
        for solver, row in hand.items():
            for tau, value in row.items():
                self.assertAlmostEqual(profile.value(solver, tau), value, places=14)
        self.assertEqual(profile.value("A", 0.5), 0.0)
        self.assertEqual(profile.wins("A"), 2 / 5)
        self.assertEqual(profile.solved_fraction("A"), 4 / 5)
        self.assertEqual(profile.solved_fraction("B"), 1.0)
        self.assertEqual(profile.tau_at("C", 0.6), 2.0)
        self.assertEqual(profile.tau_at("A", 1.0), math.inf)

    def test_random_tables_agree_with_the_definition(self) -> None:
        """Seeded random tables with ties and failures, in ``Fraction``."""
        rng = random.Random(20261205)
        for _ in range(25):
            solvers = rng.randint(2, 4)
            problems_count = rng.randint(3, 12)
            table = {
                f"s{i}": [
                    None if rng.random() < 0.2 else rng.randint(1, 9)
                    for _ in range(problems_count)
                ]
                for i in range(solvers)
            }
            profile = performance_profile(table)
            ratios = _dolan_more(table)
            for index, solver in enumerate(profile.solvers):
                ours = ratios[solver]
                for p, r in enumerate(ours):
                    got = profile.ratios[index][p]
                    if r is None:
                        self.assertEqual(got, math.inf)
                    else:
                        self.assertAlmostEqual(got, float(r), places=14)
                taus = {Fraction(1)} | {r for r in ours if r is not None}
                taus |= {r - Fraction(1, 1000) for r in taus} | {Fraction(7, 2)}
                for tau in taus:
                    self.assertAlmostEqual(
                        profile.value(solver, float(tau)),
                        float(_rho(ours, tau)),
                        places=14,
                        msg=(table, solver, tau),
                    )

    def test_area_is_the_step_function_integral_derived_by_hand(self) -> None:
        """``area`` with ``tau_max = 4`` equals the exact integral, by hand.

        The area is ``(1/L) int_0^L rho_s(2^t) dt`` with ``L = log2 4 = 2``.
        ``rho`` is a step function of ``t = log2 tau``; its jumps are at the
        logarithms of the ratios of the hand table (``log2 3`` for B).

        * A: ``rho = 2/5`` on ``[0, 1)`` and ``4/5`` on ``[1, 2]``, so
          ``(2/5 + 4/5) / 2 = 0.6``.
        * B: ``2/5`` on ``[0, 1)``, ``4/5`` on ``[1, log2 3)``, ``1`` on
          ``[log2 3, 2]``, so ``(2/5 + 4/5 (log2 3 - 1) + (2 - log2 3)) / 2``.
        * C: ``2/5`` on ``[0, 1)``, ``3/5`` on ``[1, 2)`` (ratios 1, 1, 2, 4,
          4 give the value at ``tau = 2`` as 3/5), and the jump to 1 is at
          ``t = 2``, so ``(2/5 + 3/5) / 2 = 0.5``.
        """
        profile = performance_profile(self.TABLE)
        log3 = math.log2(3.0)
        hand = {
            "A": 0.6,
            "B": (0.4 + 0.8 * (log3 - 1.0) + 1.0 * (2.0 - log3)) / 2.0,
            "C": 0.5,
        }
        self.assertAlmostEqual(hand["B"], 0.6415037499278844, places=14)
        for solver, value in hand.items():
            self.assertAlmostEqual(
                profile.area(solver, 4.0), value, places=14, msg=solver
            )

    def test_a_failure_is_never_better_than_a_success(self) -> None:
        """Replacing A's failure by a huge cost cannot lower the failure count.

        A failed run is ``None``/``inf``/``NaN``; all three forms give the same
        profile, and a finite huge cost eventually counts as solved while the
        failure never does.
        """
        base = performance_profile(self.TABLE)
        for failure in (math.inf, math.nan):
            table = {k: list(v) for k, v in self.TABLE.items()}
            table["A"][3] = failure
            again = performance_profile(table)
            self.assertEqual(again.ratios, base.ratios)
        table = {k: list(v) for k, v in self.TABLE.items()}
        table["A"][3] = 10**6
        huge = performance_profile(table)
        self.assertEqual(huge.solved_fraction("A"), 1.0)
        self.assertEqual(base.value("A", 1e12), 4 / 5)

    def test_nonpositive_or_ragged_tables_are_refused(self) -> None:
        """Zero cost, ragged rows and an empty table raise."""
        with self.assertRaises(ValueError):
            performance_profile({"A": [1, 0], "B": [1, 2]})
        with self.assertRaises(ValueError):
            performance_profile({"A": [1, 2], "B": [1]})
        with self.assertRaises(ValueError):
            performance_profile({})


def _toy_problem(key: str = "toy") -> Any:
    """Return a harness problem with a known reference and a cost counter."""
    return problems.Problem(
        key=key,
        category="reliability",
        title="toy",
        description="one quantity with a known reference",
        reference_note="exact by construction",
        build=lambda seed: problems.Instance(problems.CostCounter()),
        references=lambda seed: {"Pf": problems.Reference(0.25)},
        error_kinds={"Pf": "relative"},
    )


def _toy_method(
    name: str, cost: int, value: float, se: float | None, deterministic: bool = False
) -> Any:
    """Return a method that spends ``cost`` evaluations and reports ``value``."""

    def run(instance: Any, seed: int, sizes: Any, problem: Any) -> Any:
        instance.model.evaluations += cost
        return methods.MethodOutput({"Pf": methods.Estimate(value, se)})

    return methods.Method(name, "reliability", run, deterministic=deterministic)


def _failing(instance: Any, seed: int, sizes: Any, problem: Any) -> Any:
    """Spend two evaluations, then fail like a buggy method."""
    instance.model.evaluations += 2
    raise RuntimeError("deliberate failure")


class BenchmarkHarnessRecordTests(unittest.TestCase):
    """MR-12-06 (part 2): ``benchmarks.harness`` records feed a profile.

    The harness reads the evaluation cost from the model counter, so a method
    cannot under-report it; a raising method becomes a ``failed`` record that
    still carries the cost spent. The records of three toy methods on two toy
    problems are turned into a cost table and a performance profile, whose
    ratios are checked against the definition.
    """

    SIZES = {"seeds": {"reliability": 3}}

    def _records(self) -> list[Any]:
        suite = (
            _toy_method("cheap", 10, 0.26, 0.01),
            _toy_method("dear", 40, 0.25, 0.01),
            methods.Method("broken", "reliability", _failing),
            _toy_method("exact", 5, 0.25, None, deterministic=True),
        )
        return harness.run_benchmarks(
            (_toy_problem("toy-1"), _toy_problem("toy-2")), suite, self.SIZES
        )

    def test_costs_errors_and_status_are_recorded_exactly(self) -> None:
        """Cost, error, z and coverage of every record equal the hand values."""
        records = self._records()
        by_method: dict[str, list[Any]] = {}
        for record in records:
            by_method.setdefault(record["method"], []).append(record)
        # 2 problems: stochastic methods run 3 seeds, the deterministic one 1
        self.assertEqual(len(by_method["cheap"]), 6)
        self.assertEqual(len(by_method["exact"]), 2)
        self.assertEqual(len(by_method["broken"]), 6)
        for record in by_method["cheap"]:
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["evaluations"], 10)
            self.assertAlmostEqual(record["abs_error"], 0.01, places=15)
            self.assertAlmostEqual(record["rel_error"], 0.04, places=14)
            self.assertAlmostEqual(record["z"], 1.0, places=12)
            self.assertTrue(record["covered"])
            self.assertGreaterEqual(record["wall_time_s"], 0.0)
        for record in by_method["dear"]:
            self.assertEqual(record["evaluations"], 40)
            self.assertEqual(record["abs_error"], 0.0)
        for record in by_method["broken"]:
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["evaluations"], 2)
            self.assertIn("RuntimeError: deliberate failure", record["error"])
        for record in by_method["exact"]:
            self.assertIsNone(record["z"])

    def test_summary_counts_runs_and_failures(self) -> None:
        """``aggregate`` reports ok, failed and the mean cost per method."""
        records = self._records()
        summary = harness.aggregate(
            records, (_toy_problem("toy-1"), _toy_problem("toy-2"))
        )
        rows = {(r["problem"], r["method"]): r for r in summary}
        broken = rows[("toy-1", "broken")]
        self.assertEqual((broken["ok"], broken["failed"], broken["runs"]), (0, 3, 3))
        cheap = rows[("toy-1", "cheap")]
        self.assertEqual((cheap["ok"], cheap["failed"]), (3, 0))
        self.assertEqual(cheap["evaluations"], 10.0)

    def test_records_give_the_performance_profile_of_the_hand_costs(self) -> None:
        """Mean cost per (method, problem), failures as ``None``, then a profile.

        Hand costs: cheap 10, dear 40, exact 5, broken fails on both problems.
        Ratios per problem: exact 1, cheap 2, dear 8, broken infinity; hence
        ``rho_exact(1) = 1``, ``rho_cheap(1) = 0``, ``rho_cheap(2) = 1``,
        ``rho_dear(4) = 0``, ``rho_dear(8) = 1`` and ``rho_broken = 0``.
        """
        problems_used = (_toy_problem("toy-1"), _toy_problem("toy-2"))
        records = self._records()
        summary = harness.aggregate(records, problems_used)
        table: dict[str, list[Any]] = {}
        for row in summary:
            cost = row["evaluations"] if row["ok"] else None
            table.setdefault(row["method"], []).append(cost)
        profile = performance_profile(table)
        self.assertEqual(profile.value("exact", 1.0), 1.0)
        self.assertEqual(profile.value("cheap", 1.0), 0.0)
        self.assertEqual(profile.value("cheap", 2.0), 1.0)
        self.assertEqual(profile.value("dear", 4.0), 0.0)
        self.assertEqual(profile.value("dear", 8.0), 1.0)
        self.assertEqual(profile.value("broken", 1e9), 0.0)
        self.assertEqual(profile.solved_fraction("broken"), 0.0)

    def test_skipped_runs_say_why(self) -> None:
        """A skip rule produces a ``skipped`` record with its reason."""
        skipping = methods.Method(
            "skipper",
            "reliability",
            _failing,
            skip=lambda problem, sizes: "budget exceeded",
        )
        records = harness.run_benchmarks((_toy_problem(),), (skipping,), self.SIZES)
        self.assertTrue(records)
        for record in records:
            self.assertEqual(record["status"], "skipped")
            self.assertIn("budget", record["notes"][0])
            self.assertEqual(record["evaluations"], 0)


# ---------------------------------------------------------------------------
# MR-13-02: campaign ledger, dataset manifests, checkpoint executor
# ---------------------------------------------------------------------------


def _sha(obj: object, *, ascii_only: bool = True) -> str:
    """Return the SHA-256 hex digest of the canonical JSON of ``obj``.

    Canonical JSON: sorted keys, no whitespace, no ``NaN``; this is the rule
    the campaign record documents. It is written out here with ``json`` and
    ``hashlib`` only.
    """
    text = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=ascii_only,
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _event_digest(event: dict[str, Any], previous: str) -> str:
    """Return the digest of one campaign event from its documented fields."""
    return _sha(
        {
            "sequence": event["sequence"],
            "kind": event["kind"],
            "before": event["state_before"],
            "after": event["state_after"],
            "payload": event["payload"],
            "previous": previous,
        }
    )


def _rechain(data: dict[str, Any]) -> dict[str, Any]:
    """Recompute every chain, head and evidence hash of a saved record.

    This is what an editor who knows the rule can do; it models an attacker
    who keeps the record internally consistent.
    """
    previous = "0" * 64
    for event in data["events"]:
        event["previous_sha256"] = previous
        event["event_sha256"] = _event_digest(event, previous)
        previous = event["event_sha256"]
    data["head_sha256"] = previous
    data["evidence_sha256"] = _sha(
        [
            [e["sequence"], e["kind"], _sha(e["payload"])]
            for e in data["events"]
            if e["kind"] in ("plan", "ingest", "reclassify", "amend")
        ]
    )
    return data


class CampaignLedgerTests(unittest.TestCase):
    """MR-13-02 (part 1): the campaign record is a hash chain that replays.

    The chain rule is recomputed here from the saved JSON with ``json`` and
    ``hashlib``: ``event_sha256`` is the SHA-256 of the canonical JSON of the
    event fields and the previous hash (zeros for the first event); the
    configuration hash covers ``config``; the evidence hash covers the plan,
    ingest, reclassify and amend payload hashes in order; each ingested raw
    file has its own content hash.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """Drive one campaign to the calibration stage."""
        cls.campaign = drive(fresh(), "calibrate")
        cls.text = cls.campaign.to_json()

    def test_chain_configuration_evidence_and_content_hashes(self) -> None:
        """Every stored hash equals the independent recomputation."""
        data = json.loads(self.text)
        previous = "0" * 64
        for event in data["events"]:
            self.assertEqual(event["previous_sha256"], previous)
            self.assertEqual(event["event_sha256"], _event_digest(event, previous))
            previous = event["event_sha256"]
        self.assertEqual(data["head_sha256"], previous)
        self.assertEqual(self.campaign.head_sha256, previous)
        self.assertEqual(data["config_sha256"], _sha(data["config"]))
        rechained = _rechain(json.loads(self.text))
        self.assertEqual(rechained["evidence_sha256"], data["evidence_sha256"])
        ingested = [e for e in data["events"] if e["kind"] == "ingest"]
        self.assertTrue(ingested)
        for event in ingested:
            payload = event["payload"]
            self.assertEqual(
                payload["content_sha256"],
                hashlib.sha256(payload["raw_csv"].encode("utf-8")).hexdigest(),
            )

    def test_round_trip_is_byte_identical_and_keeps_every_hash(self) -> None:
        """``from_json(to_json(c)).to_json()`` is the same text."""
        resumed = ExperimentCampaign.from_json(self.text)
        self.assertEqual(resumed.to_json(), self.text)
        self.assertEqual(resumed.head_sha256, self.campaign.head_sha256)
        self.assertEqual(resumed.evidence_sha256(), self.campaign.evidence_sha256())

    def test_the_record_is_append_only(self) -> None:
        """Earlier events keep their hash when the campaign goes on."""
        early = drive(fresh(), "plan")
        before = [e.event_sha256 for e in early.events]
        drive(early, "calibrate")
        after = [e.event_sha256 for e in early.events]
        self.assertEqual(after[: len(before)], before)
        self.assertGreater(len(after), len(before))
        self.assertIsInstance(early.events, tuple)

    def test_edited_raw_data_is_refused_even_when_every_hash_is_repaired(self) -> None:
        """The raw content hash catches an edit that re-chains the record."""
        data = json.loads(self.text)
        for event in data["events"]:
            if event["kind"] == "ingest":
                event["payload"]["raw_csv"] += "\n"
        _rechain(data)
        with self.assertRaises(CampaignIntegrityError) as caught:
            ExperimentCampaign.from_json(json.dumps(data))
        self.assertIn("raw data hash", str(caught.exception))

    def test_dropped_swapped_and_edited_events_are_refused(self) -> None:
        """Structural damage is refused by the chain."""
        base = json.loads(self.text)
        dropped = json.loads(self.text)
        del dropped["events"][2]
        swapped = json.loads(self.text)
        swapped["events"][1], swapped["events"][2] = (
            swapped["events"][2],
            swapped["events"][1],
        )
        edited = json.loads(self.text)
        edited["events"][2]["payload"]["description"] = "changed"
        wrong_head = json.loads(self.text)
        wrong_head["head_sha256"] = "1" * 64
        wrong_config = json.loads(self.text)
        wrong_config["config"]["seed"] = base["config"]["seed"] + 1
        for name, bad in (
            ("dropped", dropped),
            ("swapped", swapped),
            ("edited", edited),
            ("head", wrong_head),
            ("config", wrong_config),
        ):
            with self.assertRaises(CampaignIntegrityError, msg=name):
                ExperimentCampaign.from_json(json.dumps(bad))

    def test_a_fully_rechained_edit_is_accepted_but_changes_the_head(self) -> None:
        """Limit of a hash chain: tamper evidence needs an external anchor.

        An editor who recomputes every hash of an event that no replay check
        reads (here the planned cost) produces a record that loads. Its head
        hash differs from the original, so comparing the head with a copy
        stored elsewhere detects it. The record documents a hash chain, not an
        authenticated log. This test documents that scope (a documented limitation
        of the module, not a required behaviour): if an external anchor is added
        later, the test is to be replaced by one that expects a refusal.
        """
        data = json.loads(self.text)
        for event in data["events"]:
            if event["kind"] == "plan":
                event["payload"]["planned_cost"] = 0.01
        _rechain(data)
        forged = ExperimentCampaign.from_json(json.dumps(data))
        self.assertNotEqual(forged.head_sha256, self.campaign.head_sha256)
        self.assertEqual(forged.head_sha256, data["head_sha256"])

    def test_dataset_manifest_digest_is_recorded_in_the_ingest_event(self) -> None:
        """A manifest-checked ingest stores the independently computed digest."""
        campaign = planned_campaign()
        plan = dict(campaign.plans()[-1])
        schema = (
            "record_id",
            "run_id",
            "reference",
            "indication",
            "unit",
            "independent_unit",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = make_manifest(root, csv_text(csv_rows(plan)))
            digest = "sha256:" + _sha(manifest.as_dict(), ascii_only=False)
            campaign.ingest_manifest(
                manifest,
                root,
                plan_id=plan["plan_id"],
                schema=schema,
                expected_digest=digest,
            )
        record = campaign.events[-1].payload["dataset"]
        self.assertEqual(record["manifest_digest"], digest)
        raw = campaign.events[-1].payload["raw_csv"]
        self.assertEqual(
            record["file_sha256"], hashlib.sha256(raw.encode("utf-8")).hexdigest()
        )
        self.assertEqual(
            ExperimentCampaign.from_json(campaign.to_json()).to_json(),
            campaign.to_json(),
        )
        # a pinned digest of another manifest is refused
        again = planned_campaign()
        plan2 = dict(again.plans()[-1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = make_manifest(root, csv_text(csv_rows(plan2)))
            with self.assertRaises(CampaignInputError):
                again.ingest_manifest(
                    manifest,
                    root,
                    plan_id=plan2["plan_id"],
                    schema=schema,
                    expected_digest="sha256:" + "0" * 64,
                )


class DatasetManifestTests(unittest.TestCase):
    """MR-13-02 (part 2): dataset manifests, digests and file verification."""

    def setUp(self) -> None:
        """Create a temporary directory."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        plan_campaign = planned_campaign()
        plan = dict(plan_campaign.plans()[-1])
        self.text = csv_text(csv_rows(plan))
        self.manifest = make_manifest(self.root, self.text)

    def test_digest_is_the_sha256_of_the_canonical_text(self) -> None:
        """``digest()`` and the digest inside ``to_json()`` are recomputed."""
        expected = "sha256:" + _sha(self.manifest.as_dict(), ascii_only=False)
        self.assertEqual(self.manifest.digest(), expected)
        document = json.loads(self.manifest.to_json())
        stored = document.pop("manifest_digest")
        self.assertEqual(stored, expected)
        self.assertEqual("sha256:" + _sha(document, ascii_only=False), expected)

    def test_round_trip_and_every_edit_changes_the_digest(self) -> None:
        """JSON round trip is exact; a changed field fails the stored digest."""
        again = DatasetManifest.from_json(self.manifest.to_json())
        self.assertEqual(again, self.manifest)
        self.assertEqual(again.to_json(), self.manifest.to_json())
        document = json.loads(self.manifest.to_json())
        for key, value in (
            ("dataset_id", "other"),
            ("license_note", "changed"),
            ("parser_version", "2"),
        ):
            bad = dict(document)
            bad[key] = value
            with self.assertRaises(ValueError, msg=key):
                DatasetManifest.from_json(json.dumps(bad))
        bad = dict(document)
        bad["files"] = [
            dict(document["files"][0], size=document["files"][0]["size"] + 1)
        ]
        with self.assertRaises(ValueError):
            DatasetManifest.from_json(json.dumps(bad))

    def test_file_entries_agree_with_hashlib(self) -> None:
        """Size and SHA-256 of the raw file are those of the bytes."""
        raw = (self.root / "raw.csv").read_bytes()
        entry = self.manifest.files[0]
        self.assertEqual(entry.size, len(raw))
        self.assertEqual(entry.sha256, hashlib.sha256(raw).hexdigest())
        report = self.manifest.verify(self.root)
        self.assertEqual((report.files_checked, report.bytes_checked), (1, len(raw)))
        self.assertEqual(report.manifest_digest, self.manifest.digest())
        self.assertEqual(self.manifest.read_verified(self.root), raw)

    def test_changed_truncated_missing_and_escaping_files_are_refused(self) -> None:
        """Every kind of file damage raises ``ManifestVerificationError``."""
        path = self.root / "raw.csv"
        raw = path.read_bytes()
        flipped = bytes([raw[0] ^ 1]) + raw[1:]
        for label, data in (
            ("flip", flipped),
            ("truncate", raw[:-1]),
            ("grow", raw + b"x"),
        ):
            path.write_bytes(data)
            with self.assertRaises(ManifestVerificationError, msg=label):
                self.manifest.verify(self.root)
            with self.assertRaises(ManifestVerificationError, msg=label):
                self.manifest.read_verified(self.root)
        path.unlink()
        with self.assertRaises(ManifestVerificationError):
            self.manifest.verify(self.root)
        path.write_bytes(raw)
        self.manifest.verify(self.root)
        for bad in ("../raw.csv", "/abs.csv", "a\\b.csv", "C:/x.csv", "a/../b"):
            with self.assertRaises(ValueError, msg=bad):
                RawFile(bad, 1, "0" * 64)

    def test_cache_key_follows_the_bytes_and_ignores_descriptive_text(self) -> None:
        """``derived_cache_key(root=...)`` changes with the file, not the licence."""
        import dataclasses

        key = derived_cache_key(self.manifest, {"a": 1}, root=self.root)
        relicensed = dataclasses.replace(self.manifest, license_note="another note")
        self.assertEqual(derived_cache_key(relicensed, {"a": 1}, root=self.root), key)
        self.assertNotEqual(
            derived_cache_key(self.manifest, {"a": 2}, root=self.root), key
        )
        path = self.root / "raw.csv"
        raw = path.read_bytes()
        path.write_bytes(raw.replace(b"R001", b"R00X", 1))
        self.assertNotEqual(
            derived_cache_key(self.manifest, {"a": 1}, root=self.root), key
        )
        # the manifest alone still gives the old key: it was not edited
        self.assertEqual(derived_cache_key(self.manifest, {"a": 1}), key)


def _block_task(index: int, stream: Any) -> list[float]:
    """Return three draws of the block stream plus the block seed."""
    generator = stream.generator()
    return [float(stream.seed % 1000), generator.random(), generator.random()]


class CheckpointExecutorTests(unittest.TestCase):
    """MR-13-02 (part 3): ``foundations.run_blocks`` with a checkpoint.

    Block ``i`` uses the stream of ``derive_seed(root_seed, 'block', i)``; a
    checkpoint stores each result with the digest of its canonical JSON and
    a digest of the whole manifest. The tests recompute those digests with
    ``json`` and ``hashlib``, cancel a run midway, resume it, and compare
    with an uninterrupted run.
    """

    ROOT_SEED = 20261205
    BLOCKS = 7

    def setUp(self) -> None:
        """Create a temporary directory."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "run.json"

    def test_block_streams_follow_the_documented_seed_rule(self) -> None:
        """The seed a block sees is ``derive_seed(root, 'block', i)``."""
        seen: dict[int, int] = {}

        def task(index: int, stream: Any) -> int:
            seen[index] = stream.seed
            return index

        run = run_blocks(task, self.BLOCKS, root_seed=self.ROOT_SEED)
        self.assertEqual(run.results, tuple(range(self.BLOCKS)))
        for index in range(self.BLOCKS):
            self.assertEqual(seen[index], derive_seed(self.ROOT_SEED, "block", index))
        self.assertEqual(len(set(seen.values())), self.BLOCKS)

    def test_checkpoint_digests_equal_the_independent_recomputation(self) -> None:
        """Block digests and the manifest digest, from the stored file."""
        run = run_blocks(
            _block_task,
            self.BLOCKS,
            root_seed=self.ROOT_SEED,
            checkpoint=self.path,
            config_digest="cfg-m40",
        )
        document = json.loads(self.path.read_text(encoding="utf-8"))
        body = {k: v for k, v in document.items() if k != "manifest_digest"}
        self.assertEqual(
            document["manifest_digest"], "sha256:" + _sha(body, ascii_only=False)
        )
        self.assertEqual(document["config_digest"], "cfg-m40")
        self.assertEqual(document["root_seed"], self.ROOT_SEED)
        self.assertEqual(
            sorted(document["blocks"], key=int), [str(i) for i in range(self.BLOCKS)]
        )
        for index in range(self.BLOCKS):
            entry = document["blocks"][str(index)]
            self.assertEqual(
                entry["digest"], "sha256:" + _sha(entry["result"], ascii_only=False)
            )
            self.assertEqual(run.block_digests[index], entry["digest"])  # type: ignore[index]
            self.assertEqual(entry["result"], list(run.results[index]))

    def test_cancelled_run_resumes_and_equals_the_uninterrupted_run(self) -> None:
        """Cancel after 3 blocks, resume: only 4 blocks are computed again."""
        full = run_blocks(
            _block_task,
            self.BLOCKS,
            root_seed=self.ROOT_SEED,
            checkpoint=self.path.with_name("full.json"),
            config_digest="cfg-m40",
        )
        calls: list[int] = []

        def counting(index: int, stream: Any) -> list[float]:
            calls.append(index)
            return _block_task(index, stream)

        with self.assertRaises(BlockRunCancelled) as caught:
            run_blocks(
                counting,
                self.BLOCKS,
                root_seed=self.ROOT_SEED,
                checkpoint=self.path,
                config_digest="cfg-m40",
                cancel=lambda: len(calls) >= 3,
            )
        self.assertEqual(caught.exception.finished, (0, 1, 2))
        self.assertEqual(caught.exception.unfinished, (3, 4, 5, 6))
        self.assertEqual(calls, [0, 1, 2])
        resumed = run_blocks(
            counting,
            self.BLOCKS,
            root_seed=self.ROOT_SEED,
            checkpoint=self.path,
            config_digest="cfg-m40",
        )
        self.assertEqual(calls, [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(resumed.resumed, (0, 1, 2))
        self.assertEqual(resumed.computed, (3, 4, 5, 6))
        self.assertEqual(resumed.results, full.results)
        self.assertEqual(resumed.block_digests, full.block_digests)
        # a complete checkpoint computes nothing
        calls.clear()
        again = run_blocks(
            counting,
            self.BLOCKS,
            root_seed=self.ROOT_SEED,
            checkpoint=self.path,
            config_digest="cfg-m40",
        )
        self.assertEqual(calls, [])
        self.assertEqual(again.resumed, tuple(range(self.BLOCKS)))
        self.assertEqual(again.results, full.results)

    def test_thread_executor_gives_the_serial_results(self) -> None:
        """Results do not depend on the executor or the worker count."""
        serial = run_blocks(_block_task, self.BLOCKS, root_seed=self.ROOT_SEED)
        threaded = run_blocks(
            _block_task,
            self.BLOCKS,
            root_seed=self.ROOT_SEED,
            executor="thread",
            workers=3,
        )
        self.assertEqual(threaded.results, serial.results)
        self.assertEqual(threaded.block_digests, serial.block_digests)

    def test_a_checkpoint_of_another_run_is_refused(self) -> None:
        """Changed seed, configuration or block count raise ``CheckpointError``."""
        run_blocks(
            _block_task,
            self.BLOCKS,
            root_seed=self.ROOT_SEED,
            checkpoint=self.path,
            config_digest="cfg-m40",
        )
        for kwargs in (
            {"root_seed": self.ROOT_SEED + 1, "config_digest": "cfg-m40"},
            {"root_seed": self.ROOT_SEED, "config_digest": "cfg-other"},
        ):
            with self.assertRaises(CheckpointError, msg=str(kwargs)):
                run_blocks(_block_task, self.BLOCKS, checkpoint=self.path, **kwargs)
        with self.assertRaises(CheckpointError):
            run_blocks(
                _block_task,
                self.BLOCKS + 1,
                root_seed=self.ROOT_SEED,
                checkpoint=self.path,
                config_digest="cfg-m40",
            )
        with self.assertRaises(ValueError):
            run_blocks(
                _block_task, 3, root_seed=1, checkpoint=self.path, config_digest=""
            )

    def test_an_edited_stored_result_is_refused_on_resume(self) -> None:
        """A changed result fails its digest, with or without the file digest."""
        run_blocks(
            _block_task,
            self.BLOCKS,
            root_seed=self.ROOT_SEED,
            checkpoint=self.path,
            config_digest="cfg-m40",
        )
        document = json.loads(self.path.read_text(encoding="utf-8"))
        document["blocks"]["3"]["result"][1] += 0.125
        self.path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(CheckpointError):
            run_blocks(
                _block_task,
                self.BLOCKS,
                root_seed=self.ROOT_SEED,
                checkpoint=self.path,
                config_digest="cfg-m40",
            )
        del document["manifest_digest"]
        document["manifest_digest"] = "sha256:" + _sha(
            {k: v for k, v in document.items() if k != "manifest_digest"},
            ascii_only=False,
        )
        self.path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(CheckpointError) as caught:
            run_blocks(
                _block_task,
                self.BLOCKS,
                root_seed=self.ROOT_SEED,
                checkpoint=self.path,
                config_digest="cfg-m40",
            )
        self.assertIn("digest", str(caught.exception))
