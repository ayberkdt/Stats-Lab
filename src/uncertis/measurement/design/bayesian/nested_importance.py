"""Laplace importance sampling for the inner loop of the nested gain.

Experimental.

:func:`uncertis.measurement.design.nested_monte_carlo_eig` estimates the expected
information gain of a design for ``y_j = g(theta; d_j) + e_j``, ``e_j ~
N(0, s_j^2)``, ``theta ~ N(m, S)``, with, for each outer pair ``(theta_n,
y_n)``, an inner mean of the likelihood over fresh *prior* draws. When the
data are informative the likelihood is concentrated in a small part of the
prior and that mean is dominated by a few draws, so the logarithm of the
inner mean is biased upward by a large amount. This module replaces the
prior draws of the inner loop by draws from a Gaussian proposal fitted to the
posterior of the outer reading. Every formula is derived here and checked by
an independent route in the tests; no source was read for it.

Laplace proposal (EQ-MEAS-DES-100). For the reading ``y`` the mode ``t`` of
the posterior is found by damped Gauss-Newton steps on

``f(theta) = |(y - g(theta)) / s|^2 / 2 + (theta - m)' S^-1 (theta - m) / 2``

from the prior mean, and the proposal is ``N(t, a H^-1)`` with ``H = S^-1 +
J' R^-1 J`` at ``t`` (``J`` the Jacobian of the design predictions, ``R =
diag(s_j^2)``) and a widening factor ``a >= 1`` (default 1). The proposal is
a function of the outer reading only, so every proposal is valid, whether or
not the iteration converged; a poor proposal costs efficiency, never bias.

Importance estimate of the evidence (EQ-MEAS-DES-101). With ``theta_m ~ q``
independent, ``w_m = L(theta_m) p(theta_m) / q(theta_m)``, ``L(theta) =
exp(-|(y - g(theta)) / s|^2 / 2)``, the mean of the ``w_m`` is unbiased for
the evidence ``Z(y) = E_p[L(theta)]`` (the Gaussian constants of the
likelihood cancel in the gain). The weights normalised to sum one give the
effective sample size ``1 / sum w~_m^2`` as a diagnostic. In a
linear-Gaussian model ``q`` is the posterior, ``p L / q`` equals ``Z`` for
every ``theta``, and the estimate is exact for any ``M >= 1``.

Gain estimator (EQ-MEAS-DES-102). The term of the nested estimator is
``ln L(theta_n) - ln mean_m w_m`` with the same outer draws and inner
standard normal coordinates as the plain estimator, so the two are paired by
common random numbers. With the proposal equal to the prior (``q = p``) the
weights are ``L(theta_m)`` and the estimate equals
:func:`~uncertis.measurement.design.nested_monte_carlo_eig` bit for bit.

Studies (EQ-MEAS-DES-103). :func:`importance_reduction_study` repeats the
estimator over independent seeded streams for each proposal and reports the
mean, the bias against a reference gain when one is given, the variance with
the standard error of its logarithm and the variance ratio to the first
proposal.

Main entry points:
    ``laplace_proposal``: the Gaussian proposal of one reading.
    ``importance_evidence``: the weighted inner estimate of the evidence.
    ``nested_eig_importance``: the nested gain with an importance inner loop.
    ``importance_reduction_study``: bias and variance over seeded repetitions.

Assumptions:
    Scalar observations with independent Gaussian noise, a Gaussian prior and
    a forward model that is finite on the region the proposals visit, as in
    :class:`~uncertis.measurement.design.NonlinearExperimentModel`.

Common pitfalls:
    - The estimate of the evidence is unbiased, its logarithm is not; the
      upward bias of the gain stays, smaller as the proposal approaches the
      posterior.
    - A proposal narrower than the posterior in some direction (a
      multimodal or heavy-tailed posterior) gives weights of infinite
      variance; widen it with ``inflation`` and read the effective sample
      size.
    - The reduction ratios hold for the model, design and budget measured,
      not as a rate.

Layer: ``design`` (5).

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-TIERNEY-KADANE-1986], [REF-OWEN-2013], [REF-HUAN-MARZOUK-2013],
    [REF-RAINFORTH-ETAL-2018]. These general references were not read for
    this module; every formula above is derived here and checked by an
    independent route in the tests.

"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement.design._shared import log_mean_exp as _log_mean_exp
from uncertis.measurement.design.bayesian._shared import plain_normals as _plain_normals
from uncertis.measurement.design.bayesian.nested_control import _log_variance_se
from uncertis.measurement.design.bayesian.nonlinear import (
    NonlinearExperimentModel,
    _check_design,
    _log_kernel,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    cholesky,
    inverse_spd,
    log_det_spd,
    solve_lower,
)

__all__ = [
    "ImportanceEigEstimate",
    "ImportanceReductionRow",
    "ImportanceReductionStudy",
    "InnerEvidence",
    "LaplaceProposal",
    "importance_evidence",
    "importance_reduction_study",
    "laplace_proposal",
    "nested_eig_importance",
    "prior_proposal",
]

GradientFunction = Callable[[Vector, float], Sequence[float]]

_LOG_TWO_PI = math.log(2.0 * math.pi)
_PROPOSALS = ("prior", "laplace")


@dataclass(frozen=True, slots=True)
class LaplaceProposal:
    """A Gaussian proposal for the inner loop of one outer reading.

    Attributes:
        mean: Proposal mean (the posterior mode for a Laplace proposal).
        covariance: Proposal covariance.
        factor: Lower Cholesky factor of ``covariance``.
        log_det: ``ln det covariance``.
        iterations: Gauss-Newton iterations used (0 for the prior).
        converged: Whether the Newton decrement fell below the tolerance.
        evaluations: Predictions of the whole design spent on the fit.

    References:
        [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

    """

    mean: Vector
    covariance: Matrix
    factor: Matrix
    log_det: float
    iterations: int
    converged: bool
    evaluations: int

    @_equation("EQ-MEAS-DES-101")
    def log_density(self, theta: Sequence[float]) -> float:
        """Return the log density of the proposal at ``theta``.

        Args:
            theta: Parameter vector.

        Returns:
            ``-p ln(2 pi) / 2 - ln det C / 2 - |L^-1 (theta - mean)|^2 / 2``.

        References:
            [EQ-MEAS-DES-101].

        """
        diff = tuple(t - m for t, m in zip(theta, self.mean, strict=True))
        whitened = solve_lower(self.factor, diff)
        return (
            -0.5 * len(diff) * _LOG_TWO_PI
            - 0.5 * self.log_det
            - 0.5 * math.fsum(v * v for v in whitened)
        )

    @_equation("EQ-MEAS-DES-101")
    def draw(self, z: Sequence[float]) -> Vector:
        """Map standard normal coordinates to a proposal draw.

        Args:
            z: Standard normal coordinates of length ``p``.

        Returns:
            ``mean + L z``, evaluated as
            :meth:`~uncertis.measurement.design.NonlinearExperimentModel` draws a prior
            sample, so that the prior proposal reproduces its draws.

        References:
            [EQ-MEAS-DES-101].

        """
        return tuple(
            self.mean[i] + sum(self.factor[i][j] * z[j] for j in range(i + 1))
            for i in range(len(self.factor))
        )


@dataclass(frozen=True, slots=True)
class InnerEvidence:
    """The importance estimate of the evidence of one reading.

    Attributes:
        log_evidence: ``ln mean_m w_m`` with the likelihood kernel of the
            nested estimator (no Gaussian constants).
        effective_sample_size: ``1 / sum w~_m^2`` for the normalised weights.
        log_weights: ``ln w_m`` of the inner draws.

    References:
        [EQ-MEAS-DES-101]. No mathematical equation is evaluated.

    """

    log_evidence: float
    effective_sample_size: float
    log_weights: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ImportanceEigEstimate:
    """A nested gain estimate with an importance inner loop.

    Attributes:
        value: Estimate in nats.
        standard_error: Standard error over the outer samples (it omits the
            bias).
        proposal: ``"prior"`` or ``"laplace"``.
        outer_samples: Outer samples.
        inner_samples: Inner draws per outer sample.
        mean_effective_sample_size: Mean over outer samples of the effective
            sample size of the inner weights.
        minimum_effective_sample_size: Smallest effective sample size.
        converged_fraction: Share of Laplace fits whose iteration converged
            (1 for the prior).
        model_evaluations: Predictions of the design, counting the fits.
        terms: The outer terms, in draw order.

    References:
        [EQ-MEAS-DES-102]. No mathematical equation is evaluated.

    """

    value: float
    standard_error: float
    proposal: str
    outer_samples: int
    inner_samples: int
    mean_effective_sample_size: float
    minimum_effective_sample_size: float
    converged_fraction: float
    model_evaluations: int
    terms: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ImportanceReductionRow:
    """One proposal of an importance study.

    Attributes:
        name: Proposal name.
        repetitions: Number of repetitions.
        mean: Mean estimate.
        mean_mcse: Standard error of the mean.
        bias: Mean minus the reference gain, or ``None`` without one.
        variance: Variance of the estimate over repetitions.
        log_variance_se: Standard error of the logarithm of the variance.
        variance_ratio: Variance divided by that of the first proposal.
        log_ratio_se: Standard error of the logarithm of the ratio.
        mean_effective_sample_size: Mean of the per-run mean effective sample
            size.
        evaluations: Predictions of the design per estimate.

    References:
        [EQ-MEAS-DES-103]. No mathematical equation is evaluated.

    """

    name: str
    repetitions: int
    mean: float
    mean_mcse: float
    bias: float | None
    variance: float
    log_variance_se: float
    variance_ratio: float
    log_ratio_se: float
    mean_effective_sample_size: float
    evaluations: int


@dataclass(frozen=True, slots=True)
class ImportanceReductionStudy:
    """Rows of an importance study with its settings.

    Attributes:
        rows: One row per proposal.
        outer: Outer samples per estimate.
        inner: Inner draws per outer sample.
        reference: Reference gain, or ``None``.

    References:
        [EQ-MEAS-DES-103]. No mathematical equation is evaluated.

    """

    rows: tuple[ImportanceReductionRow, ...]
    outer: int
    inner: int
    reference: float | None


@_equation("EQ-MEAS-DES-100")
def _gaussian_proposal(
    mean: Vector, covariance: Matrix, iterations: int, converged: bool, evaluations: int
) -> LaplaceProposal:
    """Build a proposal object from a mean and a covariance.

    Args:
        mean: Mean vector.
        covariance: SPD covariance.
        iterations: Iterations spent.
        converged: Convergence flag.
        evaluations: Predictions spent.

    Returns:
        The proposal with its Cholesky factor and log determinant.

    References:
        [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

    """
    factor = cholesky(covariance)
    return LaplaceProposal(
        mean,
        covariance,
        factor,
        log_det_spd(covariance),
        iterations,
        converged,
        evaluations,
    )


@_equation("EQ-MEAS-DES-102")
@_scientific_method("uncertis.prior_proposal", operation="stats.sampling.proposal")
def prior_proposal(model: NonlinearExperimentModel) -> LaplaceProposal:
    """Return the prior of ``model`` as a proposal.

    Args:
        model: Experiment model.

    Returns:
        The proposal ``N(m, S)``; importance weights with it are the plain
        likelihoods.

    Raises:
        TypeError: If ``model`` has the wrong type.

    References:
        [EQ-MEAS-DES-102]. The prior proposal gives the plain estimator.

    """
    if not isinstance(model, NonlinearExperimentModel):
        raise TypeError("model must be a NonlinearExperimentModel")
    return _gaussian_proposal(model.prior_mean, model.prior_covariance, 0, True, 0)


class _Predictor:
    """Counted predictions and Jacobians of a model at one design.

    Attributes:
        model: Experiment model.
        points: Design points.
        gradient: Optional analytic gradient ``(theta, d) -> (dg/dtheta_i)``.
        step: Relative central-difference step.
        count: Predictions of the whole design spent so far.

    References:
        [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

    """

    @_equation("EQ-MEAS-DES-100")
    def __init__(
        self,
        model: NonlinearExperimentModel,
        points: Vector,
        gradient: GradientFunction | None,
        step: float,
    ) -> None:
        """Store the model, the design and the derivative rule.

        Args:
            model: Experiment model.
            points: Design points.
            gradient: Optional analytic gradient.
            step: Relative central-difference step.

        References:
            [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

        """
        self.model = model
        self.points = points
        self.gradient = gradient
        self.step = step
        self.count = 0

    @_equation("EQ-MEAS-DES-100")
    def predict(self, theta: Vector) -> Vector:
        """Return the predictions of the design and count them.

        Args:
            theta: Parameter.

        Returns:
            ``(g(theta; d_j))_j``.

        References:
            [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

        """
        self.count += 1
        return self.model._predict(theta, self.points)

    @_equation("EQ-MEAS-DES-100")
    def jacobian(self, theta: Vector) -> list[list[float]]:
        """Return the Jacobian of the design predictions.

        Args:
            theta: Parameter.

        Returns:
            ``J[j][i] = dg_j / dtheta_i``, analytic when a gradient was given
            and by central differences otherwise.

        Raises:
            ValueError: If an analytic gradient has the wrong length.

        References:
            [EQ-MEAS-DES-100]. The central difference is classical.

        """
        p = len(theta)
        m = len(self.points)
        if self.gradient is not None:
            rows = []
            for d in self.points:
                row = [
                    require_finite_real(v, name="gradient")
                    for v in self.gradient(theta, d)
                ]
                if len(row) != p:
                    raise ValueError("gradient must return one value per parameter")
                rows.append(row)
            return rows
        jac = [[0.0] * p for _ in range(m)]
        for i in range(p):
            delta = self.step * max(1.0, abs(theta[i]))
            up = (*theta[:i], theta[i] + delta, *theta[i + 1 :])
            dn = (*theta[:i], theta[i] - delta, *theta[i + 1 :])
            g_up = self.predict(up)
            g_dn = self.predict(dn)
            for j in range(m):
                jac[j][i] = (g_up[j] - g_dn[j]) / (2.0 * delta)
        return jac


@_equation("EQ-MEAS-DES-100")
def _objective(
    theta: Vector,
    y: Vector,
    inverse: Vector,
    mean: Vector,
    precision: Matrix,
    predictor: _Predictor,
) -> float:
    """Return the negative log posterior kernel ``f(theta)``.

    Args:
        theta: Parameter.
        y: Reading.
        inverse: ``1 / s_j``.
        mean: Prior mean.
        precision: Prior precision.
        predictor: Counted predictor.

    Returns:
        ``|(y - g) / s|^2 / 2 + (theta - m)' S^-1 (theta - m) / 2``.

    References:
        [EQ-MEAS-DES-100].

    """
    fit = -_log_kernel(y, predictor.predict(theta), inverse)
    diff = [t - m for t, m in zip(theta, mean, strict=True)]
    prior = 0.5 * math.fsum(
        diff[a] * precision[a][b] * diff[b]
        for a in range(len(diff))
        for b in range(len(diff))
    )
    return fit + prior


@_equation("EQ-MEAS-DES-100")
def _gauss_newton_system(
    theta: Vector,
    y: Vector,
    inverse: Vector,
    mean: Vector,
    precision: Matrix,
    predictor: _Predictor,
) -> tuple[Matrix, Vector]:
    """Return the Gauss-Newton matrix and the gradient of ``f``.

    Args:
        theta: Parameter.
        y: Reading.
        inverse: ``1 / s_j``.
        mean: Prior mean.
        precision: Prior precision.
        predictor: Counted predictor.

    Returns:
        ``(H, grad)`` with ``H = S^-1 + J' R^-1 J`` and ``grad = S^-1 (theta
        - m) - J' R^-1 (y - g)``.

    References:
        [EQ-MEAS-DES-100].

    """
    p = len(theta)
    g = predictor.predict(theta)
    jac = predictor.jacobian(theta)
    m = len(y)
    diff = [t - mu for t, mu in zip(theta, mean, strict=True)]
    hessian = tuple(
        tuple(
            precision[a][b]
            + math.fsum(
                jac[j][a] * jac[j][b] * inverse[j] * inverse[j] for j in range(m)
            )
            for b in range(p)
        )
        for a in range(p)
    )
    grad = tuple(
        math.fsum(precision[a][b] * diff[b] for b in range(p))
        - math.fsum(
            jac[j][a] * inverse[j] * inverse[j] * (y[j] - g[j]) for j in range(m)
        )
        for a in range(p)
    )
    return hessian, grad


@_equation("EQ-MEAS-DES-100")
@_source("REF-TIERNEY-KADANE-1986", where=None, relation="background")
@_scientific_method(
    "uncertis.laplace_proposal", operation="stats.inference.laplace_approximation"
)
def laplace_proposal(
    model: NonlinearExperimentModel,
    design: Sequence[float],
    y: Sequence[float],
    *,
    jacobian: GradientFunction | None = None,
    step: float = 1e-5,
    max_iterations: int = 50,
    tolerance: float = 1e-12,
    inflation: float = 1.0,
) -> LaplaceProposal:
    """Return the Laplace (Gaussian) proposal of the posterior of a reading.

    Damped Gauss-Newton steps from the prior mean minimise ``f`` (the
    negative log posterior kernel); the step is halved until ``f`` does not
    increase. The iteration stops when the Newton decrement ``grad' H^-1 grad
    / 2`` is at most ``tolerance``. The proposal is ``N(t, a H^-1)`` at the
    last point ``t`` with ``H = S^-1 + J' R^-1 J`` and ``a = inflation``.

    Args:
        model: Experiment model.
        design: Design points.
        y: Reading, one value per design point.
        jacobian: Optional analytic gradient ``(theta, d) -> dg/dtheta``;
            central differences with the relative ``step`` otherwise.
        step: Relative central-difference step.
        max_iterations: Iteration cap.
        tolerance: Newton-decrement tolerance.
        inflation: Factor ``a >= 1`` applied to the covariance.

    Returns:
        The :class:`LaplaceProposal`; ``converged`` tells whether the
        decrement fell below the tolerance.

    Raises:
        TypeError: If ``model`` has the wrong type.
        ValueError: For a wrong reading length, a non-positive step or
            tolerance, ``inflation < 1`` or a non-finite prediction at the
            prior mean.

    Equation:
        [EQ-MEAS-DES-100].

    References:
        [EQ-MEAS-DES-100], [REF-TIERNEY-KADANE-1986] (not read for this
        function; the construction is derived here).

    """
    points = _check_design(model, design)
    data = tuple(require_finite_real(v, name="y") for v in y)
    if len(data) != len(points):
        raise ValueError("y must have one value per design point")
    h = require_finite_real(step, name="step")
    tol = require_finite_real(tolerance, name="tolerance")
    a = require_finite_real(inflation, name="inflation")
    if h <= 0.0 or tol <= 0.0:
        raise ValueError("step and tolerance must be positive")
    if a < 1.0:
        raise ValueError("inflation must be at least 1")
    cap = require_non_negative_integer(max_iterations, name="max_iterations")
    predictor = _Predictor(model, points, jacobian, h)
    inverse = tuple(1.0 / s for s in model._scales(points))
    mean = model.prior_mean
    precision = inverse_spd(model.prior_covariance)
    theta: Vector = mean
    value = _objective(theta, data, inverse, mean, precision, predictor)
    converged = False
    iterations = 0
    hessian, grad = _gauss_newton_system(
        theta, data, inverse, mean, precision, predictor
    )
    while True:
        newton = inverse_spd(hessian)
        direction = tuple(
            -math.fsum(newton[r][c] * grad[c] for c in range(len(grad)))
            for r in range(len(grad))
        )
        decrement = -0.5 * math.fsum(
            g * d for g, d in zip(grad, direction, strict=True)
        )
        if decrement <= tol:
            converged = True
            break
        if iterations >= cap:
            break
        scale = 1.0
        accepted = False
        for _ in range(40):
            trial = tuple(t + scale * d for t, d in zip(theta, direction, strict=True))
            try:
                trial_value = _objective(
                    trial, data, inverse, mean, precision, predictor
                )
            except ValueError:
                trial_value = math.inf
            if trial_value <= value:
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        iterations += 1
        theta, value = trial, trial_value
        hessian, grad = _gauss_newton_system(
            theta, data, inverse, mean, precision, predictor
        )
    covariance = inverse_spd(hessian)
    covariance = tuple(
        tuple(
            a * 0.5 * (covariance[i][j] + covariance[j][i]) for j in range(len(theta))
        )
        for i in range(len(theta))
    )
    return _gaussian_proposal(theta, covariance, iterations, converged, predictor.count)


@_equation("EQ-MEAS-DES-101")
@_source(
    "REF-OWEN-2013",
    where="Section 9.1, Eqs. (9.1)-(9.3)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the importance integration identity underlying the evidence "
        "estimate."
    ),
)
@_scientific_method(
    "uncertis.importance_evidence", operation="stats.inference.marginal_likelihood"
)
def importance_evidence(
    model: NonlinearExperimentModel,
    design: Sequence[float],
    y: Sequence[float],
    proposal: LaplaceProposal,
    draws: Sequence[Sequence[float]],
) -> InnerEvidence:
    """Return the importance estimate of the evidence of a reading.

    Args:
        model: Experiment model.
        design: Design points.
        y: Reading.
        proposal: Gaussian proposal.
        draws: Standard normal coordinates of the inner draws (length ``p``
            each, at least one); ``theta_m = mean + L z_m``.

    Returns:
        ``ln mean_m w_m`` with ``w_m = L(theta_m) p(theta_m) / q(theta_m)``,
        the effective sample size and the log weights. The mean of the
        weights is unbiased for ``E_p[L]``.

    Raises:
        TypeError: If ``model`` has the wrong type.
        ValueError: For an empty set of draws or a wrong reading length.

    Equation:
        [EQ-MEAS-DES-101].

    References:
        [EQ-MEAS-DES-101], [REF-OWEN-2013] (classical, not read for this
        function; the estimate is derived here).

    """
    points = _check_design(model, design)
    data = tuple(require_finite_real(v, name="y") for v in y)
    if len(data) != len(points) or not draws:
        raise ValueError(
            "y needs one value per design point and draws must be non-empty"
        )
    inverse = tuple(1.0 / s for s in model._scales(points))
    prior = _gaussian_proposal(model.prior_mean, model.prior_covariance, 0, True, 0)
    logs = []
    for z in draws:
        theta = proposal.draw(z)
        kernel = _log_kernel(data, model._predict(theta, points), inverse)
        logs.append(kernel + prior.log_density(theta) - proposal.log_density(theta))
    return _evidence_from_logs(logs)


@_equation("EQ-MEAS-DES-101")
def _evidence_from_logs(logs: Sequence[float]) -> InnerEvidence:
    """Return the evidence and the effective sample size of log weights.

    Args:
        logs: Log weights.

    Returns:
        :class:`InnerEvidence`.

    References:
        [EQ-MEAS-DES-101].

    """
    top = max(logs)
    shifted = [math.exp(v - top) for v in logs]
    total = math.fsum(shifted)
    ess = total * total / math.fsum(s * s for s in shifted)
    return InnerEvidence(_log_mean_exp(logs), ess, tuple(logs))


@_equation("EQ-DES-NOED-001")
@_equation("EQ-MEAS-DES-102")
@_scientific_method(
    "uncertis.nested_eig_importance",
    operation="measurement.design.nested_expected_information_gain",
)
def nested_eig_importance(
    model: NonlinearExperimentModel,
    design: Sequence[float],
    *,
    outer: int = 500,
    inner: int = 100,
    proposal: str = "laplace",
    jacobian: GradientFunction | None = None,
    step: float = 1e-5,
    inflation: float = 1.0,
    max_iterations: int = 50,
    seed: int | RandomStream | None = None,
) -> ImportanceEigEstimate:
    """Estimate the gain by nested Monte Carlo with an importance inner loop.

    The outer draws ``(theta_n, y_n)`` and the standard normal coordinates of the inner
    draws are those of :func:`~uncertis.measurement.design.nested_monte_carlo_eig` for
    the same seed (streams ``"theta"``, ``"noise"`` and ``("inner", n)``). The term of
    outer point ``n`` is ``ln L(theta_n) - ln mean_m w_nm`` with the weights of
    :func:`importance_evidence`; with ``proposal="prior"`` the weights are the
    likelihoods and the result equals the plain estimator exactly.

    Args:
        model: Experiment model.
        design: Design points.
        outer: Outer samples (at least 2).
        inner: Inner draws (at least 1).
        proposal: ``"laplace"`` (a fit per outer reading) or ``"prior"``.
        jacobian: Optional analytic gradient for the Laplace fit.
        step: Relative central-difference step of the fit.
        inflation: Covariance widening factor of the Laplace proposal.
        max_iterations: Gauss-Newton iteration cap.
        seed: Integer seed or stream.

    Returns:
        :class:`ImportanceEigEstimate`.

    Raises:
        TypeError: If ``model`` has the wrong type.
        ValueError: For invalid sizes, an unknown proposal or a non-finite
            prediction.

    Equation:
        [EQ-MEAS-DES-102].

    References:
        [EQ-MEAS-DES-102], [EQ-DES-NOED-001].

    """
    known_number(step, "step")
    known_number(inflation, "inflation")
    integer_at_least(max_iterations, "max_iterations", 0)
    points = _check_design(model, design)
    n_outer = require_non_negative_integer(outer, name="outer")
    n_inner = require_non_negative_integer(inner, name="inner")
    if n_outer < 2 or n_inner < 1:
        raise ValueError("outer must be at least 2 and inner at least 1")
    if proposal not in _PROPOSALS:
        raise ValueError(f"proposal must be one of {_PROPOSALS}")
    stream = resolve_stream(seed)
    factor = model._factor()
    scales = model._scales(points)
    inverse = tuple(1.0 / s for s in scales)
    p = model.dimension
    theta_rng = stream.child("theta").generator()
    noise_rng = stream.child("noise").generator()
    prior = prior_proposal(model)
    terms: list[float] = []
    sizes: list[float] = []
    converged = 0
    evaluations = 0
    for n in range(n_outer):
        theta = model._draw(factor, theta_rng)
        center = model._predict(theta, points)
        y = tuple(
            c + s * noise_rng.gauss(0.0, 1.0)
            for c, s in zip(center, scales, strict=True)
        )
        evaluations += 1
        if proposal == "laplace":
            q = laplace_proposal(
                model,
                points,
                y,
                jacobian=jacobian,
                step=step,
                max_iterations=max_iterations,
                inflation=inflation,
            )
            evaluations += q.evaluations
            converged += int(q.converged)
        else:
            q = prior
            converged += 1
        inner_rng = stream.child("inner", n).generator()
        draws = [_plain_normals(inner_rng, p) for _ in range(n_inner)]
        evaluations += n_inner
        evidence = importance_evidence(model, points, y, q, draws)
        terms.append(_log_kernel(y, center, inverse) - evidence.log_evidence)
        sizes.append(evidence.effective_sample_size)
    mean = math.fsum(terms) / n_outer
    error = statistics.stdev(terms) / math.sqrt(n_outer)
    return ImportanceEigEstimate(
        value=mean,
        standard_error=error,
        proposal=proposal,
        outer_samples=n_outer,
        inner_samples=n_inner,
        mean_effective_sample_size=math.fsum(sizes) / n_outer,
        minimum_effective_sample_size=min(sizes),
        converged_fraction=converged / n_outer,
        model_evaluations=evaluations * len(points),
        terms=tuple(terms),
    )


@_equation("EQ-MEAS-DES-096")
@_equation("EQ-MEAS-DES-103")
@_scientific_method(
    "uncertis.importance_reduction_study",
    operation="measurement.design.importance_inner_loop_study",
)
def importance_reduction_study(
    model: NonlinearExperimentModel,
    design: Sequence[float],
    *,
    outer: int = 40,
    inner: int = 8,
    repetitions: int = 30,
    proposals: Sequence[str] = ("prior", "laplace"),
    reference: float | None = None,
    jacobian: GradientFunction | None = None,
    inflation: float = 1.0,
    seed: int | RandomStream | None = None,
) -> ImportanceReductionStudy:
    """Measure the bias and variance of the importance inner loop over seeds.

    Each proposal is repeated on its own independent seeded streams
    ``seed / proposal / name / repetition / r``, so the variances are
    independent and the standard error of the log ratio applies.

    Args:
        model: Experiment model.
        design: Design points.
        outer: Outer samples per estimate.
        inner: Inner draws per outer sample.
        repetitions: Repetitions per proposal (at least 4).
        proposals: Proposal names; the first is the baseline of the ratios.
        reference: Reference gain for the bias, if known.
        jacobian: Optional analytic gradient for the Laplace fit.
        inflation: Covariance widening factor of the Laplace proposal.
        seed: Integer seed or stream.

    Returns:
        :class:`ImportanceReductionStudy`.

    Raises:
        ValueError: For fewer than four repetitions or an empty or unknown
            proposal list.

    Equation:
        [EQ-MEAS-DES-103].

    References:
        [EQ-MEAS-DES-103], [EQ-MEAS-DES-096].

    """
    reps = require_non_negative_integer(repetitions, name="repetitions")
    if reps < 4:
        raise ValueError("repetitions must be at least 4")
    names = tuple(proposals)
    if not names or any(name not in _PROPOSALS for name in names):
        raise ValueError(f"proposals must be a non-empty subset of {_PROPOSALS}")
    ref = (
        None if reference is None else require_finite_real(reference, name="reference")
    )
    stream = resolve_stream(seed)
    measured: dict[str, tuple[list[float], list[float], int]] = {}
    for name in names:
        values: list[float] = []
        sizes: list[float] = []
        evaluations = 0
        for r in range(reps):
            estimate = nested_eig_importance(
                model,
                design,
                outer=outer,
                inner=inner,
                proposal=name,
                jacobian=jacobian,
                inflation=inflation,
                seed=stream.child("proposal", name, "repetition", r),
            )
            values.append(estimate.value)
            sizes.append(estimate.mean_effective_sample_size)
            evaluations = estimate.model_evaluations
        measured[name] = (values, sizes, evaluations)
    base_values = measured[names[0]][0]
    base_variance = statistics.variance(base_values)
    base_se = _log_variance_se(base_values)
    rows = []
    for name, (values, sizes, evaluations) in measured.items():
        variance = statistics.variance(values)
        se = _log_variance_se(values)
        mean = math.fsum(values) / reps
        rows.append(
            ImportanceReductionRow(
                name=name,
                repetitions=reps,
                mean=mean,
                mean_mcse=math.sqrt(variance / reps),
                bias=None if ref is None else mean - ref,
                variance=variance,
                log_variance_se=se,
                variance_ratio=variance / base_variance,
                log_ratio_se=0.0 if name == names[0] else math.hypot(se, base_se),
                mean_effective_sample_size=math.fsum(sizes) / reps,
                evaluations=evaluations,
            )
        )
    return ImportanceReductionStudy(tuple(rows), outer, inner, ref)
