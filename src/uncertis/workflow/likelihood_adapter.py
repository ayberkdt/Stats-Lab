"""One likelihood adapter for inverse studies and measurement-aware design.

Experimental.

A parameterized :class:`~uncertis.measurement.MeasurementChain` is the
observation model of two consumers: :class:`~uncertis.workflow.InverseStudy`
(through :mod:`uncertis.workflow.chain_inverse`) and the measurement-aware
design functions of :mod:`uncertis.measurement.design`. This module builds both from one
object so that they cannot disagree [EQ-WF-CHAININV-002]:

- :class:`LikelihoodAdapter` holds the forward model ``G``, the Gaussian
  noise covariance ``Gamma`` of the chain and the Gaussian prior. Its
  :meth:`~LikelihoodAdapter.inverse_problem` is the existing
  :func:`~uncertis.workflow.chain_inverse_problem`; its
  :meth:`~LikelihoodAdapter.design_problem` is a
  :class:`~uncertis.measurement.design.MeasurementAwareDesignProblem` whose basis rows
  are the rows of the Jacobian ``J(theta0)`` and whose noise variances are the
  diagonal of ``Gamma``. The expected information gain of the design equals
  the information of the Laplace posterior of the inverse side in the
  linear-Gaussian case.
- :class:`NoiseInferenceProblem` treats noise parameters (a standard
  deviation, a covariance scale) as inference variables: the Gaussian
  likelihood carries the covariance ``Gamma(theta)`` and its log-determinant
  [EQ-WF-CHAININV-003]. ``InverseStudy`` holds ``Gamma`` fixed, so this
  problem has its own Newton MAP and Laplace covariance.
- :func:`coverage_study` repeats the inverse side on seeded synthetic data
  and reports the coverage of the Laplace intervals with its Monte Carlo
  standard error [EQ-WF-CHAININV-004].

The refusals of :mod:`uncertis.workflow.chain_inverse` stay: a clipper, a
quantizer or a hysteresis makes the latent map non-smooth, heteroscedastic
noise has a covariance that depends on ``G(theta)`` and an outlier mixture
is not Gaussian. A heteroscedastic stage has an exact likelihood
(:meth:`~uncertis.measurement.HeteroscedasticNoiseStage.log_likelihood`), but
an exact density is not a fixed covariance: the design side would need the
extra term of the Fisher information of a parameter-dependent covariance,
which this adapter does not supply.

Common pitfalls:
    - The design basis is the Jacobian at one point ``theta0``: for a
      nonlinear chain the gain is local and equals the Laplace information
      at ``theta0`` only to first order.
    - ``MeasurementAwareDesignProblem`` carries independent variances. A
      cross-channel chain is scored by
      :meth:`LikelihoodAdapter.expected_information_gain` with the full
      covariance, and :meth:`LikelihoodAdapter.design_problem` refuses it.
    - The Laplace information is read at the MAP of one data set. It
      equals the design gain only when the posterior covariance does not
      depend on the data (a response affine in the parameters).
    - A Bayesian interval has the nominal coverage averaged over the prior.
      :func:`coverage_study` draws the truth from the prior by default; a
      fixed truth measures the frequentist coverage, which a prior that
      shrinks toward the wrong place lowers.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-KAIPIO-SOMERSALO-2007], [REF-CHALONER-VERDINELLI-1995],
    [REF-JCGM-GUM-6-2020].

"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import seeded_generator
from uncertis.measurement import (
    CrossChannelNoiseStage,
    HeteroscedasticNoiseStage,
    HysteresisStage,
    MeasurementChain,
    NoiseStage,
    WhiteNoise,
    as_extended,
)
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    exact_design_information_gain,
    linear_gaussian_information_gain,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    cholesky,
    cholesky_solve,
    inverse_spd,
    log_det_spd,
)
from uncertis.workflow.chain_inverse import (
    ChainBuilder,
    ChainForwardModel,
    ChainInverseProblem,
    chain_inverse_problem,
    chain_noise_covariance,
)
from uncertis.workflow.inverse_study import InverseStudy

__all__ = [
    "CoverageStudy",
    "LikelihoodAdapter",
    "NoiseInferenceProblem",
    "NoiseMapEstimate",
    "coverage_study",
]

_LOG_TWO_PI = math.log(2.0 * math.pi)
_FD = 1e-4


@_equation("EQ-WF-CHAININV-002")
def _refuse(chain: MeasurementChain) -> None:
    """Refuse a chain whose likelihood cannot be a fixed Gaussian model.

    A hysteresis and a heteroscedastic stage are named with the status of
    their exact likelihood, because an exact likelihood is not enough for a
    fixed Gaussian covariance.

    Args:
        chain: A chain built at some parameter value.

    Raises:
        ValueError: If the chain has a hysteresis or heteroscedastic noise.

    References:
        [EQ-WF-CHAININV-002]. No mathematical equation is evaluated.

    """
    for stage in chain.stages:
        if isinstance(stage, HysteresisStage):
            status = as_extended(chain).likelihood_status(path_known=False)
            raise ValueError(
                "refused: hysteresis makes the latent map path dependent and "
                f"non-smooth in the parameters ({status.reason})"
            )
        if isinstance(stage, HeteroscedasticNoiseStage):
            raise ValueError(
                "refused: heteroscedastic noise has an exact likelihood but "
                "its covariance depends on G(theta), so there is no fixed "
                "noise covariance for the inverse or the design side"
            )


@_equation("EQ-WF-CHAININV-001")
@_equation("EQ-WF-CHAININV-002")
def _dense_noise(chain: MeasurementChain, n_values: int) -> Matrix:
    """Return the dense noise covariance of a chain's record.

    Args:
        chain: A chain whose last stage is white or cross-channel noise.
        n_values: Length of the flat record.

    Returns:
        ``Gamma`` as a tuple of rows.

    Raises:
        ValueError: If the noise is not a Gaussian with a covariance or the
            record does not fit the channels.

    References:
        [EQ-WF-CHAININV-002], [EQ-WF-CHAININV-001].

    """
    _refuse(chain)
    chain_noise_covariance(chain, n_values)
    stage = chain.stages[-1]
    if isinstance(stage, CrossChannelNoiseStage):
        c = stage.channels
        cov = stage.covariance
        return tuple(
            tuple(
                cov[i % c][j % c] if i // c == j // c else 0.0 for j in range(n_values)
            )
            for i in range(n_values)
        )
    assert isinstance(stage, NoiseStage) and isinstance(stage.model, WhiteNoise)
    var = stage.model.sigma**2
    return tuple(
        tuple(var if i == j else 0.0 for j in range(n_values)) for i in range(n_values)
    )


@_equation("EQ-WF-CHAININV-002")
def _diagonal(matrix: Matrix) -> Vector | None:
    """Return the diagonal of a matrix, or ``None`` if it has off-diagonals.

    Args:
        matrix: Square matrix.

    Returns:
        The diagonal when every off-diagonal entry is zero.

    References:
        [EQ-WF-CHAININV-002]. No mathematical equation is evaluated.

    """
    n = len(matrix)
    if any(matrix[i][j] != 0.0 for i in range(n) for j in range(n) if i != j):
        return None
    return tuple(matrix[i][i] for i in range(n))


@_equation("EQ-WF-CHAININV-002")
def _prior_arguments(
    prior_mean: Sequence[float], prior_sd: Sequence[float]
) -> tuple[Vector, Vector]:
    """Validate and return the prior mean and standard deviations.

    Args:
        prior_mean: Prior mean of ``theta``.
        prior_sd: Positive prior standard deviations.

    Returns:
        The two vectors.

    Raises:
        ValueError: If the lengths differ or a deviation is not positive.

    References:
        [EQ-WF-CHAININV-002]. No mathematical equation is evaluated.

    """
    mean = as_vector(prior_mean, name="prior_mean")
    sd = as_vector(prior_sd, name="prior_sd")
    if not mean or len(sd) != len(mean) or any(not s > 0.0 for s in sd):
        raise ValueError("prior_sd must be positive with the length of prior_mean")
    return mean, sd


class LikelihoodAdapter:
    """One observation model for the inverse study and the design problem.

    The Jacobian and the covariance that the design functions consume are
    the ones of :class:`~uncertis.workflow.chain_inverse.ChainForwardModel`
    and the noise stage of the chain that the inverse study consumes.

    References:
        [EQ-WF-CHAININV-002].

    """

    @_equation("EQ-WF-CHAININV-002")
    def __init__(
        self,
        build: ChainBuilder,
        q: Sequence[float],
        *,
        prior_mean: Sequence[float],
        prior_sd: Sequence[float],
        dt: float = 1.0,
        step: float = 1e-6,
    ) -> None:
        """Build the forward model, the noise covariance and the prior.

        Args:
            build: Function from ``theta`` to a chain: deterministic smooth
                stages first, a white or cross-channel Gaussian noise stage
                last.
            q: Quantity values of the record.
            prior_mean: Prior mean of ``theta``.
            prior_sd: Positive prior standard deviations (independent).
            dt: Sampling interval.
            step: Relative finite-difference step of the Jacobian.

        Raises:
            ValueError: If the chain is refused (clipping, quantization,
                hysteresis, heteroscedastic or mixture noise), a length
                disagrees or the prior is invalid.

        References:
            [EQ-WF-CHAININV-002]. No mathematical equation is evaluated.

        """
        mean, sd = _prior_arguments(prior_mean, prior_sd)
        chain = build(mean)
        _refuse(chain)
        self._build = build
        self._q = as_vector(q, name="q")
        self._dt = dt
        self._step = step
        self._mean = mean
        self._sd = sd
        self._forward = ChainForwardModel(
            build, len(mean), q, dt, step=step, check_at=mean
        )
        self._noise = _dense_noise(chain, len(self._q))
        for i, spread in enumerate(sd):
            shifted = list(mean)
            shifted[i] += spread
            if _dense_noise(build(tuple(shifted)), len(self._q)) != self._noise:
                raise ValueError(
                    f"the noise covariance depends on parameter {i}: use "
                    "NoiseInferenceProblem for noise parameters"
                )

    @property
    @_equation("EQ-WF-CHAININV-002")
    def forward(self) -> ChainForwardModel:
        """Return the forward model shared by both sides.

        Returns:
            The :class:`ChainForwardModel`.

        References:
            [EQ-WF-CHAININV-002]. No mathematical equation is evaluated.

        """
        return self._forward

    @property
    @_equation("EQ-WF-CHAININV-002")
    def noise_matrix(self) -> Matrix:
        """Return the dense noise covariance ``Gamma`` of the record.

        Returns:
            ``m`` rows of length ``m``.

        References:
            [EQ-WF-CHAININV-002]. No mathematical equation is evaluated.

        """
        return self._noise

    @property
    @_equation("EQ-WF-CHAININV-002")
    def prior_mean(self) -> Vector:
        """Return the prior mean of ``theta``.

        Returns:
            The vector.

        References:
            [EQ-WF-CHAININV-002]. No mathematical equation is evaluated.

        """
        return self._mean

    @property
    @_equation("EQ-WF-CHAININV-002")
    def prior_covariance(self) -> Matrix:
        """Return the prior covariance ``diag(t^2)``.

        Returns:
            The diagonal matrix as rows.

        References:
            [EQ-WF-CHAININV-002].

        """
        n = len(self._sd)
        return tuple(
            tuple(self._sd[i] ** 2 if i == j else 0.0 for j in range(n))
            for i in range(n)
        )

    @_equation("EQ-WF-CHAININV-001")
    @_equation("EQ-WF-CHAININV-002")
    def jacobian(self, theta: Sequence[float] | None = None) -> tuple[Vector, ...]:
        """Return the Jacobian ``J(theta)`` of the latent prediction.

        Args:
            theta: Parameters; the prior mean when omitted.

        Returns:
            ``m`` rows of length ``n``.

        References:
            [EQ-WF-CHAININV-001], [EQ-WF-CHAININV-002].

        """
        point = self._mean if theta is None else as_vector(theta, name="theta")
        return self._forward.jacobian(point)

    @_equation("EQ-MEAS-NOISE-006")
    @_equation("EQ-WF-CHAININV-002")
    def simulate(self, theta: Sequence[float], rng: random.Random) -> Vector:
        """Simulate a record with the chain that the study consumes.

        Args:
            theta: True parameters.
            rng: Seeded generator owned by the caller.

        Returns:
            The recorded values for the adapter's quantities.

        References:
            [EQ-WF-CHAININV-002], [EQ-MEAS-NOISE-006].

        """
        chain = self._build(tuple(theta))
        return tuple(chain.simulate(self._q, self._dt, rng).output)

    @_equation("EQ-WF-CHAININV-002")
    def noise_variances(self) -> Vector | None:
        """Return the diagonal of ``Gamma`` when the noise is independent.

        Returns:
            The variances, or ``None`` for a cross-channel covariance.

        References:
            [EQ-WF-CHAININV-002]. No mathematical equation is evaluated.

        """
        return _diagonal(self._noise)

    @_equation("EQ-WF-CHAININV-001")
    @_equation("EQ-WF-CHAININV-002")
    def inverse_problem(self, data: Sequence[float]) -> ChainInverseProblem:
        """Return the inverse side: the problem ``InverseStudy`` consumes.

        Args:
            data: Recorded values, one per entry of ``q``.

        Returns:
            The :class:`~uncertis.workflow.ChainInverseProblem`.

        Raises:
            ValueError: If the data length differs from ``q``.

        References:
            [EQ-WF-CHAININV-002], [EQ-WF-CHAININV-001].

        """
        return chain_inverse_problem(
            self._build,
            self._q,
            data,
            prior_mean=self._mean,
            prior_sd=self._sd,
            dt=self._dt,
            step=self._step,
        )

    @_equation("EQ-MEAS-DES-003")
    @_equation("EQ-WF-CHAININV-002")
    def design_problem(
        self, theta: Sequence[float] | None = None
    ) -> MeasurementAwareDesignProblem:
        """Return the design side: candidates are the records' samples.

        Candidate ``k`` is the sample ``k`` of the record; its basis row is
        row ``k`` of ``J(theta)`` and its noise variance is ``Gamma_kk``.

        Args:
            theta: Point of linearization; the prior mean when omitted.

        Returns:
            The :class:`~uncertis.measurement.design.MeasurementAwareDesignProblem`.

        Raises:
            ValueError: If the noise covariance is not diagonal.

        References:
            [EQ-WF-CHAININV-002], [EQ-MEAS-DES-003].

        """
        variances = self.noise_variances()
        if variances is None:
            raise ValueError(
                "a MeasurementAwareDesignProblem carries independent noise "
                "variances: use expected_information_gain for a cross-channel "
                "covariance"
            )
        rows = self.jacobian(theta)

        def basis(point: Vector) -> Sequence[float]:
            """Return the Jacobian row of the sample ``point[0]``.

            References:
                [EQ-WF-CHAININV-002].

            """
            return rows[int(point[0])]

        def variance(point: Vector) -> float:
            """Return the noise variance of the sample ``point[0]``.

            References:
                [EQ-WF-CHAININV-002].

            """
            return variances[int(point[0])]

        return MeasurementAwareDesignProblem(
            tuple((float(k),) for k in range(len(rows))), basis, variance
        )

    @_equation("EQ-OED-EIG-LIN-001")
    @_equation("EQ-WF-CHAININV-002")
    def design_information_gain(self, theta: Sequence[float] | None = None) -> float:
        """Return the expected information gain through the design problem.

        All samples of the record are the runs of the design.

        Args:
            theta: Point of linearization; the prior mean when omitted.

        Returns:
            ``1/2 log det(I + Sigma0 J' Gamma^-1 J)`` in nats, computed by
            :func:`uncertis.measurement.design.exact_design_information_gain`.

        Raises:
            ValueError: If the noise covariance is not diagonal.

        References:
            [EQ-WF-CHAININV-002], [EQ-OED-EIG-LIN-001].

        """
        problem = self.design_problem(theta)
        runs = tuple((float(k),) for k in range(len(self._q)))
        return exact_design_information_gain(problem, runs, self.prior_covariance).joint

    @_equation("EQ-OED-EIG-LIN-001")
    @_equation("EQ-WF-CHAININV-002")
    def expected_information_gain(self, theta: Sequence[float] | None = None) -> float:
        """Return the expected information gain with the full covariance.

        Args:
            theta: Point of linearization; the prior mean when omitted.

        Returns:
            ``1/2 log det(I + Sigma0 J' Gamma^-1 J)`` in nats, for a white
            or a cross-channel noise.

        References:
            [EQ-WF-CHAININV-002], [EQ-OED-EIG-LIN-001].

        """
        return linear_gaussian_information_gain(
            self.jacobian(theta),
            self.prior_covariance,
            noise_covariance=self._noise,
        )

    @_equation("EQ-INV-LAPX-003")
    @_equation("EQ-WF-CHAININV-002")
    def laplace_covariance(self, study: InverseStudy) -> Matrix:
        """Return the Laplace posterior covariance of a study as a matrix.

        Args:
            study: A study of :meth:`inverse_problem` after ``map()`` and
                ``laplace()``.

        Returns:
            ``n`` rows: the covariance action on the unit vectors.

        Raises:
            ValueError: If the study has no Laplace stage.

        References:
            [EQ-WF-CHAININV-002], [EQ-INV-LAPX-003].

        """
        laplace = study.latest("laplace").result
        n = len(self._mean)
        columns = []
        for i in range(n):
            unit = [0.0] * n
            unit[i] = 1.0
            columns.append(laplace.covariance_action(unit))
        return tuple(
            tuple(0.5 * (columns[j][i] + columns[i][j]) for j in range(n))
            for i in range(n)
        )

    @_equation("EQ-INV-LAPX-003")
    @_equation("EQ-WF-CHAININV-002")
    def laplace_information_gain(self, study: InverseStudy) -> float:
        """Return the information of the Laplace posterior of a study.

        Args:
            study: A study of :meth:`inverse_problem` after ``map()`` and
                ``laplace()`` with a threshold small enough to keep every
                direction.

        Returns:
            ``1/2 (log det Sigma0 - log det Sigma_post)`` in nats, the
            information gain from the prior to the Laplace posterior.

        References:
            [EQ-WF-CHAININV-002], [EQ-INV-LAPX-003].

        """
        post = self.laplace_covariance(study)
        return 0.5 * (log_det_spd(self.prior_covariance) - log_det_spd(post))


# ---------------------------------------------------------------------------
# Noise parameters as inference variables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseMapEstimate:
    """The MAP of a noise-parameter inference with its Laplace covariance.

    Attributes:
        theta: The MAP point.
        log_posterior: Unnormalized log-posterior at the MAP.
        gradient_norm: Largest absolute entry of the gradient there.
        iterations: Newton iterations used.
        converged: Whether the stopping rule was met.
        covariance: Laplace covariance ``(-Hessian)^-1`` (rows).

    References:
        [EQ-WF-CHAININV-003].

    """

    theta: Vector
    log_posterior: float
    gradient_norm: float
    iterations: int
    converged: bool
    covariance: Matrix

    @_equation("EQ-WF-CHAININV-003")
    def standard_deviations(self) -> Vector:
        """Return the Laplace marginal standard deviations.

        Returns:
            ``sqrt`` of the diagonal of the covariance.

        References:
            [EQ-WF-CHAININV-003].

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(len(self.theta)))

    @_equation("EQ-WF-CHAININV-003")
    @_equation("EQ-WF-CHAININV-004")
    def intervals(self, level: float = 0.95) -> tuple[tuple[float, float], ...]:
        """Return the central Laplace intervals of every parameter.

        Args:
            level: Probability content in ``(0, 1)``.

        Returns:
            ``(lower, upper)`` per parameter.

        Raises:
            ValueError: If the level is not in ``(0, 1)``.

        References:
            [EQ-WF-CHAININV-003], [EQ-WF-CHAININV-004].

        """
        z = _normal_quantile(level)
        return tuple(
            (t - z * s, t + z * s)
            for t, s in zip(self.theta, self.standard_deviations(), strict=True)
        )


@_equation("EQ-WF-CHAININV-004")
def _normal_quantile(level: float) -> float:
    """Return the two-sided normal quantile of a probability content.

    Args:
        level: Content in ``(0, 1)``.

    Returns:
        ``z`` with ``P(|Z| <= z) = level``.

    Raises:
        ValueError: If the level is not in ``(0, 1)``.

    References:
        [EQ-WF-CHAININV-004].

    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    return statistics.NormalDist().inv_cdf(0.5 + 0.5 * level)


class NoiseInferenceProblem:
    """Posterior of the chain parameters and the noise parameters together.

    The chain builder maps ``theta`` (physical and noise parameters) to a
    chain whose noise stage may depend on ``theta``. The log-likelihood is
    the normalized Gaussian density including the log-determinant of the
    covariance, so a noise parameter is identified by the data
    [EQ-WF-CHAININV-003].

    References:
        [EQ-WF-CHAININV-003].

    """

    @_equation("EQ-WF-CHAININV-003")
    def __init__(
        self,
        build: ChainBuilder,
        q: Sequence[float],
        data: Sequence[float],
        *,
        prior_mean: Sequence[float],
        prior_sd: Sequence[float],
        dt: float = 1.0,
        step: float = 1e-6,
    ) -> None:
        """Store the builder, the data and the Gaussian prior.

        Args:
            build: Function from ``theta`` to a chain with a white or
                cross-channel Gaussian noise stage last.
            q: Quantity values of the record.
            data: Recorded values, one per entry of ``q``.
            prior_mean: Prior mean of ``theta``.
            prior_sd: Positive prior standard deviations (independent).
            dt: Sampling interval.
            step: Relative step of the Jacobian of the latent map.

        Raises:
            ValueError: If the chain is refused, a length disagrees or the
                prior is invalid.

        References:
            [EQ-WF-CHAININV-003]. No mathematical equation is evaluated.

        """
        mean, sd = _prior_arguments(prior_mean, prior_sd)
        chain = build(mean)
        _refuse(chain)
        self._build = build
        self._q = as_vector(q, name="q")
        self._y = as_vector(data, name="data")
        if len(self._q) != len(self._y):
            raise ValueError("data and q must have the same length")
        self._dt = dt
        self._mean = mean
        self._sd = sd
        self._forward = ChainForwardModel(
            build, len(mean), q, dt, step=step, check_at=mean
        )
        _dense_noise(chain, len(self._y))

    @property
    @_equation("EQ-WF-CHAININV-003")
    def dimension(self) -> int:
        """Return the number of parameters, noise parameters included.

        Returns:
            ``n``.

        References:
            [EQ-WF-CHAININV-003]. No mathematical equation is evaluated.

        """
        return len(self._mean)

    @_equation("EQ-WF-CHAININV-003")
    def noise_matrix(self, theta: Sequence[float]) -> Matrix:
        """Return the dense covariance ``Gamma(theta)``.

        Args:
            theta: Parameters.

        Returns:
            The covariance of the chain built at ``theta``.

        References:
            [EQ-WF-CHAININV-003].

        """
        return _dense_noise(self._build(tuple(theta)), len(self._y))

    @_equation("EQ-WF-CHAININV-003")
    def log_likelihood(self, theta: Sequence[float]) -> float:
        """Return the normalized Gaussian log-likelihood at ``theta``.

        Args:
            theta: Parameters.

        Returns:
            ``-1/2 r' Gamma^-1 r - 1/2 log det Gamma - (m/2) log(2 pi)``
            with ``r = y - G(theta)``.

        Raises:
            ValueError: If the chain at ``theta`` is invalid (for example a
                non-positive standard deviation).

        References:
            [EQ-WF-CHAININV-003].

        """
        point = tuple(theta)
        mean = self._forward.value(point)
        residual = tuple(y - g for y, g in zip(self._y, mean, strict=True))
        lower = cholesky(self.noise_matrix(point))
        solved = cholesky_solve(lower, residual)
        quad = math.fsum(r * s for r, s in zip(residual, solved, strict=True))
        log_det = 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))
        return -0.5 * (quad + log_det + len(self._y) * _LOG_TWO_PI)

    @_equation("EQ-WF-CHAININV-003")
    def log_prior(self, theta: Sequence[float]) -> float:
        """Return the normalized Gaussian log-prior at ``theta``.

        Args:
            theta: Parameters.

        Returns:
            ``sum_i [-(theta_i - m_i)^2 / (2 t_i^2) - log t_i - log(2 pi)/2]``.

        References:
            [EQ-WF-CHAININV-003].

        """
        return math.fsum(
            -((t - m) ** 2) / (2.0 * s * s) - math.log(s) - 0.5 * _LOG_TWO_PI
            for t, m, s in zip(theta, self._mean, self._sd, strict=True)
        )

    @_equation("EQ-WF-CHAININV-003")
    def log_posterior(self, theta: Sequence[float]) -> float:
        """Return the unnormalized log-posterior at ``theta``.

        Args:
            theta: Parameters.

        Returns:
            The log-likelihood plus the log-prior.

        References:
            [EQ-WF-CHAININV-003].

        """
        return self.log_likelihood(theta) + self.log_prior(theta)

    @_equation("EQ-WF-CHAININV-003")
    def _safe(self, theta: Sequence[float]) -> float:
        """Return the log-posterior, or ``-inf`` where the chain is invalid.

        Args:
            theta: Parameters.

        Returns:
            The log-posterior or ``-inf``.

        References:
            [EQ-WF-CHAININV-003].

        """
        try:
            return self.log_posterior(theta)
        except ValueError:
            return -math.inf

    @_equation("EQ-WF-CHAININV-003")
    def _derivatives(self, theta: Vector) -> tuple[Vector, Matrix]:
        """Return the central-difference gradient and Hessian.

        Args:
            theta: Parameters.

        Returns:
            The gradient and the symmetric Hessian of the log-posterior.

        References:
            [EQ-WF-CHAININV-003].

        """
        n = len(theta)
        h = [_FD * (1.0 + abs(t)) for t in theta]

        def at(shifts: dict[int, float]) -> float:
            """Return the log-posterior at ``theta`` shifted in some axes.

            References:
                [EQ-WF-CHAININV-003].

            """
            point = list(theta)
            for i, d in shifts.items():
                point[i] += d
            return self.log_posterior(point)

        f0 = at({})
        grad = []
        hess = [[0.0] * n for _ in range(n)]
        for i in range(n):
            fp, fm = at({i: h[i]}), at({i: -h[i]})
            grad.append((fp - fm) / (2.0 * h[i]))
            hess[i][i] = (fp - 2.0 * f0 + fm) / (h[i] * h[i])
            for j in range(i):
                pp = at({i: h[i], j: h[j]})
                pm = at({i: h[i], j: -h[j]})
                mp = at({i: -h[i], j: h[j]})
                mm = at({i: -h[i], j: -h[j]})
                hess[i][j] = hess[j][i] = (pp - pm - mp + mm) / (4.0 * h[i] * h[j])
        return tuple(grad), tuple(tuple(r) for r in hess)

    @_equation("EQ-WF-CHAININV-003")
    def map(
        self,
        initial: Sequence[float] | None = None,
        *,
        max_iterations: int = 100,
        tolerance: float = 1e-12,
    ) -> NoiseMapEstimate:
        """Return the MAP by damped Newton iteration and its Laplace covariance.

        Args:
            initial: Start point; the prior mean when omitted.
            max_iterations: Iteration cap.
            tolerance: Stop when the Newton decrement ``g' (-H)^-1 g`` is
                below ``tolerance`` times ``1 + |log posterior|``.

        Returns:
            The :class:`NoiseMapEstimate`; ``converged`` is ``False`` when the
            cap was reached or no ascent step was found.

        Raises:
            ValueError: If the start is invalid or has no finite
                log-posterior.

        References:
            [EQ-WF-CHAININV-003].

        """
        theta: Vector = (
            self._mean if initial is None else as_vector(initial, name="initial")
        )
        if len(theta) != self.dimension:
            raise ValueError("initial must have the length of prior_mean")
        value = self._safe(theta)
        if not math.isfinite(value):
            raise ValueError("the log-posterior is not finite at the start")
        converged = False
        iterations = 0
        grad, hess = self._derivatives(theta)
        for _ in range(max_iterations):
            iterations += 1
            neg = tuple(tuple(-v for v in row) for row in hess)
            try:
                step = cholesky_solve(cholesky(neg), grad)
            except ValueError:
                scale = max(1.0, max(abs(g) for g in grad))
                step = tuple(g / scale for g in grad)
            decrement = math.fsum(g * s for g, s in zip(grad, step, strict=True))
            if decrement <= tolerance * (1.0 + abs(value)):
                converged = True
                break
            t = 1.0
            moved = False
            while t > 1e-12:
                trial = tuple(x + t * s for x, s in zip(theta, step, strict=True))
                trial_value = self._safe(trial)
                if trial_value >= value + 1e-4 * t * decrement:
                    theta, value, moved = trial, trial_value, True
                    break
                t *= 0.5
            if not moved:
                converged = decrement <= 1e-6 * (1.0 + abs(value))
                break
            grad, hess = self._derivatives(theta)
        covariance = inverse_spd(tuple(tuple(-v for v in row) for row in hess))
        return NoiseMapEstimate(
            theta,
            value,
            max(abs(g) for g in grad),
            iterations,
            converged,
            covariance,
        )


# ---------------------------------------------------------------------------
# Calibration coverage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoverageStudy:
    """Coverage of Laplace intervals on repeated synthetic data.

    Attributes:
        level: Nominal content of the intervals.
        replications: Number of synthetic data sets ``R``.
        seed: Root seed.
        truth: ``"prior"`` (truth drawn from the prior in every replication)
            or ``"fixed"``.
        coverage: Fraction of replications whose interval holds the true
            parameter, per parameter.
        mcse: Monte Carlo standard error ``sqrt(c (1 - c) / R)`` of each
            coverage.
        nominal_mcse: ``sqrt(level (1 - level) / R)``, the standard error
            when the coverage is exactly nominal.
        mean_width: Mean interval width per parameter.
        unconverged: Replications whose MAP did not converge.

    References:
        [EQ-WF-CHAININV-004].

    """

    level: float
    replications: int
    seed: int
    truth: str
    coverage: Vector
    mcse: Vector
    nominal_mcse: float
    mean_width: Vector
    unconverged: int

    @property
    @_equation("EQ-WF-CHAININV-004")
    def z_scores(self) -> Vector:
        """Return ``(coverage - level) / nominal_mcse`` per parameter.

        Returns:
            The standardized departures from the nominal level.

        References:
            [EQ-WF-CHAININV-004].

        """
        return tuple((c - self.level) / self.nominal_mcse for c in self.coverage)


@_equation("EQ-WF-CHAININV-004")
@_source("REF-KAIPIO-SOMERSALO-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.coverage_study", operation="inverse.chain.interval_coverage"
)
def coverage_study(
    adapter: LikelihoodAdapter,
    *,
    replications: int,
    level: float = 0.9,
    seed: int = 0,
    truth: Sequence[float] | None = None,
) -> CoverageStudy:
    """Measure the coverage of the Laplace intervals on synthetic data.

    Each replication draws a true ``theta`` (from the prior unless ``truth``
    is given), simulates a record from the chain built at it with a private
    generator, runs ``InverseStudy.map`` and ``laplace`` on the adapter's
    inverse problem and checks whether ``theta_i`` lies in
    ``map_i +- z sd_i``. A Bayesian interval has the nominal coverage when
    the truth is drawn from the prior; for a response affine in ``theta``
    the Laplace posterior is exact, so the departure is Monte Carlo error.

    Args:
        adapter: The adapter whose inverse side is exercised.
        replications: Number of data sets, at least 2.
        level: Nominal content in ``(0, 1)``.
        seed: Root seed; replication ``r`` uses children of it.
        truth: Fixed true parameters, or ``None`` to draw from the prior.

    Returns:
        The :class:`CoverageStudy`.

    Raises:
        ValueError: If a count, level or the truth length is invalid.

    References:
        [EQ-WF-CHAININV-004], [REF-KAIPIO-SOMERSALO-2007].

    """
    if replications < 2:
        raise ValueError("replications must be at least 2")
    z = _normal_quantile(level)
    n = len(adapter.prior_mean)
    fixed = None if truth is None else as_vector(truth, name="truth")
    if fixed is not None and len(fixed) != n:
        raise ValueError("truth must have the length of the prior mean")
    sds = tuple(math.sqrt(adapter.prior_covariance[i][i]) for i in range(n))
    master = seeded_generator(seed)
    hits = [0] * n
    widths = [0.0] * n
    unconverged = 0
    for r in range(replications):
        draw = random.Random(master.getrandbits(64))
        theta_true = (
            fixed
            if fixed is not None
            else tuple(
                draw.gauss(m, s) for m, s in zip(adapter.prior_mean, sds, strict=True)
            )
        )
        data = adapter.simulate(theta_true, draw)
        study = adapter.inverse_problem(data).study(seed=seed + r)
        study.map()
        study.laplace(threshold=1e-10)
        if not study.latest("map").result.converged:
            unconverged += 1
        estimate = study.latest("map").result.physical
        cov = adapter.laplace_covariance(study)
        for i in range(n):
            half = z * math.sqrt(cov[i][i])
            widths[i] += 2.0 * half
            if abs(theta_true[i] - estimate[i]) <= half:
                hits[i] += 1
    coverage = tuple(h / replications for h in hits)
    return CoverageStudy(
        level,
        replications,
        seed,
        "prior" if fixed is None else "fixed",
        coverage,
        tuple(math.sqrt(c * (1.0 - c) / replications) for c in coverage),
        math.sqrt(level * (1.0 - level) / replications),
        tuple(w / replications for w in widths),
        unconverged,
    )
