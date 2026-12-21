"""Adapter from a parameterized measurement chain to ``InverseStudy``.

Experimental.

``workflow`` is layer 7 and ``measurement`` is layer 5, so the adapter lives
here. A :class:`~uncertis.measurement.MeasurementChain` whose response
depends on parameters ``theta`` (gain, offset, temperature coefficients, ...)
becomes the pieces :class:`~uncertis.workflow.InverseStudy` expects
[EQ-WF-CHAININV-001]:

- the forward model ``G(theta) = latent prediction of the chain at the
  declared inputs`` with a central finite-difference Jacobian
  (:class:`ChainForwardModel`, a ``DifferentiableForward``);
- the Gaussian noise covariance of the chain's last noise stage: a white
  stage gives ``sigma^2 I`` and a cross-channel stage gives the declared
  covariance for every sample (:func:`chain_noise_covariance`);
- a Gaussian prior on ``theta``.

The same chain simulates the data (``chain.simulate``) and is consumed
unchanged by the study, so design, simulation and inference share one
observation model.

A chain is refused, not approximated, when the pieces above do not exist:
clipping, quantization and hysteresis make the forward map non-smooth,
heteroscedastic noise has a covariance that depends on ``theta``, and an
outlier mixture is not Gaussian.

Common pitfalls:
    - The Jacobian is a central finite difference of the chain's latent
      prediction with step ``step * (1 + |theta_i|)``. It is exact up to
      rounding for a response linear in ``theta`` and approximate otherwise.
    - The study's likelihood has no normalizing constant, as in
      :class:`~uncertis.inverse.NonlinearBayesProblem`;
      :meth:`ChainInverseProblem.log_likelihood` is the normalized density
      of the chain.
    - The stage inputs ``q`` are taken as known. Uncertainty in ``q`` or in
      a temperature input is not propagated by this adapter.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-KAIPIO-SOMERSALO-2007], [REF-JCGM-GUM-6-2020].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.inverse import NonlinearBayesProblem
from uncertis.measurement import (
    ClipStage,
    CrossChannelNoiseStage,
    ExtendedMeasurementChain,
    HeteroscedasticNoiseStage,
    HysteresisStage,
    MeasurementChain,
    NoiseStage,
    OutlierMixtureNoiseStage,
    QuantizeStage,
    WhiteNoise,
    as_extended,
)
from uncertis.numerics.linalg import (
    BlockDiagonalCovariance,
    DenseCovariance,
    DenseOperator,
    ScaledIdentityCovariance,
    Vector,
    as_vector,
)
from uncertis.workflow.inverse_study import InverseStudy

__all__ = [
    "ChainForwardModel",
    "ChainInverseProblem",
    "chain_inverse_problem",
    "chain_noise_covariance",
]

ChainBuilder = Callable[[Sequence[float]], MeasurementChain]


@_equation("EQ-WF-CHAININV-001")
def _check_smooth(chain: MeasurementChain) -> None:
    """Refuse a chain whose latent map is not smooth in the parameters.

    Args:
        chain: A chain built at some parameter value.

    Raises:
        ValueError: If the chain has clipping, a quantizer or hysteresis.

    References:
        [EQ-WF-CHAININV-001]. No mathematical equation is evaluated.

    """
    bad = [
        type(s).__name__
        for s in chain.stages
        if isinstance(s, (ClipStage, QuantizeStage, HysteresisStage))
    ]
    if bad:
        raise ValueError(
            "the latent map is not smooth in the parameters: "
            + ", ".join(sorted(set(bad)))
        )


class ChainForwardModel:
    """The latent prediction of a parameterized chain as a forward model.

    Implements the ``DifferentiableForward`` protocol of
    :mod:`uncertis.inverse`. The Jacobian is a dense central finite
    difference of the latent prediction.

    References:
        [EQ-WF-CHAININV-001].

    """

    @_equation("EQ-WF-CHAININV-001")
    def __init__(
        self,
        build: ChainBuilder,
        n_parameters: int,
        q: Sequence[float],
        dt: float = 1.0,
        *,
        step: float = 1e-6,
        check_at: Sequence[float] | None = None,
    ) -> None:
        """Store the builder and check the chain it builds.

        Args:
            build: Function from ``theta`` to a chain.
            n_parameters: Dimension of ``theta``.
            q: Quantity values (the controlled inputs) of the record.
            dt: Sampling interval.
            step: Relative finite-difference step, positive.
            check_at: Parameters at which the chain is built to check that it
                is smooth; zeros when omitted. Give a point inside the
                builder's domain when ``theta = 0`` is not valid (a noise
                standard deviation among the parameters).

        Raises:
            ValueError: If a dimension or the step is invalid, or the chain
                built at the check point is not smooth.

        References:
            [EQ-WF-CHAININV-001]. No mathematical equation is evaluated.

        """
        if n_parameters < 1:
            raise ValueError("n_parameters must be at least 1")
        if not step > 0.0 or not math.isfinite(step):
            raise ValueError("step must be positive and finite")
        self._build = build
        self._n = int(n_parameters)
        self._q = as_vector(q, name="q")
        if not self._q:
            raise ValueError("q must not be empty")
        self._dt = dt
        self._step = step
        point = (0.0,) * self._n if check_at is None else tuple(check_at)
        if len(point) != self._n:
            raise ValueError("check_at must have the length n_parameters")
        _check_smooth(build(point))

    @property
    @_equation("EQ-WF-CHAININV-001")
    def input_dimension(self) -> int:
        """Return the number of parameters.

        Returns:
            ``n``.

        References:
            [EQ-WF-CHAININV-001]. No mathematical equation is evaluated.

        """
        return self._n

    @property
    @_equation("EQ-WF-CHAININV-001")
    def output_dimension(self) -> int:
        """Return the record length.

        Returns:
            ``m``, the number of values of the flat record.

        References:
            [EQ-WF-CHAININV-001]. No mathematical equation is evaluated.

        """
        return len(self._q)

    @_equation("EQ-WF-CHAININV-001")
    def value(self, x: Sequence[float]) -> Vector:
        """Return the latent prediction of the chain at ``theta = x``.

        Args:
            x: Parameters.

        Returns:
            ``G(x)``.

        References:
            [EQ-WF-CHAININV-001].

        """
        chain = self._build(tuple(x))
        return as_vector(chain.predict_latent(self._q, self._dt), name="G")

    @_equation("EQ-WF-CHAININV-001")
    def _jacobian(self, x: Sequence[float]) -> tuple[Vector, ...]:
        """Return the central-difference Jacobian as rows.

        Args:
            x: Parameters.

        Returns:
            ``m`` rows of length ``n``.

        References:
            [EQ-WF-CHAININV-001].

        """
        base = list(x)
        columns = []
        for i in range(self._n):
            h = self._step * (1.0 + abs(base[i]))
            up = list(base)
            dn = list(base)
            up[i] += h
            dn[i] -= h
            gu, gd = self.value(up), self.value(dn)
            columns.append(
                tuple((a - b) / (2.0 * h) for a, b in zip(gu, gd, strict=True))
            )
        return tuple(zip(*columns, strict=True))

    @_equation("EQ-WF-CHAININV-001")
    def jacobian(self, x: Sequence[float]) -> tuple[Vector, ...]:
        """Return the central-difference Jacobian ``J(x)`` as rows.

        Args:
            x: Parameters.

        Returns:
            ``m`` rows of length ``n``; the same matrix that :meth:`jvp` and
            :meth:`vjp` apply, so a design problem can use it unchanged.

        References:
            [EQ-WF-CHAININV-001].

        """
        return self._jacobian(x)

    @_equation("EQ-WF-CHAININV-001")
    def jvp(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return ``J(x) v``.

        Args:
            x: Parameters.
            v: Direction of length ``n``.

        Returns:
            The Jacobian action.

        References:
            [EQ-WF-CHAININV-001].

        """
        rows = self._jacobian(x)
        return tuple(math.fsum(a * b for a, b in zip(r, v, strict=True)) for r in rows)

    @_equation("EQ-WF-CHAININV-001")
    def vjp(self, x: Sequence[float], w: Sequence[float]) -> Vector:
        """Return ``J(x)' w``.

        Args:
            x: Parameters.
            w: Vector of length ``m``.

        Returns:
            The adjoint action.

        References:
            [EQ-WF-CHAININV-001].

        """
        rows = self._jacobian(x)
        return tuple(
            math.fsum(rows[k][i] * w[k] for k in range(len(rows)))
            for i in range(self._n)
        )


@_equation("EQ-MEAS-NOISE-009")
@_equation("EQ-WF-CHAININV-001")
@_scientific_method(
    "uncertis.chain_noise_covariance",
    operation="measurement.instrument.noise_covariance_factor",
)
def chain_noise_covariance(chain: MeasurementChain, n_values: int) -> object:
    """Return the Gaussian noise covariance factor of a chain's record.

    Args:
        chain: A chain whose last stage is a white Gaussian noise stage or a
            cross-channel noise stage.
        n_values: Length of the flat record.

    Returns:
        A ``uncertis.numerics.linalg`` covariance factor of dimension ``n_values``.

    Raises:
        ValueError: If the noise is not Gaussian with a covariance that is
            fixed (heteroscedastic, mixture, coloured or missing) or the
            record length does not fit the channels.

    References:
        [EQ-WF-CHAININV-001], [EQ-MEAS-NOISE-009].

    """
    stage = chain.stages[-1]
    if isinstance(stage, NoiseStage) and isinstance(stage.model, WhiteNoise):
        return ScaledIdentityCovariance(n_values, stage.model.sigma**2)
    if isinstance(stage, CrossChannelNoiseStage):
        c = stage.channels
        if n_values % c != 0:
            raise ValueError("the record length must be a multiple of the channels")
        block = DenseCovariance(stage.covariance)
        return BlockDiagonalCovariance([block] * (n_values // c))
    if isinstance(stage, HeteroscedasticNoiseStage):
        raise ValueError(
            "heteroscedastic noise has a covariance that depends on the "
            "parameters: not a fixed Gaussian covariance"
        )
    if isinstance(stage, OutlierMixtureNoiseStage):
        raise ValueError("an outlier mixture is not Gaussian")
    raise ValueError("the last stage must be white or cross-channel Gaussian noise")


@dataclass(frozen=True)
class ChainInverseProblem:
    """The pieces of an inverse study built from a chain.

    Attributes:
        forward: The forward model ``G``.
        noise: The Gaussian noise covariance factor.
        problem: The :class:`~uncertis.inverse.NonlinearBayesProblem`.
        build: The chain builder.
        q: Quantity values.
        data: The recorded values.
        dt: Sampling interval.

    References:
        [EQ-WF-CHAININV-001].

    """

    forward: ChainForwardModel
    noise: object
    problem: NonlinearBayesProblem
    build: ChainBuilder
    q: tuple[float, ...]
    data: tuple[float, ...]
    dt: float

    @_equation("EQ-WF-CHAININV-001")
    def study(
        self, *, seed: int = 0, label: str = "Measurement chain inverse study"
    ) -> InverseStudy:
        """Return an :class:`InverseStudy` of the problem.

        Args:
            seed: Root seed of the study.
            label: Report label.

        Returns:
            The study.

        References:
            [EQ-WF-CHAININV-001].

        """
        return InverseStudy(self.problem, seed=seed, label=label)

    @_equation("EQ-MEAS-INST-009")
    @_equation("EQ-WF-CHAININV-001")
    def log_likelihood(self, theta: Sequence[float]) -> float:
        """Return the normalized log-likelihood of the data at ``theta``.

        Args:
            theta: Parameters.

        Returns:
            The exact log-likelihood of the chain built at ``theta``
            (:meth:`ExtendedMeasurementChain.log_likelihood`).

        References:
            [EQ-WF-CHAININV-001], [EQ-MEAS-INST-009].

        """
        chain: ExtendedMeasurementChain = as_extended(self.build(tuple(theta)))
        return chain.log_likelihood(self.data, self.q, self.dt)


@_equation("EQ-WF-CHAININV-001")
@_source("REF-KAIPIO-SOMERSALO-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.chain_inverse_problem", operation="inverse.chain.bayesian_problem"
)
def chain_inverse_problem(
    build: ChainBuilder,
    q: Sequence[float],
    data: Sequence[float],
    *,
    prior_mean: Sequence[float],
    prior_sd: Sequence[float],
    dt: float = 1.0,
    step: float = 1e-6,
) -> ChainInverseProblem:
    """Turn a parameterized chain into the problem ``InverseStudy`` expects.

    The prior is independent Gaussian, ``theta_i ~ N(mean_i, sd_i^2)``.

    Args:
        build: Function from ``theta`` to a chain, deterministic stages
            first and a white or cross-channel Gaussian noise stage last.
        q: Quantity values of the record.
        data: Recorded values, one per entry of ``q``.
        prior_mean: Prior mean of ``theta``.
        prior_sd: Prior standard deviations, positive.
        dt: Sampling interval.
        step: Relative finite-difference step of the Jacobian.

    Returns:
        The :class:`ChainInverseProblem`.

    Raises:
        ValueError: If the chain is not supported (see the module text), a
            length disagrees or the prior is invalid.

    References:
        [EQ-WF-CHAININV-001], [REF-KAIPIO-SOMERSALO-2007].

    """
    mean = as_vector(prior_mean, name="prior_mean")
    sd = as_vector(prior_sd, name="prior_sd")
    n = len(mean)
    if len(sd) != n or any(s <= 0.0 for s in sd):
        raise ValueError("prior_sd must be positive with the length of prior_mean")
    forward = ChainForwardModel(build, n, q, dt, step=step)
    y = as_vector(data, name="data")
    if len(y) != forward.output_dimension:
        raise ValueError("data and q must have the same length")
    noise = chain_noise_covariance(build(mean), len(y))
    prior_factor = DenseOperator(
        tuple(tuple(sd[i] if i == j else 0.0 for j in range(n)) for i in range(n))
    )
    problem = NonlinearBayesProblem(
        forward, y, noise=noise, prior_factor=prior_factor, prior_mean=mean
    )
    return ChainInverseProblem(
        forward, noise, problem, build, as_vector(q, name="q"), y, dt
    )
