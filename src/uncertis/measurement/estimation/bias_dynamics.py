"""A mean-reverting or linearly trending sensor bias in the multi-rate fusion.

:mod:`uncertis.measurement.estimation.bias_drift` fuses a fast sensor ``y = x + b + e``
with a slow reference ``z = x + r`` when the bias ``b`` is a random walk. This
module replaces the bias dynamics by two other linear-Gaussian laws and keeps
the rest of the scenario (the same readings, the same records, the same
result type):

- a mean-reverting (Ornstein-Uhlenbeck) bias around a level ``mu``,
  ``db = -(b - mu) / tau dt + sqrt(q_b) dW``, whose exact discretization over
  an interval ``dt`` is ``b_k - mu = phi (b_(k-1) - mu) + w_k`` with
  ``phi = exp(-dt / tau)`` and ``Var w_k = (q_b tau / 2) (1 - phi^2)``
  [EQ-MEAS-FUS-082]. The diffusion rate ``q_b`` is the same as that of the
  random walk, so ``tau -> infinity`` is the random-walk bias exactly;
- a trending bias with the level ``b`` driven by a slope ``c``,
  ``b' = c + sqrt(q_b) W'``, ``c' = sqrt(q_c) W'``, whose exact transition is
  ``[[1, dt], [0, 1]]`` on ``(b, c)`` and whose process covariance is that
  of an integrated random walk plus the level diffusion [EQ-MEAS-FUS-083].

Both are fused by the augmented-state Kalman filter and the Rauch-Tung-Striebel smoother
of :func:`uncertis.measurement.estimation.multirate_fusion.async_fusion`, so the
Gaussian conditioning of every state on all readings is exact; the tests compare it with
a dense conditioning of the stacked states whose covariance comes from the
continuous-time law, not from the discretization. The cost of a wrongly specified bias
model is measured by fusing the same seeded records with the assumed model and reporting
the coverage and the error of the bias estimate [EQ-MEAS-FUS-084].

Derived here; no source is cited for the models.

Not provided: unknown noise variances and several sensors. The reversion
time is estimated from data in
:mod:`uncertis.measurement.estimation.bias_reversion_estimate`, and a bias that is both
mean-reverting and trending is in
:mod:`uncertis.measurement.estimation.reverting_trend_bias`.

References:
    [EQ-MEAS-FUS-082], [EQ-MEAS-FUS-083], [EQ-MEAS-FUS-084],
    [EQ-MEAS-FUS-073], [EQ-MEAS-FUS-014].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import positive_integer as _positive_int
from uncertis.core._checks import seeded_generator
from uncertis.measurement.estimation.bias_drift import (
    BiasDriftFusion,
    BiasDriftModel,
    BiasDriftRecord,
)
from uncertis.measurement.estimation.multirate_fusion import (
    AsyncFusion,
    SensorMeasurement,
    async_fusion,
)
from uncertis.numerics.linalg.dense import Matrix

__all__ = [
    "BiasModelScore",
    "MeanRevertingBiasModel",
    "TrendingBiasModel",
    "bias_misspecification_study",
]

_FAST = "fast"
_REFERENCE = "reference"
_NORMAL_95 = 1.959963984540054


@_equation("EQ-MEAS-FUS-082")
def _check_common(
    model: object, rates: Sequence[str], positives: Sequence[str]
) -> None:
    """Validate non-negative rates, positive variances and finite values.

    Args:
        model: The dataclass instance.
        rates: Names of fields that must be non-negative.
        positives: Names of fields that must be positive.

    Raises:
        ValueError: If a rate is negative, a variance is not positive or a
            field is not finite.

    References:
        [EQ-MEAS-FUS-082]. No mathematical equation is evaluated.

    """
    for name in rates:
        if require_finite_real(getattr(model, name), name=name) < 0.0:
            raise ValueError(f"{name} must be non-negative")
    for name in positives:
        if require_finite_real(getattr(model, name), name=name) <= 0.0:
            raise ValueError(f"{name} must be positive")


@_equation("EQ-MEAS-FUS-073")
def _readings(
    fast_variance: float,
    reference_variance: float,
    fast_times: Sequence[float],
    fast_values: Sequence[float],
    reference_times: Sequence[float],
    reference_values: Sequence[float],
    fast_row: tuple[float, ...],
    reference_row: tuple[float, ...],
    fast_offset: float,
) -> list[SensorMeasurement]:
    """Return the two sensors' readings as filter measurements.

    Args:
        fast_variance: Error variance of a fast reading.
        reference_variance: Error variance of a reference reading.
        fast_times: Times of the fast readings.
        fast_values: The fast readings.
        reference_times: Times of the reference readings.
        reference_values: The reference readings.
        fast_row: Observation row of the fast sensor.
        reference_row: Observation row of the reference.
        fast_offset: Constant subtracted from every fast reading.

    Returns:
        The measurements.

    Raises:
        ValueError: If the lengths disagree, nothing is given or a value is
            not finite.

    References:
        [EQ-MEAS-FUS-073]. No mathematical equation is evaluated.

    """
    if len(fast_times) != len(fast_values) or len(reference_times) != len(
        reference_values
    ):
        raise ValueError("each time sequence needs one value per time")
    if not fast_times and not reference_times:
        raise ValueError("at least one reading is required")
    out = [
        SensorMeasurement(
            float(t),
            _FAST,
            (require_finite_real(v, name="fast_values") - fast_offset,),
            (fast_row,),
            ((fast_variance,),),
        )
        for t, v in zip(fast_times, fast_values, strict=True)
    ]
    out += [
        SensorMeasurement(
            float(t),
            _REFERENCE,
            (require_finite_real(v, name="reference_values"),),
            (reference_row,),
            ((reference_variance,),),
        )
        for t, v in zip(reference_times, reference_values, strict=True)
    ]
    return out


@_equation("EQ-MEAS-FUS-014")
def _log_likelihood(fusion_run: AsyncFusion) -> float:
    """Return the Gaussian log density of the readings from the innovations.

    Args:
        fusion_run: An
        :class:`~uncertis.measurement.estimation.multirate_fusion.AsyncFusion`.

    Returns:
        ``sum -0.5 (log S + nis + log 2 pi)`` over the innovations.

    References:
        [EQ-MEAS-FUS-014].

    """
    items = fusion_run.innovations
    return math.fsum(
        -0.5 * (math.log(i.covariance[0][0]) + i.nis + math.log(2.0 * math.pi))
        for i in items
    )


@_equation("EQ-MEAS-FUS-014")
def _pack(run: AsyncFusion, loglik: float, level: float) -> BiasDriftFusion:
    """Pack a filter run into the result of the random-walk module.

    Args:
        run: The :class:`~uncertis.measurement.estimation.multirate_fusion.AsyncFusion`.
        loglik: Log density of the readings.
        level: Constant added to every bias mean (the stationary level).

    Returns:
        The :class:`~uncertis.measurement.estimation.bias_drift.BiasDriftFusion` whose
        covariances are those of the full augmented state.

    References:
        [EQ-MEAS-FUS-014]. No mathematical equation is evaluated.

    """
    sm = run.smoothed_means
    sc = run.smoothed_covariances
    fm = run.filtered_means
    fc = run.filtered_covariances
    return BiasDriftFusion(
        run.times,
        tuple(m[0] for m in sm),
        tuple(c[0][0] for c in sc),
        tuple(m[1] + level for m in sm),
        tuple(c[1][1] for c in sc),
        sc,
        tuple(m[0] for m in fm),
        tuple(c[0][0] for c in fc),
        tuple(m[1] + level for m in fm),
        tuple(c[1][1] for c in fc),
        loglik,
        run,
    )


# ---------------------------------------------------------- mean-reverting


@dataclass(frozen=True)
class MeanRevertingBiasModel:
    """The quantity and a mean-reverting (Ornstein-Uhlenbeck) bias.

    The state is ``(x, d)`` with ``d = b - mu`` the deviation of the bias
    from its level; the fast sensor reads ``y = x + mu + d + e`` and the
    reference ``z = x + r``. The quantity is a random walk of rate ``q_x``.

    Attributes:
        quantity_rate: ``q_x >= 0``, variance growth per unit time of the
            quantity.
        drift_rate: ``q_b >= 0``, diffusion rate of the bias (the variance
            growth per unit time of a short interval, as in the random walk).
        reversion_time: ``tau > 0``, time constant of the reversion (use
            ``math.inf`` for no reversion, the random-walk bias).
        bias_level: ``mu``, the level the bias reverts to (default 0).
        fast_variance: Error variance of a fast reading.
        reference_variance: Error variance of a reference reading.
        quantity_prior_mean: Prior mean of ``x`` at the initial time.
        quantity_prior_variance: Prior variance of ``x`` (positive).
        bias_prior_mean: Prior mean of ``b`` (default 0).
        bias_prior_variance: Prior variance of ``b`` (positive; the
            stationary variance :attr:`stationary_variance` starts the bias
            in its stationary law).
        initial_time: Time of the prior (default 0).

    References:
        [EQ-MEAS-FUS-082].

    """

    quantity_rate: float
    drift_rate: float
    reversion_time: float
    fast_variance: float
    reference_variance: float
    quantity_prior_mean: float
    quantity_prior_variance: float
    bias_level: float = 0.0
    bias_prior_mean: float = 0.0
    bias_prior_variance: float = 1.0
    initial_time: float = 0.0

    @_equation("EQ-MEAS-FUS-082")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a rate is negative, a variance or the reversion
                time is not positive or a value is not finite.

        References:
            [EQ-MEAS-FUS-082]. No mathematical equation is evaluated.

        """
        _check_common(
            self,
            ("quantity_rate", "drift_rate"),
            (
                "fast_variance",
                "reference_variance",
                "quantity_prior_variance",
                "bias_prior_variance",
            ),
        )
        tau = self.reversion_time
        if isinstance(tau, bool) or not isinstance(tau, (int, float)):
            raise ValueError("reversion_time must be a number")
        if math.isnan(tau) or tau <= 0.0:
            raise ValueError("reversion_time must be positive")
        for name in (
            "quantity_prior_mean",
            "bias_level",
            "bias_prior_mean",
            "initial_time",
        ):
            require_finite_real(getattr(self, name), name=name)

    @property
    @_equation("EQ-MEAS-FUS-082")
    def stationary_variance(self) -> float:
        """Return the stationary variance ``q_b tau / 2`` of the bias.

        Returns:
            ``q_b tau / 2`` (infinite for ``tau = inf`` unless ``q_b = 0``).

        References:
            [EQ-MEAS-FUS-082].

        """
        if self.drift_rate == 0.0:
            return 0.0
        return self.drift_rate * self.reversion_time / 2.0

    @_equation("EQ-MEAS-FUS-073")
    @_equation("EQ-MEAS-FUS-082")
    def to_random_walk(self) -> BiasDriftModel:
        """Return the random-walk bias model with the same rates.

        This is the limit ``tau -> infinity`` (the transition is the identity
        and the covariance ``q_b dt``); the bias level only shifts the
        readings and drops out of the model.

        Returns:
            A :class:`~uncertis.measurement.estimation.bias_drift.BiasDriftModel` with
            the same rates, variances, priors and initial time.

        References:
            [EQ-MEAS-FUS-082], [EQ-MEAS-FUS-073]. No mathematical equation is
            evaluated.

        """
        return BiasDriftModel(
            self.quantity_rate,
            self.drift_rate,
            self.fast_variance,
            self.reference_variance,
            self.quantity_prior_mean,
            self.quantity_prior_variance,
            self.bias_prior_mean,
            self.bias_prior_variance,
            self.initial_time,
        )

    @_equation("EQ-MEAS-FUS-084")
    def to_constant_bias(self) -> BiasDriftModel:
        """Return the model that treats the bias as a constant.

        Returns:
            The random-walk model with ``drift_rate = 0``.

        References:
            [EQ-MEAS-FUS-084]. No mathematical equation is evaluated.

        """
        return self.to_random_walk().ignoring_drift()

    @_equation("EQ-MEAS-FUS-082")
    def with_reversion_time(self, reversion_time: float) -> MeanRevertingBiasModel:
        """Return a copy with another time constant.

        Args:
            reversion_time: The new ``tau``.

        Returns:
            The copy.

        References:
            [EQ-MEAS-FUS-082]. No mathematical equation is evaluated.

        """
        return replace(self, reversion_time=reversion_time)

    @_equation("EQ-MEAS-FUS-082")
    @_scientific_method(
        "uncertis.mean_reverting_bias_model.transition_factor",
        operation="stats.dynamics.decay_factor",
    )
    def transition_factor(self, dt: float) -> float:
        """Return ``phi = exp(-dt / tau)``.

        Args:
            dt: Non-negative interval.

        Returns:
            The decay of the deviation over ``dt`` (1 for ``tau = inf``).

        Raises:
            ValueError: If ``dt`` is negative or not finite.

        References:
            [EQ-MEAS-FUS-082].

        """
        h = require_finite_real(dt, name="dt")
        if h < 0.0:
            raise ValueError("dt must be non-negative")
        if math.isinf(self.reversion_time):
            return 1.0
        return math.exp(-h / self.reversion_time)

    @_equation("EQ-MEAS-FUS-082")
    @_scientific_method(
        "uncertis.mean_reverting_bias_model.innovation_variance",
        operation="stats.dynamics.process_noise_variance",
    )
    def innovation_variance(self, dt: float) -> float:
        """Return ``Var w = (q_b tau / 2) (1 - phi^2)`` over ``dt``.

        The expression is evaluated as ``-q_b tau / 2 expm1(-2 dt / tau)``,
        which stays accurate for ``dt / tau`` near zero and equals ``q_b dt``
        for ``tau = inf``.

        Args:
            dt: Non-negative interval.

        Returns:
            The variance added to the deviation over ``dt``.

        Raises:
            ValueError: If ``dt`` is negative or not finite.

        References:
            [EQ-MEAS-FUS-082].

        """
        h = require_finite_real(dt, name="dt")
        if h < 0.0:
            raise ValueError("dt must be non-negative")
        if math.isinf(self.reversion_time):
            return self.drift_rate * h
        tau = self.reversion_time
        return -(self.drift_rate * tau / 2.0) * math.expm1(-2.0 * h / tau)

    @_equation("EQ-MEAS-FUS-082")
    def _discretize(self, dt: float) -> tuple[Matrix, Matrix]:
        """Return ``(F, Q)`` of ``(x, d)`` over ``dt``.

        Args:
            dt: Positive interval.

        Returns:
            ``diag(1, phi)`` and ``diag(q_x dt, Var w)``.

        References:
            [EQ-MEAS-FUS-082]. The exact Ornstein-Uhlenbeck transition is
            evaluated.

        """
        return (
            ((1.0, 0.0), (0.0, self.transition_factor(dt))),
            ((self.quantity_rate * dt, 0.0), (0.0, self.innovation_variance(dt))),
        )

    @_equation("EQ-MEAS-FUS-014")
    @_equation("EQ-MEAS-FUS-082")
    @_scientific_method(
        "uncertis.mean_reverting_bias_model.fuse",
        operation="measurement.estimation.fuse_drifting_bias",
    )
    def fuse(
        self,
        fast_times: Sequence[float],
        fast_values: Sequence[float],
        reference_times: Sequence[float],
        reference_values: Sequence[float],
    ) -> BiasDriftFusion:
        """Fuse the fast and the reference readings.

        The returned bias means are those of ``b`` (the level is added back);
        the covariances are those of ``(x, d)``, equal to those of ``(x, b)``.

        Args:
            fast_times: Times of the fast readings (after the initial time).
            fast_values: The fast readings.
            reference_times: Times of the reference readings.
            reference_values: The reference readings.

        Returns:
            The result at the initial time and every distinct reading time.

        Raises:
            ValueError: If the lengths disagree, a time precedes the initial
                time or a value is not finite.

        References:
            [EQ-MEAS-FUS-082], [EQ-MEAS-FUS-014].

        """
        readings = _readings(
            self.fast_variance,
            self.reference_variance,
            fast_times,
            fast_values,
            reference_times,
            reference_values,
            (1.0, 1.0),
            (1.0, 0.0),
            self.bias_level,
        )
        run = async_fusion(
            readings,
            self._discretize,
            self.initial_time,
            (self.quantity_prior_mean, self.bias_prior_mean - self.bias_level),
            ((self.quantity_prior_variance, 0.0), (0.0, self.bias_prior_variance)),
        )
        return _pack(run, _log_likelihood(run), self.bias_level)

    @_equation("EQ-MEAS-FUS-082")
    def simulate(
        self,
        n_fast: int,
        fast_period: float,
        reference_every: int,
        seed: int,
    ) -> BiasDriftRecord:
        """Simulate a record from the model by its exact transition.

        Args:
            n_fast: Number of fast ticks.
            fast_period: Interval between ticks.
            reference_every: A reference reading every this many ticks.
            seed: Seed of the generator.

        Returns:
            The record, with the simulated ``x`` and ``b``.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-FUS-082].

        """
        n = _positive_int(n_fast, "n_fast")
        every = _positive_int(reference_every, "reference_every")
        dt = require_finite_real(fast_period, name="fast_period")
        if dt <= 0.0:
            raise ValueError("fast_period must be positive")
        rng = seeded_generator(seed)
        x = self.quantity_prior_mean + math.sqrt(
            self.quantity_prior_variance
        ) * rng.gauss(0.0, 1.0)
        d = (self.bias_prior_mean - self.bias_level) + math.sqrt(
            self.bias_prior_variance
        ) * rng.gauss(0.0, 1.0)
        sx = math.sqrt(self.quantity_rate * dt)
        phi = self.transition_factor(dt)
        sd = math.sqrt(self.innovation_variance(dt))
        sf = math.sqrt(self.fast_variance)
        sr = math.sqrt(self.reference_variance)
        ft: list[float] = []
        fv: list[float] = []
        rt: list[float] = []
        rv: list[float] = []
        tx: list[float] = []
        tb: list[float] = []
        for k in range(1, n + 1):
            x += sx * rng.gauss(0.0, 1.0)
            d = phi * d + sd * rng.gauss(0.0, 1.0)
            t = self.initial_time + k * dt
            b = self.bias_level + d
            ft.append(t)
            fv.append(x + b + sf * rng.gauss(0.0, 1.0))
            tx.append(x)
            tb.append(b)
            if k % every == 0:
                rt.append(t)
                rv.append(x + sr * rng.gauss(0.0, 1.0))
        return BiasDriftRecord(
            tuple(ft), tuple(fv), tuple(rt), tuple(rv), tuple(tx), tuple(tb)
        )


# ---------------------------------------------------------------- trending


@dataclass(frozen=True)
class TrendingBiasModel:
    """The quantity and a bias that trends linearly with time.

    The state is ``(x, b, c)``: the quantity (a random walk of rate ``q_x``),
    the bias level and its slope. ``b' = c + sqrt(q_b) W'`` and
    ``c' = sqrt(q_c) W'``; with ``q_b = q_c = 0`` the bias is the straight
    line ``b_0 + c_0 t`` with a random intercept and slope.

    Attributes:
        quantity_rate: ``q_x >= 0``.
        level_rate: ``q_b >= 0``, diffusion rate of the level around the
            trend (default 0).
        slope_rate: ``q_c >= 0``, variance growth rate of the slope, 0 for
            a constant slope (default 0).
        fast_variance: Error variance of a fast reading.
        reference_variance: Error variance of a reference reading.
        quantity_prior_mean: Prior mean of ``x``.
        quantity_prior_variance: Prior variance of ``x`` (positive).
        bias_prior_mean: Prior mean of ``b`` at the initial time.
        bias_prior_variance: Prior variance of ``b`` (positive).
        slope_prior_mean: Prior mean of the slope ``c`` (default 0).
        slope_prior_variance: Prior variance of ``c`` (positive).
        initial_time: Time of the prior (default 0).

    References:
        [EQ-MEAS-FUS-083].

    """

    quantity_rate: float
    fast_variance: float
    reference_variance: float
    quantity_prior_mean: float
    quantity_prior_variance: float
    level_rate: float = 0.0
    slope_rate: float = 0.0
    bias_prior_mean: float = 0.0
    bias_prior_variance: float = 1.0
    slope_prior_mean: float = 0.0
    slope_prior_variance: float = 1.0
    initial_time: float = 0.0

    @_equation("EQ-MEAS-FUS-083")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a rate is negative, a variance is not positive or
                a value is not finite.

        References:
            [EQ-MEAS-FUS-083]. No mathematical equation is evaluated.

        """
        _check_common(
            self,
            ("quantity_rate", "level_rate", "slope_rate"),
            (
                "fast_variance",
                "reference_variance",
                "quantity_prior_variance",
                "bias_prior_variance",
                "slope_prior_variance",
            ),
        )
        for name in (
            "quantity_prior_mean",
            "bias_prior_mean",
            "slope_prior_mean",
            "initial_time",
        ):
            require_finite_real(getattr(self, name), name=name)

    @_equation("EQ-MEAS-FUS-084")
    def to_random_walk(self) -> BiasDriftModel:
        """Return the random-walk bias model with the same level rate.

        The slope is dropped: this is the model that ignores the trend, with
        the diffusion of the level only (a constant bias if ``level_rate`` is
        zero).

        Returns:
            The :class:`~uncertis.measurement.estimation.bias_drift.BiasDriftModel`.

        References:
            [EQ-MEAS-FUS-084]. No mathematical equation is evaluated.

        """
        return BiasDriftModel(
            self.quantity_rate,
            self.level_rate,
            self.fast_variance,
            self.reference_variance,
            self.quantity_prior_mean,
            self.quantity_prior_variance,
            self.bias_prior_mean,
            self.bias_prior_variance,
            self.initial_time,
        )

    @_equation("EQ-MEAS-FUS-083")
    def _block(self, dt: float) -> tuple[float, float, float]:
        """Return the process covariance of ``(b, c)`` over ``dt``.

        Args:
            dt: Non-negative interval.

        Returns:
            ``(q_b dt + q_c dt^3 / 3, q_c dt^2 / 2, q_c dt)``.

        References:
            [EQ-MEAS-FUS-083]. The integrated-random-walk covariance is
            evaluated.

        """
        qb, qc = self.level_rate, self.slope_rate
        return (qb * dt + qc * dt**3 / 3.0, qc * dt**2 / 2.0, qc * dt)

    @_equation("EQ-MEAS-FUS-083")
    def _discretize(self, dt: float) -> tuple[Matrix, Matrix]:
        """Return ``(F, Q)`` of ``(x, b, c)`` over ``dt``.

        Args:
            dt: Positive interval.

        Returns:
            The exact transition and process covariance.

        References:
            [EQ-MEAS-FUS-083]. The exact transition is evaluated.

        """
        bb, bc, cc = self._block(dt)
        return (
            ((1.0, 0.0, 0.0), (0.0, 1.0, dt), (0.0, 0.0, 1.0)),
            (
                (self.quantity_rate * dt, 0.0, 0.0),
                (0.0, bb, bc),
                (0.0, bc, cc),
            ),
        )

    @_equation("EQ-MEAS-FUS-014")
    @_equation("EQ-MEAS-FUS-083")
    def fuse(
        self,
        fast_times: Sequence[float],
        fast_values: Sequence[float],
        reference_times: Sequence[float],
        reference_values: Sequence[float],
    ) -> BiasDriftFusion:
        """Fuse the fast and the reference readings.

        The result carries the quantity and the bias; the slope estimate is
        read with :meth:`slope_estimate`, and ``covariance`` holds the full
        ``3 x 3`` smoothed covariance at each time.

        Args:
            fast_times: Times of the fast readings (after the initial time).
            fast_values: The fast readings.
            reference_times: Times of the reference readings.
            reference_values: The reference readings.

        Returns:
            The result at the initial time and every distinct reading time.

        Raises:
            ValueError: If the lengths disagree, a time precedes the initial
                time or a value is not finite.

        References:
            [EQ-MEAS-FUS-083], [EQ-MEAS-FUS-014].

        """
        readings = _readings(
            self.fast_variance,
            self.reference_variance,
            fast_times,
            fast_values,
            reference_times,
            reference_values,
            (1.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            0.0,
        )
        run = async_fusion(
            readings,
            self._discretize,
            self.initial_time,
            (
                self.quantity_prior_mean,
                self.bias_prior_mean,
                self.slope_prior_mean,
            ),
            (
                (self.quantity_prior_variance, 0.0, 0.0),
                (0.0, self.bias_prior_variance, 0.0),
                (0.0, 0.0, self.slope_prior_variance),
            ),
        )
        return _pack(run, _log_likelihood(run), 0.0)

    @staticmethod
    @_equation("EQ-MEAS-FUS-083")
    def slope_estimate(
        fusion: BiasDriftFusion, *, filtered: bool = False
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return the slope means and variances of a fused record.

        Args:
            fusion: A result of :meth:`fuse`.
            filtered: Use the filtered rather than the smoothed moments.

        Returns:
            The slope mean and variance at each time.

        References:
            [EQ-MEAS-FUS-083]. No mathematical equation is evaluated.

        """
        means = fusion.run.filtered_means if filtered else fusion.run.smoothed_means
        covs = (
            fusion.run.filtered_covariances
            if filtered
            else fusion.run.smoothed_covariances
        )
        return (tuple(m[2] for m in means), tuple(c[2][2] for c in covs))

    @_equation("EQ-MEAS-FUS-083")
    def simulate(
        self,
        n_fast: int,
        fast_period: float,
        reference_every: int,
        seed: int,
    ) -> BiasDriftRecord:
        """Simulate a record from the model by its exact transition.

        Args:
            n_fast: Number of fast ticks.
            fast_period: Interval between ticks.
            reference_every: A reference reading every this many ticks.
            seed: Seed of the generator.

        Returns:
            The record, with the simulated ``x`` and ``b``.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-FUS-083].

        """
        n = _positive_int(n_fast, "n_fast")
        every = _positive_int(reference_every, "reference_every")
        dt = require_finite_real(fast_period, name="fast_period")
        if dt <= 0.0:
            raise ValueError("fast_period must be positive")
        rng = seeded_generator(seed)
        x = self.quantity_prior_mean + math.sqrt(
            self.quantity_prior_variance
        ) * rng.gauss(0.0, 1.0)
        b = self.bias_prior_mean + math.sqrt(self.bias_prior_variance) * rng.gauss(
            0.0, 1.0
        )
        c = self.slope_prior_mean + math.sqrt(self.slope_prior_variance) * rng.gauss(
            0.0, 1.0
        )
        sx = math.sqrt(self.quantity_rate * dt)
        bb, bc, cc = self._block(dt)
        l11 = math.sqrt(bb)
        l21 = bc / l11 if l11 > 0.0 else 0.0
        l22 = math.sqrt(max(cc - l21 * l21, 0.0))
        sf = math.sqrt(self.fast_variance)
        sr = math.sqrt(self.reference_variance)
        ft: list[float] = []
        fv: list[float] = []
        rt: list[float] = []
        rv: list[float] = []
        tx: list[float] = []
        tb: list[float] = []
        for k in range(1, n + 1):
            x += sx * rng.gauss(0.0, 1.0)
            z1 = rng.gauss(0.0, 1.0)
            z2 = rng.gauss(0.0, 1.0)
            b = b + dt * c + l11 * z1
            c = c + l21 * z1 + l22 * z2
            t = self.initial_time + k * dt
            ft.append(t)
            fv.append(x + b + sf * rng.gauss(0.0, 1.0))
            tx.append(x)
            tb.append(b)
            if k % every == 0:
                rt.append(t)
                rv.append(x + sr * rng.gauss(0.0, 1.0))
        return BiasDriftRecord(
            tuple(ft), tuple(fv), tuple(rt), tuple(rv), tuple(tx), tuple(tb)
        )


# ------------------------------------------------- misspecification study


class _FusesBias(Protocol):
    """A model that fuses the two sensors' readings."""

    @_equation("EQ-MEAS-FUS-084")
    def fuse(
        self,
        fast_times: Sequence[float],
        fast_values: Sequence[float],
        reference_times: Sequence[float],
        reference_values: Sequence[float],
    ) -> BiasDriftFusion:
        """Fuse the readings.

        Args:
            fast_times: Times of the fast readings.
            fast_values: The fast readings.
            reference_times: Times of the reference readings.
            reference_values: The reference readings.

        Returns:
            The fused result.

        References:
            [EQ-MEAS-FUS-084]. No mathematical equation is evaluated.

        """
        ...


class _SimulatesBias(Protocol):
    """A model that simulates records of the scenario."""

    @_equation("EQ-MEAS-FUS-084")
    def simulate(
        self, n_fast: int, fast_period: float, reference_every: int, seed: int
    ) -> BiasDriftRecord:
        """Simulate one record.

        Args:
            n_fast: Number of fast ticks.
            fast_period: Interval between ticks.
            reference_every: Reference spacing in ticks.
            seed: Seed of the generator.

        Returns:
            The record.

        References:
            [EQ-MEAS-FUS-084]. No mathematical equation is evaluated.

        """
        ...


@dataclass(frozen=True)
class BiasModelScore:
    """Accuracy of one assumed bias model against simulated truth.

    Attributes:
        name: Label of the assumed model.
        records: Number of simulated records.
        coverage: Share of records whose 95 % interval of the filtered bias at
            the last tick contains the true bias.
        coverage_mcse: Monte Carlo standard error of ``coverage``.
        bias_rmse: Root mean squared error of the filtered bias at the last
            tick.
        quantity_rmse: Root mean squared error of the filtered quantity at the
            last tick.
        standardized_mse: Mean of the squared bias error over the filtered
            bias variance (1 for a consistent model).
        mean_log_likelihood: Mean log density of the readings under the
            assumed model.

    References:
        [EQ-MEAS-FUS-084].

    """

    name: str
    records: int
    coverage: float
    coverage_mcse: float
    bias_rmse: float
    quantity_rmse: float
    standardized_mse: float
    mean_log_likelihood: float


@_equation("EQ-MEAS-FUS-084")
@_scientific_method(
    "uncertis.bias_misspecification_study",
    operation="measurement.estimation.bias_model_comparison",
)
def bias_misspecification_study(
    truth: _SimulatesBias,
    assumed: Mapping[str, _FusesBias],
    *,
    n_fast: int,
    fast_period: float,
    reference_every: int,
    records: int,
    seed: int = 0,
) -> dict[str, BiasModelScore]:
    """Fuse seeded records of the true model with each assumed model.

    Record ``r`` is simulated with seed ``seed + r`` and fused by every
    assumed model, so the models are compared on the same data; the score is
    taken at the last fast tick from the filtered moments.

    Args:
        truth: The model that simulates the records.
        assumed: Label to model; each model fuses the records.
        n_fast: Number of fast ticks per record.
        fast_period: Interval between ticks.
        reference_every: Reference spacing in ticks.
        records: Number of records, at least two.
        seed: First seed.

    Returns:
        The :class:`BiasModelScore` of every assumed model, by label.

    Raises:
        ValueError: If ``records`` is below two or ``assumed`` is empty.

    References:
        [EQ-MEAS-FUS-084].

    """
    count = _positive_int(records, "records")
    if count < 2:
        raise ValueError("records must be at least two")
    if not assumed:
        raise ValueError("assumed must not be empty")
    hits = dict.fromkeys(assumed, 0)
    sq_b = dict.fromkeys(assumed, 0.0)
    sq_x = dict.fromkeys(assumed, 0.0)
    std = dict.fromkeys(assumed, 0.0)
    ll = dict.fromkeys(assumed, 0.0)
    for r in range(count):
        rec = truth.simulate(n_fast, fast_period, reference_every, seed + r)
        for name, model in assumed.items():
            fit = model.fuse(
                rec.fast_times,
                rec.fast_values,
                rec.reference_times,
                rec.reference_values,
            )
            # The last fast tick is the last reading time of the fit.
            idx = fit.times.index(rec.fast_times[-1])
            err_b = fit.filtered_bias_mean[idx] - rec.true_bias[-1]
            err_x = fit.filtered_quantity_mean[idx] - rec.true_quantity[-1]
            var_b = fit.filtered_bias_variance[idx]
            if abs(err_b) <= _NORMAL_95 * math.sqrt(var_b):
                hits[name] += 1
            sq_b[name] += err_b * err_b
            sq_x[name] += err_x * err_x
            std[name] += err_b * err_b / var_b
            ll[name] += fit.log_likelihood
    out: dict[str, BiasModelScore] = {}
    for name in assumed:
        p = hits[name] / count
        out[name] = BiasModelScore(
            name,
            count,
            p,
            math.sqrt(p * (1.0 - p) / count),
            math.sqrt(sq_b[name] / count),
            math.sqrt(sq_x[name] / count),
            std[name] / count,
            ll[name] / count,
        )
    return out
