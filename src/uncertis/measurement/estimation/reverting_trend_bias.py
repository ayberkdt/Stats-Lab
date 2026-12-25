"""A sensor bias that reverts to a linear trend with an uncertain rate.

:mod:`uncertis.measurement.estimation.bias_dynamics` has a bias that reverts to a
constant level
(:class:`~uncertis.measurement.estimation.bias_dynamics.MeanRevertingBiasModel`) and a
bias that drifts along a line with a random slope
(:class:`~uncertis.measurement.estimation.bias_dynamics.TrendingBiasModel`). Here the
bias does both: with ``s = t - t0`` the time since the prior,

``b(t) = mu + c s + d(t)``,

where ``mu`` is the level at the initial time, ``c`` is a constant rate with a
Gaussian prior (the uncertain rate of the trend) and ``d`` is an
Ornstein-Uhlenbeck deviation of diffusion rate ``q_b`` and reversion time
``tau``, so that the bias reverts to the line ``mu + c s`` rather than to a
level [EQ-MEAS-FUS-110]. The fast sensor reads ``y = x + b + e`` and the
reference ``z = x + r`` as in the other bias models, and the quantity ``x`` is a
random walk of rate ``q_x``.

The state ``(x, d, c)`` is linear-Gaussian with the exact transition
``diag(1, phi, 1)``, ``phi = exp(-dt / tau)``, and process covariance
``diag(q_x dt, Var w, 0)`` of the exact discretization of the deviation
[EQ-MEAS-FUS-082]. The trend enters through the time-dependent observation row
``(1, 1, s)`` of the fast sensor. The Kalman filter, the Rauch-Tung-Striebel smoother
and the log density of the readings come from
:func:`uncertis.measurement.estimation.multirate_fusion.async_fusion` and the
innovations [EQ-MEAS-FUS-111]. Two limits are exact and tested:

* with the rate held (prior variance zero) the model is the mean-reverting
  model of the readings minus the known line, and with the rate held at zero
  it is :class:`~uncertis.measurement.estimation.bias_dynamics.MeanRevertingBiasModel`;
* with no reversion (``tau = inf``) and a constant rate the deviation is a
  random walk and ``b = d + c s`` is the level of the trending model with
  ``level_rate = q_b`` and ``slope_rate = 0``
  (:class:`~uncertis.measurement.estimation.bias_dynamics.TrendingBiasModel`).

Derived here; no source is cited for the model.

Not provided: a rate that is itself a random process (the trending model has
one), unknown noise variances, several sensors, and estimation of ``tau`` from
data (see :mod:`uncertis.measurement.estimation.bias_reversion_estimate`).

References:
    [EQ-MEAS-FUS-110], [EQ-MEAS-FUS-111], [EQ-MEAS-FUS-082],
    [EQ-MEAS-FUS-083], [EQ-MEAS-FUS-014].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from uncertis._scimeta import equation as _equation
from uncertis.core import require_finite_real
from uncertis.core._checks import positive_integer as _positive_int
from uncertis.core._checks import seeded_generator
from uncertis.measurement.estimation.bias_dynamics import (
    MeanRevertingBiasModel,
    TrendingBiasModel,
    _check_common,
    _log_likelihood,
)
from uncertis.measurement.estimation.multirate_fusion import (
    AsyncFusion,
    SensorMeasurement,
    async_fusion,
)
from uncertis.numerics.linalg.dense import Matrix

__all__ = [
    "RevertingTrendBiasModel",
    "RevertingTrendFusion",
    "RevertingTrendRecord",
]


@dataclass(frozen=True)
class RevertingTrendRecord:
    """A simulated record of the two sensors with the true hidden values.

    Attributes:
        fast_times: Times of the fast readings.
        fast_values: The fast readings.
        reference_times: Times of the reference readings.
        reference_values: The reference readings.
        true_quantity: The simulated ``x`` at the fast times.
        true_bias: The simulated bias ``b`` at the fast times.
        true_rate: The simulated rate ``c`` of the trend.

    References:
        [EQ-MEAS-FUS-110].

    """

    fast_times: tuple[float, ...]
    fast_values: tuple[float, ...]
    reference_times: tuple[float, ...]
    reference_values: tuple[float, ...]
    true_quantity: tuple[float, ...]
    true_bias: tuple[float, ...]
    true_rate: float


@dataclass(frozen=True)
class RevertingTrendFusion:
    """Result of fusing a record with the reverting-trend bias model.

    Attributes:
        times: Initial time followed by the distinct reading times.
        quantity_mean: Smoothed mean of ``x`` at each time.
        quantity_variance: Smoothed variance of ``x``.
        bias_mean: Smoothed mean of ``b = mu + c s + d``.
        bias_variance: Smoothed variance of ``b``.
        deviation_mean: Smoothed mean of ``d``.
        deviation_variance: Smoothed variance of ``d``.
        rate_mean: Smoothed mean of the rate ``c`` at each time (the rate is
            constant, so the smoothed values are equal at every time).
        rate_variance: Smoothed variance of ``c``.
        filtered_rate_mean: Filtered mean of ``c`` (readings up to the time).
        filtered_rate_variance: Filtered variance of ``c``.
        covariance: Smoothed ``3 x 3`` covariance of ``(x, d, c)`` at each time.
        log_likelihood: Gaussian log density of all readings.
        run: The underlying
        :class:`~uncertis.measurement.estimation.multirate_fusion.AsyncFusion`.

    References:
        [EQ-MEAS-FUS-111].

    """

    times: tuple[float, ...]
    quantity_mean: tuple[float, ...]
    quantity_variance: tuple[float, ...]
    bias_mean: tuple[float, ...]
    bias_variance: tuple[float, ...]
    deviation_mean: tuple[float, ...]
    deviation_variance: tuple[float, ...]
    rate_mean: tuple[float, ...]
    rate_variance: tuple[float, ...]
    filtered_rate_mean: tuple[float, ...]
    filtered_rate_variance: tuple[float, ...]
    covariance: tuple[Matrix, ...]
    log_likelihood: float
    run: AsyncFusion


@dataclass(frozen=True)
class RevertingTrendBiasModel:
    """The quantity and a bias that reverts to a line with an uncertain rate.

    The state is ``(x, d, c)``: the quantity, the deviation of the bias from
    the line and the rate of the line. The bias is ``b = mu + c (t - t0) + d``.

    Attributes:
        quantity_rate: ``q_x >= 0``, variance growth per unit time of ``x``.
        drift_rate: ``q_b >= 0``, diffusion rate of the deviation.
        reversion_time: ``tau > 0`` (``math.inf`` for no reversion).
        fast_variance: Error variance of a fast reading.
        reference_variance: Error variance of a reference reading.
        quantity_prior_mean: Prior mean of ``x``.
        quantity_prior_variance: Prior variance of ``x`` (positive).
        bias_level: ``mu``, the level of the line at the initial time.
        bias_prior_mean: Prior mean of the bias at the initial time (so the
            deviation starts at ``bias_prior_mean - bias_level``).
        bias_prior_variance: Prior variance of the deviation (positive).
        rate_prior_mean: Prior mean of the rate ``c`` (default 0).
        rate_prior_variance: Prior variance of ``c`` (non-negative; zero holds
            the rate at its prior mean).
        initial_time: Time of the prior (default 0).

    References:
        [EQ-MEAS-FUS-110].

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
    rate_prior_mean: float = 0.0
    rate_prior_variance: float = 1.0
    initial_time: float = 0.0

    @_equation("EQ-MEAS-FUS-110")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a rate is negative, a variance or the reversion
                time is not positive, the rate variance is negative or a
                value is not finite.

        References:
            [EQ-MEAS-FUS-110]. No mathematical equation is evaluated.

        """
        # The mean-reverting model validates every field it shares.
        self.to_mean_reverting()
        require_finite_real(self.rate_prior_mean, name="rate_prior_mean")
        _check_common(self, ("rate_prior_variance",), ())

    @property
    @_equation("EQ-MEAS-FUS-082")
    def stationary_variance(self) -> float:
        """Return the stationary variance ``q_b tau / 2`` of the deviation.

        Returns:
            ``q_b tau / 2`` (zero when ``q_b`` is zero).

        References:
            [EQ-MEAS-FUS-082].

        """
        return self.to_mean_reverting().stationary_variance

    @_equation("EQ-MEAS-FUS-110")
    def with_reversion_time(self, reversion_time: float) -> RevertingTrendBiasModel:
        """Return a copy with another time constant.

        Args:
            reversion_time: The new ``tau``.

        Returns:
            The copy.

        References:
            [EQ-MEAS-FUS-110]. No mathematical equation is evaluated.

        """
        return replace(self, reversion_time=reversion_time)

    @_equation("EQ-MEAS-FUS-082")
    @_equation("EQ-MEAS-FUS-110")
    def to_mean_reverting(self) -> MeanRevertingBiasModel:
        """Return the mean-reverting model with the same rates and priors.

        This is the model with the rate held at zero; the rate fields are
        dropped. With ``rate_prior_mean = 0`` and ``rate_prior_variance = 0``
        its fusion is that of this model exactly.

        Returns:
            The :class:`~uncertis.measurement.MeanRevertingBiasModel`.

        References:
            [EQ-MEAS-FUS-110], [EQ-MEAS-FUS-082]. No mathematical equation is
            evaluated.

        """
        return MeanRevertingBiasModel(
            self.quantity_rate,
            self.drift_rate,
            self.reversion_time,
            self.fast_variance,
            self.reference_variance,
            self.quantity_prior_mean,
            self.quantity_prior_variance,
            self.bias_level,
            self.bias_prior_mean,
            self.bias_prior_variance,
            self.initial_time,
        )

    @_equation("EQ-MEAS-FUS-083")
    @_equation("EQ-MEAS-FUS-110")
    def to_trending(self) -> TrendingBiasModel:
        """Return the trending model that this model equals without reversion.

        The level of the trending model is ``b = d + c s`` with ``d`` a random
        walk of rate ``q_b``; its slope is constant (``slope_rate = 0``).

        Returns:
            The
            :class:`~uncertis.measurement.estimation.bias_dynamics.TrendingBiasModel`.

        Raises:
            ValueError: If the reversion time is finite (the models differ)
                or the rate variance is zero (the trending model needs a
                positive slope variance).

        References:
            [EQ-MEAS-FUS-110], [EQ-MEAS-FUS-083]. No mathematical equation is
            evaluated.

        """
        if not math.isinf(self.reversion_time):
            raise ValueError("the trending model is the limit of infinite reversion")
        if self.rate_prior_variance <= 0.0:
            raise ValueError("the trending model needs a positive rate variance")
        return TrendingBiasModel(
            self.quantity_rate,
            self.fast_variance,
            self.reference_variance,
            self.quantity_prior_mean,
            self.quantity_prior_variance,
            level_rate=self.drift_rate,
            slope_rate=0.0,
            bias_prior_mean=self.bias_prior_mean,
            bias_prior_variance=self.bias_prior_variance,
            slope_prior_mean=self.rate_prior_mean,
            slope_prior_variance=self.rate_prior_variance,
            initial_time=self.initial_time,
        )

    @_equation("EQ-MEAS-FUS-082")
    @_equation("EQ-MEAS-FUS-110")
    def _discretize(self, dt: float) -> tuple[Matrix, Matrix]:
        """Return ``(F, Q)`` of ``(x, d, c)`` over ``dt``.

        Args:
            dt: Positive interval.

        Returns:
            ``diag(1, phi, 1)`` and ``diag(q_x dt, Var w, 0)``.

        References:
            [EQ-MEAS-FUS-110], [EQ-MEAS-FUS-082]. The exact transition of the
            deviation is evaluated.

        """
        f2, q2 = self.to_mean_reverting()._discretize(dt)
        return (
            ((1.0, 0.0, 0.0), (0.0, f2[1][1], 0.0), (0.0, 0.0, 1.0)),
            ((q2[0][0], 0.0, 0.0), (0.0, q2[1][1], 0.0), (0.0, 0.0, 0.0)),
        )

    @_equation("EQ-MEAS-FUS-110")
    def _readings(
        self,
        fast_times: Sequence[float],
        fast_values: Sequence[float],
        reference_times: Sequence[float],
        reference_values: Sequence[float],
    ) -> list[SensorMeasurement]:
        """Return the readings as filter measurements.

        Args:
            fast_times: Times of the fast readings.
            fast_values: The fast readings.
            reference_times: Times of the reference readings.
            reference_values: The reference readings.

        Returns:
            The measurements; a fast reading at ``t`` has the observation row
            ``(1, 1, t - t0)`` and the level subtracted.

        Raises:
            ValueError: If the lengths disagree, nothing is given or a value
                is not finite.

        References:
            [EQ-MEAS-FUS-110]. No mathematical equation is evaluated.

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
                "fast",
                (require_finite_real(v, name="fast_values") - self.bias_level,),
                ((1.0, 1.0, float(t) - self.initial_time),),
                ((self.fast_variance,),),
            )
            for t, v in zip(fast_times, fast_values, strict=True)
        ]
        out += [
            SensorMeasurement(
                float(t),
                "reference",
                (require_finite_real(v, name="reference_values"),),
                ((1.0, 0.0, 0.0),),
                ((self.reference_variance,),),
            )
            for t, v in zip(reference_times, reference_values, strict=True)
        ]
        return out

    @_equation("EQ-MEAS-FUS-014")
    @_equation("EQ-MEAS-FUS-111")
    def fuse(
        self,
        fast_times: Sequence[float],
        fast_values: Sequence[float],
        reference_times: Sequence[float],
        reference_values: Sequence[float],
    ) -> RevertingTrendFusion:
        """Fuse the fast and the reference readings.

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
            [EQ-MEAS-FUS-111], [EQ-MEAS-FUS-014].

        """
        if self.rate_prior_variance == 0.0:
            return self._fuse_held_rate(
                fast_times, fast_values, reference_times, reference_values
            )
        run = async_fusion(
            self._readings(fast_times, fast_values, reference_times, reference_values),
            self._discretize,
            self.initial_time,
            (
                self.quantity_prior_mean,
                self.bias_prior_mean - self.bias_level,
                self.rate_prior_mean,
            ),
            (
                (self.quantity_prior_variance, 0.0, 0.0),
                (0.0, self.bias_prior_variance, 0.0),
                (0.0, 0.0, self.rate_prior_variance),
            ),
        )
        times = run.times
        sm, sc = run.smoothed_means, run.smoothed_covariances
        bias_mean: list[float] = []
        bias_var: list[float] = []
        for t, m, c in zip(times, sm, sc, strict=True):
            s = t - self.initial_time
            bias_mean.append(self.bias_level + m[1] + s * m[2])
            bias_var.append(c[1][1] + 2.0 * s * c[1][2] + s * s * c[2][2])
        return RevertingTrendFusion(
            times,
            tuple(m[0] for m in sm),
            tuple(c[0][0] for c in sc),
            tuple(bias_mean),
            tuple(bias_var),
            tuple(m[1] for m in sm),
            tuple(c[1][1] for c in sc),
            tuple(m[2] for m in sm),
            tuple(c[2][2] for c in sc),
            tuple(m[2] for m in run.filtered_means),
            tuple(c[2][2] for c in run.filtered_covariances),
            sc,
            _log_likelihood(run),
            run,
        )

    @_equation("EQ-MEAS-FUS-082")
    @_equation("EQ-MEAS-FUS-110")
    def _fuse_held_rate(
        self,
        fast_times: Sequence[float],
        fast_values: Sequence[float],
        reference_times: Sequence[float],
        reference_values: Sequence[float],
    ) -> RevertingTrendFusion:
        """Fuse with the rate held at its prior mean (a known line).

        The known line ``c s`` is subtracted from the fast readings and the
        mean-reverting model of the remainder is fused; the singular prior of
        the rate is never factored.

        Args:
            fast_times: Times of the fast readings.
            fast_values: The fast readings.
            reference_times: Times of the reference readings.
            reference_values: The reference readings.

        Returns:
            The result, with a rate of zero variance.

        Raises:
            ValueError: As :meth:`fuse`.

        References:
            [EQ-MEAS-FUS-110], [EQ-MEAS-FUS-082]. No mathematical equation is
            evaluated beyond the subtraction of the line.

        """
        c = self.rate_prior_mean
        if len(fast_times) != len(fast_values):
            raise ValueError("each time sequence needs one value per time")
        corrected = [
            require_finite_real(v, name="fast_values")
            - c * (float(t) - self.initial_time)
            for t, v in zip(fast_times, fast_values, strict=True)
        ]
        inner = self.to_mean_reverting().fuse(
            fast_times, corrected, reference_times, reference_values
        )
        n = len(inner.times)
        covariance = tuple(
            (
                (cv[0][0], cv[0][1], 0.0),
                (cv[1][0], cv[1][1], 0.0),
                (0.0, 0.0, 0.0),
            )
            for cv in inner.covariance
        )
        bias_mean = tuple(
            b + c * (t - self.initial_time)
            for t, b in zip(inner.times, inner.bias_mean, strict=True)
        )
        return RevertingTrendFusion(
            inner.times,
            inner.quantity_mean,
            inner.quantity_variance,
            bias_mean,
            inner.bias_variance,
            tuple(b - self.bias_level for b in inner.bias_mean),
            inner.bias_variance,
            (c,) * n,
            (0.0,) * n,
            (c,) * n,
            (0.0,) * n,
            covariance,
            inner.log_likelihood,
            inner.run,
        )

    @_equation("EQ-MEAS-FUS-082")
    @_equation("EQ-MEAS-FUS-110")
    def simulate(
        self,
        n_fast: int,
        fast_period: float,
        reference_every: int,
        seed: int,
    ) -> RevertingTrendRecord:
        """Simulate a record from the model by its exact transition.

        Args:
            n_fast: Number of fast ticks.
            fast_period: Interval between ticks.
            reference_every: A reference reading every this many ticks.
            seed: Seed of the generator.

        Returns:
            The record, with the simulated ``x``, ``b`` and rate.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-FUS-110], [EQ-MEAS-FUS-082].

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
        rate = self.rate_prior_mean + math.sqrt(self.rate_prior_variance) * rng.gauss(
            0.0, 1.0
        )
        inner = self.to_mean_reverting()
        sx = math.sqrt(self.quantity_rate * dt)
        phi = inner.transition_factor(dt)
        sd = math.sqrt(inner.innovation_variance(dt))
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
            b = self.bias_level + rate * (k * dt) + d
            ft.append(t)
            fv.append(x + b + sf * rng.gauss(0.0, 1.0))
            tx.append(x)
            tb.append(b)
            if k % every == 0:
                rt.append(t)
                rv.append(x + sr * rng.gauss(0.0, 1.0))
        return RevertingTrendRecord(
            tuple(ft), tuple(fv), tuple(rt), tuple(rv), tuple(tx), tuple(tb), rate
        )
