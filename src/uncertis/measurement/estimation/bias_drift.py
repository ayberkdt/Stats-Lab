"""A fast sensor with a drifting bias fused with a slow reference.

The scenario has one measurand ``x_t`` (a constant or a slow random walk), a
fast sensor that reads ``y_t = x_t + b_t + e_t`` at a short period, where the
bias ``b_t`` drifts as a random walk, and a reference that reads
``z_t = x_t + r_t`` only every few fast ticks. The sensor alone cannot
separate ``x`` from ``b``; the reference anchors the sum and lets the filter
follow the bias. The state is augmented with the bias, ``s = (x, b)``, with

``s_k = s_(k-1) + w_k``,  ``w_k ~ N(0, diag(q_x dt, q_b dt))``,

``y_k = (1, 1) s_k + e_k``,  ``z_k = (1, 0) s_k + r_k``

[EQ-MEAS-FUS-073]. The model is a linear-Gaussian state-space model, so the Kalman
filter and the Rauch-Tung-Striebel smoother of
:func:`uncertis.measurement.estimation.multirate_fusion.async_fusion` give the exact
Gaussian conditioning of the quantity and the bias on all readings; the tests compare it
with a dense conditioning of the stacked states at 1e-10. Setting ``q_b = 0`` is the
model that ignores the drift (a constant bias); its coverage and error against a
drifting truth are what :meth:`BiasDriftModel.ignoring_drift` is for [EQ-MEAS-FUS-073].

Derived here; no source is cited for the model.

Not provided here: a bias that is mean-reverting or has a deterministic trend
(see :mod:`uncertis.measurement.estimation.bias_dynamics` and
:mod:`uncertis.measurement.traceability.drift_models`), unknown noise variances, several
sensors and time-varying noise levels.

References:
    [EQ-MEAS-FUS-073], [EQ-MEAS-FUS-014], [EQ-MEAS-FUS-011],
    [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import seeded_generator
from uncertis.measurement.estimation.multirate_fusion import (
    AsyncFusion,
    SensorMeasurement,
    async_fusion,
)
from uncertis.numerics.linalg.dense import Matrix

__all__ = [
    "BiasDriftFusion",
    "BiasDriftModel",
    "BiasDriftRecord",
]

_FAST = "fast"
_REFERENCE = "reference"
_NORMAL_95 = 1.959963984540054


@dataclass(frozen=True)
class BiasDriftRecord:
    """A simulated record of the scenario.

    Attributes:
        fast_times: Times of the fast readings.
        fast_values: The fast readings ``y``.
        reference_times: Times of the reference readings (a subset of the
            fast times).
        reference_values: The reference readings ``z``.
        true_quantity: The simulated ``x`` at the fast times.
        true_bias: The simulated ``b`` at the fast times.

    References:
        [EQ-MEAS-FUS-073].

    """

    fast_times: tuple[float, ...]
    fast_values: tuple[float, ...]
    reference_times: tuple[float, ...]
    reference_values: tuple[float, ...]
    true_quantity: tuple[float, ...]
    true_bias: tuple[float, ...]


@dataclass(frozen=True)
class BiasDriftFusion:
    """Result of fusing a record with the augmented bias model.

    Attributes:
        times: Initial time followed by the distinct reading times.
        quantity_mean: Smoothed mean of ``x`` at each time.
        quantity_variance: Smoothed variance of ``x``.
        bias_mean: Smoothed mean of ``b``.
        bias_variance: Smoothed variance of ``b``.
        covariance: Smoothed covariance of ``(x, b)`` at each time.
        filtered_quantity_mean: Filtered mean of ``x`` (readings up to the
            time only).
        filtered_bias_mean: Filtered mean of ``b``.
        filtered_bias_variance: Filtered variance of ``b``.
        filtered_quantity_variance: Filtered variance of ``x``.
        log_likelihood: Gaussian log density of all readings.
        run: The underlying
        :class:`~uncertis.measurement.estimation.multirate_fusion.AsyncFusion`.

    References:
        [EQ-MEAS-FUS-073].

    """

    times: tuple[float, ...]
    quantity_mean: tuple[float, ...]
    quantity_variance: tuple[float, ...]
    bias_mean: tuple[float, ...]
    bias_variance: tuple[float, ...]
    covariance: tuple[Matrix, ...]
    filtered_quantity_mean: tuple[float, ...]
    filtered_quantity_variance: tuple[float, ...]
    filtered_bias_mean: tuple[float, ...]
    filtered_bias_variance: tuple[float, ...]
    log_likelihood: float
    run: AsyncFusion

    @_equation("EQ-MEAS-FUS-073")
    def bias_interval(
        self, index: int, *, filtered: bool = False, z: float = _NORMAL_95
    ) -> tuple[float, float]:
        """Return a normal interval for the bias at one time.

        Args:
            index: Index into ``times``.
            filtered: Use the filtered rather than the smoothed moments.
            z: Half-width in standard deviations (default 95 %).

        Returns:
            Lower and upper limits ``mean -+ z sd``.

        Raises:
            ValueError: If ``z`` is not positive and finite.
            IndexError: If ``index`` is out of range.

        References:
            [EQ-MEAS-FUS-073].

        """
        half = require_finite_real(z, name="z")
        if half <= 0.0:
            raise ValueError("z must be positive")
        mean = (self.filtered_bias_mean if filtered else self.bias_mean)[index]
        var = (self.filtered_bias_variance if filtered else self.bias_variance)[index]
        width = half * math.sqrt(var)
        return (mean - width, mean + width)


@dataclass(frozen=True)
class BiasDriftModel:
    """The augmented quantity-and-bias model and its noise levels.

    Attributes:
        quantity_rate: ``q_x >= 0``, variance growth per unit time of the
            quantity (0 for a constant quantity).
        drift_rate: ``q_b >= 0``, variance growth per unit time of the bias
            (0 for a constant bias, the model that ignores drift).
        fast_variance: Error variance of a fast reading.
        reference_variance: Error variance of a reference reading.
        quantity_prior_mean: Prior mean of ``x`` at the initial time.
        quantity_prior_variance: Prior variance of ``x`` (positive).
        bias_prior_mean: Prior mean of ``b`` (default 0).
        bias_prior_variance: Prior variance of ``b`` (positive).
        initial_time: Time of the prior (default 0).

    References:
        [EQ-MEAS-FUS-073].

    """

    quantity_rate: float
    drift_rate: float
    fast_variance: float
    reference_variance: float
    quantity_prior_mean: float
    quantity_prior_variance: float
    bias_prior_mean: float = 0.0
    bias_prior_variance: float = 1.0
    initial_time: float = 0.0

    @_equation("EQ-MEAS-FUS-073")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a rate is negative, a variance is not positive or
                a value is not finite.

        References:
            [EQ-MEAS-FUS-073]. No mathematical equation is evaluated.

        """
        for name in ("quantity_rate", "drift_rate"):
            if require_finite_real(getattr(self, name), name=name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        for name in (
            "fast_variance",
            "reference_variance",
            "quantity_prior_variance",
            "bias_prior_variance",
        ):
            if require_finite_real(getattr(self, name), name=name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name in ("quantity_prior_mean", "bias_prior_mean", "initial_time"):
            require_finite_real(getattr(self, name), name=name)

    @_equation("EQ-MEAS-FUS-073")
    def ignoring_drift(self) -> BiasDriftModel:
        """Return the same model with a constant bias.

        Returns:
            A copy with ``drift_rate = 0``.

        References:
            [EQ-MEAS-FUS-073]. No mathematical equation is evaluated.

        """
        return replace(self, drift_rate=0.0)

    @_equation("EQ-MEAS-FUS-073")
    def _discretize(self, dt: float) -> tuple[Matrix, Matrix]:
        """Return ``(F, Q)`` for an interval ``dt``.

        Args:
            dt: Positive interval.

        Returns:
            The identity transition and ``diag(q_x dt, q_b dt)``.

        References:
            [EQ-MEAS-FUS-073]. The random-walk covariance is evaluated.

        """
        return (
            ((1.0, 0.0), (0.0, 1.0)),
            ((self.quantity_rate * dt, 0.0), (0.0, self.drift_rate * dt)),
        )

    @_equation("EQ-MEAS-FUS-014")
    @_equation("EQ-MEAS-FUS-073")
    @_scientific_method(
        "uncertis.bias_drift_model.fuse",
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

        Args:
            fast_times: Times of the fast readings (after the initial time).
            fast_values: The fast readings.
            reference_times: Times of the reference readings.
            reference_values: The reference readings.

        Returns:
            The :class:`BiasDriftFusion` at the initial time and every
            distinct reading time.

        Raises:
            ValueError: If the lengths disagree, a time precedes the initial
                time or a value is not finite.

        References:
            [EQ-MEAS-FUS-073], [EQ-MEAS-FUS-014].

        """
        if len(fast_times) != len(fast_values) or len(reference_times) != len(
            reference_values
        ):
            raise ValueError("each time sequence needs one value per time")
        if not fast_times and not reference_times:
            raise ValueError("at least one reading is required")
        readings = [
            SensorMeasurement(
                float(t),
                _FAST,
                (require_finite_real(v, name="fast_values"),),
                ((1.0, 1.0),),
                ((self.fast_variance,),),
            )
            for t, v in zip(fast_times, fast_values, strict=True)
        ] + [
            SensorMeasurement(
                float(t),
                _REFERENCE,
                (require_finite_real(v, name="reference_values"),),
                ((1.0, 0.0),),
                ((self.reference_variance,),),
            )
            for t, v in zip(reference_times, reference_values, strict=True)
        ]
        run = async_fusion(
            readings,
            self._discretize,
            self.initial_time,
            (self.quantity_prior_mean, self.bias_prior_mean),
            (
                (self.quantity_prior_variance, 0.0),
                (0.0, self.bias_prior_variance),
            ),
        )
        loglik = math.fsum(
            -0.5
            * (math.log(item.covariance[0][0]) + item.nis + math.log(2.0 * math.pi))
            for item in run.innovations
        )
        sm, sc = run.smoothed_means, run.smoothed_covariances
        fm, fc = run.filtered_means, run.filtered_covariances
        return BiasDriftFusion(
            run.times,
            tuple(m[0] for m in sm),
            tuple(c[0][0] for c in sc),
            tuple(m[1] for m in sm),
            tuple(c[1][1] for c in sc),
            sc,
            tuple(m[0] for m in fm),
            tuple(c[0][0] for c in fc),
            tuple(m[1] for m in fm),
            tuple(c[1][1] for c in fc),
            loglik,
            run,
        )

    @_equation("EQ-MEAS-FUS-073")
    @_scientific_method(
        "uncertis.bias_drift_model.simulate",
        operation="measurement.simulation.simulate_drifting_bias",
    )
    def simulate(
        self,
        n_fast: int,
        fast_period: float,
        reference_every: int,
        seed: int,
    ) -> BiasDriftRecord:
        """Simulate a record from the model.

        The initial ``x`` and ``b`` are drawn from the priors; at each fast
        tick ``k = 1 .. n_fast`` both random walks advance by
        ``N(0, q dt)``, the fast sensor reads ``x + b`` and, when ``k`` is a
        multiple of ``reference_every``, the reference reads ``x``.

        Args:
            n_fast: Number of fast ticks.
            fast_period: Interval ``dt`` between ticks.
            reference_every: A reference reading every this many ticks.
            seed: Seed of the generator.

        Returns:
            The :class:`BiasDriftRecord`.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-FUS-073].

        """
        if isinstance(n_fast, bool) or not isinstance(n_fast, int) or n_fast < 1:
            raise ValueError("n_fast must be a positive integer")
        if (
            isinstance(reference_every, bool)
            or not isinstance(reference_every, int)
            or reference_every < 1
        ):
            raise ValueError("reference_every must be a positive integer")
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
        sx = math.sqrt(self.quantity_rate * dt)
        sb = math.sqrt(self.drift_rate * dt)
        sf = math.sqrt(self.fast_variance)
        sr = math.sqrt(self.reference_variance)
        ft: list[float] = []
        fv: list[float] = []
        rt: list[float] = []
        rv: list[float] = []
        tx: list[float] = []
        tb: list[float] = []
        for k in range(1, n_fast + 1):
            x += sx * rng.gauss(0.0, 1.0)
            b += sb * rng.gauss(0.0, 1.0)
            t = self.initial_time + k * dt
            ft.append(t)
            fv.append(x + b + sf * rng.gauss(0.0, 1.0))
            tx.append(x)
            tb.append(b)
            if k % reference_every == 0:
                rt.append(t)
                rv.append(x + sr * rng.gauss(0.0, 1.0))
        return BiasDriftRecord(
            tuple(ft), tuple(fv), tuple(rt), tuple(rv), tuple(tx), tuple(tb)
        )
