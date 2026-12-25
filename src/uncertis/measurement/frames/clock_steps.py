"""A clock model with step adjustments and the error of an extrapolated time.

:mod:`uncertis.measurement.frames.clock_model` fits one quadratic offset function to
the comparisons of a relative clock with an absolute scale. A clock that was
set (stepped) at known readings has a separate offset after each step and the
same rate and drift:

    ``y(x) = T - r = a_k + rho x + (c / 2) x^2``,  ``x = r - r0``,

where ``a_k`` is the offset of the segment ``k`` (the readings from the
``k``-th step on). The parameters ``(a_0, ..., a_K, rho, c)`` are fitted by
generalised least squares and a step size is the difference of two
neighbouring offsets [EQ-MEAS-TIME-062]. Outside the span of the comparisons a
fitted polynomial does not describe the clock: when the frequency follows a
random walk with the intensity ``q`` the time error grows beyond the
parameter uncertainty by the variance ``q h^3 / 3`` at the distance ``h`` from
the nearest comparison [EQ-MEAS-TIME-063]. Everything is derived here from the
linear model; no source is claimed.

References:
    [EQ-MEAS-TIME-062], [EQ-MEAS-TIME-063], [EQ-MEAS-TIME-043],
    [EQ-MEAS-TIME-044].

"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_entries, finite_real
from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.numerics.linalg import inverse_spd, matmul, transpose

__all__ = ["ExtrapolatedTime", "SteppedClockModel", "fit_stepped_clock_model"]


@dataclass(frozen=True)
class ExtrapolatedTime:
    """A converted time with the parameter part and the model part of its error.

    Attributes:
        stamp: The converted timestamp.
        standard_uncertainty: Total standard uncertainty in seconds,
            ``sqrt(parameter^2 + model_error^2 + reading^2)``.
        parameter_uncertainty: Standard uncertainty from the fitted
            parameters, in seconds.
        model_error: Standard uncertainty ``sqrt(q h^3 / 3)`` of the
            frequency random walk beyond the comparisons, in seconds.
        distance: ``h``, the distance in seconds of the reading from the span
            of the comparisons (0 inside it).

    References:
        [EQ-MEAS-TIME-063]. No mathematical equation is evaluated.

    """

    stamp: TimeStamp
    standard_uncertainty: float
    parameter_uncertainty: float
    model_error: float
    distance: float

    @_equation("EQ-MEAS-TIME-063")
    def interval(self, coverage_factor: float = 1.96) -> tuple[float, float]:
        """Return the interval of the absolute time in seconds.

        Args:
            coverage_factor: Multiplier ``k`` of the standard uncertainty.

        Returns:
            ``(T - k u, T + k u)`` in the seconds of the stamp.

        Raises:
            ValueError: If ``coverage_factor`` is not positive.

        References:
            [EQ-MEAS-TIME-063].

        """
        k = require_finite_real(coverage_factor, name="coverage_factor")
        if k <= 0.0:
            raise ValueError("coverage_factor must be positive")
        half = k * self.standard_uncertainty
        return self.stamp.seconds - half, self.stamp.seconds + half


@dataclass(frozen=True)
class SteppedClockModel:
    """The fitted relation of a stepped relative clock to an absolute scale.

    Attributes:
        reference_reading: ``r0``, in seconds of the relative clock.
        step_epochs: Increasing readings at which the offset steps; the
            reading ``r`` belongs to segment ``#{s_k <= r}``.
        parameters: ``(a_0, ..., a_K, rho)`` or ``(a_0, ..., a_K, rho, c)``:
            offsets in seconds, the dimensionless rate offset and the drift
            in 1/s.
        covariance: Covariance matrix of the parameters.
        chi_squared: Weighted sum of squared residuals.
        degrees_of_freedom: ``n - p``.
        span: Smallest and largest relative reading compared.
        relative_epoch: Epoch label the relative readings must carry.
        absolute_scale: Scale of the converted stamps.
        absolute_epoch: Epoch label of the converted stamps.

    Raises:
        ValueError: If the sizes of the steps, parameters and covariance
            disagree.

    References:
        [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

    """

    reference_reading: float
    step_epochs: tuple[float, ...]
    parameters: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    chi_squared: float
    degrees_of_freedom: int
    span: tuple[float, float]
    relative_epoch: str
    absolute_scale: TimeScale
    absolute_epoch: str

    @_equation("EQ-MEAS-TIME-062")
    def __post_init__(self) -> None:
        """Validate the sizes.

        Raises:
            ValueError: If the sizes disagree.

        References:
            [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

        """
        p = len(self.parameters)
        k = len(self.step_epochs) + 1
        if p not in (k + 1, k + 2) or len(self.covariance) != p:
            raise ValueError("one offset per segment, a rate, a drift, a covariance")

    @property
    @_equation("EQ-MEAS-TIME-062")
    def segments(self) -> int:
        """Return the number of segments, one more than the steps.

        Returns:
            ``K + 1``.

        References:
            [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

        """
        return len(self.step_epochs) + 1

    @_equation("EQ-MEAS-TIME-062")
    def segment_of(self, reading: float) -> int:
        """Return the segment of a reading.

        Args:
            reading: Reading of the relative clock in seconds.

        Returns:
            The number of step epochs not after the reading, so a reading at
            a step epoch belongs to the new segment.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-MEAS-TIME-062].

        """
        finite_real(reading, "reading")
        return bisect_right(self.step_epochs, reading)

    @_equation("EQ-MEAS-TIME-062")
    def _gradient(self, reading: float) -> tuple[float, ...]:
        """Return ``dy/d(parameters)`` at a reading.

        Args:
            reading: Reading of the relative clock.

        Returns:
            The segment indicator, then ``x`` and, with a drift, ``x^2 / 2``.

        References:
            [EQ-MEAS-TIME-062].

        """
        x = reading - self.reference_reading
        k = self.segments
        indicator = [0.0] * k
        indicator[self.segment_of(reading)] = 1.0
        tail = (x, 0.5 * x * x)[: len(self.parameters) - k]
        return (*indicator, *tail)

    @_equation("EQ-MEAS-TIME-063")
    def _quadratic_form(self, vector: Sequence[float]) -> float:
        """Return ``v' C v`` for a vector over the parameters.

        Args:
            vector: Coefficients of the combination.

        Returns:
            The variance of ``v' theta``.

        References:
            [EQ-MEAS-TIME-063].

        """
        p = len(vector)
        return math.fsum(
            vector[i] * self.covariance[i][j] * vector[j]
            for i in range(p)
            for j in range(p)
        )

    @_equation("EQ-MEAS-TIME-062")
    def step_size(self, step: int) -> tuple[float, float]:
        """Return the size of one step and its standard uncertainty.

        Args:
            step: Index ``1 .. K`` of the step at ``step_epochs[step - 1]``.

        Returns:
            ``a_step - a_(step - 1)`` in seconds and
            ``sqrt(C_ss + C_tt - 2 C_st)``.

        Raises:
            ValueError: If ``step`` is not between 1 and the number of steps.

        References:
            [EQ-MEAS-TIME-062].

        """
        if not 1 <= step <= len(self.step_epochs):
            raise ValueError("step must be between 1 and the number of steps")
        vector = [0.0] * len(self.parameters)
        vector[step], vector[step - 1] = 1.0, -1.0
        value = self.parameters[step] - self.parameters[step - 1]
        return value, math.sqrt(max(self._quadratic_form(vector), 0.0))

    @_equation("EQ-MEAS-TIME-063")
    def to_absolute(
        self,
        reading: TimeStamp,
        reading_sd: float = 0.0,
        frequency_walk: float = 0.0,
    ) -> ExtrapolatedTime:
        """Convert a relative reading, adding the error of an extrapolation.

        ``T = r + g' theta`` with ``g`` the gradient of the reading's
        segment; the variance is ``g' C g + q h^3 / 3 + (1 + rho + c x)^2
        u_r^2`` where ``h`` is the distance of the reading from the span of
        the comparisons and ``q`` the intensity of the frequency random walk
        (the variance of the frequency change per second, in 1/s). A reading
        after the last step lies in the last segment.

        Args:
            reading: Reading of the relative clock.
            reading_sd: Standard uncertainty of the reading itself in seconds.
            frequency_walk: ``q`` in 1/s; zero keeps only the parameter
                uncertainty.

        Returns:
            The absolute timestamp with its uncertainty and its parts.

        Raises:
            ValueError: For a stamp on another scale or epoch, a negative
                ``reading_sd`` or a negative ``frequency_walk``.

        References:
            [EQ-MEAS-TIME-063].

        """
        if reading.scale != TimeScale.RELATIVE or reading.epoch != self.relative_epoch:
            raise ValueError(
                f"a relative stamp on the epoch {self.relative_epoch!r} is required"
            )
        u = require_finite_real(reading_sd, name="reading_sd")
        q = require_finite_real(frequency_walk, name="frequency_walk")
        if u < 0.0 or q < 0.0:
            raise ValueError("reading_sd and frequency_walk must not be negative")
        g = self._gradient(reading.seconds)
        y = math.fsum(gi * pi for gi, pi in zip(g, self.parameters, strict=True))
        x = reading.seconds - self.reference_reading
        k = self.segments
        rho = self.parameters[k]
        drift = self.parameters[k + 1] if len(self.parameters) == k + 2 else 0.0
        slope = 1.0 + rho + drift * x
        h = max(self.span[0] - reading.seconds, reading.seconds - self.span[1], 0.0)
        parameter_variance = max(self._quadratic_form(g), 0.0)
        model_variance = q * h**3 / 3.0
        total = parameter_variance + model_variance + (slope * u) ** 2
        return ExtrapolatedTime(
            TimeStamp(reading.seconds + y, self.absolute_scale, self.absolute_epoch),
            math.sqrt(total),
            math.sqrt(parameter_variance),
            math.sqrt(model_variance),
            h,
        )


@_equation("EQ-MEAS-TIME-043")
@_equation("EQ-MEAS-TIME-062")
@_scientific_method(
    "uncertis.fit_stepped_clock_model", operation="measurement.time.clock_model_fit"
)
def fit_stepped_clock_model(
    readings: Sequence[float],
    absolute: Sequence[float],
    step_epochs: Sequence[float],
    sds: Sequence[float] | None = None,
    *,
    covariance: Sequence[Sequence[float]] | None = None,
    degree: int = 2,
    reference_reading: float | None = None,
    relative_epoch: str = "relative clock",
    absolute_scale: TimeScale = TimeScale.TAI,
    absolute_epoch: str = "absolute epoch",
) -> SteppedClockModel:
    """Fit a clock with an offset after each step and a common rate and drift.

    With the design matrix ``A`` (row ``i``: the indicator of the segment of
    ``r_i``, then ``x_i`` and ``x_i^2 / 2`` as far as ``degree`` asks) and the
    error covariance ``S`` of the comparisons, the estimate is
    ``theta = (A' S^-1 A)^-1 A' S^-1 y`` with covariance ``(A' S^-1 A)^-1``
    (derived here). With no step epoch the design equals that of
    :func:`uncertis.measurement.fit_clock_model`.

    Args:
        readings: Readings ``r_i`` of the relative clock in seconds.
        absolute: The simultaneous absolute times ``T_i`` in seconds.
        step_epochs: Readings at which the offset steps, strictly increasing
            (may be empty); a comparison at a step epoch belongs to the new
            segment and every segment needs at least one comparison.
        sds: Standard uncertainties of ``T_i - r_i``; give either ``sds`` or
            ``covariance``.
        covariance: Full covariance matrix of the comparison errors.
        degree: 1 for offsets and rate, 2 for offsets, rate and drift.
        reference_reading: ``r_0``; the mean of the readings by default.
        relative_epoch: Epoch label of the relative readings.
        absolute_scale: Scale of the absolute times.
        absolute_epoch: Epoch label of the absolute times.

    Returns:
        The fitted model.

    Raises:
        ValueError: If the inputs disagree in size, the step epochs are not
            increasing, a segment has no comparison, there are fewer
            comparisons than parameters, uncertainties are not positive, the
            covariance is not positive definite, or the readings do not
            determine the parameters.

    References:
        [EQ-MEAS-TIME-062], [EQ-MEAS-TIME-043].

    """
    finite_entries(covariance or (), "covariance")
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    r = [require_finite_real(v, name="readings") for v in readings]
    t = [require_finite_real(v, name="absolute") for v in absolute]
    steps = tuple(require_finite_real(v, name="step_epochs") for v in step_epochs)
    if any(steps[i + 1] <= steps[i] for i in range(len(steps) - 1)):
        raise ValueError("step_epochs must be strictly increasing")
    n = len(r)
    k = len(steps) + 1
    p = k + degree
    if len(t) != n or n < p:
        raise ValueError(f"at least {p} paired comparisons are required")
    segment = [bisect_right(steps, v) for v in r]
    if len(set(segment)) != k:
        raise ValueError("every segment between the steps needs a comparison")
    if (sds is None) == (covariance is None):
        raise ValueError("give either sds or covariance")
    if sds is not None:
        if len(sds) != n:
            raise ValueError("sds must have one entry per comparison")
        sigma = [require_finite_real(s, name="sds") for s in sds]
        if any(s <= 0.0 for s in sigma):
            raise ValueError("sds must be positive")
        weights = tuple(
            tuple(1.0 / (sigma[i] ** 2) if i == j else 0.0 for j in range(n))
            for i in range(n)
        )
    else:
        assert covariance is not None
        if len(covariance) != n or any(len(row) != n for row in covariance):
            raise ValueError("covariance must be n by n")
        weights = inverse_spd(tuple(tuple(float(v) for v in row) for row in covariance))
    r0 = (
        math.fsum(r) / n
        if reference_reading is None
        else require_finite_real(reference_reading, name="reference_reading")
    )
    x = [v - r0 for v in r]
    y = [ti - ri for ti, ri in zip(t, r, strict=True)]
    design = tuple(
        (
            *(1.0 if j == segment[i] else 0.0 for j in range(k)),
            *(x[i], 0.5 * x[i] * x[i])[:degree],
        )
        for i in range(n)
    )
    at = transpose(design)
    normal = matmul(matmul(at, weights), design)
    try:
        cov = inverse_spd(normal)
    except ValueError as error:
        raise ValueError("the readings do not determine the parameters") from error
    rhs = matmul(at, matmul(weights, tuple((v,) for v in y)))
    theta = tuple(math.fsum(cov[i][j] * rhs[j][0] for j in range(p)) for i in range(p))
    resid = tuple(
        (y[i] - math.fsum(design[i][j] * theta[j] for j in range(p)),) for i in range(n)
    )
    wres = matmul(weights, resid)
    chi2 = math.fsum(resid[i][0] * wres[i][0] for i in range(n))
    return SteppedClockModel(
        r0,
        steps,
        theta,
        cov,
        chi2,
        n - p,
        (min(r), max(r)),
        relative_epoch,
        absolute_scale,
        absolute_epoch,
    )
