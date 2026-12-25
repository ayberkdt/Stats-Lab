"""A clock model between a relative clock and an absolute time scale.

A relative clock (a data logger counting seconds since its start) is compared
with an absolute scale (TAI, say) at several instants. The difference of the
two readings is modelled as a quadratic function of the elapsed relative time:

    ``y(x) = T - r = a + rho x + (c / 2) x^2``,  ``x = r - r0``,

with the offset ``a`` at the reference reading ``r0``, the fractional rate
offset ``rho`` and the frequency drift ``c`` (derived here, see
[EQ-MEAS-TIME-043]). The parameters are fitted by weighted least squares, or
by generalised least squares when the comparisons have a covariance matrix,
and the covariance of the parameters propagates to a converted time
[EQ-MEAS-TIME-044], to the inverse conversion and to the elapsed absolute time
between two relative readings [EQ-MEAS-TIME-045]. Everything is derived here
from the linear model; no source is claimed.

References:
    [EQ-MEAS-TIME-043], [EQ-MEAS-TIME-044], [EQ-MEAS-TIME-045],
    [EQ-MEAS-QC-002].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_entries
from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.numerics.linalg import inverse_spd, matmul, transpose

__all__ = ["ClockModel", "ConvertedTime", "fit_clock_model"]


@dataclass(frozen=True)
class ConvertedTime:
    """A converted time with its standard uncertainty.

    Attributes:
        stamp: The converted timestamp.
        standard_uncertainty: Standard uncertainty in seconds.
        extrapolated: ``True`` when the reading lies outside the span of the
            comparisons the model was fitted to; the uncertainty then covers
            the fitted parameters only, not a model error.

    References:
        [EQ-MEAS-TIME-044]. No mathematical equation is evaluated.

    """

    stamp: TimeStamp
    standard_uncertainty: float
    extrapolated: bool


@dataclass(frozen=True)
class ClockModel:
    """The fitted relation between a relative clock and an absolute scale.

    Attributes:
        reference_reading: ``r0``, in seconds of the relative clock.
        parameters: ``(a, rho)`` or ``(a, rho, c)``: offset in seconds,
            dimensionless rate offset and drift in 1/s.
        covariance: Covariance matrix of the parameters.
        chi_squared: Weighted sum of squared residuals.
        degrees_of_freedom: ``n - p``.
        span: Smallest and largest relative reading compared.
        relative_epoch: Epoch label the relative readings must carry.
        absolute_scale: Scale of the converted stamps.
        absolute_epoch: Epoch label of the converted stamps.

    Raises:
        ValueError: If the parameter and covariance sizes disagree.

    References:
        [EQ-MEAS-TIME-043]. No mathematical equation is evaluated.

    """

    reference_reading: float
    parameters: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    chi_squared: float
    degrees_of_freedom: int
    span: tuple[float, float]
    relative_epoch: str
    absolute_scale: TimeScale
    absolute_epoch: str

    @_equation("EQ-MEAS-TIME-043")
    def __post_init__(self) -> None:
        """Validate the sizes.

        Raises:
            ValueError: If the sizes disagree.

        References:
            [EQ-MEAS-TIME-043]. No mathematical equation is evaluated.

        """
        p = len(self.parameters)
        if p not in (2, 3) or len(self.covariance) != p:
            raise ValueError("two or three parameters with a matching covariance")

    @_equation("EQ-MEAS-TIME-044")
    def _gradient(self, x: float) -> tuple[float, ...]:
        """Return ``dy/d(parameters)`` at ``x``.

        Args:
            x: Elapsed relative time ``r - r0``.

        Returns:
            ``(1, x)`` or ``(1, x, x^2 / 2)``.

        References:
            [EQ-MEAS-TIME-044].

        """
        full = (1.0, x, 0.5 * x * x)
        return full[: len(self.parameters)]

    @_equation("EQ-MEAS-TIME-044")
    def _slope(self, x: float) -> float:
        """Return ``dT/dr = 1 + rho + c x`` at ``x``.

        Args:
            x: Elapsed relative time.

        Returns:
            The rate of the absolute time against the relative clock.

        References:
            [EQ-MEAS-TIME-044].

        """
        drift = self.parameters[2] if len(self.parameters) == 3 else 0.0
        return 1.0 + self.parameters[1] + drift * x

    @_equation("EQ-MEAS-TIME-044")
    def _variance_of_parameters(self, vector: Sequence[float]) -> float:
        """Return ``v' C v`` for a vector over the parameters.

        Args:
            vector: Coefficients of the combination.

        Returns:
            The variance of ``v' theta``.

        References:
            [EQ-MEAS-TIME-044].

        """
        p = len(vector)
        return math.fsum(
            vector[i] * self.covariance[i][j] * vector[j]
            for i in range(p)
            for j in range(p)
        )

    @_equation("EQ-MEAS-TIME-043")
    def _check_relative(self, stamp: TimeStamp) -> float:
        """Return ``x = r - r0`` of a relative stamp.

        Args:
            stamp: Relative-clock timestamp.

        Returns:
            Elapsed relative time since the reference reading.

        Raises:
            ValueError: For another scale or epoch.

        References:
            [EQ-MEAS-TIME-043]. No mathematical equation is evaluated.

        """
        if stamp.scale != TimeScale.RELATIVE or stamp.epoch != self.relative_epoch:
            raise ValueError(
                f"a relative stamp on the epoch {self.relative_epoch!r} is required"
            )
        return stamp.seconds - self.reference_reading

    @_equation("EQ-MEAS-TIME-044")
    def to_absolute(self, reading: TimeStamp, reading_sd: float = 0.0) -> ConvertedTime:
        """Convert a relative reading to the absolute scale.

        ``T = r + a + rho x + (c / 2) x^2`` with variance
        ``g' C g + (1 + rho + c x)^2 u_r^2``, ``g = (1, x, x^2 / 2)``.

        Args:
            reading: Reading of the relative clock.
            reading_sd: Standard uncertainty of the reading itself in
                seconds, independent of the fitted parameters.

        Returns:
            The absolute timestamp with its standard uncertainty.

        Raises:
            ValueError: For a stamp on another scale or epoch, or a negative
                ``reading_sd``.

        References:
            [EQ-MEAS-TIME-044].

        """
        x = self._check_relative(reading)
        u = require_finite_real(reading_sd, name="reading_sd")
        if u < 0.0:
            raise ValueError("reading_sd must not be negative")
        g = self._gradient(x)
        y = math.fsum(gi * pi for gi, pi in zip(g, self.parameters, strict=True))
        variance = self._variance_of_parameters(g) + (self._slope(x) * u) ** 2
        return ConvertedTime(
            TimeStamp(reading.seconds + y, self.absolute_scale, self.absolute_epoch),
            math.sqrt(max(variance, 0.0)),
            not self.span[0] <= reading.seconds <= self.span[1],
        )

    @_equation("EQ-MEAS-TIME-045")
    def to_relative(
        self, absolute: TimeStamp, absolute_sd: float = 0.0
    ) -> tuple[TimeStamp, float]:
        """Convert an absolute time to a reading of the relative clock.

        Solves ``x + a + rho x + (c / 2) x^2 = T - r0`` for ``x`` with the
        root that continues the linear one,
        ``x = 2 q / (b + sqrt(b^2 + 2 c q))``, ``b = 1 + rho``,
        ``q = T - r0 - a``. The variance is ``(g' C g + u_T^2) / s^2`` with
        ``s = 1 + rho + c x`` (implicit function theorem).

        Args:
            absolute: Timestamp on the absolute scale and epoch of the model.
            absolute_sd: Standard uncertainty of ``T`` in seconds.

        Returns:
            The relative timestamp and its standard uncertainty.

        Raises:
            ValueError: For a stamp on another scale or epoch, a negative
                ``absolute_sd`` or when no real root exists.

        References:
            [EQ-MEAS-TIME-045].

        """
        if (
            absolute.scale != self.absolute_scale
            or absolute.epoch != self.absolute_epoch
        ):
            raise ValueError(
                f"a {self.absolute_scale} stamp on the epoch "
                f"{self.absolute_epoch!r} is required"
            )
        u = require_finite_real(absolute_sd, name="absolute_sd")
        if u < 0.0:
            raise ValueError("absolute_sd must not be negative")
        a, rho = self.parameters[0], self.parameters[1]
        c = self.parameters[2] if len(self.parameters) == 3 else 0.0
        b = 1.0 + rho
        q = absolute.seconds - self.reference_reading - a
        disc = b * b + 2.0 * c * q
        if disc < 0.0 or b + math.sqrt(max(disc, 0.0)) == 0.0:
            raise ValueError("the model has no real inverse at this time")
        x = 2.0 * q / (b + math.sqrt(disc))
        variance = (self._variance_of_parameters(self._gradient(x)) + u * u) / (
            self._slope(x) ** 2
        )
        return (
            TimeStamp(
                self.reference_reading + x, TimeScale.RELATIVE, self.relative_epoch
            ),
            math.sqrt(max(variance, 0.0)),
        )

    @_equation("EQ-MEAS-TIME-045")
    def elapsed_absolute(
        self,
        first: TimeStamp,
        second: TimeStamp,
        first_sd: float = 0.0,
        second_sd: float = 0.0,
    ) -> tuple[float, float]:
        """Return the absolute time between two relative readings.

        The two conversions share the fitted parameters, so the variance of
        the difference is ``(g_2 - g_1)' C (g_2 - g_1) + s_1^2 u_1^2 +
        s_2^2 u_2^2`` and not the sum of the two converted variances.

        Args:
            first: Earlier reading of the relative clock.
            second: Later reading of the relative clock.
            first_sd: Standard uncertainty of the first reading.
            second_sd: Standard uncertainty of the second reading.

        Returns:
            ``T_2 - T_1`` in seconds and its standard uncertainty.

        Raises:
            ValueError: For a stamp on another scale or epoch, or a negative
                uncertainty.

        References:
            [EQ-MEAS-TIME-045].

        """
        x1 = self._check_relative(first)
        x2 = self._check_relative(second)
        u1 = require_finite_real(first_sd, name="first_sd")
        u2 = require_finite_real(second_sd, name="second_sd")
        if u1 < 0.0 or u2 < 0.0:
            raise ValueError("reading uncertainties must not be negative")
        g1, g2 = self._gradient(x1), self._gradient(x2)
        diff = tuple(b - a for a, b in zip(g1, g2, strict=True))
        value = (second.seconds - first.seconds) + math.fsum(
            d * p for d, p in zip(diff, self.parameters, strict=True)
        )
        variance = (
            self._variance_of_parameters(diff)
            + (self._slope(x1) * u1) ** 2
            + (self._slope(x2) * u2) ** 2
        )
        return value, math.sqrt(max(variance, 0.0))


@_equation("EQ-MEAS-QC-002")
@_equation("EQ-MEAS-TIME-043")
@_scientific_method(
    "uncertis.fit_clock_model", operation="measurement.time.clock_model_fit"
)
def fit_clock_model(
    readings: Sequence[float],
    absolute: Sequence[float],
    sds: Sequence[float] | None = None,
    *,
    covariance: Sequence[Sequence[float]] | None = None,
    degree: int = 2,
    reference_reading: float | None = None,
    relative_epoch: str = "relative clock",
    absolute_scale: TimeScale = TimeScale.TAI,
    absolute_epoch: str = "absolute epoch",
) -> ClockModel:
    """Fit offset, rate and drift of a relative clock to an absolute scale.

    The data are ``y_i = T_i - r_i`` at ``x_i = r_i - r_0``. With the design
    matrix ``A`` (rows ``(1, x_i, x_i^2 / 2)`` truncated to ``degree + 1``
    columns) and the error covariance ``S`` of the comparisons, the estimate
    is ``theta = (A' S^-1 A)^-1 A' S^-1 y`` with covariance
    ``(A' S^-1 A)^-1`` and ``chi^2 = (y - A theta)' S^-1 (y - A theta)``
    (generalised least squares, derived here; weighted least squares when
    ``S`` is diagonal).

    Args:
        readings: Readings ``r_i`` of the relative clock in seconds.
        absolute: The simultaneous absolute times ``T_i`` in seconds (any
            consistent epoch, kept as the label ``absolute_epoch``).
        sds: Standard uncertainties of ``T_i - r_i``; give either ``sds`` or
            ``covariance``.
        covariance: Full covariance matrix of the comparison errors.
        degree: 1 for offset and rate, 2 for offset, rate and drift.
        reference_reading: ``r_0``; the mean of the readings by default.
        relative_epoch: Epoch label of the relative readings.
        absolute_scale: Scale of the absolute times.
        absolute_epoch: Epoch label of the absolute times.

    Returns:
        The fitted model.

    Raises:
        ValueError: If the inputs disagree in size, there are fewer
            comparisons than parameters, uncertainties are not positive, the
            covariance is not positive definite, or the readings do not
            determine the parameters.

    References:
        [EQ-MEAS-TIME-043], [EQ-MEAS-QC-002].

    """
    finite_entries(covariance or (), "covariance")
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    r = [require_finite_real(v, name="readings") for v in readings]
    t = [require_finite_real(v, name="absolute") for v in absolute]
    n = len(r)
    p = degree + 1
    if len(t) != n or n < p:
        raise ValueError(f"at least {p} paired comparisons are required")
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
    full = [(1.0, xi, 0.5 * xi * xi) for xi in x]
    design = tuple(row[:p] for row in full)
    at = transpose(design)
    normal = matmul(matmul(at, weights), design)
    try:
        cov = inverse_spd(normal)
    except ValueError as error:
        raise ValueError("the readings do not determine the parameters") from error
    wy = matmul(weights, tuple((v,) for v in y))
    rhs = matmul(at, wy)
    theta = tuple(math.fsum(cov[i][k] * rhs[k][0] for k in range(p)) for i in range(p))
    resid = tuple(
        (y[i] - math.fsum(design[i][k] * theta[k] for k in range(p)),) for i in range(n)
    )
    wres = matmul(weights, resid)
    chi2 = math.fsum(resid[i][0] * wres[i][0] for i in range(n))
    return ClockModel(
        r0,
        theta,
        cov,
        chi2,
        n - p,
        (min(r), max(r)),
        relative_epoch,
        absolute_scale,
        absolute_epoch,
    )
