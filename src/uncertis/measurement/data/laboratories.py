"""Baselines for the measurement laboratories (synthetic, analytic).

Each function here is the small analytic kernel that a laboratory exercise
checks a numerical or Monte Carlo pipeline against. They are synthetic
baselines with closed forms; none of them is a claim about real hardware.

``tilt_from_gravity`` and ``tilt_uncertainty``
    pitch and roll from a static accelerometer triple, with the first-order
    uncertainty ``sigma / g`` for pitch and ``sigma / (g cos pitch)`` for
    roll; the roll is undefined at ±90 degrees of pitch and the first-order
    formula is flagged near it [EQ-MEAS-LAB-001].
``TwoDofChain``
    the fixed-free two-mass chain: eigenvalues, natural frequencies,
    mass-normalised mode shapes with a fixed sign convention, and
    first-order frequency uncertainty from independent stiffness
    uncertainties [EQ-MEAS-LAB-002].
``heater_step_response`` and ``node_energy_balance``
    a thermal node heated by a power step and read by a first-order
    sensor: closed-form node and sensor rises, the sensor lag and its peak,
    and the energy balance [EQ-MEAS-LAB-003].
``pixel_mean_uncertainty``
    the standard uncertainty of an area mean with common, exponentially
    correlated and independent errors [EQ-MEAS-LAB-004].
``weibull_strength_summary``
    the Weibull fit of rupture stresses with observed-information
    covariance, a profile-likelihood interval for the scale, the mean
    strength by the delta method and a parametric bootstrap
    [EQ-MEAS-LAB-005]. Characteristic strength (the Weibull scale) and mean
    strength are different measurands; the summary names both.

Assumptions:
    Isotropic white accelerometer noise; independent stiffness
    uncertainties; a linear thermal node with constant coefficients;
    a one-dimensional pixel row; a two-parameter Weibull law.

Common pitfalls:
    - A roll angle near a pitch of ±90 degrees has no meaningful first-order
      uncertainty; read the ``first_order_valid`` flag.
    - A mode shape has no sign; the convention here makes the largest
      component positive.
    - An interval from the profile likelihood and the Wald interval differ
      in the last digit; the summary records both.

References:
    [REF-POSSOLO-2015], [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020],
    [REF-FIDUCEO-FCDR], [REF-MITTAZ-2019].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core.random_streams import check_seed
from uncertis.numerics.special.polygamma import digamma
from uncertis.stats.inference.estimation.continuous_mle import fit_weibull_mle

# --------------------------------------------------------------- tilt

#: A pitch whose cosine is below this many ``sigma / g`` is "near" ±90 degrees.
NEAR_VERTICAL_SIGMAS = 3.0


@_equation("EQ-MEAS-LAB-001")
@_scientific_method(
    "uncertis.tilt_from_gravity", operation="measurement.imu.tilt_angles"
)
def tilt_from_gravity(ax: float, ay: float, az: float) -> tuple[float, float]:
    """Return ``(pitch, roll)`` in radians from a static accelerometer triple.

    The reading is ``(-g sin p, g cos p sin r, g cos p cos r)``, so
    ``p = atan2(-ax, sqrt(ay^2 + az^2))`` and ``r = atan2(ay, az)``.

    Args:
        ax: Specific force along x.
        ay: Specific force along y.
        az: Specific force along z.

    Returns:
        Pitch in ``[-pi/2, pi/2]`` and roll in ``(-pi, pi]``. At ±90
        degrees of pitch the roll is arbitrary (``atan2(0, 0) = 0``).

    Raises:
        ValueError: If the vector is zero or a component is not finite.

    References:
        [EQ-MEAS-LAB-001].

    """
    x = require_finite_real(ax, name="ax")
    y = require_finite_real(ay, name="ay")
    z = require_finite_real(az, name="az")
    if x == 0.0 and y == 0.0 and z == 0.0:
        raise ValueError("the acceleration vector must be non-zero")
    return math.atan2(-x, math.hypot(y, z)), math.atan2(y, z)


@dataclass(frozen=True)
class TiltUncertainty:
    """First-order tilt uncertainties from isotropic accelerometer noise.

    Attributes:
        u_pitch: ``sigma / g`` in radians.
        u_roll: ``sigma / (g cos pitch)`` in radians; ``math.inf`` when
            ``cos pitch`` is zero.
        roll_growth: ``1 / cos pitch``, the factor over the level value.
        first_order_valid: ``False`` when ``cos pitch`` is within
            ``NEAR_VERTICAL_SIGMAS * sigma / g`` of zero, where the
            first-order formulas do not describe the uncertainty.

    References:
        [EQ-MEAS-LAB-001].

    """

    u_pitch: float
    u_roll: float
    roll_growth: float
    first_order_valid: bool


@_equation("EQ-MEAS-LAB-001")
@_scientific_method(
    "uncertis.tilt_uncertainty", operation="measurement.attitude.tilt_error_propagation"
)
def tilt_uncertainty(pitch: float, sigma: float, g: float = 9.80665) -> TiltUncertainty:
    """Return the first-order uncertainty of pitch and roll.

    Args:
        pitch: Pitch in radians.
        sigma: Accelerometer noise standard deviation per axis (m/s^2),
            positive.
        g: Magnitude of gravity (m/s^2), positive.

    Returns:
        The uncertainties and the validity flag.

    Raises:
        ValueError: If ``sigma`` or ``g`` is not positive.

    References:
        [EQ-MEAS-LAB-001].

    """
    p = require_finite_real(pitch, name="pitch")
    s = require_finite_real(sigma, name="sigma")
    gg = require_finite_real(g, name="g")
    if s <= 0.0 or gg <= 0.0:
        raise ValueError("sigma and g must be positive")
    c = abs(math.cos(p))
    level = s / gg
    if c < 1e-15:
        return TiltUncertainty(level, math.inf, math.inf, False)
    return TiltUncertainty(level, level / c, 1.0 / c, c > NEAR_VERTICAL_SIGMAS * level)


# -------------------------------------------------------- two-DOF chain


@dataclass(frozen=True)
class TwoDofModes:
    """Modes of a two-mass chain.

    Attributes:
        eigenvalues: ``omega^2`` in ascending order.
        omega: Natural frequencies (rad/s) in ascending order.
        shapes: Mass-normalised shapes (``phi^T M phi = 1``), one tuple per
            mode, largest component positive.

    References:
        [EQ-MEAS-LAB-002].

    """

    eigenvalues: tuple[float, float]
    omega: tuple[float, float]
    shapes: tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class TwoDofChain:
    """Fixed-free chain ``wall -k1- m1 -k2- m2``.

    Args:
        m1: First mass, positive.
        m2: Second mass, positive.
        k1: Stiffness of the wall spring, positive.
        k2: Stiffness between the masses, positive.

    Raises:
        ValueError: If a parameter is not positive and finite.

    References:
        [EQ-MEAS-LAB-002].

    """

    m1: float = 1.0
    m2: float = 1.0
    k1: float = 1.0
    k2: float = 1.0

    @_equation("EQ-MEAS-LAB-002")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a parameter is invalid.

        References:
            [EQ-MEAS-LAB-002]. No mathematical equation is evaluated.

        """
        for name in ("m1", "m2", "k1", "k2"):
            if require_finite_real(getattr(self, name), name=name) <= 0.0:
                raise ValueError(f"{name} must be positive")

    @_equation("EQ-MEAS-LAB-002")
    @_scientific_method(
        "uncertis.two_dof_chain.modes",
        operation="measurement.structure.two_dof_modal_solution",
    )
    def modes(self) -> TwoDofModes:
        """Return eigenvalues, frequencies and mass-normalised shapes.

        The symmetric matrix ``M^(-1/2) K M^(-1/2)`` is diagonalised in
        closed form.

        Returns:
            The modes.

        References:
            [EQ-MEAS-LAB-002].

        """
        s1, s2 = math.sqrt(self.m1), math.sqrt(self.m2)
        a = (self.k1 + self.k2) / self.m1
        b = -self.k2 / (s1 * s2)
        d = self.k2 / self.m2
        mid = 0.5 * (a + d)
        radius = math.hypot(0.5 * (a - d), b)
        lams = (mid - radius, mid + radius)
        shapes = []
        for lam in lams:
            v = (b, lam - a) if abs(b) > 0.0 else ((1.0, 0.0) if lam == a else (0, 1.0))
            norm = math.hypot(v[0], v[1])
            phi = (v[0] / norm / s1, v[1] / norm / s2)
            if abs(phi[1]) > abs(phi[0]):
                big = phi[1]
            else:
                big = phi[0]
            if big < 0.0:
                phi = (-phi[0], -phi[1])
            shapes.append((phi[0], phi[1]))
        return TwoDofModes(
            lams, (math.sqrt(lams[0]), math.sqrt(lams[1])), (shapes[0], shapes[1])
        )

    @_equation("EQ-MEAS-LAB-002")
    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.1.2, Eq. (10)",
        review="equation_read",
        relation="background",
    )
    def omega_uncertainty(
        self, rel_u_k1: float, rel_u_k2: float
    ) -> tuple[float, float]:
        """Return first-order ``u(omega)`` for independent stiffness errors.

        ``d lambda = phi^T dK phi`` for a mass-normalised shape, so
        ``d lambda / d k1 = phi_1^2`` and
        ``d lambda / d k2 = (phi_1 - phi_2)^2``; ``u(omega) = u(lambda) /
        (2 omega)``.

        Args:
            rel_u_k1: Relative standard uncertainty of ``k1``.
            rel_u_k2: Relative standard uncertainty of ``k2``.

        Returns:
            ``u(omega)`` of the two modes (rad/s).

        References:
            [EQ-MEAS-LAB-002], [REF-JCGM-100-2008].

        """
        modes = self.modes()
        u1 = self.k1 * require_finite_real(rel_u_k1, name="rel_u_k1")
        u2 = self.k2 * require_finite_real(rel_u_k2, name="rel_u_k2")
        out = []
        for w, (p1, p2) in zip(modes.omega, modes.shapes, strict=True):
            var = (p1 * p1 * u1) ** 2 + ((p1 - p2) ** 2 * u2) ** 2
            out.append(math.sqrt(var) / (2.0 * w))
        return out[0], out[1]


# ------------------------------------------------- heater step and lag


@dataclass(frozen=True)
class HeaterStepResponse:
    """Node and sensor rises after a heater power step.

    Attributes:
        time: Time since the step (s).
        node_rise: Node temperature rise (K).
        sensor_rise: Reading of the first-order sensor (K).
        lag: ``node_rise - sensor_rise`` (K): what an instantaneous
            reading would miss.

    References:
        [EQ-MEAS-LAB-003].

    """

    time: float
    node_rise: float
    sensor_rise: float
    lag: float


@_equation("EQ-MEAS-LAB-003")
def _check_thermal(
    heat: float, conductance: float, capacitance: float, tau: float
) -> None:
    """Validate thermal parameters.

    Args:
        heat: Step power (W).
        conductance: ``G`` (W/K), positive.
        capacitance: ``C`` (J/K), positive.
        tau: Sensor time constant (s), positive.

    Raises:
        ValueError: If a parameter is invalid.

    References:
        [EQ-MEAS-LAB-003]. No mathematical equation is evaluated.

    """
    require_finite_real(heat, name="heat")
    if min(conductance, capacitance, tau) <= 0.0:
        raise ValueError("conductance, capacitance and tau must be positive")


@_equation("EQ-MEAS-LAB-003")
@_equation("EQ-MEAS-SIG-004")
@_scientific_method(
    "uncertis.heater_step_response",
    operation="measurement.thermal.lumped_step_response",
)
def heater_step_response(
    t: float, heat: float, conductance: float, capacitance: float, tau_sensor: float
) -> HeaterStepResponse:
    """Return the closed-form node and sensor rises at time ``t``.

    With ``tau_n = C / G`` and ``tau_s`` the sensor time constant,
    ``T = (Q / G)(1 - e^(-t / tau_n))`` and
    ``T_s = (Q / G)(1 - (tau_n e^(-t / tau_n) - tau_s e^(-t / tau_s))
    / (tau_n - tau_s))``; equal time constants use the limit
    ``(Q / G)(1 - (1 + t / tau) e^(-t / tau))``.

    Args:
        t: Time since the step (s), non-negative.
        heat: Step power ``Q`` (W).
        conductance: ``G`` (W/K), positive.
        capacitance: ``C`` (J/K), positive.
        tau_sensor: Sensor time constant (s), positive.

    Returns:
        The response.

    Raises:
        ValueError: If ``t`` is negative or a parameter is invalid.

    References:
        [EQ-MEAS-LAB-003], [EQ-MEAS-SIG-004].

    """
    _check_thermal(heat, conductance, capacitance, tau_sensor)
    if require_finite_real(t, name="t") < 0.0:
        raise ValueError("t must be non-negative")
    final = heat / conductance
    tn = capacitance / conductance
    ts = tau_sensor
    node = -final * math.expm1(-t / tn)
    if math.isclose(tn, ts, rel_tol=1e-9):
        sensor = final * (1.0 - (1.0 + t / tn) * math.exp(-t / tn))
    else:
        sensor = final * (
            1.0 - (tn * math.exp(-t / tn) - ts * math.exp(-t / ts)) / (tn - ts)
        )
    return HeaterStepResponse(t, node, sensor, node - sensor)


@_equation("EQ-MEAS-LAB-003")
@_scientific_method(
    "uncertis.lag_peak", operation="measurement.thermal.sensor_lag_peak"
)
def lag_peak(
    heat: float, conductance: float, capacitance: float, tau_sensor: float
) -> tuple[float, float]:
    """Return the time and size of the largest sensor lag.

    The lag is ``tau_s dT_s/dt`` and peaks when node and sensor rise at the
    same rate, at ``t = tau_n tau_s ln(tau_n / tau_s) / (tau_n - tau_s)``.

    Args:
        heat: Step power ``Q`` (W).
        conductance: ``G`` (W/K), positive.
        capacitance: ``C`` (J/K), positive.
        tau_sensor: Sensor time constant (s), positive.

    Returns:
        ``(t_peak, lag_peak)``.

    References:
        [EQ-MEAS-LAB-003].

    """
    _check_thermal(heat, conductance, capacitance, tau_sensor)
    tn = capacitance / conductance
    ts = tau_sensor
    if math.isclose(tn, ts, rel_tol=1e-9):
        t_peak = tn
    else:
        t_peak = tn * ts * math.log(tn / ts) / (tn - ts)
    return t_peak, heater_step_response(t_peak, heat, conductance, capacitance, ts).lag


@_equation("EQ-MEAS-LAB-003")
@_scientific_method(
    "uncertis.node_energy_balance",
    operation="measurement.thermal.stored_dissipated_energy",
)
def node_energy_balance(
    t: float, heat: float, conductance: float, capacitance: float
) -> tuple[float, float]:
    """Return stored and dissipated energy of the node at time ``t``.

    Args:
        t: Time since the step (s), non-negative.
        heat: Step power ``Q`` (W).
        conductance: ``G`` (W/K), positive.
        capacitance: ``C`` (J/K), positive.

    Returns:
        ``(C T(t), G * integral of T)`` in joules; their sum is ``Q t``.

    References:
        [EQ-MEAS-LAB-003].

    """
    _check_thermal(heat, conductance, capacitance, 1.0)
    if require_finite_real(t, name="t") < 0.0:
        raise ValueError("t must be non-negative")
    final = heat / conductance
    tn = capacitance / conductance
    stored = capacitance * (-final * math.expm1(-t / tn))
    integral = final * (t + tn * math.expm1(-t / tn))
    return stored, conductance * integral


# ------------------------------------------------------- pixel average


@dataclass(frozen=True)
class PixelMeanUncertainty:
    """Uncertainty of the mean of a row of pixels.

    Attributes:
        u_mean: Standard uncertainty with the full covariance.
        u_mean_if_independent: Value if the pixels were treated as
            independent (variances only).
        variance_parts: Variance of the mean from the common, structured
            and independent terms.

    References:
        [EQ-MEAS-LAB-004].

    """

    u_mean: float
    u_mean_if_independent: float
    variance_parts: tuple[float, float, float]


@_equation("EQ-MEAS-LAB-004")
@_scientific_method(
    "uncertis.pixel_covariance", operation="measurement.pixel.error_covariance"
)
def pixel_covariance(
    n: int,
    sd_common: float,
    sd_structured: float,
    corr_length: float,
    sd_independent: float,
) -> tuple[tuple[float, ...], ...]:
    """Return the covariance of a row of ``n`` pixels.

    ``Sigma_ij = s_c^2 + s_s^2 exp(-|i - j| / L) + s_i^2 [i = j]``.

    Args:
        n: Number of pixels, at least one.
        sd_common: Standard deviation of the error shared by all pixels.
        sd_structured: Standard deviation of the structured error.
        corr_length: Correlation length in pixels, positive.
        sd_independent: Standard deviation of the independent error.

    Returns:
        The symmetric matrix.

    Raises:
        ValueError: If ``n`` or the correlation length is invalid or a
            standard deviation is negative.

    References:
        [EQ-MEAS-LAB-004].

    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if require_finite_real(corr_length, name="corr_length") <= 0.0:
        raise ValueError("corr_length must be positive")
    sds = [
        require_finite_real(v, name="sd")
        for v in (sd_common, sd_structured, sd_independent)
    ]
    if min(sds) < 0.0:
        raise ValueError("standard deviations must be non-negative")
    return tuple(
        tuple(
            sds[0] ** 2
            + sds[1] ** 2 * math.exp(-abs(i - j) / corr_length)
            + (sds[2] ** 2 if i == j else 0.0)
            for j in range(n)
        )
        for i in range(n)
    )


@_equation("EQ-MEAS-LAB-004")
@_source("REF-MITTAZ-2019", where=None, relation="background")
@_scientific_method(
    "uncertis.pixel_mean_uncertainty",
    operation="measurement.imaging.area_mean_uncertainty",
)
def pixel_mean_uncertainty(
    n: int,
    sd_common: float,
    sd_structured: float,
    corr_length: float,
    sd_independent: float,
) -> PixelMeanUncertainty:
    """Return the uncertainty of the mean of ``n`` pixels.

    Args:
        n: Number of pixels.
        sd_common: Standard deviation of the common error.
        sd_structured: Standard deviation of the structured error.
        corr_length: Correlation length in pixels, positive.
        sd_independent: Standard deviation of the independent error.

    Returns:
        The uncertainty with the covariance and under the independence
        assumption.

    References:
        [EQ-MEAS-LAB-004], [REF-MITTAZ-2019].

    """
    cov = pixel_covariance(n, sd_common, sd_structured, corr_length, sd_independent)
    n2 = float(n * n)
    common = sd_common**2
    structured = (
        math.fsum(
            math.exp(-abs(i - j) / corr_length) for i in range(n) for j in range(n)
        )
        * sd_structured**2
        / n2
    )
    independent = sd_independent**2 / n
    total = math.fsum(v for row in cov for v in row) / n2
    diag = math.fsum(cov[i][i] for i in range(n)) / n2
    return PixelMeanUncertainty(
        math.sqrt(total), math.sqrt(diag), (common, structured, independent)
    )


# ------------------------------------------------------ Weibull strength


@dataclass(frozen=True)
class WeibullStrengthSummary:
    """Weibull fit of rupture stresses with two named measurands.

    Attributes:
        shape: Maximum-likelihood shape.
        scale: Maximum-likelihood scale, the characteristic strength (the
            stress with failure probability ``1 - e^-1``).
        u_shape: Standard uncertainty of the shape (observed information).
        u_scale: Standard uncertainty of the scale.
        correlation: Correlation of shape and scale estimates.
        wald_scale: Wald interval for the scale.
        profile_scale: Profile-likelihood interval for the scale.
        mean_strength: ``scale * Gamma(1 + 1 / shape)``, the mean strength.
        u_mean: Delta-method standard uncertainty of the mean strength.
        bootstrap_mean: Mean of the bootstrap means, or ``None``.
        bootstrap_interval: Percentile interval for the mean strength, or
            ``None`` when no bootstrap was run.
        interval_method: Names of the interval constructions.
        confidence: Coverage level of the intervals.
        replicates: Number of bootstrap replicates.

    References:
        [EQ-MEAS-LAB-005], [REF-POSSOLO-2015].

    """

    shape: float
    scale: float
    u_shape: float
    u_scale: float
    correlation: float
    wald_scale: tuple[float, float]
    profile_scale: tuple[float, float]
    mean_strength: float
    u_mean: float
    bootstrap_mean: float | None
    bootstrap_interval: tuple[float, float] | None
    interval_method: str
    confidence: float
    replicates: int


@_equation("EQ-MEAS-LAB-005")
def _weibull_loglik(data: Sequence[float], k: float, lam: float) -> float:
    """Return the Weibull log-likelihood.

    Args:
        data: Positive observations.
        k: Shape.
        lam: Scale.

    Returns:
        ``n ln k - n k ln lam + (k - 1) sum ln x - sum (x / lam)^k``.

    References:
        [EQ-MEAS-LAB-005].

    """
    n = len(data)
    return (
        n * math.log(k)
        - n * k * math.log(lam)
        + (k - 1.0) * math.fsum(math.log(x) for x in data)
        - math.fsum((x / lam) ** k for x in data)
    )


@_equation("EQ-MEAS-LAB-005")
def _profile_shape(data: Sequence[float], lam: float, start: float) -> float:
    """Return the shape maximising the likelihood at a fixed scale.

    The score ``n / k - sum r ln(x / lam) + sum ln(x / lam)`` with
    ``r = (x / lam)^k`` decreases in ``k``; the root is bracketed and
    bisected on ``log k``.

    Args:
        data: Positive observations.
        lam: Fixed scale.
        start: Starting guess for the bracket.

    Returns:
        The shape.

    References:
        [EQ-MEAS-LAB-005].

    """
    n = len(data)
    logs = [math.log(x / lam) for x in data]
    total = math.fsum(logs)

    def score(k: float) -> float:
        """Return the score in the shape at the fixed scale.

        Args:
            k: Shape.

        Returns:
            The derivative of the log-likelihood in ``k``.

        References:
            [EQ-MEAS-LAB-005].

        """
        return n / k + total - math.fsum(math.exp(k * z) * z for z in logs)

    lo, hi = start, start
    while score(lo) < 0.0:
        lo /= 2.0
    while score(hi) > 0.0:
        hi *= 2.0
    a, b = math.log(lo), math.log(hi)
    for _ in range(200):
        m = 0.5 * (a + b)
        if score(math.exp(m)) > 0.0:
            a = m
        else:
            b = m
        if b - a < 1e-15:
            break
    return math.exp(0.5 * (a + b))


@_equation("EQ-MEAS-LAB-005")
def _profile_interval(
    data: Sequence[float], k_hat: float, lam_hat: float, level: float
) -> tuple[float, float]:
    """Return the profile-likelihood interval for the scale.

    Args:
        data: Positive observations.
        k_hat: Maximum-likelihood shape.
        lam_hat: Maximum-likelihood scale.
        level: Coverage level in ``(0, 1)``.

    Returns:
        The two scales where twice the log-likelihood drop equals the
        chi-square quantile with one degree of freedom.

    References:
        [EQ-MEAS-LAB-005].

    """
    z = NormalDist().inv_cdf(0.5 + 0.5 * level)
    crit = z * z
    peak = _weibull_loglik(data, k_hat, lam_hat)

    def excess(lam: float) -> float:
        """Return ``2 (l_max - l_profile(lam)) - crit``.

        Args:
            lam: Scale.

        Returns:
            The excess drop.

        References:
            [EQ-MEAS-LAB-005].

        """
        k = _profile_shape(data, lam, k_hat)
        return 2.0 * (peak - _weibull_loglik(data, k, lam)) - crit

    ends = []
    for direction in (-1.0, 1.0):
        inner, outer = lam_hat, lam_hat
        step = 1.05**direction
        while excess(outer) < 0.0:
            inner = outer
            outer *= step
        for _ in range(200):
            mid = 0.5 * (inner + outer)
            if excess(mid) < 0.0:
                inner = mid
            else:
                outer = mid
            if abs(outer - inner) < 1e-13 * lam_hat:
                break
        ends.append(0.5 * (inner + outer))
    return ends[0], ends[1]


@_equation("EQ-MEAS-LAB-005")
def _information_covariance(
    data: Sequence[float], k: float, lam: float
) -> tuple[float, float, float]:
    """Return the covariance of ``(k, lam)`` from the observed information.

    Args:
        data: Positive observations.
        k: Shape.
        lam: Scale.

    Returns:
        ``(var_k, var_lam, cov)``, the inverse of minus the Hessian.

    References:
        [EQ-MEAS-LAB-005].

    """
    n = len(data)
    z = [math.log(x / lam) for x in data]
    r = [math.exp(k * v) for v in z]
    sr = math.fsum(r)
    h_kk = -n / (k * k) - math.fsum(ri * v * v for ri, v in zip(r, z, strict=True))
    h_ll = n * k / (lam * lam) - k * (k + 1.0) * sr / (lam * lam)
    h_kl = (sr - n) / lam + k / lam * math.fsum(
        ri * v for ri, v in zip(r, z, strict=True)
    )
    a, b, d = -h_kk, -h_kl, -h_ll
    det = a * d - b * b
    if det <= 0.0:
        raise ArithmeticError("observed information is not positive definite")
    return d / det, a / det, -b / det


@_equation("EQ-MEAS-LAB-005")
@_source(
    "REF-POSSOLO-2015",
    where="Example E14, pp. 51-54",
    review="equation_read",
    relation="background",
    note=(
        "Fits the Weibull strength model and describes characteristic strength "
        "and a lower strength quantile as two measurands."
    ),
)
@_scientific_method(
    "uncertis.weibull_strength_summary",
    operation="measurement.strength.rupture_stress_summary",
)
def weibull_strength_summary(
    data: Sequence[float],
    *,
    confidence: float = 0.95,
    bootstrap: int = 0,
    seed: int | RandomStream | None = 0,
) -> WeibullStrengthSummary:
    """Fit a Weibull law to rupture stresses and report two measurands.

    Args:
        data: At least three positive, not all equal, rupture stresses.
        confidence: Coverage level of the intervals, in ``(0, 1)``.
        bootstrap: Number of parametric bootstrap replicates for the mean
            strength (``0`` for none).
        seed: Seed or stream of the bootstrap.

    Returns:
        The summary; ``interval_method`` names the constructions used.

    Raises:
        ValueError: If the data or a level is invalid.

    References:
        [EQ-MEAS-LAB-005], [REF-POSSOLO-2015].

    """
    check_seed(seed)
    values = [require_finite_real(v, name="stress") for v in data]
    if len(values) < 3 or min(values) <= 0.0:
        raise ValueError("at least three positive stresses are required")
    if not 0.0 < require_finite_real(confidence, name="confidence") < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 0:
        raise ValueError("bootstrap must be a non-negative integer")
    law = fit_weibull_mle(values)
    k, lam = law.shape, law.scale
    var_k, var_l, cov = _information_covariance(values, k, lam)
    u_k, u_l = math.sqrt(var_k), math.sqrt(var_l)
    z = NormalDist().inv_cdf(0.5 + 0.5 * confidence)
    gam = math.exp(math.lgamma(1.0 + 1.0 / k))
    mean = lam * gam
    d_k = -mean * digamma(1.0 + 1.0 / k) / (k * k)
    d_l = gam
    u_mean = math.sqrt(d_k * d_k * var_k + d_l * d_l * var_l + 2.0 * d_k * d_l * cov)
    boot_mean: float | None = None
    boot_int: tuple[float, float] | None = None
    if bootstrap:
        gen = resolve_stream(seed).generator()
        means = []
        for _ in range(bootstrap):
            sample = [lam * (-math.log1p(-gen.random())) ** (1.0 / k) for _ in values]
            fit = fit_weibull_mle(sample)
            means.append(fit.scale * math.exp(math.lgamma(1.0 + 1.0 / fit.shape)))
        means.sort()
        tail = 0.5 * (1.0 - confidence)

        def percentile(p: float) -> float:
            """Return the linearly interpolated percentile of the means.

            Args:
                p: Probability in ``[0, 1]``.

            Returns:
                The percentile (type 7 interpolation).

            References:
                [REF-POSSOLO-2015]. No mathematical equation is evaluated
                beyond linear interpolation of order statistics.

            """
            pos = p * (len(means) - 1)
            i = int(pos)
            frac = pos - i
            nxt = means[min(i + 1, len(means) - 1)]
            return means[i] + frac * (nxt - means[i])

        boot_mean = math.fsum(means) / len(means)
        boot_int = (percentile(tail), percentile(1.0 - tail))
    method = "profile likelihood and Wald (scale); delta method"
    if bootstrap:
        method += "; parametric bootstrap percentile (mean strength)"
    return WeibullStrengthSummary(
        k,
        lam,
        u_k,
        u_l,
        cov / (u_k * u_l),
        (lam - z * u_l, lam + z * u_l),
        _profile_interval(values, k, lam, confidence),
        mean,
        u_mean,
        boot_mean,
        boot_int,
        method,
        confidence,
        bootstrap,
    )
