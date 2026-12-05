"""IMU and attitude measurement: from sensor noise to a tilt with its uncertainty.

A synthetic rate gyro and accelerometer carry the errors that decide how well
a tilt can be known: a turn-on bias, white rate noise (angle random walk), a
drifting bias (rate random walk), quantization, and, for the accelerometer,
white noise and scale errors. The laboratory follows those errors from the
sensor record to the attitude estimate and asks at each step whether the
numbers can be trusted.

The laboratory has seven steps.

1. Validate the Allan-family estimators on the NIST SP 1065 test suites
   (fixture FX-10-SP1065-SUITES) and on white rate noise, whose overlapping
   Allan variance is ``sigma^2 / m`` (fixture FX-10-ALLAN-WHITE).
2. Characterize a simulated gyro record (bias, white noise, rate random
   walk, quantization) by its overlapping Allan deviation with chi-square
   confidence intervals and the lag-1 noise identification, and fit the angle
   random walk and the rate random walk.
3. The static gravity-vector geometry (fixture FX-16-LAB-BASELINES): the
   first-order uncertainty of pitch and roll against a seeded Monte Carlo.
4. Independent and common calibration sources: a scale error shared by the
   three accelerometer axes cancels from the tilt, independent scale errors
   do not (source graph).
5. Frame convention: the body-frame gravity of a yaw-pitch-roll rotation
   matrix is the vector the tilt formulas invert.
6. A two-state attitude filter (tilt as the measurement, gyro bias as the
   second state) with parameters taken from the Allan fit: the analytic
   steady-state covariance, observability, and the NEES consistency check on
   independent held-out trajectories.
7. Negative case: a model with white rate noise only, calibrated at the
   shortest averaging time, underestimates the drift and fails the NEES check.

Definitions:
    gyro reading: ``g_k = b0 + b_k + n_k`` rounded to a quantization step
        ``Delta``; ``n_k`` is white with variance ``sigma_v^2 / dt`` (angle
        random walk density ``sigma_v`` in rad/sqrt(s)); ``b_k`` is a random
        walk with step variance ``sigma_u^2 dt`` (rate random walk density
        ``sigma_u`` in rad/s/sqrt(s)); ``b0`` is a constant turn-on bias.
    overlapping Allan deviation: the square root of half the mean squared
        difference of adjacent cluster means, at the averaging time
        ``tau = m dt`` [REF-RILEY-2008]; white rate noise has slope -1/2 on a
        log-log plot, a rate random walk +1/2.
    tilt: pitch ``p = atan2(-a_x, sqrt(a_y^2 + a_z^2))`` and roll
        ``r = atan2(a_y, a_z)`` of a static specific force
        ``a = g (-sin p, cos p sin r, cos p cos r)``; the body frame is
        ``R = R_z(yaw) R_y(pitch) R_x(roll)`` and ``a = R^T (0, 0, g)``.
    filter: states ``x = (attitude error, gyro bias)``; the gyro propagates,
        the accelerometer tilt (noise ``sigma_a / g``) updates once per second.
    NEES: normalized estimation error squared ``e^T P^-1 e`` of a filter
        against a known truth; for a consistent filter it is chi-square with
        two degrees of freedom.

Assumptions:
    - Every record is synthetic. No claim is made about a real sensor or
      vehicle.
    - One axis, small angles; the gyro noise is white plus a random-walk bias.
      Flicker noise (bias instability), a temperature dependence, timing
      jitter, misalignment and cross-axis coupling are not simulated, and
      this laboratory does not choose calibration orientations; it makes no
      statement about them.
    - No quaternion code is used; the rotation convention is checked on
      yaw-pitch-roll matrices only.
    - The accelerometer noise is white and isotropic, its quantization is
      negligible, and static gravity is the only specific force.
    - The Allan confidence intervals assume one noise type at each averaging
      time and the degrees of freedom of SP 1065 Table 5; at the corner
      between the two noises they are approximate.
    - The filter uses the parameters of the Allan fit, which carry their own
      error (reported); the held-out trajectories are simulated from the true
      parameters, independently of the calibration record.

Equations:
    EQ-MEAS-LAB-103: variance of the integrated angle of a gyro with white
        rate noise and a rate random walk, and the white-only drift.
    EQ-MEAS-LAB-104: angle random walk equivalent of white noise plus
        quantization.
    EQ-MEAS-LAB-105: a scale error common to the three axes cancels from tilt.
    EQ-MEAS-LAB-001: tilt from gravity and its first-order uncertainty.
    EQ-MEAS-SIG-005: overlapping Allan variance and the SP 1065 family.
    EQ-MEAS-SIG-013: degrees of freedom and confidence interval of the Allan
        deviation.
    EQ-MEAS-SIG-014: lag-1 noise identification.
    EQ-MEAS-SRC-001: covariance of a source graph with shared sources.
    EQ-MEAS-FUS-009: NEES chi-square bounds of a Kalman filter.
    EQ-AERO-ATT-001: gyro and tracker model and its exact discretisation.
    EQ-AERO-ATT-002: closed-form steady-state attitude covariance.
    EQ-AERO-ATT-005: Allan variance of the sampled gyro model.
    EQ-AERO-ATT-006: Allan noise fit.

Diagnostics:
    - the largest relative difference to the printed SP 1065 deviations, and
      the white-noise estimate against ``sigma^2 / m`` in standard errors;
    - the fraction of Allan intervals that hold the model curve, the
      identified noise type per averaging time, and the fit error;
    - the tilt uncertainties against Monte Carlo, in standard errors;
    - the rotation-convention residual (should be rounding);
    - the filter covariance against the closed-form steady state, the
      observability determinant, the average NEES against its two-sided
      chi-square bounds, and the lag-1 autocorrelation of the statistics;
    - the white-only drift against the drift of the full model, and the
      NEES of the white-only filter.

Cost and error:
    The gyro record has 32768 samples; the Allan estimates cost one pass per
    averaging time. The tilt check draws 20000 triples (relative standard
    error 0.5 % on a standard deviation). The filter study runs 30 held-out
    trajectories of 300 one-second steps per model; the NEES bounds use the 30
    independent final-step statistics. The drift check integrates 300 runs of
    600 s (relative standard error 4 %). The laboratory runs in a few
    seconds.

References:
    [REF-RILEY-2008], [REF-ALLAN-1966], [REF-JCGM-100-2008],
    [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001], [REF-KALMAN-1960],
    [REF-FARRENKOPF-1978], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uncertis.core import RandomStream
from uncertis.engineering.aerospace.attitude_estimation import (
    GyroStarTrackerModel,
    allan_model_variance,
    attitude_state_space,
    fit_allan_noise,
    overlapping_allan_deviation,
    simulate_attitude_error,
    simulate_gyro_rate,
    steady_state_attitude_closed_form,
)
from uncertis.measurement import (
    Quantizer,
    RandomWalk,
    WhiteNoise,
    allan_deviation_interval,
    linear_kalman_filter,
    nees_statistics,
    normalized_statistics_test,
    rotation_matrix,
    stability_estimate,
    stability_suite,
    tilt_from_gravity,
    tilt_uncertainty,
)
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.uq import (
    EvaluationType,
    MeasurementSource,
    SourceGraph,
    SourceObservation,
    SourceScope,
)
from uncertis.visualization import save_figure, theme

# Seed of every random stream in the laboratory.
SEED = 2071

GRAVITY = 9.80665  # m/s^2
DT_GYRO = 0.1  # s
SIGMA_V = 1.0e-4  # rad/sqrt(s), angle random walk density
SIGMA_U = 8.0e-6  # rad/s/sqrt(s), rate random walk density
GYRO_STEP = 1.5e-4  # rad/s, quantization step
TURN_ON_BIAS = 5.0e-4  # rad/s
GYRO_SAMPLES = 2**15

SIGMA_ACC = 0.01  # m/s^2 per axis
SCALE_UNCERTAINTY = 2.0e-3  # relative
TILT_DRAWS = 20_000
TILT_PITCHES = (0.0, 60.0, 80.0)  # degrees, roll 20 degrees
ROLL = math.radians(20.0)

DT_FILTER = 1.0  # s
WHITE_ONLY_SIGMA_U = 1.0e-9  # rad/s/sqrt(s), numerically zero random walk
FILTER_STEPS = 300
HOLDOUT_RUNS = 30
DRIFT_SECONDS = 600
DRIFT_RUNS = 300

WHITE_SAMPLES = 65_536
WHITE_FACTORS = (1, 4, 16, 64)

# NIST SP 1065 Tables 30 and 31 as printed (FX-10-SP1065-SUITES): ADEV,
# OADEV, MDEV, TDEV, HDEV, OHDEV, TOTDEV at each averaging factor.
SUITE_LABELS = ("ADEV", "OADEV", "MDEV", "TDEV", "HDEV", "OHDEV", "TOTDEV")
NBS_FREQUENCY = (892.0, 809.0, 823.0, 798.0, 671.0, 644.0, 883.0, 903.0, 677.0)
PRINTED_NBS = {
    1: (91.22945, 91.22945, 91.22945, 52.671347, 70.806073, 70.806073, 91.22945),
    2: (115.80821, 85.95287, 74.788493, 86.358314, 116.79799, 85.614872, 93.903791),
}
PRINTED_1000 = {
    1: (
        0.29223188,
        0.29223188,
        0.29223188,
        0.16872015,
        0.29438833,
        0.29438833,
        0.29223188,
    ),
    10: (
        0.099657361,
        0.091599534,
        0.061723764,
        0.35636232,
        0.10527542,
        0.095810832,
        0.091347433,
    ),
    100: (
        0.038978043,
        0.03241343,
        0.021709209,
        1.2533818,
        0.039108606,
        0.032376383,
        0.034065303,
    ),
}


# ----------------------------------------------------------- estimators


def suite_generator() -> list[float]:
    """Return the 1000-point SP 1065 frequency set.

    Returns:
        ``y_i = n_i / 2147483647`` for ``n_(i+1) = 16807 n_i mod 2147483647``,
        ``n_0 = 1234567890``, ``i = 0 .. 999``.

    References:
        [REF-RILEY-2008]. No mathematical equation is evaluated.

    """
    n = 1234567890
    out = []
    for _ in range(1000):
        out.append(n / 2147483647)
        n = 16807 * n % 2147483647
    return out


def suite_deviation() -> float:
    """Return the largest relative difference to the printed SP 1065 values.

    Computes the seven deviations of the nine-point NBS set at ``m = 1, 2`` and
    of the 1000-point set at ``m = 1, 10, 100`` and compares each with the
    printed table.

    Returns:
        The largest ``|computed - printed| / printed``.

    References:
        [EQ-MEAS-SIG-005], [REF-RILEY-2008].

    """
    worst = 0.0
    cases = [(NBS_FREQUENCY, m, row) for m, row in PRINTED_NBS.items()]
    data = suite_generator()
    cases += [(data, m, row) for m, row in PRINTED_1000.items()]
    for series, m, row in cases:
        computed = stability_suite(series, 1.0, m)
        for label, printed in zip(SUITE_LABELS, row, strict=True):
            worst = max(worst, abs(computed[label] - printed) / printed)
    return worst


@dataclass(frozen=True)
class WhiteCheck:
    """White rate noise against ``sigma^2 / m`` (FX-10-ALLAN-WHITE).

    Attributes:
        factors: Averaging factors.
        variances: Overlapping Allan variances of one record.
        expected: ``sigma^2 / m``.
        z_scores: ``(variance - expected) / (expected sqrt(2 / edf))`` with the
            SP 1065 degrees of freedom of white FM noise.
        inside: Whether the expected deviation lies in the 95 % interval.

    References:
        [EQ-MEAS-SIG-005], [EQ-MEAS-SIG-013].

    """

    factors: tuple[int, ...]
    variances: tuple[float, ...]
    expected: tuple[float, ...]
    z_scores: tuple[float, ...]
    inside: tuple[bool, ...]


def white_check(rng: random.Random) -> WhiteCheck:
    """Check the Allan variance of unit white rate noise.

    Args:
        rng: Seeded generator.

    Returns:
        The check at ``m = 1, 4, 16, 64``.

    References:
        [EQ-MEAS-SIG-005], [EQ-MEAS-SIG-013].

    """
    y = WhiteNoise(1.0).simulate(WHITE_SAMPLES, 1.0, rng)
    variances = []
    expected = []
    scores = []
    inside = []
    for m in WHITE_FACTORS:
        interval = allan_deviation_interval(y, 1.0, m, alpha=0, confidence=0.95)
        estimate = stability_estimate(y, 1.0, m, "oavar")
        variances.append(estimate.variance)
        expected.append(1.0 / m)
        scores.append(
            (estimate.variance - 1.0 / m) / ((1.0 / m) * math.sqrt(2.0 / interval.edf))
        )
        inside.append(interval.lower <= math.sqrt(1.0 / m) <= interval.upper)
    return WhiteCheck(
        WHITE_FACTORS, tuple(variances), tuple(expected), tuple(scores), tuple(inside)
    )


# ------------------------------------------------------------ gyro record


def effective_arw(sigma_v: float, dt: float, step: float) -> float:
    """Return the angle random walk density that includes quantization.

    Rounding to a step ``Delta`` adds white noise of variance ``Delta^2 / 12``
    to a signal that spans many steps, so the sampled white variance
    ``sigma_v^2 / dt`` becomes ``sigma_v^2 / dt + Delta^2 / 12``.

    Args:
        sigma_v: Angle random walk density without quantization (rad/sqrt(s)).
        dt: Sampling interval (s).
        step: Quantization step (rad/s).

    Returns:
        ``sqrt(sigma_v^2 + dt Delta^2 / 12)`` in rad/sqrt(s).

    References:
        [EQ-MEAS-LAB-104].

    """
    return math.sqrt(sigma_v**2 + dt * step**2 / 12.0)


def simulate_gyro(rng: random.Random) -> list[float]:
    """Simulate a quantized gyro record with a turn-on bias.

    Args:
        rng: Seeded generator.

    Returns:
        ``GYRO_SAMPLES`` readings (rad/s).

    References:
        [EQ-AERO-ATT-005], [EQ-MEAS-LAB-104].

    """
    white = WhiteNoise(SIGMA_V / math.sqrt(DT_GYRO)).simulate(
        GYRO_SAMPLES, DT_GYRO, rng
    )
    walk = RandomWalk(SIGMA_U**2).simulate(GYRO_SAMPLES, DT_GYRO, rng)
    quantizer = Quantizer(GYRO_STEP)
    return [
        quantizer.quantize(TURN_ON_BIAS + a + b).value
        for a, b in zip(white, walk, strict=True)
    ]


@dataclass(frozen=True)
class AllanRow:
    """One averaging time of the gyro Allan analysis.

    Attributes:
        m: Averaging factor.
        tau: Averaging time (s).
        deviation: Overlapping Allan deviation (rad/s).
        lower: Lower limit of the 68 % interval.
        upper: Upper limit of the 68 % interval.
        noise: Identified noise type by the lag-1 autocorrelation.
        model: Deviation of the fitted two-noise model.
        white_only: Deviation of the white-only model.

    References:
        [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-014], [EQ-AERO-ATT-005].

    """

    m: int
    tau: float
    deviation: float
    lower: float
    upper: float
    noise: str
    model: float
    white_only: float


@dataclass(frozen=True)
class GyroCharacterization:
    """Allan analysis of one gyro record.

    Attributes:
        rows: One row per octave of the averaging time.
        sigma_v: Fitted angle random walk density (rad/sqrt(s)).
        sigma_u: Fitted rate random walk density (rad/s/sqrt(s)).
        sigma_v_error: Standard error of ``sigma_v``.
        sigma_u_error: Standard error of ``sigma_u``.
        sigma_v_white: White-only density taken at the shortest time.
        sigma_v_expected: ``effective_arw`` of the true noise and quantization.
        slope_short: Log-log slope of the deviation over ``tau <= 1.6`` s.
        slope_long: Log-log slope over the three longest times.
        inside_fraction: Fraction of intervals that hold the fitted model.

    References:
        [EQ-AERO-ATT-006], [EQ-MEAS-SIG-013].

    """

    rows: tuple[AllanRow, ...]
    sigma_v: float
    sigma_u: float
    sigma_v_error: float
    sigma_u_error: float
    sigma_v_white: float
    sigma_v_expected: float
    slope_short: float
    slope_long: float
    inside_fraction: float


def log_slope(taus: Sequence[float], values: Sequence[float]) -> float:
    """Return the least-squares slope of ``log values`` on ``log taus``.

    Args:
        taus: Averaging times.
        values: Deviations.

    Returns:
        The slope.

    References:
        [EQ-MEAS-SIG-014]. No new equation is evaluated.

    """
    x = [math.log(t) for t in taus]
    y = [math.log(v) for v in values]
    mx = math.fsum(x) / len(x)
    my = math.fsum(y) / len(y)
    num = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    return num / math.fsum((a - mx) ** 2 for a in x)


def characterize_gyro(readings: Sequence[float]) -> GyroCharacterization:
    """Characterize a gyro record by its Allan deviation.

    The deviation, its 68 % chi-square interval and the noise type come from
    :func:`uncertis.measurement.allan_deviation_interval` at the octaves
    ``m = 1, 2, 4, ..., 1024`` (at least 32 cluster means each, as the noise
    identification needs about 30). The two noise densities come from the
    weighted fit of the Allan variance; the white-only model is calibrated at
    the shortest averaging time, ``sigma_v = sqrt(AVAR(dt) dt)``.

    Args:
        readings: Gyro readings (rad/s).

    Returns:
        The characterization.

    References:
        [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-014], [EQ-AERO-ATT-005],
        [EQ-AERO-ATT-006].

    """
    fit = fit_allan_noise(overlapping_allan_deviation(readings, DT_GYRO))
    first = stability_estimate(readings, DT_GYRO, 1, "oavar")
    white = math.sqrt(first.variance * DT_GYRO)
    rows = []
    for k in range(11):
        m = 2**k
        interval = allan_deviation_interval(readings, DT_GYRO, m)
        rows.append(
            AllanRow(
                m,
                interval.tau,
                interval.deviation,
                interval.lower,
                interval.upper,
                {0: "W FM", -1: "F FM", -2: "RW FM"}.get(
                    interval.alpha, f"alpha {interval.alpha}"
                ),
                math.sqrt(allan_model_variance(fit.sigma_v, fit.sigma_u, DT_GYRO, m)),
                white / math.sqrt(interval.tau),
            )
        )
    inside = sum(r.lower <= r.model <= r.upper for r in rows) / len(rows)
    short = [r for r in rows if r.tau <= 1.6]
    long = rows[-3:]
    return GyroCharacterization(
        tuple(rows),
        fit.sigma_v,
        fit.sigma_u,
        fit.sigma_v_error,
        fit.sigma_u_error,
        white,
        effective_arw(SIGMA_V, DT_GYRO, GYRO_STEP),
        log_slope([r.tau for r in short], [r.deviation for r in short]),
        log_slope([r.tau for r in long], [r.deviation for r in long]),
        inside,
    )


def drift_variance(sigma_v: float, sigma_u: float, dt: float, steps: int) -> float:
    """Return the exact variance of the integrated angle of a sampled gyro.

    For readings ``g_k = b_k + n_k`` (``k = 1..N``) with ``n_k`` white of
    variance ``sigma_v^2 / dt`` and ``b_k`` a random walk of step variance
    ``sigma_u^2 dt``, the angle ``dt sum g_k`` has variance
    ``sigma_v^2 N dt + sigma_u^2 dt^3 N (N + 1) (2 N + 1) / 6``, which tends to
    ``sigma_v^2 T + sigma_u^2 T^3 / 3`` for ``T = N dt``.

    Args:
        sigma_v: Angle random walk density (rad/sqrt(s)).
        sigma_u: Rate random walk density (rad/s/sqrt(s)).
        dt: Sampling interval (s).
        steps: Number of readings ``N``.

    Returns:
        The variance (rad^2).

    References:
        [EQ-MEAS-LAB-103].

    """
    n = steps
    return sigma_v**2 * n * dt + sigma_u**2 * dt**3 * n * (n + 1) * (2 * n + 1) / 6.0


@dataclass(frozen=True)
class DriftCheck:
    """Drift of the integrated gyro angle: full model, white-only and observed.

    Attributes:
        seconds: Integration time (s).
        full_sd: Standard deviation of the full model (rad).
        white_sd: Standard deviation claimed by the white-only model (rad).
        observed_sd: Standard deviation over the simulated runs (rad).
        observed_se: Its standard error.
        ratio: ``full_sd / white_sd``: how much the white-only model
            underestimates the drift.

    References:
        [EQ-MEAS-LAB-103].

    """

    seconds: float
    full_sd: float
    white_sd: float
    observed_sd: float
    observed_se: float
    ratio: float


def drift_check(sigma_v_white: float, stream: RandomStream) -> DriftCheck:
    """Compare the white-only drift with the drift of the full model.

    Args:
        sigma_v_white: White-only angle random walk density (rad/sqrt(s)).
        stream: Random stream; each run uses a child stream.

    Returns:
        The check after ``DRIFT_SECONDS`` of integration with one-second
        steps.

    References:
        [EQ-MEAS-LAB-103].

    """
    steps = DRIFT_SECONDS
    angles = []
    for run in range(DRIFT_RUNS):
        rates = simulate_gyro_rate(
            SIGMA_V, SIGMA_U, 1.0, steps, seed=stream.child(f"run-{run}")
        )
        angles.append(math.fsum(rates))
    mean = math.fsum(angles) / len(angles)
    var = math.fsum((a - mean) ** 2 for a in angles) / (len(angles) - 1)
    full = math.sqrt(drift_variance(SIGMA_V, SIGMA_U, 1.0, steps))
    white = sigma_v_white * math.sqrt(steps)
    observed = math.sqrt(var)
    return DriftCheck(
        float(steps),
        full,
        white,
        observed,
        observed / math.sqrt(2.0 * (len(angles) - 1)),
        full / white,
    )


# -------------------------------------------------------------------- tilt


@dataclass(frozen=True)
class TiltRow:
    """Tilt uncertainty at one pitch (FX-16-LAB-BASELINES).

    Attributes:
        pitch_deg: Pitch (degrees); the roll is 20 degrees.
        u_pitch: First-order standard uncertainty of pitch (rad).
        u_roll: First-order standard uncertainty of roll (rad).
        mc_pitch: Monte Carlo standard deviation of pitch (rad).
        mc_roll: Monte Carlo standard deviation of roll (rad).
        valid: Whether the first-order formulas apply.

    References:
        [EQ-MEAS-LAB-001].

    """

    pitch_deg: float
    u_pitch: float
    u_roll: float
    mc_pitch: float
    mc_roll: float
    valid: bool


def specific_force(pitch: float, roll: float) -> tuple[float, float, float]:
    """Return the static specific force of an attitude in the body frame.

    Args:
        pitch: Pitch (rad).
        roll: Roll (rad).

    Returns:
        ``g (-sin p, cos p sin r, cos p cos r)`` (m/s^2).

    References:
        [EQ-MEAS-LAB-001].

    """
    return (
        -GRAVITY * math.sin(pitch),
        GRAVITY * math.cos(pitch) * math.sin(roll),
        GRAVITY * math.cos(pitch) * math.cos(roll),
    )


def tilt_check(rng: random.Random) -> list[TiltRow]:
    """Compare the first-order tilt uncertainty with a seeded Monte Carlo.

    Args:
        rng: Seeded generator.

    Returns:
        One row per pitch in ``TILT_PITCHES``.

    References:
        [EQ-MEAS-LAB-001].

    """
    rows = []
    for degrees in TILT_PITCHES:
        pitch = math.radians(degrees)
        a = specific_force(pitch, ROLL)
        pitches = []
        rolls = []
        for _ in range(TILT_DRAWS):
            p, r = tilt_from_gravity(
                a[0] + rng.gauss(0.0, SIGMA_ACC),
                a[1] + rng.gauss(0.0, SIGMA_ACC),
                a[2] + rng.gauss(0.0, SIGMA_ACC),
            )
            pitches.append(p)
            rolls.append(r)
        first = tilt_uncertainty(pitch, SIGMA_ACC, GRAVITY)
        rows.append(
            TiltRow(
                degrees,
                first.u_pitch,
                first.u_roll,
                _sd(pitches),
                _sd(rolls),
                first.first_order_valid,
            )
        )
    return rows


def _sd(values: Sequence[float]) -> float:
    """Return the sample standard deviation.

    References:
        [REF-JCGM-100-2008]. No new equation is evaluated.

    """
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


def tilt_jacobian(a: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the gradients of pitch and roll with respect to the force.

    Central differences of :func:`uncertis.measurement.tilt_from_gravity`.

    Args:
        a: Specific force ``(a_x, a_y, a_z)`` (m/s^2).

    Returns:
        ``(d pitch / d a, d roll / d a)``.

    References:
        [EQ-MEAS-LAB-001].

    """
    d_pitch = []
    d_roll = []
    for i in range(3):
        h = 1e-6 * GRAVITY
        up = list(a)
        down = list(a)
        up[i] += h
        down[i] -= h
        pu, ru = tilt_from_gravity(*up)
        pd, rd = tilt_from_gravity(*down)
        d_pitch.append((pu - pd) / (2.0 * h))
        d_roll.append((ru - rd) / (2.0 * h))
    return tuple(d_pitch), tuple(d_roll)


def scale_graph(a: Sequence[float], *, common: bool, independent: bool) -> SourceGraph:
    """Return the source graph of the three accelerometer readings.

    Every axis has white noise (one latent error per axis). Optionally the
    three axes share one relative scale error (campaign scope) and/or each has
    its own (channel scope); the sensitivity of a reading to a relative scale
    error is the reading itself.

    Args:
        a: Specific force ``(a_x, a_y, a_z)`` (m/s^2).
        common: Include the shared scale error.
        independent: Include the per-axis scale errors.

    Returns:
        The source graph with observations ``ax``, ``ay`` and ``az``.

    References:
        [EQ-MEAS-SRC-001], [EQ-MEAS-LAB-105].

    """
    sources = [
        MeasurementSource(
            "noise",
            SIGMA_ACC,
            EvaluationType.TYPE_A,
            SourceScope.OBSERVATION,
            unit="m/s^2",
        )
    ]
    if common:
        sources.append(
            MeasurementSource(
                "scale_common",
                SCALE_UNCERTAINTY,
                EvaluationType.TYPE_B,
                SourceScope.CAMPAIGN,
                unit="1",
            )
        )
    if independent:
        sources.append(
            MeasurementSource(
                "scale_axis",
                SCALE_UNCERTAINTY,
                EvaluationType.TYPE_B,
                SourceScope.CHANNEL,
                unit="1",
            )
        )
    observations = []
    for name, value in zip(("ax", "ay", "az"), a, strict=True):
        sens = {"noise": 1.0}
        if common:
            sens["scale_common"] = value
        if independent:
            sens["scale_axis"] = value
        observations.append(SourceObservation(name, sens, {"channel": name}))
    return SourceGraph(sources, observations)


@dataclass(frozen=True)
class ScaleSources:
    """Tilt uncertainty with independent and common scale errors.

    Attributes:
        noise_only: ``(u_pitch, u_roll)`` with white noise only (rad).
        common: The same with one scale error shared by the three axes.
        independent: The same with an independent scale error per axis.
        gradient_dot_force: ``J . a`` for the pitch gradient (rad per unit
            relative scale), zero up to rounding.

    References:
        [EQ-MEAS-LAB-105].

    """

    noise_only: tuple[float, float]
    common: tuple[float, float]
    independent: tuple[float, float]
    gradient_dot_force: float


def scale_comparison(pitch_deg: float = 30.0) -> ScaleSources:
    """Compare common and independent scale errors in the tilt.

    Pitch and roll are homogeneous of degree zero in the force, so a scale
    error common to the three axes changes neither (``J . a = 0``), while
    independent scale errors do.

    Args:
        pitch_deg: Pitch of the attitude (degrees); the roll is 20 degrees.

    Returns:
        The uncertainties of pitch and roll in each case.

    References:
        [EQ-MEAS-LAB-105], [EQ-MEAS-SRC-001].

    """
    a = specific_force(math.radians(pitch_deg), ROLL)
    d_pitch, d_roll = tilt_jacobian(a)

    def pair(common: bool, independent: bool) -> tuple[float, float]:
        """Return ``(u_pitch, u_roll)`` for one choice of sources.

        References:
            [EQ-MEAS-SRC-001].

        """
        graph = scale_graph(a, common=common, independent=independent)
        return (
            math.sqrt(graph.combination_variance(d_pitch)),
            math.sqrt(graph.combination_variance(d_roll)),
        )

    return ScaleSources(
        pair(False, False),
        pair(True, False),
        pair(False, True),
        math.fsum(j * x for j, x in zip(d_pitch, a, strict=True)),
    )


def convention_residual(pitch_deg: float = 30.0, roll_deg: float = 20.0) -> float:
    """Return how far the rotation matrix is from the tilt convention.

    The body-frame gravity is ``R^T (0, 0, g)`` for
    ``R = R_z(yaw) R_y(pitch) R_x(roll)``; its tilt must return the pitch and
    roll that built ``R``, whatever the yaw.

    Args:
        pitch_deg: Pitch (degrees).
        roll_deg: Roll (degrees).

    Returns:
        The largest absolute difference (rad) in pitch and roll.

    References:
        [EQ-MEAS-LAB-001].

    """
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)
    worst = 0.0
    for yaw in (0.0, 0.7, -2.1):
        rz = rotation_matrix((0.0, 0.0, 1.0), yaw)
        ry = rotation_matrix((0.0, 1.0, 0.0), pitch)
        rx = rotation_matrix((1.0, 0.0, 0.0), roll)
        body_to_world = _matmul(_matmul(rz, ry), rx)
        f = tuple(GRAVITY * body_to_world[2][i] for i in range(3))
        p, r = tilt_from_gravity(*f)
        worst = max(worst, abs(p - pitch), abs(r - roll))
    return worst


def _matmul(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]
) -> tuple[tuple[float, ...], ...]:
    """Return the product of two 3 x 3 matrices.

    References:
        [EQ-MEAS-LAB-001]. No new equation is evaluated.

    """
    return tuple(
        tuple(math.fsum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


# ------------------------------------------------------------------ filter


@dataclass(frozen=True)
class FilterStudy:
    """NEES study of one filter model on independent trajectories.

    Attributes:
        label: Name of the filter model.
        nees_mean: Mean of the final-step NEES values over the runs.
        lower: Lower bound of the 95 % interval of that mean.
        upper: Upper bound.
        consistent: Whether the mean lies inside the bounds.
        lag1: Lag-1 autocorrelation of the statistics.
        rms_error: Root mean square attitude error at the final step (rad).
        claimed_sd: Mean claimed attitude standard deviation (rad).

    References:
        [EQ-MEAS-FUS-009].

    """

    label: str
    nees_mean: float
    lower: float
    upper: float
    consistent: bool
    lag1: float
    rms_error: float
    claimed_sd: float


def run_filter(
    label: str,
    model: GyroStarTrackerModel,
    truth: GyroStarTrackerModel,
    stream: RandomStream,
    runs: int = HOLDOUT_RUNS,
    steps: int = FILTER_STEPS,
) -> FilterStudy:
    """Run a filter on independent trajectories and test its NEES.

    Each trajectory is simulated from the exact discretisation of the true
    model; the filter uses its own model. The final-step NEES of the runs are
    independent chi-square statistics with two degrees of freedom when the
    filter is consistent.

    Args:
        label: Name of the filter model.
        model: Model used by the filter.
        truth: Model that generates the trajectories.
        stream: Random stream; each run uses a child stream.
        runs: Number of independent trajectories.
        steps: Steps per trajectory.

    Returns:
        The study.

    References:
        [EQ-MEAS-FUS-009], [EQ-AERO-ATT-001].

    """
    space = attitude_state_space(model)
    statistics = []
    squared = []
    claimed = []
    for run in range(runs):
        sim = simulate_attitude_error(truth, steps, seed=stream.child(f"run-{run}"))
        result = linear_kalman_filter(
            space.transition_matrix,
            space.observation_matrix,
            space.process_covariance,
            space.observation_covariance,
            space.initial_mean,
            space.initial_covariance,
            sim.measurements,
        )
        error = tuple(
            a - b for a, b in zip(sim.truth[-1], result.filtered_means[-1], strict=True)
        )
        covariance = result.filtered_covariances[-1]
        statistics.append(nees_statistics([error], [covariance])[0])
        squared.append(error[0] ** 2)
        claimed.append(math.sqrt(covariance[0][0]))
    test = normalized_statistics_test(statistics, 2)
    return FilterStudy(
        label,
        test.mean,
        test.lower,
        test.upper,
        test.consistent,
        test.lag1_autocorrelation,
        math.sqrt(math.fsum(squared) / runs),
        math.fsum(claimed) / runs,
    )


@dataclass(frozen=True)
class SteadyCheck:
    """Filter covariance against the analytic steady state.

    Attributes:
        closed_form: ``sqrt(P_11)`` of the closed form (rad).
        filter_value: ``sqrt(P_11)`` after the filter has converged (rad).
        relative_difference: Relative difference of the variances.
        observability_det: Determinant of ``[H; H F]``.
        observability_min: Smallest singular value of ``[H; H F]``.
        sigma_n: Tracker noise used (rad).
        sigma_n_tilt: ``sigma / g`` of the tilt formula (rad).

    References:
        [EQ-AERO-ATT-002], [EQ-MEAS-LAB-001].

    """

    closed_form: float
    filter_value: float
    relative_difference: float
    observability_det: float
    observability_min: float
    sigma_n: float
    sigma_n_tilt: float


def steady_check(model: GyroStarTrackerModel) -> SteadyCheck:
    """Compare the converged filter covariance with the closed form.

    Args:
        model: The filter model.

    Returns:
        The comparison, the observability of ``(attitude, bias)`` from the
        tilt measurement, and the link between the tracker noise and the tilt
        uncertainty.

    References:
        [EQ-AERO-ATT-002], [EQ-MEAS-LAB-001].

    """
    space = attitude_state_space(model)
    zeros = tuple((0.0,) for _ in range(FILTER_STEPS * 2))
    result = linear_kalman_filter(
        space.transition_matrix,
        space.observation_matrix,
        space.process_covariance,
        space.observation_covariance,
        space.initial_mean,
        space.initial_covariance,
        zeros,
    )
    steady = steady_state_attitude_closed_form(model)
    filtered = result.filtered_covariances[-1][0][0]
    expected = steady.filtered_covariance[0][0]
    f = space.transition_matrix
    h = space.observation_matrix[0]
    hf = tuple(sum(h[k] * f[k][j] for k in range(2)) for j in range(2))
    obs = ((h[0], h[1]), (hf[0], hf[1]))
    gram = tuple(
        tuple(sum(obs[k][i] * obs[k][j] for k in range(2)) for j in range(2))
        for i in range(2)
    )
    values, _ = symmetric_eigen(gram)
    return SteadyCheck(
        math.sqrt(expected),
        math.sqrt(filtered),
        abs(filtered - expected) / expected,
        obs[0][0] * obs[1][1] - obs[0][1] * obs[1][0],
        math.sqrt(values[0]),
        model.sigma_n,
        tilt_uncertainty(0.0, SIGMA_ACC, GRAVITY).u_pitch,
    )


# ------------------------------------------------------------------ report


@dataclass(frozen=True)
class LabResults:
    """Everything the report and the figure need.

    References:
        [EQ-MEAS-FUS-009].

    """

    suite_deviation: float
    white: WhiteCheck
    gyro: GyroCharacterization
    tilt: list[TiltRow]
    scale: ScaleSources
    convention: float
    steady: SteadyCheck
    calibrated: FilterStudy
    white_only: FilterStudy
    drift: DriftCheck


def run_analysis() -> LabResults:
    """Run every step of the laboratory.

    Returns:
        The results.

    References:
        [EQ-MEAS-FUS-009], [EQ-AERO-ATT-005], [EQ-MEAS-LAB-103].

    """
    stream = RandomStream(SEED)
    deviation = suite_deviation()
    white = white_check(stream.child("white").generator())
    gyro = characterize_gyro(simulate_gyro(stream.child("gyro").generator()))
    tilt = tilt_check(stream.child("tilt").generator())
    scale = scale_comparison()
    convention = convention_residual()
    sigma_n = SIGMA_ACC / GRAVITY
    truth = GyroStarTrackerModel(
        effective_arw(SIGMA_V, DT_FILTER, 0.0), SIGMA_U, sigma_n, DT_FILTER
    )
    calibrated = GyroStarTrackerModel(gyro.sigma_v, gyro.sigma_u, sigma_n, DT_FILTER)
    white_model = GyroStarTrackerModel(
        gyro.sigma_v_white, WHITE_ONLY_SIGMA_U, sigma_n, DT_FILTER
    )
    steady = steady_check(calibrated)
    holdout = stream.child("holdout")
    study = run_filter("Allan-fitted two-noise model", calibrated, truth, holdout)
    study_white = run_filter("white rate noise only", white_model, truth, holdout)
    drift = drift_check(gyro.sigma_v_white, stream.child("drift"))
    return LabResults(
        deviation,
        white,
        gyro,
        tilt,
        scale,
        convention,
        steady,
        study,
        study_white,
        drift,
    )


def print_report(results: LabResults) -> None:
    """Print the numbers behind each step of the laboratory.

    Args:
        results: Output of :func:`run_analysis`.

    References:
        [EQ-MEAS-FUS-009].

    """
    print("1. Estimator validation")
    print(
        f"   SP 1065 suites (FX-10-SP1065-SUITES): 35 deviations, largest "
        f"relative difference {results.suite_deviation:.2e}"
    )
    w = results.white
    for m, v, e, z, ok in zip(
        w.factors, w.variances, w.expected, w.z_scores, w.inside, strict=True
    ):
        print(
            f"   white noise (FX-10-ALLAN-WHITE) m = {m:2d}: AVAR {v:.5f} vs "
            f"{e:.5f} ({z:+.2f} s.e.), 95 % interval holds the truth: {ok}"
        )
    g = results.gyro
    print("2. Gyro record (overlapping Allan deviation, 68 % intervals)")
    print("   tau [s]   deviation [rad/s]   interval              noise   model")
    for r in g.rows:
        print(
            f"   {r.tau:7.1f}   {r.deviation:.3e}     {r.lower:.3e} {r.upper:.3e}"
            f"   {r.noise:6s}  {r.model:.3e}"
        )
    print(
        f"   slopes: {g.slope_short:+.2f} (short, W FM expects -0.50), "
        f"{g.slope_long:+.2f} (long, RW FM expects +0.50); {g.inside_fraction:.0%} "
        "of intervals hold the fitted model"
    )
    print(
        f"   sigma_v = {g.sigma_v:.3e} +/- {g.sigma_v_error:.1e} (truth with "
        f"quantization {g.sigma_v_expected:.3e}); sigma_u = {g.sigma_u:.3e} +/- "
        f"{g.sigma_u_error:.1e} (truth {SIGMA_U:.3e})"
    )
    print("3. Tilt from gravity (FX-16-LAB-BASELINES), sigma = 0.01 m/s^2")
    for row in results.tilt:
        print(
            f"   pitch {row.pitch_deg:4.0f} deg: u(pitch) {row.u_pitch:.5f} "
            f"(MC {row.mc_pitch:.5f}), u(roll) {row.u_roll:.6f} (MC "
            f"{row.mc_roll:.6f}), first order valid: {row.valid}"
        )
    s = results.scale
    print(f"4. Scale errors at pitch 30 deg ({SCALE_UNCERTAINTY:.1%} each)")
    print(
        f"   u(pitch): noise only {s.noise_only[0]:.6f}, common scale "
        f"{s.common[0]:.6f}, independent scales {s.independent[0]:.6f} rad; "
        f"J.a = {s.gradient_dot_force:.1e}"
    )
    print(f"5. Frame convention residual {results.convention:.1e} rad")
    c = results.steady
    print(
        f"6. Filter: sqrt(P11) {c.filter_value:.4e} rad, closed form "
        f"{c.closed_form:.4e} (relative difference of variances "
        f"{c.relative_difference:.1e}); observability det {c.observability_det:.2f}, "
        f"smallest singular value {c.observability_min:.3f}"
    )
    for study in (results.calibrated, results.white_only):
        print(
            f"   {study.label}: mean NEES {study.nees_mean:.2f} in "
            f"[{study.lower:.2f}, {study.upper:.2f}] -> consistent: "
            f"{study.consistent}; rms error {study.rms_error:.2e} rad vs claimed "
            f"{study.claimed_sd:.2e}"
        )
    d = results.drift
    print(
        f"7. After {d.seconds:.0f} s the angle error is {d.full_sd:.2e} rad (full "
        f"model; observed {d.observed_sd:.2e} +/- {d.observed_se:.1e}); the "
        f"white-only model claims {d.white_sd:.2e}, a factor {d.ratio:.1f} too small"
    )


# ------------------------------------------------------------------ figure


def _label(ax: Any, x: float, y: float, text: str, colour: str, **kwargs: Any) -> None:
    """Write a direct label next to a point.

    References:
        [REF-MATPLOTLIB]. No equation is evaluated.

    """
    options: dict[str, Any] = {
        "xytext": (6.0, 0.0),
        "textcoords": "offset points",
        "ha": "left",
        "va": "center",
        "fontsize": theme.ANNOTATION_SIZE,
        "fontweight": "bold",
        "color": colour,
    }
    options.update(kwargs)
    ax.annotate(text, (x, y), **options)


def figure_allan(results: LabResults) -> Any:
    """Draw the Allan deviation with its band, the fit and the white-only model.

    Args:
        results: Output of :func:`run_analysis`.

    Returns:
        The Matplotlib figure.

    References:
        [REF-MATPLOTLIB], [EQ-MEAS-SIG-013].

    """
    plt = theme.pyplot()
    palette = theme.active_palette()
    figure, ax = plt.subplots(figsize=(7.2, 4.4))
    theme.style_axes(ax)
    rows = results.gyro.rows
    taus = [r.tau for r in rows]
    theme.band(
        ax,
        taus,
        [r.lower for r in rows],
        [r.upper for r in rows],
        color=palette.observed,
    )
    ax.plot(
        taus, [r.deviation for r in rows], "o", color=palette.observed, markersize=4.5
    )
    ax.plot(
        taus, [r.model for r in rows], color=palette.model, linewidth=theme.LINE_WIDTH
    )
    ax.plot(
        taus,
        [r.white_only for r in rows],
        color=palette.accent,
        linewidth=theme.REFERENCE_WIDTH,
        linestyle="--",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    last = rows[-1]
    ax.set_ylim(last.white_only * 0.6, rows[0].upper * 1.5)
    mid = rows[8]
    _label(
        ax,
        mid.tau,
        mid.white_only,
        "white noise only",
        palette.accent,
        xytext=(-6.0, -12.0),
        ha="right",
    )
    _label(
        ax,
        last.tau,
        last.model,
        "fitted two-noise model",
        palette.model,
        xytext=(-4.0, 14.0),
        ha="right",
    )
    _label(
        ax,
        rows[0].tau,
        rows[0].deviation,
        "overlapping Allan deviation, 68 % band",
        palette.observed,
        xytext=(10.0, 12.0),
    )
    theme.axis_labels(
        ax, "Averaging time", "Allan deviation", x_unit="s", y_unit="rad/s"
    )
    theme.title_block(
        ax,
        f"White noise alone reads {last.deviation / last.white_only:.1f} times "
        f"too low at {last.tau:.0f} s",
        f"Slopes {results.gyro.slope_short:+.2f} and {results.gyro.slope_long:+.2f} "
        "(white and random-walk rate noise); synthetic quantized gyro record",
    )
    return figure


def write_figures(results: LabResults, output: Path) -> list[Path]:
    """Draw and save the figure of the laboratory.

    Args:
        results: Output of :func:`run_analysis`.
        output: Destination folder.

    Returns:
        The written path.

    References:
        [REF-MATPLOTLIB].

    """
    plt = theme.pyplot()
    with theme.chart_theme(theme.active_palette()):
        figure = figure_allan(results)
        path = save_figure(figure, output / "imu_allan_characterization.png")
        plt.close(figure)
    return [path]


def main() -> None:
    """Run the laboratory, print its report, and save its figure.

    References:
        [REF-RILEY-2008], [REF-MATPLOTLIB].

    """
    started = time.perf_counter()
    print("Characterizing a synthetic gyro and filtering a tilt...")
    results = run_analysis()
    print_report(results)
    output = Path(__file__).parent / "generated"
    written = write_figures(results, output)
    print(
        f"\nResult: the Allan fit recovers sigma_v = {results.gyro.sigma_v:.2e} and "
        f"sigma_u = {results.gyro.sigma_u:.2e}; the held-out NEES is consistent "
        f"({results.calibrated.consistent}) for that model and inconsistent "
        f"({not results.white_only.consistent}) for white noise only."
    )
    folder = output.relative_to(Path(__file__).parent.parent)
    print(
        f"Wrote {len(written)} figure in {time.perf_counter() - started:.0f} s. "
        f"Next: open {folder / written[0].name}"
    )


if __name__ == "__main__":
    main()
