"""Remote sensing: the uncertainty of an area average of correlated radiances.

A synthetic two-channel radiance grid (an infrared scene of 4 rows by 5
columns, two channels at 900 and 830 cm^-1) is read with errors that are
common to the whole grid (calibration), correlated in space and between
channels (a structured error), and independent from pixel to pixel (detector
noise). The laboratory follows the grid from the radiances to one derived
quantity, the area mean of a split-window combination of brightness
temperatures, and asks at each step what an analysis that treats the pixels as
independent would get wrong. No satellite observation is used or invented; the
scene, the errors and the instrument limits are declared constants.

The laboratory has seven steps.

1. Baseline (fixtures FX-16-LAB25-BASELINES and FX-09-INTERP-COV): the mean of
   ten pixels with common 0.10, exponentially correlated 0.20 (length 2) and
   independent 0.30 errors has u = 0.1795, against 0.11832 for independent
   pixels, checked by the vector GUM and a seeded Monte Carlo; the variance
   0.158125 of a linearly interpolated value from correlated samples with a
   shared calibration term, with the shared part 0.04.
2. Error model: the covariance of the 2 x 20 radiances from the three
   sources, with channel correlation of the calibration and structured
   errors, and its agreement with the one-row baseline covariance.
3. Derived quantity: the brightness temperature of each channel by the
   inverse Planck law and the area mean of ``T_11 + A (T_11 - T_12)``,
   propagated by the vector GUM (autodiff Jacobian, full covariance) and by a
   Monte Carlo of correlated draws.
4. Budget: the area-mean variance split into common, structured and noise
   parts, the effective number of independent pixels, and the effect of
   channel correlation, which here lowers the uncertainty.
5. Wrong and right: the same area mean with the pixels treated as independent
   (variances only) beside the covariance-preserving answer.
6. Missing pixels and saturation: pixels above the detector limit and pixels
   lost to a mask are flagged; the mean over the valid pixels uses the
   sub-covariance, and dropping the saturated warm pixels shifts the mean
   (the loss is not random).
7. Filling and resampling: gaps filled from the row neighbours and the grid
   resampled to half-pixel centres by linear interpolation, with
   ``A Sigma A^T`` (fixture FX-09-INTERP-COV), so that interpolated pixels
   are dependent and the common term passes through unchanged; coverage of
   the 95 % interval over simulated error realizations for both answers.

Definitions:
    grid: ``R`` rows by ``C`` columns of pixels, ``N = R C``; the stacked
        radiance vector has ``2 N`` entries, channel 1 then channel 2, each
        row by row.
    error covariance: ``Sigma = Sigma_cal + Sigma_str + Sigma_noise`` with
        ``Sigma_cal = rho_cal u_a u_b`` between channels ``a`` and ``b``
        (the same for every pixel pair), ``Sigma_str = rho_str s_a s_b
        exp(-d / L)`` with ``d`` the distance between pixel centres, and
        ``Sigma_noise = n_a^2 [a = b][i = j]`` [EQ-MEAS-LAB-111].
    brightness temperature: ``T = c2 nu / ln(1 + c1 nu^3 / L)``, the inverse
        of ``L = c1 nu^3 / (exp(c2 nu / T) - 1)`` [EQ-MEAS-LAB-112].
    derived quantity: the split-window combination ``S = T_11 + A (T_11 -
        T_12)`` of the two brightness temperatures and its mean over the
        pixels.
    area mean: ``S_bar = (1 / n) sum_k S_k``, with variance ``g^T Sigma g``
        for the sensitivities ``g`` of the radiances [EQ-MEAS-LAB-113].
    independent-pixel answer: the same propagation with the off-diagonal
        entries of the covariance set to zero.
    valid mean: the mean over the pixels that are neither saturated nor
        masked [EQ-MEAS-LAB-114].
    processing operator: the matrix ``P`` that maps the stacked radiances to
        the radiances of the processed pixels (selection, fill or resample);
        the covariance of the processed radiances is ``P Sigma P^T``
        [EQ-MEAS-LAB-115].

Assumptions:
    - Every radiance is synthetic: a declared temperature field, the Planck
      law with rounded declared constants, and drawn errors. No claim is made
      about a real sensor, a real scene or any satellite product.
    - The errors are Gaussian with the declared covariance; the Jacobian is
      taken at the observed radiances. The derived quantity is smooth and
      nearly linear over the error range, so the vector GUM and the Monte
      Carlo agree to their simulation error.
    - Saturation is decided on the observed radiance, so it depends on the
      error; the flagged pixels are the warmest ones, and the lab reports the
      resulting shift instead of correcting it.
    - Interpolation is linear along a row, with no extrapolation and a
      declared largest gap; a row with fewer than two valid pixels or a gap
      wider than the limit raises ``ValueError``.
    - The correlation structure is declared, not estimated; a real analysis
      would take it from a documented uncertainty model of the instrument.

Equations:
    EQ-MEAS-LAB-111: covariance of a two-channel radiance grid with common,
        spatially correlated and independent errors.
    EQ-MEAS-LAB-112: brightness temperature from radiance by the inverse
        Planck law and the split-window derived quantity.
    EQ-MEAS-LAB-113: variance of an area mean with the covariance kept, the
        independent-pixel value, the effective number of pixels and the
        component budget.
    EQ-MEAS-LAB-114: mean over valid pixels with the sub-covariance and the
        shift caused by dropping saturated pixels.
    EQ-MEAS-LAB-115: processing operator and the covariance ``P Sigma P^T`` of
        filled and resampled pixels.
    EQ-MEAS-LAB-004: uncertainty of an area mean with common and structured
        errors (baseline).
    EQ-MEAS-QC-001: covariance of linearly interpolated values.
    EQ-MEAS-GUM-003: vector propagation ``J Sigma J^T``.
    EQ-MEAS-GUM-007: Monte Carlo propagation of a sample of input vectors.

Diagnostics:
    - the baseline mean of ten pixels against the closed form, the vector GUM
      and the Monte Carlo in standard errors, and the interpolation variance
      against the fixture and its Monte Carlo;
    - the grid covariance against the one-row baseline covariance and its
      Cholesky factor (positive definiteness);
    - the area-mean uncertainty of the vector GUM against the Monte Carlo of
      correlated draws in Monte Carlo standard errors;
    - the independent-to-correct uncertainty ratio and the effective number
      of pixels for each case;
    - the coverage of the 95 % interval over simulated error realizations for
      the covariance answer and for the independent answer, against the
      binomial standard error;
    - the shift of the valid-pixel mean from the full-area truth in standard
      uncertainties.

Cost and error:
    The laboratory draws 20000 correlated error vectors of 40 values (a
    Cholesky factor of a 40 x 40 matrix, about 5 s in pure Python) and
    propagates each through four processing cases (relative Monte Carlo error
    of a standard deviation 0.5 %); the coverage study uses 2000 realizations
    (binomial standard error 0.005 at 95 %); the baselines use 40000 and
    100000 draws. The vector GUM uses 40 exact autodiff derivatives and costs
    milliseconds. Everything runs in about twenty seconds on a laptop.

References:
    [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-MITTAZ-2019],
    [REF-FIDUCEO-FCDR], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from uncertis.core import RandomStream
from uncertis.measurement import (
    interpolate_with_covariance,
    pixel_covariance,
    pixel_mean_uncertainty,
)
from uncertis.numerics import admath
from uncertis.numerics.linalg import Matrix, Vector, cholesky
from uncertis.uq import propagate_gum, propagate_samples
from uncertis.visualization import save_figure, theme

SEED = 2093

ROWS = 4
COLS = 5
NU = (900.0, 830.0)  # cm^-1, the two channels
C1 = 1.19104e-5  # mW m^-2 sr^-1 (cm^-1)^-4, declared constant
C2 = 1.43878  # cm K, declared constant
SPLIT_COEFFICIENT = 1.8  # A of the split-window quantity
CHANNEL_OFFSET = 0.8  # K, channel 2 reads this much colder than channel 1

U_CAL = (0.25, 0.22)  # common calibration error per channel (radiance units)
RHO_CAL = 0.8  # correlation of the calibration error between channels
U_STR = (0.20, 0.20)  # spatially correlated error per channel
RHO_STR = 0.5  # correlation of the structured error between channels
LENGTH = 2.0  # pixels, correlation length of the structured error
U_NOISE = (0.30, 0.35)  # independent detector noise per channel

SATURATION = (105.0, 116.0)  # detector limits per channel (radiance units)
MASKED = ((2, 1), (0, 3))  # (row, column) of pixels lost to a mask
MAX_GAP = 2.0  # largest sample spacing, in pixels, bridged by interpolation

BASELINE_PIXELS = 10
BASELINE_SD = (0.10, 0.20, 0.30)  # common, structured, independent
BASELINE_LENGTH = 2.0
BASELINE_DRAWS = 40_000
INTERP_DRAWS = 100_000
MC_DRAWS = 20_000
COVERAGE_RUNS = 2_000
LEVEL = 0.95

CASE_LABELS = (
    "complete grid",
    "valid pixels only",
    "gaps filled",
    "resampled half pixel",
)
SHORT_LABELS = ("complete grid", "valid only", "gaps filled", "resampled")
PARTS = ("calibration", "structured", "noise")


# ----------------------------------------------------------- baselines


@dataclass(frozen=True)
class BaselineCheck:
    """The mean of ten pixels with common, structured and independent errors.

    Attributes:
        u_closed_form: Library closed-form uncertainty of the mean.
        u_independent: Value if the pixels were treated as independent.
        u_gum: Vector GUM uncertainty of the mean.
        u_monte_carlo: Monte Carlo standard deviation of the mean.
        u_standard_error: Standard error of the Monte Carlo value.
        covariance_difference: Largest absolute difference between the grid
            covariance of one row and the library pixel covariance.

    References:
        [EQ-MEAS-LAB-004], [EQ-MEAS-LAB-111].

    """

    u_closed_form: float
    u_independent: float
    u_gum: float
    u_monte_carlo: float
    u_standard_error: float
    covariance_difference: float


def baseline_check(rng: random.Random) -> BaselineCheck:
    """Reproduce the mean-of-ten-pixels baseline three ways.

    Args:
        rng: Generator of the Monte Carlo draws.

    Returns:
        The baseline check of fixture FX-16-LAB25-BASELINES.

    References:
        [EQ-MEAS-LAB-004], [EQ-MEAS-GUM-003], [EQ-MEAS-GUM-007],
        [REF-JCGM-100-2008], [REF-MITTAZ-2019].

    """
    n = BASELINE_PIXELS
    common, structured, noise = BASELINE_SD
    exact = pixel_mean_uncertainty(n, common, structured, BASELINE_LENGTH, noise)
    cov = pixel_covariance(n, common, structured, BASELINE_LENGTH, noise)
    gum = propagate_gum(lambda x: sum(x) / n, [0.0] * n, cov)
    factor = cholesky(cov)
    means: list[float] = []
    for _ in range(BASELINE_DRAWS):
        z = [rng.gauss(0.0, 1.0) for _ in range(n)]
        means.append(
            math.fsum(factor[i][k] * z[k] for i in range(n) for k in range(i + 1)) / n
        )
    sd = _sd(means)
    one_row = grid_covariance(
        1,
        n,
        u_cal=(common, 0.0),
        u_structured=(structured, 0.0),
        length=BASELINE_LENGTH,
        u_noise=(noise, 0.0),
    )
    difference = max(abs(one_row[i][j] - cov[i][j]) for i in range(n) for j in range(n))
    return BaselineCheck(
        exact.u_mean,
        exact.u_mean_if_independent,
        gum.standard_uncertainties[0],
        sd,
        sd / math.sqrt(2.0 * (BASELINE_DRAWS - 1)),
        difference,
    )


def _sd(values: Sequence[float]) -> float:
    """Return the sample standard deviation.

    Args:
        values: At least two numbers.

    Returns:
        The square root of the sum of squares about the mean over ``n - 1``.

    References:
        [REF-JCGM-100-2008, Section 4.2]. The experimental standard deviation
        of a sample.

    """
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


@dataclass(frozen=True)
class InterpolationCheck:
    """Variance of a linearly interpolated value with a shared term.

    Attributes:
        variance: ``A Sigma A^T`` plus the shared variance.
        shared_part: The shared calibration variance.
        variance_independent: Value with the correlation and the shared term
            ignored.
        variance_monte_carlo: Monte Carlo variance of the interpolated value.
        standard_error: Standard error of the Monte Carlo variance.

    References:
        [EQ-MEAS-QC-001], [EQ-MEAS-LAB-115].

    """

    variance: float
    shared_part: float
    variance_independent: float
    variance_monte_carlo: float
    standard_error: float


def interpolation_check(rng: random.Random) -> InterpolationCheck:
    """Reproduce the interpolation covariance of fixture FX-09-INTERP-COV.

    Two samples with standard deviations 0.4 and 0.3, correlation 0.5 and a
    shared calibration standard uncertainty 0.2 are interpolated at weight
    0.25 on the second.

    Args:
        rng: Generator of the Monte Carlo draws.

    Returns:
        The interpolation check.

    References:
        [EQ-MEAS-QC-001], [EQ-MEAS-LAB-115], [REF-JCGM-100-2008].

    """
    s1, s2, rho, shared, weight = 0.4, 0.3, 0.5, 0.2, 0.25
    cross = rho * s1 * s2
    series = interpolate_with_covariance(
        (0.0, 1.0),
        (0.0, 0.0),
        ((s1 * s1, cross), (cross, s2 * s2)),
        (weight,),
        shared_variance=shared * shared,
    )
    plain = interpolate_with_covariance(
        (0.0, 1.0),
        (0.0, 0.0),
        ((s1 * s1, 0.0), (0.0, s2 * s2)),
        (weight,),
    )
    values: list[float] = []
    for _ in range(INTERP_DRAWS):
        z1, z2, z3 = (rng.gauss(0.0, 1.0) for _ in range(3))
        y1 = s1 * z1
        y2 = s2 * (rho * z1 + math.sqrt(1.0 - rho * rho) * z2)
        values.append((1.0 - weight) * y1 + weight * y2 + shared * z3)
    var = _sd(values) ** 2
    return InterpolationCheck(
        series.covariance[0][0],
        series.shared_variance,
        plain.covariance[0][0],
        var,
        var * math.sqrt(2.0 / (INTERP_DRAWS - 1)),
    )


# --------------------------------------------------------------- scene


def planck_radiance(temperature: float, wavenumber: float) -> float:
    """Return the Planck radiance of a black body at one wavenumber.

    Args:
        temperature: Temperature in kelvin, positive.
        wavenumber: Wavenumber in cm^-1, positive.

    Returns:
        ``c1 nu^3 / (exp(c2 nu / T) - 1)`` in mW m^-2 sr^-1 (cm^-1)^-1.

    Raises:
        ValueError: If the temperature or the wavenumber is not positive.

    References:
        [EQ-MEAS-LAB-112].

    """
    if not temperature > 0.0 or not wavenumber > 0.0:
        raise ValueError("temperature and wavenumber must be positive")
    return C1 * wavenumber**3 / math.expm1(C2 * wavenumber / temperature)


def brightness_temperature(radiance: Any, wavenumber: float) -> Any:
    """Return the brightness temperature of a radiance (inverse Planck law).

    The function accepts floats and the dual numbers of the vector GUM.

    Args:
        radiance: Radiance in mW m^-2 sr^-1 (cm^-1)^-1, positive.
        wavenumber: Wavenumber in cm^-1.

    Returns:
        ``c2 nu / ln(1 + c1 nu^3 / L)`` in kelvin.

    References:
        [EQ-MEAS-LAB-112].

    """
    return C2 * wavenumber / admath.log(1.0 + C1 * wavenumber**3 / radiance)


def split_window(t_first: Any, t_second: Any) -> Any:
    """Return the split-window quantity of two brightness temperatures.

    Args:
        t_first: Brightness temperature of channel 1.
        t_second: Brightness temperature of channel 2.

    Returns:
        ``T_1 + A (T_1 - T_2)`` with ``A = SPLIT_COEFFICIENT``.

    References:
        [EQ-MEAS-LAB-112].

    """
    return t_first + SPLIT_COEFFICIENT * (t_first - t_second)


def scene_temperature(row: int, col: int) -> float:
    """Return the synthetic scene temperature of one pixel.

    A gentle gradient plus one warm patch centred on row 1, column 2.

    Args:
        row: Row index.
        col: Column index.

    Returns:
        Temperature in kelvin.

    References:
        [EQ-MEAS-LAB-112]. The field is a declared constant of the laboratory.

    """
    patch = 6.0 * math.exp(-((row - 1) ** 2 + (col - 2) ** 2) / 1.5)
    return 288.0 + 0.8 * row - 0.5 * col + patch


def true_radiances(rows: int = ROWS, cols: int = COLS) -> list[float]:
    """Return the error-free stacked radiances of the scene.

    Args:
        rows: Number of rows.
        cols: Number of columns.

    Returns:
        Channel 1 then channel 2, each row by row.

    References:
        [EQ-MEAS-LAB-112].

    """
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    first = [planck_radiance(scene_temperature(r, c), NU[0]) for r, c in cells]
    second = [
        planck_radiance(scene_temperature(r, c) - CHANNEL_OFFSET, NU[1])
        for r, c in cells
    ]
    return first + second


# --------------------------------------------------------- covariance


def _pair(values: Sequence[float], name: str) -> tuple[float, float]:
    """Return two non-negative finite numbers, one per channel.

    Args:
        values: Standard deviations of channel 1 and channel 2.
        name: Argument name for the error message.

    Returns:
        The pair as floats.

    Raises:
        ValueError: If there are not two values or one is negative or not
            finite.

    References:
        No mathematical equation is evaluated.

    """
    if len(values) != 2:
        raise ValueError(f"{name} needs one value per channel (two)")
    a, b = float(values[0]), float(values[1])
    if not (math.isfinite(a) and math.isfinite(b)) or min(a, b) < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return a, b


def grid_covariance(
    rows: int,
    cols: int,
    *,
    u_cal: Sequence[float] = U_CAL,
    rho_cal: float = RHO_CAL,
    u_structured: Sequence[float] = U_STR,
    rho_structured: float = RHO_STR,
    length: float = LENGTH,
    u_noise: Sequence[float] = U_NOISE,
    parts: Sequence[str] = PARTS,
) -> Matrix:
    """Return the error covariance of a two-channel radiance grid.

    Entry ``(a N + i, b N + j)`` is ``rho_cal^[a != b] u_a u_b + rho_str^[a !=
    b] s_a s_b exp(-d_ij / L) + n_a^2 [a = b][i = j]`` for channels ``a, b``
    and pixels ``i, j`` at centre distance ``d_ij``; the terms listed in
    ``parts`` are included.

    Args:
        rows: Number of rows, at least one.
        cols: Number of columns, at least one.
        u_cal: Common calibration standard deviation per channel.
        rho_cal: Correlation of the calibration error between channels.
        u_structured: Structured standard deviation per channel.
        rho_structured: Correlation of the structured error between channels.
        length: Correlation length of the structured error in pixels.
        u_noise: Independent noise standard deviation per channel.
        parts: Subset of ``"calibration"``, ``"structured"``, ``"noise"``.

    Returns:
        The symmetric ``2 N x 2 N`` matrix.

    Raises:
        ValueError: If the grid size is not a positive integer, a standard
            deviation is negative, a correlation is outside ``[-1, 1]``, the
            length is not positive or a part name is unknown.

    References:
        [EQ-MEAS-LAB-111], [EQ-MEAS-LAB-004].

    """
    for count, label in ((rows, "rows"), (cols, "cols")):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"{label} must be a positive integer")
    cal = _pair(u_cal, "u_cal")
    structured = _pair(u_structured, "u_structured")
    noise = _pair(u_noise, "u_noise")
    for rho in (rho_cal, rho_structured):
        if not -1.0 <= rho <= 1.0:
            raise ValueError("correlations must lie in [-1, 1]")
    if not length > 0.0:
        raise ValueError("length must be positive")
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise ValueError(f"unknown parts: {sorted(unknown)}")
    n = rows * cols
    size = 2 * n
    out = [[0.0] * size for _ in range(size)]
    for a in range(2):
        for b in range(2):
            c_ab = 1.0 if a == b else rho_cal
            s_ab = 1.0 if a == b else rho_structured
            for i in range(n):
                for j in range(n):
                    value = 0.0
                    if "calibration" in parts:
                        value += c_ab * cal[a] * cal[b]
                    if "structured" in parts:
                        d = math.hypot(i // cols - j // cols, i % cols - j % cols)
                        value += (
                            s_ab * structured[a] * structured[b] * math.exp(-d / length)
                        )
                    if "noise" in parts and a == b and i == j:
                        value += noise[a] ** 2
                    out[a * n + i][b * n + j] = value
    return tuple(tuple(row) for row in out)


def draw_errors(factor: Matrix, rng: random.Random, count: int) -> list[Vector]:
    """Draw correlated error vectors ``L z`` from a Cholesky factor.

    Args:
        factor: Lower Cholesky factor of the error covariance.
        rng: Generator of the standard normal values.
        count: Number of vectors.

    Returns:
        ``count`` vectors with covariance ``L L^T``.

    References:
        [EQ-MEAS-GUM-007], [REF-JCGM-101-2008].

    """
    size = len(factor)
    out: list[Vector] = []
    for _ in range(count):
        z = [rng.gauss(0.0, 1.0) for _ in range(size)]
        out.append(
            tuple(
                math.fsum(factor[i][k] * z[k] for k in range(i + 1))
                for i in range(size)
            )
        )
    return out


# ----------------------------------------------------------- operators


@dataclass(frozen=True)
class Operator:
    """A linear map from the stacked native radiances to processed pixels.

    Attributes:
        name: Short label.
        pixels: For each processed pixel, the native pixel indices
            (``row * cols + col``) and weights it is built from; channel 2
            uses the same weights on the second half of the vector.
        native: Number of native pixels ``N``.

    References:
        [EQ-MEAS-LAB-115].

    """

    name: str
    pixels: tuple[tuple[tuple[int, float], ...], ...]
    native: int


def apply_operator(op: Operator, x: Sequence[float]) -> list[float]:
    """Apply a processing operator to stacked radiances.

    Args:
        op: The operator.
        x: Native stacked radiances, ``2 N`` values.

    Returns:
        The processed stacked radiances, ``2 n`` values with ``n`` processed
        pixels, channel 1 then channel 2.

    Raises:
        ValueError: If ``x`` does not have ``2 N`` entries.

    References:
        [EQ-MEAS-LAB-115].

    """
    n = op.native
    if len(x) != 2 * n:
        raise ValueError("x must hold two channels of native pixels")
    first = [sum(w * x[p] for p, w in pixel) for pixel in op.pixels]
    second = [sum(w * x[n + p] for p, w in pixel) for pixel in op.pixels]
    return first + second


def operator_covariance(
    op: Operator, cov: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Return ``P Sigma P^T`` for a processing operator.

    Args:
        op: The operator ``P``.
        cov: Native covariance of the stacked radiances.

    Returns:
        The covariance of the processed stacked radiances.

    Raises:
        ValueError: If ``cov`` is not ``2 N x 2 N``.

    References:
        [EQ-MEAS-LAB-115], [EQ-MEAS-QC-001].

    """
    n = op.native
    if len(cov) != 2 * n or any(len(row) != 2 * n for row in cov):
        raise ValueError("cov must be 2 N x 2 N")
    m = len(op.pixels)
    out = [[0.0] * (2 * m) for _ in range(2 * m)]
    for a in range(2):
        for b in range(2):
            for k, pk in enumerate(op.pixels):
                for j, pl in enumerate(op.pixels):
                    out[a * m + k][b * m + j] = math.fsum(
                        w * v * cov[a * n + p][b * n + q] for p, w in pk for q, v in pl
                    )
    return out


def selection_operator(rows: int, cols: int, valid: Sequence[bool]) -> Operator:
    """Return the operator that keeps the valid pixels unchanged.

    Args:
        rows: Number of rows.
        cols: Number of columns.
        valid: One flag per pixel, row by row.

    Returns:
        The selection operator.

    Raises:
        ValueError: If ``valid`` has the wrong length or no pixel is valid.

    References:
        [EQ-MEAS-LAB-114].

    """
    if len(valid) != rows * cols:
        raise ValueError("valid needs one flag per pixel")
    kept = tuple(((p, 1.0),) for p in range(rows * cols) if valid[p])
    if not kept:
        raise ValueError("no valid pixel")
    return Operator("valid pixels only", kept, rows * cols)


def interpolation_operator(
    rows: int,
    cols: int,
    valid: Sequence[bool],
    targets: Sequence[float],
    *,
    name: str,
    max_gap: float | None = MAX_GAP,
) -> Operator:
    """Return the operator that interpolates each row at target columns.

    The weights come from :func:`uncertis.measurement.interpolate_with_covariance`
    on the valid pixels of the row, so a target outside the valid pixels or in
    a gap wider than ``max_gap`` is refused.

    Args:
        rows: Number of rows.
        cols: Number of columns.
        valid: One flag per pixel, row by row; invalid pixels are not used.
        targets: Column positions to interpolate at, the same for every row.
        name: Short label of the operator.
        max_gap: Largest spacing of valid pixels across which to interpolate.

    Returns:
        The interpolation operator; its pixels run row by row over the targets.

    Raises:
        ValueError: If ``valid`` has the wrong length, a row has fewer than
            two valid pixels, or a target is outside the valid pixels or in a
            gap wider than ``max_gap``.

    References:
        [EQ-MEAS-QC-001], [EQ-MEAS-LAB-115].

    """
    if len(valid) != rows * cols:
        raise ValueError("valid needs one flag per pixel")
    pixels: list[tuple[tuple[int, float], ...]] = []
    for r in range(rows):
        times = [float(c) for c in range(cols) if valid[r * cols + c]]
        zero = tuple((0.0,) * len(times) for _ in times)
        try:
            series = interpolate_with_covariance(
                times, (0.0,) * len(times), zero, targets, max_gap=max_gap
            )
        except ValueError as error:
            raise ValueError(f"row {r}: {error}") from error
        for weights in series.weights:
            pixels.append(
                tuple(
                    (r * cols + int(times[j]), w)
                    for j, w in enumerate(weights)
                    if w != 0.0
                )
            )
    return Operator(name, tuple(pixels), rows * cols)


# ---------------------------------------------------------- derived


def area_mean_model(pixels: int) -> Any:
    """Return the area-mean model of the split-window quantity.

    Args:
        pixels: Number of processed pixels.

    Returns:
        A function of the stacked processed radiances (``2 * pixels`` values,
        channel 1 then channel 2) returning ``(1 / n) sum_k S_k``; it accepts
        floats and dual numbers.

    Raises:
        ValueError: If ``pixels`` is not positive.

    References:
        [EQ-MEAS-LAB-112], [EQ-MEAS-LAB-113].

    """
    if pixels < 1:
        raise ValueError("pixels must be positive")

    def model(z: Sequence[Any]) -> Any:
        """Return the mean split-window quantity of stacked radiances.

        References:
            [EQ-MEAS-LAB-113].

        """
        total = 0.0
        for k in range(pixels):
            t1 = brightness_temperature(z[k], NU[0])
            t2 = brightness_temperature(z[pixels + k], NU[1])
            total = total + split_window(t1, t2)
        return total / pixels

    return model


def flag_pixels(
    x: Sequence[float], rows: int = ROWS, cols: int = COLS
) -> tuple[list[bool], list[bool]]:
    """Flag saturated and masked pixels of an observed grid.

    Args:
        x: Observed stacked radiances.
        rows: Number of rows.
        cols: Number of columns.

    Returns:
        ``(saturated, masked)``: a pixel is saturated when either channel is
        above its detector limit, masked when its (row, column) is in
        ``MASKED``.

    Raises:
        ValueError: If ``x`` does not match the grid.

    References:
        [EQ-MEAS-LAB-114].

    """
    n = rows * cols
    if len(x) != 2 * n:
        raise ValueError("x must hold two channels of the grid")
    saturated = [x[p] > SATURATION[0] or x[n + p] > SATURATION[1] for p in range(n)]
    masked = [(p // cols, p % cols) in MASKED for p in range(n)]
    return saturated, masked


@dataclass(frozen=True)
class CaseResult:
    """The area mean of one processing case, right and wrong.

    Attributes:
        name: Case label.
        pixels: Number of processed pixels.
        estimate: Area mean of the observed radiances (K).
        target: True area mean the estimate is judged against (K).
        u_gum: Vector GUM uncertainty with the full covariance.
        u_native: Vector GUM uncertainty from the native covariance and the
            operator (equal to ``u_gum`` for a linear operator).
        u_monte_carlo: Monte Carlo standard deviation of correlated draws.
        standard_error: Standard error of the Monte Carlo value.
        u_independent: Uncertainty with the processed pixels treated as
            independent (variances only).
        coverage: Coverage of the 95 % interval with the full covariance.
        coverage_independent: Coverage of the independent-pixel interval.

    References:
        [EQ-MEAS-LAB-113], [EQ-MEAS-LAB-115].

    """

    name: str
    pixels: int
    estimate: float
    target: float
    u_gum: float
    u_native: float
    u_monte_carlo: float
    standard_error: float
    u_independent: float
    coverage: float
    coverage_independent: float

    @property
    def ratio(self) -> float:
        """Return the independent-pixel uncertainty over the correct one.

        Returns:
            ``u_independent / u_gum``; below one means the independent answer
            is too small.

        References:
            [EQ-MEAS-LAB-113]. A ratio of two computed uncertainties.

        """
        return self.u_independent / self.u_gum

    @property
    def effective_pixels(self) -> float:
        """Return the effective number of independent pixels.

        Returns:
            ``n (u_independent / u_gum)^2``: the number of independent pixels
            of the same variance that would give the correct uncertainty.

        References:
            [EQ-MEAS-LAB-113].

        """
        return self.pixels * self.ratio**2


def analyse_case(
    op: Operator,
    x_obs: Sequence[float],
    x_true: Sequence[float],
    cov: Sequence[Sequence[float]],
    points: Sequence[Vector],
    errors: Sequence[Vector],
    target: float | None = None,
) -> CaseResult:
    """Propagate one processing case by the vector GUM and a Monte Carlo.

    Args:
        op: Processing operator.
        x_obs: Observed native stacked radiances.
        x_true: Error-free native stacked radiances.
        cov: Native error covariance.
        points: Native Monte Carlo input vectors centred on ``x_obs``.
        errors: Native error realizations for the coverage study.
        target: True value to judge against; the area mean of the processed
            true radiances when ``None``.

    Returns:
        The case result.

    References:
        [EQ-MEAS-GUM-003], [EQ-MEAS-GUM-007], [EQ-MEAS-LAB-113],
        [EQ-MEAS-LAB-115], [REF-JCGM-100-2008], [REF-JCGM-101-2008].

    """
    n = len(op.pixels)
    model = area_mean_model(n)
    z_obs = apply_operator(op, x_obs)
    cov_z = operator_covariance(op, cov)
    right = propagate_gum(model, z_obs, cov_z)
    diagonal = [
        [cov_z[i][j] if i == j else 0.0 for j in range(2 * n)] for i in range(2 * n)
    ]
    wrong = propagate_gum(model, z_obs, diagonal)
    native = propagate_gum(lambda x: model(apply_operator(op, x)), x_obs, cov)

    def processed(x: Sequence[float]) -> float:
        """Return the area mean of the processed native radiances.

        References:
            [EQ-MEAS-LAB-113].

        """
        return float(model(apply_operator(op, x)))

    sample = propagate_samples(processed, points)
    summary = sample.outputs[0]
    assert summary.standard_uncertainty is not None
    truth = processed(x_true) if target is None else target
    quantile = NormalDist().inv_cdf(0.5 + LEVEL / 2.0)
    hits = hits_independent = 0
    for e in errors:
        error = processed([a + b for a, b in zip(x_true, e, strict=True)]) - truth
        hits += abs(error) <= quantile * right.standard_uncertainties[0]
        hits_independent += abs(error) <= quantile * wrong.standard_uncertainties[0]
    return CaseResult(
        op.name,
        n,
        right.estimate[0],
        truth,
        right.standard_uncertainties[0],
        native.standard_uncertainties[0],
        summary.standard_uncertainty,
        summary.standard_uncertainty / math.sqrt(2.0 * (len(points) - 1)),
        wrong.standard_uncertainties[0],
        hits / len(errors),
        hits_independent / len(errors),
    )


@dataclass(frozen=True)
class Budget:
    """Variance of the complete-grid area mean by error source.

    Attributes:
        u_calibration: Uncertainty from the common calibration error alone.
        u_structured: Uncertainty from the structured error alone.
        u_noise: Uncertainty from the detector noise alone.
        u_total: Uncertainty from all three.
        u_no_channel_correlation: Total with the channel correlations of the
            calibration and structured errors set to zero.

    References:
        [EQ-MEAS-LAB-113].

    """

    u_calibration: float
    u_structured: float
    u_noise: float
    u_total: float
    u_no_channel_correlation: float


def area_mean_budget(x_obs: Sequence[float]) -> Budget:
    """Split the complete-grid area-mean variance by error source.

    Args:
        x_obs: Observed native stacked radiances of the full grid.

    Returns:
        The budget; the three source variances add to the total variance.

    References:
        [EQ-MEAS-LAB-113], [EQ-MEAS-GUM-003].

    """
    model = area_mean_model(ROWS * COLS)

    def u_of(**kwargs: Any) -> float:
        """Return the area-mean uncertainty for a covariance option set.

        References:
            [EQ-MEAS-LAB-113].

        """
        cov = grid_covariance(ROWS, COLS, **kwargs)
        return propagate_gum(model, x_obs, cov).standard_uncertainties[0]

    return Budget(
        u_of(parts=("calibration",)),
        u_of(parts=("structured",)),
        u_of(parts=("noise",)),
        u_of(),
        u_of(rho_cal=0.0, rho_structured=0.0),
    )


def selection_shift(
    x_true: Sequence[float], valid: Sequence[bool]
) -> tuple[float, float]:
    """Return the true area mean over all pixels and over the valid ones.

    Args:
        x_true: Error-free native stacked radiances.
        valid: Valid flags, row by row.

    Returns:
        ``(all, valid)`` area means of the true split-window quantity.

    References:
        [EQ-MEAS-LAB-114].

    """
    n = ROWS * COLS
    everything = selection_operator(ROWS, COLS, [True] * n)
    kept = selection_operator(ROWS, COLS, valid)
    out = []
    for op in (everything, kept):
        model = area_mean_model(len(op.pixels))
        out.append(float(model(apply_operator(op, x_true))))
    return out[0], out[1]


# ----------------------------------------------------------------- run


@dataclass(frozen=True)
class LabResults:
    """Everything the report and the figure use.

    References:
        [EQ-MEAS-LAB-113].

    """

    baseline: BaselineCheck
    interpolation: InterpolationCheck
    saturated: tuple[bool, ...]
    masked: tuple[bool, ...]
    budget: Budget
    cases: tuple[CaseResult, ...]
    truth_all: float
    truth_valid: float
    draws: int
    coverage_runs: int


def run_analysis(
    draws: int = MC_DRAWS, coverage_runs: int = COVERAGE_RUNS
) -> LabResults:
    """Run every step of the laboratory.

    Args:
        draws: Monte Carlo draws of the area mean.
        coverage_runs: Error realizations of the coverage study.

    Returns:
        The results.

    References:
        [EQ-MEAS-LAB-004], [EQ-MEAS-LAB-111], [EQ-MEAS-LAB-113],
        [EQ-MEAS-LAB-114], [EQ-MEAS-LAB-115].

    """
    stream = RandomStream(SEED)
    baseline = baseline_check(stream.child("baseline").generator())
    interp = interpolation_check(stream.child("interpolation").generator())
    n = ROWS * COLS
    x_true = true_radiances()
    cov = grid_covariance(ROWS, COLS)
    factor = cholesky(cov)
    realization = draw_errors(factor, stream.child("scene").generator(), 1)[0]
    x_obs = [a + b for a, b in zip(x_true, realization, strict=True)]
    saturated, masked = flag_pixels(x_obs)
    valid = [not (s or m) for s, m in zip(saturated, masked, strict=True)]
    deltas = draw_errors(factor, stream.child("monte-carlo").generator(), draws)
    points = [tuple(a + b for a, b in zip(x_obs, d, strict=True)) for d in deltas]
    errors = draw_errors(factor, stream.child("coverage").generator(), coverage_runs)
    everything = [True] * n
    middle = tuple(c + 0.5 for c in range(COLS - 1))
    complete = selection_operator(ROWS, COLS, everything)
    complete = Operator(CASE_LABELS[0], complete.pixels, n)
    kept = selection_operator(ROWS, COLS, valid)
    filled = interpolation_operator(
        ROWS, COLS, valid, tuple(float(c) for c in range(COLS)), name=CASE_LABELS[2]
    )
    resampled = interpolation_operator(ROWS, COLS, valid, middle, name=CASE_LABELS[3])
    truth_all, truth_valid = selection_shift(x_true, valid)
    cases = (
        analyse_case(complete, x_obs, x_true, cov, points, errors),
        analyse_case(kept, x_obs, x_true, cov, points, errors, truth_all),
        analyse_case(filled, x_obs, x_true, cov, points, errors, truth_all),
        analyse_case(resampled, x_obs, x_true, cov, points, errors),
    )
    return LabResults(
        baseline,
        interp,
        tuple(saturated),
        tuple(masked),
        area_mean_budget(x_obs),
        cases,
        truth_all,
        truth_valid,
        draws,
        coverage_runs,
    )


# --------------------------------------------------------------- report


def print_report(results: LabResults) -> None:
    """Print the numbers of the seven steps.

    Args:
        results: Output of :func:`run_analysis`.

    References:
        [EQ-MEAS-LAB-113]. Formatting only.

    """
    b = results.baseline
    print("\n1. Baselines (fixtures FX-16-LAB25-BASELINES, FX-09-INTERP-COV)")
    print(
        f"   mean of {BASELINE_PIXELS} pixels: u = {b.u_closed_form:.4f} "
        f"(vector GUM {b.u_gum:.4f}, Monte Carlo {b.u_monte_carlo:.4f} "
        f"+/- {b.u_standard_error:.4f}); independent pixels "
        f"{b.u_independent:.5f}"
    )
    i = results.interpolation
    print(
        f"   interpolated value: variance {i.variance:.6f} of which shared "
        f"{i.shared_part:.2f} (Monte Carlo {i.variance_monte_carlo:.4f} +/- "
        f"{i.standard_error:.4f}); without correlation and shared term "
        f"{i.variance_independent:.6f}"
    )
    print("\n2. Error model")
    print(
        f"   grid {ROWS} x {COLS}, channels {NU[0]:.0f} and {NU[1]:.0f} cm^-1; "
        f"calibration {U_CAL}, structured {U_STR} (length {LENGTH:.0f}), "
        f"noise {U_NOISE}; channel correlation {RHO_CAL} and {RHO_STR}; "
        f"one-row covariance differs from the baseline by "
        f"{b.covariance_difference:.1e}"
    )
    c = results.cases[0]
    print("\n3. Area mean of the split-window quantity (complete grid)")
    print(
        f"   estimate {c.estimate:.3f} K, truth {c.target:.3f} K; "
        f"u vector GUM {c.u_gum:.4f} K, Monte Carlo {c.u_monte_carlo:.4f} "
        f"+/- {c.standard_error:.4f} K ({results.draws} draws)"
    )
    g = results.budget
    print("\n4. Budget of the complete-grid area mean")
    print(
        f"   calibration {g.u_calibration:.4f} K, structured "
        f"{g.u_structured:.4f} K, noise {g.u_noise:.4f} K, total "
        f"{g.u_total:.4f} K; channel correlations set to zero: "
        f"{g.u_no_channel_correlation:.4f} K; effective pixels "
        f"{c.effective_pixels:.1f} of {c.pixels}"
    )
    print("\n5. Wrong and right (independent pixels against the covariance)")
    print(
        f"   {'case':<22}{'n':>3}{'estimate':>10}{'u right':>9}{'u indep':>9}"
        f"{'ratio':>7}{'n_eff':>7}{'cover':>7}{'cover*':>8}"
    )
    for k in results.cases:
        print(
            f"   {k.name:<22}{k.pixels:>3}{k.estimate:>10.3f}{k.u_gum:>9.4f}"
            f"{k.u_independent:>9.4f}{k.ratio:>7.2f}{k.effective_pixels:>7.1f}"
            f"{k.coverage:>7.3f}{k.coverage_independent:>8.3f}"
        )
    print(
        f"   (cover = 95 % interval with the covariance, cover* = independent "
        f"pixels; {results.coverage_runs} realizations, binomial standard "
        f"error {math.sqrt(0.95 * 0.05 / results.coverage_runs):.3f})"
    )
    sat = [p for p, s in enumerate(results.saturated) if s]
    mask = [p for p, m in enumerate(results.masked) if m]
    valid = ROWS * COLS - len({*sat, *mask})
    v = results.cases[1]
    shift = results.truth_valid - results.truth_all
    print("\n6. Missing pixels and saturation")
    print(
        f"   saturated pixels {[(p // COLS, p % COLS) for p in sat]}, masked "
        f"{[(p // COLS, p % COLS) for p in mask]}; {valid} valid; the true mean "
        f"over the valid pixels is {shift:+.3f} K from the true full-area mean "
        f"({shift / v.u_gum:+.2f} standard uncertainties)"
    )
    f, r = results.cases[2], results.cases[3]
    print("\n7. Filling and resampling")
    print(
        f"   filled grid: u {f.u_gum:.4f} K against {f.u_independent:.4f} K if "
        f"the filled pixels were independent; resampled to {r.pixels} "
        f"half-pixel centres: u {r.u_gum:.4f} K against {r.u_independent:.4f} K"
    )


# ------------------------------------------------------------- figure


def figure_uncertainty(results: LabResults) -> Any:
    """Draw the area-mean error with the right and the independent intervals.

    Args:
        results: Output of :func:`run_analysis`.

    Returns:
        The Matplotlib figure.

    References:
        [REF-MATPLOTLIB], [EQ-MEAS-LAB-113].

    """
    plt = theme.pyplot()
    palette = theme.active_palette()
    figure, ax = plt.subplots(figsize=(7.2, 4.0))
    theme.style_axes(ax)
    quantile = NormalDist().inv_cdf(0.5 + LEVEL / 2.0)
    labels: list[str] = []
    positions: list[float] = []
    for index, case in enumerate(results.cases):
        y = len(results.cases) - index
        error = case.estimate - case.target
        ax.errorbar(
            error,
            y + 0.13,
            xerr=quantile * case.u_gum,
            fmt="o",
            color=palette.accent,
            capsize=3,
            markersize=5,
        )
        ax.errorbar(
            error,
            y - 0.13,
            xerr=quantile * case.u_independent,
            fmt="s",
            color=palette.muted,
            capsize=3,
            markersize=4,
        )
        labels.append(SHORT_LABELS[index])
        positions.append(float(y))
    ax.axvline(
        0.0, color=palette.muted, linewidth=theme.REFERENCE_WIDTH, linestyle="--"
    )
    top = results.cases[0]
    centre = top.estimate - top.target
    ax.annotate(
        "covariance kept",
        (centre + quantile * top.u_gum, len(results.cases) + 0.13),
        xytext=(6, 0),
        textcoords="offset points",
        color=palette.accent,
        fontsize=theme.ANNOTATION_SIZE,
        va="center",
    )
    ax.annotate(
        "pixels independent",
        (centre + quantile * top.u_independent, len(results.cases) - 0.13),
        xytext=(6, 0),
        textcoords="offset points",
        color=palette.muted,
        fontsize=theme.ANNOTATION_SIZE,
        va="center",
    )
    spans = [
        (c.estimate - c.target - quantile * c.u_gum, c.estimate - c.target)
        for c in results.cases
    ]
    reach = [c.estimate - c.target + quantile * c.u_gum for c in results.cases]
    ax.set_xlim(min(low for low, _ in spans) - 0.1, max(reach) + 0.7)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=theme.ANNOTATION_SIZE)
    ax.set_ylim(0.4, len(results.cases) + 0.7)
    theme.axis_labels(ax, "Area mean minus truth (K)", None)
    figure.subplots_adjust(left=0.2, right=0.97, bottom=0.17, top=0.78)
    ratio = top.u_independent / top.u_gum
    theme.title_block(
        ax,
        f"Independent pixels understate the uncertainty {1.0 / ratio:.1f} times",
        f"95 % intervals of the area mean, {top.effective_pixels:.0f} effective "
        f"pixels of {top.pixels}; synthetic",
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
        figure = figure_uncertainty(results)
        path = save_figure(figure, output / "remote_sensing_area_mean.png")
        plt.close(figure)
    return [path]


def main() -> None:
    """Run the laboratory, print its report, and save its figure.

    References:
        [REF-MITTAZ-2019], [REF-MATPLOTLIB].

    """
    started = time.perf_counter()
    print("Propagating a synthetic two-channel radiance grid to an area mean...")
    results = run_analysis()
    print_report(results)
    output = Path(__file__).parent / "generated"
    written = write_figures(results, output)
    folder = output.relative_to(Path(__file__).parent.parent)
    top = results.cases[0]
    print(
        f"\nResult: the area mean has u = {top.u_gum:.3f} K with the covariance and "
        f"{top.u_independent:.3f} K if the pixels are taken as independent "
        f"({top.effective_pixels:.0f} effective pixels of {top.pixels})."
    )
    print(
        f"Wrote {len(written)} figure in {time.perf_counter() - started:.0f} s. "
        f"Next: open {folder / written[0].name}"
    )


if __name__ == "__main__":
    main()
