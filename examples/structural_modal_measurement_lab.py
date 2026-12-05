"""Structural vibration measurement: from accelerometer records to updated stiffness.

A synthetic two-mass chain (wall, spring 1, mass 1, spring 2, mass 2) is
excited by periodic random force at mass 2 and read by two accelerometers
whose own mass is part of the structure. The laboratory follows the readings
from the spectra to the stiffness of the two springs and asks at each step
whether the numbers can be trusted.

The laboratory has eight steps.

1. Baseline (fixture FX-16-LAB-BASELINES): the closed-form natural
   frequencies of the unit chain, 0.6180 and 1.6180 rad/s, the library
   eigen-solver against them, and the first-order frequency uncertainty for
   1 % independent stiffness uncertainty against a seeded Monte Carlo.
2. Design: which excitation point drives both modes best, and which sensor
   and mode sets identify both stiffnesses (a single mode leaves a ridge,
   one sensor leaves the mode shapes unmeasured).
3. Acquisition and spectra: five mountings of the sensors, three sub-records
   each; the force-to-acceleration frequency response by Welch and
   cross-spectra, with the normalization of fixture FX-10-PSD-WHITE and the
   random error of the estimate.
4. Modal identification: a two-mode fit of the frequency response gives the
   frequencies, damping ratios and mass-normalized shapes with their
   covariance and a chi-square check of the declared sensor noise.
5. Variance components: the one-way analysis across mountings separates the
   estimation error of one record from the run effect that repeats cannot
   average out.
6. Model updating: the stiffness scalings of the two springs, from the
   frequencies alone and from frequencies plus shapes, with their posterior
   uncertainty; the effect of a force-transducer gain error on the shape
   scale; the coverage over seeds.
7. Held-out condition: a known added mass changes the structure; the updated
   model predicts the new frequencies, which are measured in new records.
8. Negative cases: a model that ignores the accelerometer mass fits the
   frequencies and is biased; and with a mirror-symmetric structure,
   frequencies alone cannot tell the two solutions apart while one measured
   shape can.

Definitions:
    chain: masses ``m_1``, ``m_2`` (with the accelerometer mass added) and
        springs ``theta_1 k_1`` (wall to mass 1), ``theta_2 k_2`` (mass 1 to
        mass 2); ``theta`` is the stiffness scaling that is updated and the
        nominal design has ``theta = (1, 1)``.
    modes: ``K phi = lambda M phi`` with ``phi^T M phi = 1``; the sign of a
        shape is a convention and here the largest component is positive.
    accelerance: the acceleration at mass ``i`` per unit force at mass ``d``,
        ``A_id(w)``, summed over modes [EQ-MEAS-LAB-106]; the force-to-
        acceleration estimate is ``H1 = S_fa / S_ff``.
    mounting: one attachment of the sensors; it multiplies both stiffnesses
        by ``1 + e`` with ``e`` random, the run effect.
    sub-record: four segments of 1024 samples at 40 Hz with periodic random
        force, so that every segment holds whole periods and has no leakage.

Assumptions:
    - Every record is synthetic; no claim is made about a real structure.
    - Modal damping, accelerometers flat over the band (their dynamics are
      far above 20 Hz), white accelerometer noise of declared density, and a
      force record without noise; the frequency response is the exact modal
      sum, so the fit has no model error by construction. The held-out
      condition and the negative cases are where a model error can appear.
    - Identified frequencies are treated as independent across modes in the
      updating (the library likelihood); the run effect makes them mildly
      correlated, and the coverage over seeds checks the consequence.
    - The accelerometer mass is a known value in the correct model.
    - The excitation is an abstract candidate (force at one mass); nothing
      here is an instruction for a shaker or a rig.

Equations:
    EQ-MEAS-LAB-106: modal sum of the accelerance and its value at resonance.
    EQ-MEAS-LAB-107: random error of the H1 frequency-response estimate.
    EQ-MEAS-LAB-108: first-order eigenvalue shift of a point mass and the
        stiffness bias of a model that ignores it.
    EQ-MEAS-LAB-109: a force-gain error scales the mass-normalized shapes.
    EQ-MEAS-LAB-110: mirror symmetry of a symmetric chain.
    EQ-MEAS-LAB-002: fixed-free two-mass chain and frequency uncertainty.
    EQ-MEAS-SIG-003: one-sided power spectral density by Welch averaging.
    EQ-MEAS-SIG-010: cross spectrum and coherence.
    EQ-MEAS-MSA-003: one-way variance components.
    EQ-INV-MODAL-001: generalized eigenproblem of the parameterized chain.
    EQ-INV-MODAL-002: eigenvalue sensitivities.
    EQ-INV-MODAL-004: frequency likelihood.
    EQ-INV-MODAL-005: shape likelihood with profiled scale.
    EQ-INV-MODAL-007: MAP and Laplace evidence.

Diagnostics:
    - the closed-form frequencies against the library eigen-solver, and the
      first-order frequency uncertainty against Monte Carlo in standard
      errors;
    - the Welch density of noise against ``2 sigma^2 / fs`` and the
      chi-square per degree of freedom of every modal fit;
    - the identified frequencies, shapes and shape scale against the
      synthetic truth in standard errors;
    - the between-mounting and within-record standard deviations and the
      F-test of the one-way analysis;
    - the posterior against the truth, the coverage of the stiffness over
      seeds, and the held-out frequencies in predictive standard errors;
    - the bias of the model without accelerometer mass in standard errors,
      and the log evidence of the mirror solutions.

Cost and error:
    The laboratory draws 5 mountings of 3 sub-records of 4 segments plus 3
    held-out runs of 8 segments (84 segments of 1024 samples, periodic random
    force, about 86000 samples per channel) and fits 18 frequency responses;
    the baseline Monte Carlo draws 20000 stiffness pairs (relative standard
    error 0.5 % of a standard deviation) and the coverage study runs 60
    updating problems (binomial standard error 0.03 at 95 %). Everything runs
    in about fifteen seconds on a laptop.

References:
    [REF-JCGM-100-2008], [REF-WELCH-1967], [REF-BECK-KATAFYGIOTIS-1998],
    [REF-MATPLOTLIB].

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
from uncertis.inverse import (
    ModalData,
    ModalStructure,
    ModalUpdatingProblem,
    modal_laplace,
    simulate_modal_data,
)
from uncertis.inverse.identification.modal import ModalLaplace
from uncertis.measurement import (
    TwoDofChain,
    cross_spectrum,
    one_way_components,
    welch_psd,
)
from uncertis.measurement.signal.signal import dft, idft
from uncertis.numerics.linalg import inverse_spd, symmetric_eigen
from uncertis.numerics.optimize import least_squares
from uncertis.visualization import save_figure, theme

SEED = 2085

FS = 40.0  # Hz
SEGMENT = 1024  # samples per segment, one period of the excitation
BIN = FS / SEGMENT  # Hz
STRUCTURE_MASS = 1.0  # kg, each mass without sensors
SENSOR_MASS = 0.04  # kg, one accelerometer at each mass
SPRING = 4000.0  # N/m nominal stiffness of each spring
THETA_TRUE = (0.93, 1.07)  # synthetic truth of the stiffness scalings
ZETA = (0.012, 0.010)  # modal damping ratios
SIGMA_ACCEL = 0.5  # m/s^2, white noise of one accelerometer reading
FORCE_GAIN_ERROR = 0.015  # the force transducer reads 1.5 % high
FORCE_GAIN_U = 0.01  # declared standard uncertainty of that gain
MOUNT_SD = 0.004  # relative run effect of a mounting on both stiffnesses
MOUNTINGS = 5
SUBRECORDS = 3
SEGMENTS_PER_SUBRECORD = 4
ADDED_MASS = 0.5  # kg, known mass added at mass 2 in the held-out condition
HELD_RUNS = 3
HELD_SEGMENTS = 8
PRIOR_MEDIAN = 1.0
PRIOR_LOG_SD = 0.2
BASE_DRAWS = 20_000
COVERAGE_RUNS = 60
LEVEL = 0.95

SHORT_LABELS = ("frequencies", "+ shapes", "no sensor mass")
MIRROR_THETA = (0.85, 1.20)  # synthetic truth of the mirror-symmetric chain


# ----------------------------------------------------------- baselines


@dataclass(frozen=True)
class BaselineCheck:
    """Closed-form and library modes of the unit chain, and the uncertainty.

    Attributes:
        omega: Closed-form natural frequencies (rad/s).
        omega_library: Frequencies of the library generalized eigen-solver.
        max_relative_difference: Largest relative difference between them.
        u_first_order: First-order ``u(omega)`` for 1 % stiffness uncertainty.
        u_monte_carlo: Monte Carlo ``u(omega)``.
        u_standard_error: Standard error of each Monte Carlo value.

    References:
        [EQ-MEAS-LAB-002].

    """

    omega: tuple[float, float]
    omega_library: tuple[float, float]
    max_relative_difference: float
    u_first_order: tuple[float, float]
    u_monte_carlo: tuple[float, float]
    u_standard_error: tuple[float, float]


def closed_form_omega(
    m1: float = 1.0, m2: float = 1.0, k1: float = 1.0, k2: float = 1.0
) -> tuple[float, float]:
    """Return the natural frequencies of the fixed-free chain in closed form.

    Args:
        m1: First mass.
        m2: Second mass.
        k1: Wall spring.
        k2: Spring between the masses.

    Returns:
        The two frequencies in ascending order, from the roots of the
        characteristic polynomial ``m1 m2 x^2 - ((k1 + k2) m2 + k2 m1) x +
        k1 k2``.

    References:
        [EQ-MEAS-LAB-002].

    """
    b = (k1 + k2) * m2 + k2 * m1
    root = math.sqrt(b * b - 4.0 * m1 * m2 * k1 * k2)
    low = (b - root) / (2.0 * m1 * m2)
    high = (b + root) / (2.0 * m1 * m2)
    return math.sqrt(low), math.sqrt(high)


def baseline_check(rng: random.Random) -> BaselineCheck:
    """Compare the closed form, the library eigen-solver and a Monte Carlo.

    Args:
        rng: Generator of the stiffness draws.

    Returns:
        The baseline check of fixture FX-16-LAB-BASELINES.

    References:
        [EQ-MEAS-LAB-002], [EQ-INV-MODAL-001], [REF-JCGM-100-2008].

    """
    chain = TwoDofChain()
    structure = ModalStructure.spring_mass_chain((1.0, 1.0), (1.0, 1.0))
    library = tuple(math.sqrt(v) for v in structure.modes((1.0, 1.0)).eigenvalues)
    closed = closed_form_omega()
    difference = max(abs(a - b) / b for a, b in zip(library, closed, strict=True))
    first = chain.omega_uncertainty(0.01, 0.01)
    draws: list[list[float]] = [[], []]
    for _ in range(BASE_DRAWS):
        w = closed_form_omega(
            k1=1.0 + 0.01 * rng.gauss(0, 1), k2=1.0 + 0.01 * rng.gauss(0, 1)
        )
        draws[0].append(w[0])
        draws[1].append(w[1])
    sds = tuple(_sd(d) for d in draws)
    se = tuple(s / math.sqrt(2.0 * (BASE_DRAWS - 1)) for s in sds)
    return BaselineCheck(
        (closed[0], closed[1]),
        (library[0], library[1]),
        difference,
        (first[0], first[1]),
        (sds[0], sds[1]),
        (se[0], se[1]),
    )


def _sd(values: Sequence[float]) -> float:
    """Return the sample standard deviation.

    References:
        [REF-JCGM-100-2008]. The experimental standard deviation of the GUM.

    """
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


# -------------------------------------------------------- structures


def chain(
    *, sensors: bool, added: float = 0.0, springs: Sequence[float] | None = None
) -> ModalStructure:
    """Return the chain with or without the accelerometer mass.

    Args:
        sensors: Whether the accelerometer mass is part of the model.
        added: Known mass added at mass 2 (the held-out condition).
        springs: Nominal spring stiffnesses (default two of ``SPRING``).

    Returns:
        The structure with the two stiffness scalings as parameters.

    References:
        [EQ-INV-MODAL-001].

    """
    base = STRUCTURE_MASS + (SENSOR_MASS if sensors else 0.0)
    stiffness = tuple(springs) if springs is not None else (SPRING, SPRING)
    return ModalStructure.spring_mass_chain((base, base + added), stiffness)


def accelerance(
    shapes: Sequence[Sequence[float]],
    omega: Sequence[float],
    zeta: Sequence[float],
    receiver: int,
    driver: int,
    w: float,
) -> complex:
    """Return the accelerance at one angular frequency.

    ``A_id(w) = sum_j phi_ij phi_dj (-w^2) / (omega_j^2 - w^2 + 2 i zeta_j
    omega_j w)``; at ``w = omega_j`` an isolated mode contributes
    ``i phi_ij phi_dj / (2 zeta_j)``.

    Args:
        shapes: Mass-normalized shape of each mode.
        omega: Natural frequencies (rad/s).
        zeta: Damping ratios.
        receiver: Index of the mass where acceleration is read.
        driver: Index of the mass where force is applied.
        w: Angular frequency (rad/s).

    Returns:
        The complex accelerance.

    References:
        [EQ-MEAS-LAB-106].

    """
    total = 0j
    for phi, om, z in zip(shapes, omega, zeta, strict=True):
        total += (
            phi[receiver] * phi[driver] * (-w * w) / (om * om - w * w + 2j * z * om * w)
        )
    return total


def peak_accelerance(shape_at_driver: float, zeta: float) -> float:
    """Return the driving-point accelerance at resonance, ``phi_d^2 / (2 zeta)``.

    Args:
        shape_at_driver: Mass-normalized shape component at the driver.
        zeta: Damping ratio.

    Returns:
        The magnitude in 1/kg.

    References:
        [EQ-MEAS-LAB-106].

    """
    return shape_at_driver * shape_at_driver / (2.0 * zeta)


# ------------------------------------------------------------- design


@dataclass(frozen=True)
class DesignRow:
    """One sensor and mode candidate of the design table.

    Attributes:
        label: Name of the candidate.
        sd_theta: Posterior standard deviation of each stiffness scaling.
        worst_ratio: Largest posterior standard deviation of a direction in
            ``log theta`` over the prior standard deviation (near 1 means the
            data leave a direction unidentified).

    References:
        [EQ-INV-MODAL-007].

    """

    label: str
    sd_theta: tuple[float, float]
    worst_ratio: float


@dataclass(frozen=True)
class Design:
    """Excitation and sensor selection.

    Attributes:
        peaks: Driving-point peak accelerance per excitation mass and mode.
        excitation: Index of the chosen excitation mass.
        rows: The sensor and mode candidates.

    References:
        [EQ-MEAS-LAB-106], [EQ-INV-MODAL-007].

    """

    peaks: tuple[tuple[float, float], tuple[float, float]]
    excitation: int
    rows: tuple[DesignRow, ...]


def _laplace_summary(fit: ModalLaplace) -> tuple[tuple[float, float], float]:
    """Return the posterior standard deviations of theta and the worst ratio.

    References:
        [EQ-INV-MODAL-007].

    """
    cov = fit.covariance_u
    if cov is None:
        raise ValueError("no Laplace covariance")
    sd = (
        fit.theta_map[0] * math.sqrt(cov[0][0]),
        fit.theta_map[1] * math.sqrt(cov[1][1]),
    )
    top = max(symmetric_eigen(cov)[0])
    return sd, math.sqrt(top) / PRIOR_LOG_SD


def design_study(frequency_sd: float = 0.002, shape_sd: float = 0.01) -> Design:
    """Choose the excitation mass and compare sensor and mode sets.

    The excitation is chosen by the larger of the two driving-point peak
    accelerances (the weaker mode decides the signal-to-noise ratio). The sets
    are compared by the Laplace posterior of the stiffness scalings for
    planning values of the frequency and shape errors.

    Args:
        frequency_sd: Planning relative error of an identified frequency.
        shape_sd: Planning error of a unit-norm shape component.

    Returns:
        The design table.

    References:
        [EQ-MEAS-LAB-106], [EQ-INV-MODAL-007].

    """
    structure = chain(sensors=True)
    solution = structure.modes(THETA_TRUE)
    peaks = tuple(
        tuple(peak_accelerance(solution.shape(j)[d], ZETA[j]) for j in range(2))
        for d in range(2)
    )
    best = max(range(2), key=lambda d: min(peaks[d]))
    cases = (
        ("mode 1 frequency only", (0,), ()),
        ("both frequencies", (0, 1), ()),
        ("both frequencies and shapes", (0, 1), (0, 1)),
    )
    rows = []
    for label, modes, dofs in cases:
        data = simulate_modal_data(
            structure,
            THETA_TRUE,
            modes,
            frequency_std=frequency_sd,
            dofs=dofs,
            shape_std=shape_sd if dofs else 0.0,
            seed=SEED,
        )
        problem = ModalUpdatingProblem(
            structure, data, prior_median=PRIOR_MEDIAN, prior_log_std=PRIOR_LOG_SD
        )
        sd, ratio = _laplace_summary(modal_laplace(problem))
        rows.append(DesignRow(label, sd, ratio))
    return Design(
        ((peaks[0][0], peaks[0][1]), (peaks[1][0], peaks[1][1])), best, tuple(rows)
    )


# ------------------------------------------------- acquisition, spectra


def noise_density(sigma: float, fs: float = FS) -> float:
    """Return the one-sided density of white noise, ``2 sigma^2 / fs``.

    Args:
        sigma: Standard deviation of the samples.
        fs: Sampling frequency (Hz).

    Returns:
        The density in units squared per hertz (fixture FX-10-PSD-WHITE).

    References:
        [EQ-MEAS-SIG-003].

    """
    return 2.0 * sigma * sigma / fs


@dataclass(frozen=True)
class PsdCheck:
    """Welch density of a white record against ``2 sigma^2 / fs``.

    Attributes:
        expected: ``2 sigma^2 / fs``.
        estimated: Mean density over the interior bins.
        standard_error: Standard error of that mean.
        power: Integral of the density.
        variance: ``sigma^2``.

    References:
        [EQ-MEAS-SIG-003].

    """

    expected: float
    estimated: float
    standard_error: float
    power: float
    variance: float


def psd_check(rng: random.Random, segments: int = 64) -> PsdCheck:
    """Check the Welch normalization on a record of accelerometer noise.

    Args:
        rng: Generator of the noise.
        segments: Number of 1024-sample segments.

    Returns:
        The comparison with the density of fixture FX-10-PSD-WHITE.

    References:
        [EQ-MEAS-SIG-003].

    """
    record = [rng.gauss(0.0, SIGMA_ACCEL) for _ in range(segments * SEGMENT)]
    density = welch_psd(record, FS, segment_length=SEGMENT)
    interior = density.density[1 : SEGMENT // 2]
    mean = math.fsum(interior) / len(interior)
    se = mean * math.sqrt(2.0 / density.dof / len(interior))
    return PsdCheck(
        noise_density(SIGMA_ACCEL),
        mean,
        se,
        density.power,
        SIGMA_ACCEL * SIGMA_ACCEL,
    )


def frf_component_sd(s_nn: float, s_ff: float, segments: int) -> float:
    """Return the standard deviation of the real or imaginary part of ``H1``.

    Given the realized force spectrum, ``E|H1 - H|^2 = S_nn / (K S_ff)`` for
    output noise of density ``S_nn`` and ``K`` averaged segments, with
    ``S_ff`` the measured force density; the real and imaginary parts each
    carry half.

    Args:
        s_nn: One-sided density of the output noise.
        s_ff: One-sided density of the force at the bin.
        segments: Number of averaged segments ``K``.

    Returns:
        ``sqrt(S_nn / (2 K S_ff))``.

    References:
        [EQ-MEAS-LAB-107].

    """
    return math.sqrt(s_nn / (2.0 * segments * s_ff))


@dataclass(frozen=True)
class Record:
    """Force and two accelerometer channels of one sub-record.

    Attributes:
        force: Force reading (N), including the transducer gain error.
        accel: Acceleration readings at mass 1 and mass 2 (m/s^2).
        segments: Number of 1024-sample segments.

    References:
        [EQ-MEAS-LAB-106].

    """

    force: list[float]
    accel: tuple[list[float], list[float]]
    segments: int


def simulate_record(
    structure: ModalStructure,
    theta: Sequence[float],
    rng: random.Random,
    segments: int,
    *,
    gain_error: float = FORCE_GAIN_ERROR,
) -> Record:
    """Simulate periodic random excitation at mass 2 read by two accelerometers.

    Each segment holds one period of an independent white force; the response
    is the steady-state modal sum of [EQ-MEAS-LAB-106] evaluated at the bins
    of the segment, so the record has no leakage. Noise of the declared level
    is added to each accelerometer; the force reading is ``(1 + gain_error)``
    times the applied force.

    Args:
        structure: The true structure.
        theta: True stiffness scalings of this mounting.
        rng: Generator of force and noise.
        segments: Number of segments.
        gain_error: Relative gain error of the force transducer.

    Returns:
        The record.

    References:
        [EQ-MEAS-LAB-106], [EQ-MEAS-LAB-109].

    """
    solution = structure.modes(theta)
    omega = [math.sqrt(v) for v in solution.eigenvalues]
    shapes = [solution.shape(j) for j in range(2)]
    transfer = [
        [
            accelerance(shapes, omega, ZETA, i, 1, 2.0 * math.pi * k * BIN)
            for k in range(SEGMENT // 2 + 1)
        ]
        for i in range(2)
    ]
    force: list[float] = []
    accel: tuple[list[float], list[float]] = ([], [])
    for _ in range(segments):
        applied = [rng.gauss(0.0, 1.0) for _ in range(SEGMENT)]
        spectrum = dft(applied)
        for i in range(2):
            response = [0j] * SEGMENT
            for k in range(1, SEGMENT // 2):
                value = transfer[i][k] * spectrum[k]
                response[k] = value
                response[SEGMENT - k] = value.conjugate()
            samples = idft(response)
            accel[i].extend(v.real + rng.gauss(0.0, SIGMA_ACCEL) for v in samples)
        force.extend((1.0 + gain_error) * v for v in applied)
    return Record(force, accel, segments)


# --------------------------------------------------- modal identification


@dataclass(frozen=True)
class ModalFit:
    """Two-mode fit of one frequency response.

    Attributes:
        frequency_hz: Natural frequencies (Hz).
        zeta: Damping ratios.
        scale: Mass-normalized shape norms ``s_j`` (kg^-1/2).
        alpha: Shape angles; the shape is ``s (cos a, sin a)`` at masses 1, 2
            with the largest component positive.
        covariance: Covariance of ``(omega, zeta, s, alpha)`` per mode.
        chi2_per_dof: Chi-square per degree of freedom with the declared noise.
        converged: Whether the optimizer converged.

    References:
        [EQ-MEAS-LAB-106], [EQ-MEAS-LAB-107].

    """

    frequency_hz: tuple[float, float]
    zeta: tuple[float, float]
    scale: tuple[float, float]
    alpha: tuple[float, float]
    covariance: tuple[tuple[float, ...], ...]
    chi2_per_dof: float
    converged: bool

    def u_frequency_hz(self, mode: int) -> float:
        """Return the standard uncertainty of a frequency, Birge scaled.

        References:
            [EQ-MEAS-LAB-107].

        """
        scale = max(1.0, self.chi2_per_dof)
        return math.sqrt(scale * self.covariance[4 * mode][4 * mode]) / (2.0 * math.pi)

    def u_alpha(self, mode: int) -> float:
        """Return the standard uncertainty of a shape angle, Birge scaled.

        References:
            [EQ-MEAS-LAB-107].

        """
        scale = max(1.0, self.chi2_per_dof)
        return math.sqrt(scale * self.covariance[4 * mode + 3][4 * mode + 3])

    def shape(self, mode: int) -> tuple[float, float]:
        """Return the mass-normalized shape with the largest component positive.

        References:
            [EQ-MEAS-LAB-106].

        """
        s, a = self.scale[mode], self.alpha[mode]
        return s * math.cos(a), s * math.sin(a)


def _fit_shapes(p: Sequence[float]) -> tuple[list[float], list[tuple[float, float]]]:
    """Return the frequencies and shapes of a parameter vector.

    References:
        [EQ-MEAS-LAB-106]. No new equation is introduced.

    """
    omega = [p[0], p[4]]
    shapes = [
        (p[2] * math.cos(p[3]), p[2] * math.sin(p[3])),
        (p[6] * math.cos(p[7]), p[6] * math.sin(p[7])),
    ]
    return omega, shapes


def fit_modes(record: Record) -> ModalFit:
    """Fit a two-mode accelerance model to the H1 estimate of a record.

    The estimate is ``H1 = S_fa / S_ff`` from Welch averaging of the
    segments. Bins within 30 bins of each of the two peaks enter the fit, each
    with the standard deviation of [EQ-MEAS-LAB-107] for the declared noise
    density; the parameters are ``(omega, zeta, s, alpha)`` per mode.

    Args:
        record: Force and accelerometer channels.

    Returns:
        The fit with its covariance ``(J^T J)^-1``.

    References:
        [EQ-MEAS-LAB-106], [EQ-MEAS-LAB-107], [EQ-MEAS-SIG-010].

    """
    spectra = [
        cross_spectrum(record.force, a, FS, segment_length=SEGMENT)
        for a in record.accel
    ]
    h = [
        [c.cross_density[k] / c.density_x[k] for k in range(SEGMENT // 2 + 1)]
        for c in spectra
    ]
    s_ff = spectra[0].density_x
    s_nn = noise_density(SIGMA_ACCEL)
    low = int(3.0 / BIN)
    mid = int(11.5 / BIN)
    high = int(19.5 / BIN)
    peaks = [
        max(range(low, mid), key=lambda k: abs(h[1][k])),
        max(range(mid, high), key=lambda k: abs(h[1][k])),
    ]
    bins = [k for kp in peaks for k in range(kp - 30, kp + 31)]
    sd = [frf_component_sd(s_nn, s_ff[k], record.segments) for k in bins]

    def residual(p: Sequence[float]) -> tuple[float, ...]:
        """Return the whitened real and imaginary residuals of the model.

        References:
            [EQ-MEAS-LAB-106], [EQ-MEAS-LAB-107].

        """
        omega, shapes = _fit_shapes(p)
        zeta = (p[1], p[5])
        out: list[float] = []
        for k, s in zip(bins, sd, strict=True):
            w = 2.0 * math.pi * k * BIN
            for i in range(2):
                d = (accelerance(shapes, omega, zeta, i, 1, w) - h[i][k]) / s
                out.append(d.real)
                out.append(d.imag)
        return tuple(out)

    start: list[float] = []
    for kp in peaks:
        ratio = abs(h[0][kp]) / abs(h[1][kp])
        phase = (h[0][kp] / h[1][kp]).real
        cot = ratio if phase >= 0.0 else -ratio
        start += [2.0 * math.pi * kp * BIN, 0.011, 1.0, math.atan2(1.0, cot)]
    result = least_squares(residual, start, tolerance=1e-12, max_iterations=100)
    j = result.jacobian
    gram = tuple(
        tuple(math.fsum(row[a] * row[b] for row in j) for b in range(8))
        for a in range(8)
    )
    cov = inverse_spd(gram)
    x = list(result.x)
    for m in range(2):
        a = x[4 * m + 3]
        c, s = math.cos(a), math.sin(a)
        big = c if abs(c) >= abs(s) else s
        if big < 0.0:
            x[4 * m + 3] = math.atan2(-s, -c)
        x[4 * m + 2] = abs(x[4 * m + 2])
    dof = len(result.residuals) - 8
    return ModalFit(
        (x[0] / (2.0 * math.pi), x[4] / (2.0 * math.pi)),
        (abs(x[1]), abs(x[5])),
        (x[2], x[6]),
        (x[3], x[7]),
        cov,
        2.0 * result.cost / dof,
        bool(result.converged),
    )


def force_gain_scale(gain_error: float) -> float:
    """Return the factor by which a force-gain error scales the shape norm.

    The response per force reading is ``H / (1 + e)``; the residues scale as
    ``s^2``, hence ``s' = s (1 + e)^(-1/2)``; frequencies, damping and the
    shape angle are unchanged.

    Args:
        gain_error: Relative gain error ``e`` of the force transducer.

    Returns:
        ``(1 + e)^(-1/2)``.

    References:
        [EQ-MEAS-LAB-109].

    """
    return float((1.0 + gain_error) ** -0.5)


# ------------------------------------------------- variance components


@dataclass(frozen=True)
class Component:
    """One quantity across mountings and sub-records.

    Attributes:
        name: Quantity.
        mean: Grand mean.
        within_sd: Standard deviation between sub-records of one mounting.
        between_sd: Standard deviation of the mounting effect (zero when the
            moment estimate is negative).
        p_value: F-test p-value of a mounting effect.
        u_mean: Standard uncertainty of the grand mean (between-mounting form
            when the effect is significant at 5 %, pooled otherwise).

    References:
        [EQ-MEAS-MSA-003].

    """

    name: str
    mean: float
    within_sd: float
    between_sd: float
    p_value: float
    u_mean: float


def variance_component(name: str, groups: Sequence[Sequence[float]]) -> Component:
    """Return the one-way variance components of a balanced layout.

    Args:
        name: Quantity name.
        groups: Values by mounting, each with the same number of sub-records.

    Returns:
        The components.

    References:
        [EQ-MEAS-MSA-003].

    """
    anova = one_way_components(groups)
    u = anova.u_mean_between if anova.p_value < 0.05 else anova.u_mean_pooled
    return Component(
        name,
        anova.grand_mean,
        math.sqrt(anova.within_mean_square),
        math.sqrt(max(anova.between_variance, 0.0)),
        anova.p_value,
        u,
    )


# ---------------------------------------------------------- acquisition


@dataclass(frozen=True)
class Acquisition:
    """The identification experiment and its variance components.

    Attributes:
        mountings: Run effect ``e`` of each mounting.
        fits: Modal fits, ``fits[run][sub_record]``.
        components: Components of the frequencies, shape angles and scales.
        psd: Welch normalization check.
        gain_scale_expected: ``(1 + e)^(-1/2)`` for the force gain error.

    References:
        [EQ-MEAS-LAB-106], [EQ-MEAS-MSA-003].

    """

    mountings: tuple[float, ...]
    fits: tuple[tuple[ModalFit, ...], ...]
    components: dict[str, Component]
    psd: PsdCheck
    gain_scale_expected: float


def acquire(stream: RandomStream) -> Acquisition:
    """Run the mountings, the spectra, the modal fits and the components.

    Args:
        stream: Root stream; every mounting uses its own child.

    Returns:
        The acquisition.

    References:
        [EQ-MEAS-LAB-106], [EQ-MEAS-LAB-107], [EQ-MEAS-MSA-003].

    """
    structure = chain(sensors=True)
    mountings: list[float] = []
    fits: list[tuple[ModalFit, ...]] = []
    for run in range(MOUNTINGS):
        rng = stream.child("mounting", run).generator()
        effect = rng.gauss(0.0, MOUNT_SD)
        mountings.append(effect)
        theta = tuple(t * (1.0 + effect) for t in THETA_TRUE)
        subs = []
        for _ in range(SUBRECORDS):
            record = simulate_record(structure, theta, rng, SEGMENTS_PER_SUBRECORD)
            subs.append(fit_modes(record))
        fits.append(tuple(subs))
    components: dict[str, Component] = {}
    for m in range(2):
        components[f"f{m + 1}"] = variance_component(
            f"frequency {m + 1} (Hz)",
            [[f.frequency_hz[m] for f in subs] for subs in fits],
        )
        components[f"alpha{m + 1}"] = variance_component(
            f"shape angle {m + 1} (rad)", [[f.alpha[m] for f in subs] for subs in fits]
        )
        components[f"s{m + 1}"] = variance_component(
            f"shape scale {m + 1} (kg^-1/2)",
            [[f.scale[m] for f in subs] for subs in fits],
        )
    return Acquisition(
        tuple(mountings),
        tuple(fits),
        components,
        psd_check(stream.child("psd").generator()),
        force_gain_scale(FORCE_GAIN_ERROR),
    )


def identified_data(acq: Acquisition) -> tuple[ModalData, float, float]:
    """Return the modal data of the grand means and their errors.

    The relative frequency error is the larger of the two modes' standard
    uncertainties of the mean (the library takes one value), and the shape
    error the larger of the two angle uncertainties.

    Args:
        acq: The acquisition.

    Returns:
        The data with shapes at both masses, the relative frequency error and
        the shape error.

    References:
        [EQ-INV-MODAL-004], [EQ-INV-MODAL-005].

    """
    c = acq.components
    delta = max(c[f"f{m + 1}"].u_mean / c[f"f{m + 1}"].mean for m in range(2))
    sigma = max(c[f"alpha{m + 1}"].u_mean for m in range(2))
    freqs = tuple(c[f"f{m + 1}"].mean for m in range(2))
    shapes = tuple(
        (math.cos(c[f"alpha{m + 1}"].mean), math.sin(c[f"alpha{m + 1}"].mean))
        for m in range(2)
    )
    data = ModalData(freqs, (0, 1), delta, (0, 1), shapes, sigma)
    return data, delta, sigma


# ------------------------------------------------------- model updating


@dataclass(frozen=True)
class Update:
    """Posterior of the stiffness scalings under one model and data set.

    Attributes:
        label: Name of the analysis.
        theta: MAP of the scalings.
        sd: Posterior standard deviations.
        z_truth: ``(theta - truth) / sd`` for each scaling.
        converged: Whether the Laplace fit converged.
        fit: The Laplace fit.

    References:
        [EQ-INV-MODAL-007].

    """

    label: str
    theta: tuple[float, float]
    sd: tuple[float, float]
    z_truth: tuple[float, float]
    converged: bool
    fit: ModalLaplace


def update(
    label: str, structure: ModalStructure, data: ModalData, truth: Sequence[float]
) -> Update:
    """Update the stiffness scalings of ``structure`` with identified data.

    Args:
        label: Name of the analysis.
        structure: The model, with or without sensor mass.
        data: Identified frequencies, and shapes if present.
        truth: Synthetic truth of the scalings.

    Returns:
        The update.

    References:
        [EQ-INV-MODAL-004], [EQ-INV-MODAL-005], [EQ-INV-MODAL-007].

    """
    problem = ModalUpdatingProblem(
        structure, data, prior_median=PRIOR_MEDIAN, prior_log_std=PRIOR_LOG_SD
    )
    fit = modal_laplace(problem)
    sd, _ = _laplace_summary(fit)
    theta = (fit.theta_map[0], fit.theta_map[1])
    z = ((theta[0] - truth[0]) / sd[0], (theta[1] - truth[1]) / sd[1])
    return Update(label, theta, sd, z, fit.converged, fit)


def frequency_only(data: ModalData) -> ModalData:
    """Return the frequencies of ``data`` without its shapes.

    References:
        [EQ-INV-MODAL-004].

    """
    return ModalData(data.frequencies_hz, data.mode_indices, data.frequency_std)


@dataclass(frozen=True)
class Coverage:
    """Coverage of the stiffness scalings over simulated identifications.

    Attributes:
        runs: Number of simulated identifications.
        covered: Fraction of 95 % intervals that hold the truth, per scaling.
        standard_error: Binomial standard error of that fraction.

    References:
        [EQ-INV-MODAL-007].

    """

    runs: int
    covered: tuple[float, float]
    standard_error: float


def coverage_study(delta: float, sigma: float, stream: RandomStream) -> Coverage:
    """Simulate identifications from the model and count interval coverage.

    Args:
        delta: Relative frequency error of the simulated identification.
        sigma: Shape error.
        stream: Stream of the simulated data.

    Returns:
        The coverage of the Laplace intervals of both scalings.

    References:
        [EQ-INV-MODAL-004], [EQ-INV-MODAL-005], [EQ-INV-MODAL-007].

    """
    structure = chain(sensors=True)
    quantile = NormalDist().inv_cdf(0.5 + LEVEL / 2.0)
    hits = [0, 0]
    for run in range(COVERAGE_RUNS):
        data = simulate_modal_data(
            structure,
            THETA_TRUE,
            (0, 1),
            frequency_std=delta,
            dofs=(0, 1),
            shape_std=sigma,
            seed=stream.child("coverage", run).integer_seed(),
        )
        result = update("coverage", structure, data, THETA_TRUE)
        for q in range(2):
            if abs(result.z_truth[q]) <= quantile:
                hits[q] += 1
    p = (hits[0] / COVERAGE_RUNS, hits[1] / COVERAGE_RUNS)
    se = math.sqrt(LEVEL * (1.0 - LEVEL) / COVERAGE_RUNS)
    return Coverage(COVERAGE_RUNS, p, se)


# ------------------------------------------------------- held-out check


def mass_loading_shift(
    structure: ModalStructure, theta: Sequence[float], masses: Sequence[float]
) -> tuple[float, ...]:
    """Return the first-order eigenvalue shift of added point masses.

    ``d lambda_j = -lambda_j sum_i phi_ij^2 m_i`` for mass-normalized shapes
    of the model without the masses.

    Args:
        structure: Model without the added masses.
        theta: Stiffness scalings.
        masses: Added mass at each degree of freedom (kg).

    Returns:
        The shift of each eigenvalue (rad^2/s^2).

    References:
        [EQ-MEAS-LAB-108].

    """
    solution = structure.modes(theta)
    out = []
    for j, lam in enumerate(solution.eigenvalues):
        phi = solution.shape(j)
        out.append(
            -lam * math.fsum(p * p * m for p, m in zip(phi, masses, strict=True))
        )
    return tuple(out)


def ignored_mass_bias(theta: Sequence[float]) -> tuple[float, float]:
    """Return the first-order stiffness bias of a model without sensor mass.

    The model matches the frequencies of the loaded structure with the
    sensitivities ``S = d lambda / d theta`` of the unloaded model:
    ``S delta = d lambda`` with ``d lambda`` the mass-loading shift.

    Args:
        theta: True stiffness scalings.

    Returns:
        The first-order shift ``delta`` of the two scalings.

    References:
        [EQ-MEAS-LAB-108], [EQ-INV-MODAL-002].

    """
    bare = chain(sensors=False)
    shift = mass_loading_shift(bare, theta, (SENSOR_MASS, SENSOR_MASS))
    s = bare.eigenvalue_sensitivities(theta)
    det = s[0][0] * s[1][1] - s[0][1] * s[1][0]
    # a loaded structure has lower eigenvalues; the bare model must lower
    # theta to match them: solve S delta = shift
    d0 = (shift[0] * s[1][1] - s[0][1] * shift[1]) / det
    d1 = (s[0][0] * shift[1] - shift[0] * s[1][0]) / det
    return d0, d1


@dataclass(frozen=True)
class HeldOut:
    """Held-out condition: a known added mass at mass 2.

    Attributes:
        label: Model that predicts.
        measured: Mean measured frequencies (Hz).
        u_measured: Their standard uncertainties (Hz).
        predicted: Predicted frequencies (Hz).
        u_predicted: Standard uncertainty of the prediction (Hz).
        z: ``(measured - predicted)`` over the combined uncertainty.

    References:
        [EQ-INV-MODAL-002].

    """

    label: str
    measured: tuple[float, float]
    u_measured: tuple[float, float]
    predicted: tuple[float, float]
    u_predicted: tuple[float, float]
    z: tuple[float, float]


def measure_held_out(
    stream: RandomStream, acq: Acquisition
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Measure the frequencies of the loaded structure in new records.

    Args:
        stream: Root stream of the held-out records.
        acq: The calibration acquisition, whose mounting effect is reused.

    Returns:
        The mean frequencies and their standard uncertainties, which include
        the mounting effect of the calibration acquisition.

    References:
        [EQ-MEAS-LAB-107], [EQ-MEAS-MSA-003].

    """
    loaded = chain(sensors=True, added=ADDED_MASS)
    fits = []
    for run in range(HELD_RUNS):
        rng = stream.child("held-out", run).generator()
        effect = rng.gauss(0.0, MOUNT_SD)
        theta = tuple(t * (1.0 + effect) for t in THETA_TRUE)
        fits.append(fit_modes(simulate_record(loaded, theta, rng, HELD_SEGMENTS)))
    means, us = [], []
    for m in range(2):
        values = [f.frequency_hz[m] for f in fits]
        mean = math.fsum(values) / HELD_RUNS
        fit_var = math.fsum(f.u_frequency_hz(m) ** 2 for f in fits) / HELD_RUNS
        between = (
            acq.components[f"f{m + 1}"].between_sd ** 2
            * (mean / acq.components[f"f{m + 1}"].mean) ** 2
        )
        means.append(mean)
        us.append(math.sqrt((fit_var + between) / HELD_RUNS))
    return (means[0], means[1]), (us[0], us[1])


def predict_held_out(
    label: str,
    result: Update,
    structure: ModalStructure,
    measured: tuple[float, float],
    u_measured: tuple[float, float],
) -> HeldOut:
    """Predict the loaded-structure frequencies from an updated model.

    The prediction is the frequency at the MAP; its uncertainty is the
    first-order propagation of the Laplace covariance through the eigenvalue
    sensitivities.

    Args:
        label: Name of the model.
        result: The update of that model.
        structure: The same model with the added mass.
        measured: Measured frequencies of the held-out condition (Hz).
        u_measured: Their standard uncertainties (Hz).

    Returns:
        The held-out comparison.

    References:
        [EQ-INV-MODAL-002], [EQ-INV-MODAL-007].

    """
    theta = result.theta
    solution = structure.modes(theta)
    sens = structure.eigenvalue_sensitivities(theta)
    cov = result.fit.covariance_u
    if cov is None:
        raise ValueError("no Laplace covariance")
    freqs = solution.frequencies_hz
    predicted, u_pred, z = [], [], []
    for j in range(2):
        g = [sens[j][q] * theta[q] for q in range(2)]
        var_lam = math.fsum(g[a] * cov[a][b] * g[b] for a in range(2) for b in range(2))
        lam = solution.eigenvalues[j]
        u = freqs[j] * 0.5 * math.sqrt(var_lam) / lam
        predicted.append(freqs[j])
        u_pred.append(u)
        z.append((measured[j] - freqs[j]) / math.hypot(u, u_measured[j]))
    return HeldOut(
        label,
        measured,
        u_measured,
        (predicted[0], predicted[1]),
        (u_pred[0], u_pred[1]),
        (z[0], z[1]),
    )


# ----------------------------------------------------- mirror symmetry


def mirror_pair(theta: Sequence[float]) -> tuple[float, float]:
    """Return the mirror image of the wall-spring scalings of a symmetric chain.

    Swapping the two wall springs of a chain with equal masses permutes the
    degrees of freedom and leaves every frequency unchanged; the mode shapes
    swap their components.

    Args:
        theta: Scalings of the two wall springs.

    Returns:
        ``(theta_2, theta_1)``.

    References:
        [EQ-MEAS-LAB-110].

    """
    return theta[1], theta[0]


@dataclass(frozen=True)
class Mirror:
    """Frequency-only and frequency-plus-shape fits of a symmetric chain.

    Attributes:
        truth: Synthetic truth ``(theta_1, theta_3)``.
        theta_frequencies: MAP from the truth start, frequencies only.
        theta_frequencies_mirror: MAP from the mirror start, frequencies only.
        gap_frequencies: Log posterior at the mirror image of the MAP minus
            the log posterior at the MAP, frequencies only.
        theta_shapes: MAP from the truth start with shapes at both masses.
        gap_shapes: The same gap with shapes.
        weight_frequencies: Posterior weight of the true branch,
            ``1 / (1 + exp(gap))``, frequencies only.
        weight_shapes: The same with shapes.
        frequency_difference: Largest frequency difference of the two
            branches (Hz).

    References:
        [EQ-MEAS-LAB-110], [EQ-INV-MODAL-007].

    """

    truth: tuple[float, float]
    theta_frequencies: tuple[float, float]
    theta_frequencies_mirror: tuple[float, float]
    gap_frequencies: float
    theta_shapes: tuple[float, float]
    gap_shapes: float
    weight_frequencies: float
    weight_shapes: float
    frequency_difference: float


def mirror_study(delta: float, sigma: float, seed: int) -> Mirror:
    """Fit a symmetric chain with frequencies alone and with shapes.

    The weight of the mirror branch is read from the log posterior at the
    mirror image of the MAP; the swap of the two scalings has unit Jacobian
    and the prior is symmetric, so for equal branch widths the weights are
    ``1 / (1 + exp(+-gap))``. A local fit started at the mirror image of a
    data set with shapes slides to the true branch, which is why the gap is
    evaluated at the image instead of re-optimized.

    Args:
        delta: Relative frequency error.
        sigma: Shape error.
        seed: Seed of the simulated identification.

    Returns:
        The fits and the gaps for each data set.

    References:
        [EQ-MEAS-LAB-110], [EQ-INV-MODAL-007].

    """
    structure = ModalStructure.spring_mass_chain(
        (STRUCTURE_MASS + SENSOR_MASS,) * 2,
        (SPRING,) * 3,
        grounded="both",
        updated=(0, 2),
    )
    data = simulate_modal_data(
        structure,
        MIRROR_THETA,
        (0, 1),
        frequency_std=delta,
        dofs=(0, 1),
        shape_std=sigma,
        seed=seed,
    )
    mirror = mirror_pair(MIRROR_THETA)
    start = tuple(math.log(v) for v in MIRROR_THETA)
    start_mirror = tuple(math.log(v) for v in mirror)
    out: dict[str, tuple[ModalLaplace, float]] = {}
    for key, d in (("f", frequency_only(data)), ("s", data)):
        problem = ModalUpdatingProblem(
            structure, d, prior_median=PRIOR_MEDIAN, prior_log_std=0.3
        )
        fit = modal_laplace(problem, start)
        image = tuple(math.log(v) for v in mirror_pair(fit.theta_map))
        out[key] = (fit, problem.log_posterior(image) - fit.log_posterior)
    problem_f = ModalUpdatingProblem(
        structure, frequency_only(data), prior_median=PRIOR_MEDIAN, prior_log_std=0.3
    )
    other = modal_laplace(problem_f, start_mirror)
    f_true = structure.modes(MIRROR_THETA).frequencies_hz
    f_mirror = structure.modes(mirror).frequencies_hz
    gap_f, gap_s = out["f"][1], out["s"][1]
    theta_f, theta_s = out["f"][0].theta_map, out["s"][0].theta_map
    return Mirror(
        MIRROR_THETA,
        (theta_f[0], theta_f[1]),
        (other.theta_map[0], other.theta_map[1]),
        gap_f,
        (theta_s[0], theta_s[1]),
        gap_s,
        1.0 / (1.0 + math.exp(gap_f)),
        1.0 / (1.0 + math.exp(gap_s)),
        max(abs(a - b) for a, b in zip(f_true, f_mirror, strict=True)),
    )


# ----------------------------------------------------------------- run


@dataclass(frozen=True)
class LabResults:
    """Everything the report and the figure use.

    References:
        [EQ-MEAS-LAB-106].

    """

    baseline: BaselineCheck
    design: Design
    acquisition: Acquisition
    delta: float
    sigma: float
    full: Update
    frequencies_only: Update
    ignored_mass: Update
    bias_first_order: tuple[float, float]
    coverage: Coverage
    held_correct: HeldOut
    held_ignored: HeldOut
    mirror: Mirror


def run_analysis() -> LabResults:
    """Run every step of the laboratory.

    Returns:
        The results.

    References:
        [EQ-MEAS-LAB-002], [EQ-MEAS-LAB-106], [EQ-MEAS-LAB-108],
        [EQ-INV-MODAL-007].

    """
    stream = RandomStream(SEED)
    baseline = baseline_check(stream.child("baseline").generator())
    design = design_study()
    acq = acquire(stream.child("acquisition"))
    data, delta, sigma = identified_data(acq)
    model = chain(sensors=True)
    bare = chain(sensors=False)
    full = update("frequencies and shapes", model, data, THETA_TRUE)
    freq = update("frequencies only", model, frequency_only(data), THETA_TRUE)
    ignored = update("sensor mass ignored", bare, data, THETA_TRUE)
    measured, u_measured = measure_held_out(stream.child("held-out"), acq)
    held_ok = predict_held_out(
        "with sensor mass",
        full,
        chain(sensors=True, added=ADDED_MASS),
        measured,
        u_measured,
    )
    held_bad = predict_held_out(
        "sensor mass ignored",
        ignored,
        chain(sensors=False, added=ADDED_MASS),
        measured,
        u_measured,
    )
    return LabResults(
        baseline,
        design,
        acq,
        delta,
        sigma,
        full,
        freq,
        ignored,
        ignored_mass_bias(THETA_TRUE),
        coverage_study(delta, sigma, stream.child("coverage")),
        held_ok,
        held_bad,
        mirror_study(delta, sigma, stream.child("mirror").integer_seed()),
    )


# --------------------------------------------------------------- report


def print_report(results: LabResults) -> None:
    """Print the numbers of the eight steps.

    Args:
        results: Output of :func:`run_analysis`.

    References:
        [EQ-MEAS-LAB-106].

    """
    b = results.baseline
    print("1. Baseline (FX-16-LAB-BASELINES), unit chain")
    print(
        f"   omega {b.omega[0]:.10f}, {b.omega[1]:.9f} rad/s; library differs by "
        f"{b.max_relative_difference:.1e} (relative)"
    )
    for m in range(2):
        z = (b.u_monte_carlo[m] - b.u_first_order[m]) / b.u_standard_error[m]
        print(
            f"   u(omega_{m + 1}) first order {b.u_first_order[m]:.6f}, Monte Carlo "
            f"{b.u_monte_carlo[m]:.6f} ({z:+.1f} standard errors)"
        )
    d = results.design
    print("2. Design")
    for mass, row in enumerate(d.peaks):
        print(
            f"   force at mass {mass + 1}: peak accelerance {row[0]:.1f} and "
            f"{row[1]:.1f} 1/kg (weaker mode {min(row):.1f})"
        )
    print(f"   chosen excitation: mass {d.excitation + 1}")
    for r in d.rows:
        print(
            f"   {r.label:30s} sd(theta) {r.sd_theta[0]:.4f} {r.sd_theta[1]:.4f}; "
            f"worst direction {r.worst_ratio:.2f} of the prior"
        )
    a = results.acquisition
    p = a.psd
    print("3. Spectra")
    print(
        f"   noise density {p.estimated:.5f} +/- {p.standard_error:.5f} against "
        f"2 sigma^2 / fs = {p.expected:.5f} (FX-10-PSD-WHITE); power {p.power:.4f} "
        f"against {p.variance:.4f}"
    )
    chi = [f.chi2_per_dof for subs in a.fits for f in subs]
    print(
        f"   {len(chi)} modal fits, chi-square per dof {min(chi):.2f} to "
        f"{max(chi):.2f} (mean {sum(chi) / len(chi):.2f}), all converged: "
        f"{all(f.converged for subs in a.fits for f in subs)}"
    )
    print("4-5. Modal parameters and variance components")
    mean_effect = math.fsum(a.mountings) / len(a.mountings)
    truth = chain(sensors=True).modes([t * (1.0 + mean_effect) for t in THETA_TRUE])
    f_true = truth.frequencies_hz
    for m in range(2):
        c = a.components[f"f{m + 1}"]
        print(
            f"   f{m + 1} = {c.mean:.4f} Hz (truth for the mean mounting "
            f"{f_true[m]:.4f}); within {c.within_sd:.4f}, between {c.between_sd:.4f} "
            f"Hz, F-test p {c.p_value:.3g}, u(mean) {c.u_mean:.4f}"
        )
    for m in range(2):
        s = a.components[f"s{m + 1}"]
        phi = truth.shape(m)
        print(
            f"   mode {m + 1} shape scale {s.mean:.4f} (truth {math.hypot(*phi):.4f}, "
            f"gain error expects x {a.gain_scale_expected:.4f}: "
            f"{math.hypot(*phi) * a.gain_scale_expected:.4f})"
        )
    print("6. Model updating of the two stiffness scalings")
    print(
        f"   truth {THETA_TRUE[0]:.3f}, {THETA_TRUE[1]:.3f}; relative frequency error "
        f"{results.delta:.2e}, shape error {results.sigma:.2e} rad"
    )
    for u in (results.frequencies_only, results.full, results.ignored_mass):
        print(
            f"   {u.label:24s} theta {u.theta[0]:.4f} +/- {u.sd[0]:.4f}, "
            f"{u.theta[1]:.4f} +/- {u.sd[1]:.4f}; "
            f"z {u.z_truth[0]:+.1f}, {u.z_truth[1]:+.1f}"
        )
    cov = results.coverage
    print(
        f"   coverage of the 95 % intervals over {cov.runs} simulated "
        f"identifications: {cov.covered[0]:.2f} and {cov.covered[1]:.2f} "
        f"(standard error {cov.standard_error:.2f})"
    )
    print(f"7. Held-out condition: {ADDED_MASS} kg added at mass 2")
    for h in (results.held_correct, results.held_ignored):
        print(
            f"   {h.label:20s} measured {h.measured[0]:.3f}, {h.measured[1]:.3f} Hz; "
            f"predicted {h.predicted[0]:.3f}, {h.predicted[1]:.3f} Hz; "
            f"z {h.z[0]:+.1f}, {h.z[1]:+.1f}"
        )
    print("8. Negative cases")
    bias = results.bias_first_order
    print(
        f"   ignoring the {SENSOR_MASS} kg sensors lowers the stiffness by "
        f"{bias[0]:+.4f}, {bias[1]:+.4f} (first order); observed "
        f"{results.ignored_mass.theta[0] - results.full.theta[0]:+.4f}, "
        f"{results.ignored_mass.theta[1] - results.full.theta[1]:+.4f}"
    )
    mir = results.mirror
    print(
        f"   mirror chain, truth {mir.truth[0]:.2f}, {mir.truth[1]:.2f}: the two "
        f"branches have frequencies {mir.frequency_difference:.1e} Hz apart; "
        f"frequencies alone give ({mir.theta_frequencies[0]:.3f}, "
        f"{mir.theta_frequencies[1]:.3f}) and "
        f"({mir.theta_frequencies_mirror[0]:.3f}, "
        f"{mir.theta_frequencies_mirror[1]:.3f}) with weight "
        f"{mir.weight_frequencies:.3f} "
        f"for the true one; one measured shape per mode gives "
        f"({mir.theta_shapes[0]:.3f}, {mir.theta_shapes[1]:.3f}), gap "
        f"{mir.gap_shapes:.0f} in log posterior, weight {mir.weight_shapes:.1e}"
    )


# ------------------------------------------------------------- figure


def figure_stiffness(results: LabResults) -> Any:
    """Draw the stiffness estimates of the analyses against the truth.

    Args:
        results: Output of :func:`run_analysis`.

    Returns:
        The Matplotlib figure.

    References:
        [REF-MATPLOTLIB], [EQ-MEAS-LAB-108].

    """
    plt = theme.pyplot()
    palette = theme.active_palette()
    figure, ax = plt.subplots(figsize=(7.2, 4.2))
    theme.style_axes(ax)
    quantile = NormalDist().inv_cdf(0.5 + LEVEL / 2.0)
    analyses = (
        (results.frequencies_only, palette.observed),
        (results.full, palette.model),
        (results.ignored_mass, palette.accent),
    )
    labels: list[str] = []
    positions: list[float] = []
    for q in (0, 1):
        for index, (u, colour) in enumerate(analyses):
            y = 5.6 - 3.6 * q - index if q == 0 else 2.0 - index
            half = quantile * u.sd[q] / THETA_TRUE[q]
            ax.errorbar(
                u.theta[q] / THETA_TRUE[q],
                y,
                xerr=half,
                fmt="o",
                color=colour,
                capsize=3,
                markersize=5,
            )
            labels.append(f"spring {q + 1}: {SHORT_LABELS[index]}")
            positions.append(y)
    ax.axvline(
        1.0, color=palette.muted, linewidth=theme.REFERENCE_WIDTH, linestyle="--"
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=theme.ANNOTATION_SIZE)
    theme.axis_labels(ax, "Stiffness scaling over its synthetic truth", None)
    figure.subplots_adjust(left=0.24, right=0.97)
    bad = results.ignored_mass
    worst = max(abs(bad.z_truth[0]), abs(bad.z_truth[1]))
    held = results.held_ignored
    theme.title_block(
        ax,
        f"Ignoring sensor mass shifts stiffness by {worst:.0f} standard errors",
        "95 % Laplace intervals, dashed line is the truth; held-out check "
        f"{max(abs(held.z[0]), abs(held.z[1])):.1f} SE; synthetic",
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
        figure = figure_stiffness(results)
        path = save_figure(figure, output / "structural_modal_stiffness.png")
        plt.close(figure)
    return [path]


def main() -> None:
    """Run the laboratory, print its report, and save its figure.

    References:
        [REF-BECK-KATAFYGIOTIS-1998], [REF-MATPLOTLIB].

    """
    started = time.perf_counter()
    print("Identifying and updating a synthetic two-mass structure...")
    results = run_analysis()
    print_report(results)
    output = Path(__file__).parent / "generated"
    written = write_figures(results, output)
    folder = output.relative_to(Path(__file__).parent.parent)
    print(
        f"\nResult: the model with the sensor mass recovers the stiffness within "
        f"{max(abs(z) for z in results.full.z_truth):.1f} standard errors; the model "
        f"without it is off by {max(abs(z) for z in results.ignored_mass.z_truth):.0f}."
    )
    print(
        f"Wrote {len(written)} figure in {time.perf_counter() - started:.0f} s. "
        f"Next: open {folder / written[0].name}"
    )


if __name__ == "__main__":
    main()
