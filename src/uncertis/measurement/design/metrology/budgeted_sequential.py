"""Quantized information, nuisance elimination, budgeted and sequential designs.

This module extends :mod:`uncertis.measurement.design.metrology.gain` with four
pieces that score an experiment with the observation chain.

Quantized Fisher information (EQ-MEAS-DES-007): a reading ``x ~ N(mu, s^2)``
that is stored as a code of a uniform quantizer with step ``h`` carries
``I_q = sum_k (dP_k / dmu)^2 / P_k`` about ``mu``, with
``P_k = Phi(b_k) - Phi(a_k)`` and ``dP_k / dmu = (phi(a_k) - phi(b_k)) / s``,
summed exactly over the codes. By the data-processing inequality
``I_q <= 1 / s^2``; the ratio tends to one as ``h / s`` tends to zero and
falls for coarse steps. Saturated end codes own the whole tail.

Nuisance elimination (EQ-MEAS-DES-008, EQ-MEAS-DES-009): the information
about the parameters of interest when nuisance parameters are estimated too
is the Schur complement ``I_tt - I_tp I_pp^-1 I_pt``; its inverse is the
marginal covariance block. For a linear-Gaussian model
``y = A theta + B phi + e`` the joint expected information gain
``1/2 log det(I + S J' R^-1 J)`` over ``(theta, phi)`` exceeds the gain about
``theta`` alone, ``1/2 log det(I + S_t A' (R + B S_p B')^-1 A)``; the
difference is information about the nuisance that a joint score would credit.

Budgeted exchange (EQ-MEAS-DES-010): an exact design with ``n`` runs, a cost
per candidate and a budget, improved by best-improvement point exchange
that keeps the total cost within the budget. It is never worse than its
start and is compared with the unconstrained approximate optimum.

Sequential design (EQ-MEAS-DES-011): for readings ``y = a(x)' theta + e``,
``e ~ N(0, s(x))`` and the current posterior ``N(m, S)`` the gain of one
more reading is ``1/2 ln(1 + a' S a / s)``; the next point maximizes it,
and the posterior is updated by the rank-one Kalman formulas.

References:
    [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-FEDOROV-1972], [REF-LINDLEY-1956],
    [REF-CHALONER-VERDINELLI-1995], [REF-PUKELSHEIM-2006].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement.design.bayesian.expected_gain import (
    linear_gaussian_information_gain,
)
from uncertis.measurement.design.metrology._shared import block as _block
from uncertis.measurement.design.metrology.gain import MeasurementAwareDesignProblem
from uncertis.measurement.design.optimal.classical import (
    ExactDesign,
    d_efficiency,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    dot,
    inverse_spd,
    log_det_spd,
    matmul,
    matvec,
    solve_spd,
    symmetrize,
    transpose,
)

__all__ = [
    "BudgetedExchangeResult",
    "CostLine",
    "NuisanceElimination",
    "NuisanceInformationGain",
    "QuantizedFisherInformation",
    "SequentialChoice",
    "SequentialRun",
    "SequentialStep",
    "budgeted_exchange_design",
    "linear_gaussian_posterior_update",
    "next_measurement_choice",
    "nuisance_information_gain",
    "quantized_gaussian_fisher_information",
    "schur_complement_information",
    "shared_offset_joint_information_gain",
    "simulate_sequential_design",
]

_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_MAX_CODES = 2_000_000
_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------
# Quantized Fisher information
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-007")
def _density(z: float) -> float:
    """Return the standard normal density, zero at infinity.

    References:
        [EQ-MEAS-DES-007]. No new equation is introduced.

    """
    return math.exp(-0.5 * z * z) / _SQRT_2PI


@_equation("EQ-MEAS-DES-007")
def _bin_probability(a: float, b: float) -> float:
    """Return ``Phi(b) - Phi(a)`` without cancellation in either tail.

    References:
        [EQ-MEAS-DES-007]. No new equation is introduced.

    """
    if a >= 0.0:
        return 0.5 * (math.erfc(a / _SQRT2) - math.erfc(b / _SQRT2))
    if b <= 0.0:
        return 0.5 * (math.erfc(-b / _SQRT2) - math.erfc(-a / _SQRT2))
    return 0.5 * (math.erf(b / _SQRT2) - math.erf(a / _SQRT2))


@dataclass(frozen=True)
class QuantizedFisherInformation:
    """Fisher information about ``mu`` in one quantized Gaussian reading.

    Args:
        mu: Mean of the analog value.
        sigma: Standard deviation of the analog noise.
        step: Quantization step.
        codes: The codes summed over.
        probabilities: ``P_k`` of each code.
        information: ``sum_k (dP_k / dmu)^2 / P_k``.
        analog_information: ``1 / sigma^2`` of the unquantized reading.
        ratio: ``information / analog_information``, at most one.

    Equation:
        [EQ-MEAS-DES-007].

    References:
        [REF-COVER-THOMAS-2006], [REF-LINDLEY-1956].

    """

    mu: float
    sigma: float
    step: float
    codes: tuple[int, ...]
    probabilities: tuple[float, ...]
    information: float
    analog_information: float
    ratio: float


@_equation("EQ-MEAS-DES-007")
@_equation("EQ-MEAS-INST-001")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The article's information measure is an expected entropy difference. "
        "Its discrete examples do not derive Fisher information for quantized "
        "Gaussian location or the bin-probability derivatives."
    ),
)
@_scientific_method(
    "uncertis.quantized_gaussian_fisher_information",
    operation="measurement.design.quantized_fisher_information",
)
def quantized_gaussian_fisher_information(
    mu: float,
    sigma: float,
    step: float,
    *,
    offset: float = 0.0,
    code_min: int | None = None,
    code_max: int | None = None,
    tail_sigmas: float = 40.0,
) -> QuantizedFisherInformation:
    """Return the exact Fisher information of one quantized Gaussian reading.

    Code ``k`` covers ``[offset + (k - 1/2) step, offset + (k + 1/2) step)``;
    codes at ``code_min`` and ``code_max`` extend to minus and plus infinity.
    Without clipping the sum runs over the codes within ``tail_sigmas``
    standard deviations of ``mu``, whose neglected mass is below ``1e-300``
    at the default.

    Args:
        mu: Mean of the analog value.
        sigma: Positive standard deviation of the analog noise.
        step: Positive quantization step.
        offset: Value of code zero.
        code_min: Lowest code, or ``None`` for no lower clipping.
        code_max: Highest code, or ``None`` for no upper clipping.
        tail_sigmas: Half width of the summed range in standard deviations.

    Returns:
        The information, the code probabilities and the ratio to ``1/sigma^2``.

    Raises:
        ValueError: If ``sigma``, ``step`` or ``tail_sigmas`` is not positive,
            the code range is empty, or more than two million codes would be
            summed.

    Equation:
        [EQ-MEAS-DES-007], [EQ-MEAS-INST-001].

    References:
        [REF-COVER-THOMAS-2006], [REF-LINDLEY-1956].

    """
    m = require_finite_real(mu, name="mu")
    s = require_finite_real(sigma, name="sigma")
    h = require_finite_real(step, name="step")
    o = require_finite_real(offset, name="offset")
    reach = require_finite_real(tail_sigmas, name="tail_sigmas")
    if s <= 0.0 or h <= 0.0 or reach <= 0.0:
        raise ValueError("sigma, step and tail_sigmas must be positive")
    if code_min is not None and code_max is not None and code_min > code_max:
        raise ValueError("code_min must not exceed code_max")
    low = math.floor((m - reach * s - o) / h + 0.5)
    high = math.ceil((m + reach * s - o) / h - 0.5)
    if code_min is not None:
        low = max(low, code_min)
    if code_max is not None:
        high = min(high, code_max)
    if high < low:
        low = high = code_min if code_min is not None else (code_max or 0)
    if high - low + 1 > _MAX_CODES:
        raise ValueError("step is too small relative to sigma for an exact sum")
    codes = tuple(range(low, high + 1))
    probabilities: list[float] = []
    terms: list[float] = []
    for k in codes:
        lower = -math.inf if k == code_min else (o + (k - 0.5) * h - m) / s
        upper = math.inf if k == code_max else (o + (k + 0.5) * h - m) / s
        p = _bin_probability(lower, upper)
        probabilities.append(p)
        if p > 0.0:
            slope = (_density(lower) - _density(upper)) / s
            terms.append(slope * slope / p)
    information = math.fsum(terms)
    analog = 1.0 / (s * s)
    return QuantizedFisherInformation(
        mu=m,
        sigma=s,
        step=h,
        codes=codes,
        probabilities=tuple(probabilities),
        information=information,
        analog_information=analog,
        ratio=information / analog,
    )


# ---------------------------------------------------------------------------
# Nuisance elimination
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-008")
def _indices(values: Sequence[int], size: int, name: str) -> tuple[int, ...]:
    """Validate distinct parameter indices.

    References:
        [EQ-MEAS-DES-008]. No equation is evaluated.

    """
    out = tuple(require_non_negative_integer(v, name=name) for v in values)
    if len(set(out)) != len(out) or any(v >= size for v in out):
        raise ValueError(f"{name} must be distinct and below {size}")
    return out


@dataclass(frozen=True)
class NuisanceElimination:
    """Information about the parameters of interest after eliminating nuisance.

    Args:
        interest: Indices of the parameters of interest.
        nuisance: Indices of the nuisance parameters.
        known_nuisance_information: ``I_tt``, the information if the nuisance
            parameters were known.
        effective_information: ``I_tt - I_tp I_pp^-1 I_pt``.
        marginal_covariance: Inverse of the effective information, equal to
            the interest block of ``I^-1``.
        retained_fraction: ``(det I_eff / det I_tt)^(1/q)``, in ``(0, 1]``.

    Equation:
        [EQ-MEAS-DES-008].

    References:
        [REF-PUKELSHEIM-2006], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    interest: tuple[int, ...]
    nuisance: tuple[int, ...]
    known_nuisance_information: Matrix
    effective_information: Matrix
    marginal_covariance: Matrix
    retained_fraction: float


@_equation("EQ-MEAS-DES-008")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.schur_complement_information",
    operation="measurement.design.parameter_information_elimination",
)
def schur_complement_information(
    information: Sequence[Sequence[float]],
    interest: Sequence[int],
    *,
    nuisance_prior_precision: Sequence[Sequence[float]] | None = None,
) -> NuisanceElimination:
    """Return the Schur complement of a Fisher information matrix.

    With the parameters split into interest ``t`` and nuisance ``p`` the
    effective information is ``I_tt - I_tp (I_pp + Lambda)^-1 I_pt``, where
    ``Lambda`` is an optional prior precision of the nuisance block (zero by
    default). Its inverse is the covariance block of ``t`` in ``I^-1``.

    Args:
        information: Symmetric positive-definite information matrix.
        interest: Distinct indices of the parameters of interest.
        nuisance_prior_precision: Optional symmetric positive semi-definite
            precision added to the nuisance block, for a singular block.

    Returns:
        The complement, the marginal covariance and the retained fraction.

    Raises:
        ValueError: If the matrix is not symmetric, the indices are invalid,
            the nuisance block is singular (parameters not estimable; give a
            prior precision) or the effective information is singular.

    Equation:
        [EQ-MEAS-DES-008].

    References:
        [REF-PUKELSHEIM-2006], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    full = symmetrize(as_matrix(information, name="information"), name="information")
    size = len(full)
    if any(len(row) != size for row in full):
        raise ValueError("information must be square")
    keep = _indices(interest, size, "interest")
    if not keep:
        raise ValueError("interest must not be empty")
    rest = tuple(i for i in range(size) if i not in keep)
    i_tt = _block(full, keep, keep)
    if rest:
        i_pp = [list(row) for row in _block(full, rest, rest)]
        if nuisance_prior_precision is not None:
            prior = as_matrix(nuisance_prior_precision, name="nuisance_prior_precision")
            if len(prior) != len(rest) or any(len(r) != len(rest) for r in prior):
                raise ValueError("nuisance_prior_precision must match the nuisance")
            for a in range(len(rest)):
                for b in range(len(rest)):
                    i_pp[a][b] += prior[a][b]
        i_pt = _block(full, rest, keep)
        try:
            solved = tuple(
                solve_spd(
                    tuple(tuple(r) for r in i_pp),
                    tuple(i_pt[a][c] for a in range(len(rest))),
                )
                for c in range(len(keep))
            )
        except ValueError as error:
            raise ValueError(
                "the nuisance block is singular: the nuisance parameters are not "
                "estimable; supply nuisance_prior_precision"
            ) from error
        correction = matmul(transpose(i_pt), transpose(solved))
        effective = tuple(
            tuple(i_tt[a][b] - correction[a][b] for b in range(len(keep)))
            for a in range(len(keep))
        )
        effective = symmetrize(effective, name="effective information")
    else:
        effective = i_tt
    try:
        marginal = inverse_spd(effective)
        retained = math.exp((log_det_spd(effective) - log_det_spd(i_tt)) / len(keep))
    except ValueError as error:
        raise ValueError(
            "the effective information is singular: the parameters of interest "
            "are not estimable"
        ) from error
    return NuisanceElimination(
        interest=keep,
        nuisance=rest,
        known_nuisance_information=i_tt,
        effective_information=effective,
        marginal_covariance=marginal,
        retained_fraction=retained,
    )


@dataclass(frozen=True)
class NuisanceInformationGain:
    """Joint and physics-only expected information gain.

    Args:
        joint: Gain about ``(theta, phi)`` together.
        physics_only: Gain about ``theta`` with ``phi`` marginalized.
        nuisance_credit: ``joint - physics_only``, the gain about ``phi``
            given ``theta`` that a joint score would credit.

    Equation:
        [EQ-MEAS-DES-009].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """

    joint: float
    physics_only: float
    nuisance_credit: float


@_equation("EQ-MEAS-DES-009")
def _diagonal(values: Sequence[float]) -> Matrix:
    """Return a diagonal matrix.

    References:
        [EQ-MEAS-DES-009]. No equation is evaluated.

    """
    n = len(values)
    return tuple(
        tuple(values[i] if i == j else 0.0 for j in range(n)) for i in range(n)
    )


@_equation("EQ-MEAS-DES-009")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.1-2.2, p. 277",
    review="locator_checked",
    relation="background",
    note=(
        "Gives Gaussian inference and discusses applying information to a "
        "linear function of parameters. The physics-only partition and noise "
        "model are local."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, Gaussian examples, pp. 99-100 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Provides scalar and vector Gaussian log-determinant gain. The "
        "particular joint and physics-only split under shared nuisance modes is "
        "a specialization."
    ),
)
@_scientific_method(
    "uncertis.nuisance_information_gain",
    operation="measurement.design.joint_and_physics_information_gain",
)
def nuisance_information_gain(
    theta_jacobian: Sequence[Sequence[float]],
    nuisance_jacobian: Sequence[Sequence[float]],
    theta_prior_covariance: Sequence[Sequence[float]],
    nuisance_prior_covariance: Sequence[Sequence[float]],
    noise_variances: Sequence[float],
) -> NuisanceInformationGain:
    """Return the joint and physics-only gain of a linear-Gaussian model.

    For ``y = A theta + B phi + e`` with independent priors
    ``theta ~ N(., S_t)``, ``phi ~ N(., S_p)`` and ``e ~ N(0, diag(r))`` the
    joint gain is ``1/2 log det(I + S J' R^-1 J)`` with ``J = [A B]`` and
    ``S = diag(S_t, S_p)``, and the gain about ``theta`` alone is the same
    formula for ``A``, ``S_t`` and the noise covariance ``R + B S_p B'``.

    Args:
        theta_jacobian: ``m`` by ``d`` matrix ``A``.
        nuisance_jacobian: ``m`` by ``q`` matrix ``B``.
        theta_prior_covariance: SPD ``d`` by ``d`` prior covariance.
        nuisance_prior_covariance: SPD ``q`` by ``q`` prior covariance.
        noise_variances: Positive diagonal of ``R``, one per row.

    Returns:
        The joint gain, the physics-only gain and their difference (nats).

    Raises:
        ValueError: If shapes disagree or a covariance is not SPD.

    Equation:
        [EQ-MEAS-DES-009].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    a = as_matrix(theta_jacobian, name="theta_jacobian")
    b = as_matrix(nuisance_jacobian, name="nuisance_jacobian")
    s_t = as_matrix(theta_prior_covariance, name="theta_prior_covariance")
    s_p = as_matrix(nuisance_prior_covariance, name="nuisance_prior_covariance")
    r = as_vector(noise_variances, name="noise_variances")
    m = len(a)
    if len(b) != m or len(r) != m:
        raise ValueError("jacobians and noise_variances must have the same rows")
    d, q = len(s_t), len(s_p)
    if any(len(row) != d for row in a) or any(len(row) != q for row in b):
        raise ValueError("jacobian columns must match the prior covariances")
    if any(v <= 0.0 for v in r):
        raise ValueError("noise_variances must be positive")
    joint_rows = tuple(tuple(a[i]) + tuple(b[i]) for i in range(m))
    joint_cov = tuple(
        tuple(s_t[i][j] if j < d else 0.0 for j in range(d + q)) for i in range(d)
    ) + tuple(
        tuple(0.0 if j < d else s_p[i][j - d] for j in range(d + q)) for i in range(q)
    )
    joint = linear_gaussian_information_gain(
        joint_rows, joint_cov, noise_variances=tuple(r)
    )
    extra = matmul(matmul(b, s_p), transpose(b))
    noise = symmetrize(
        tuple(
            tuple(extra[i][j] + (r[i] if i == j else 0.0) for j in range(m))
            for i in range(m)
        ),
        name="noise covariance",
    )
    physics = linear_gaussian_information_gain(a, s_t, noise_covariance=noise)
    return NuisanceInformationGain(
        joint=joint, physics_only=physics, nuisance_credit=joint - physics
    )


@_equation("EQ-MEAS-DES-009")
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, multivariate Gaussian example, p. 100 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the normal log-determinant gain. Combining the physics parameter "
        "and offset as the target and collapsing repeated readings is local."
    ),
)
@_scientific_method(
    "uncertis.shared_offset_joint_information_gain",
    operation="measurement.design.nuisance_offset_expected_gain",
)
def shared_offset_joint_information_gain(
    prior_variance: float,
    noise_variance: float,
    offset_variance: float,
    readings: int,
) -> float:
    """Return the joint gain about ``(theta, b)`` for a shared offset.

    For ``y_i = theta + b + e_i`` the matrix ``S J' R^-1 J`` has rank one and
    trace ``n (v + s) / r``, so the joint gain is
    ``1/2 ln(1 + n (v + s) / r)``. It exceeds the gain about ``theta``
    alone, ``1/2 ln(1 + v / (r / n + s))``, and grows without bound in ``n``.

    Args:
        prior_variance: Prior variance ``v`` of ``theta``.
        noise_variance: Reading noise variance ``r``.
        offset_variance: Prior variance ``s`` of the offset.
        readings: Number of readings ``n``.

    Returns:
        The joint expected information gain in nats.

    Raises:
        ValueError: If a variance is not positive or ``readings`` is negative.

    Equation:
        [EQ-MEAS-DES-009].

    References:
        [REF-LINDLEY-1956].

    """
    v = require_finite_real(prior_variance, name="prior_variance")
    r = require_finite_real(noise_variance, name="noise_variance")
    s = require_finite_real(offset_variance, name="offset_variance")
    n = require_non_negative_integer(readings, name="readings")
    if v <= 0.0 or r <= 0.0 or s <= 0.0:
        raise ValueError("variances must be positive")
    return 0.5 * math.log1p(n * (v + s) / r)


# ---------------------------------------------------------------------------
# Budgeted exchange
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostLine:
    """Cost of the runs at one support point.

    Args:
        point: Design point.
        count: Number of runs.
        unit_cost: Cost of one run.
        subtotal: ``count * unit_cost``.

    Equation:
        [EQ-MEAS-DES-010].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    point: Vector
    count: int
    unit_cost: float
    subtotal: float


@dataclass(frozen=True)
class BudgetedExchangeResult:
    """Exact design found under a budget, with its cost record.

    Args:
        design: Final exact design.
        log_det: ``log det`` of its normalized information matrix.
        initial_log_det: The same for the starting design.
        cost_lines: One cost line per support point.
        total_cost: Sum of the subtotals, at most ``budget``.
        budget: The budget.
        d_efficiency: ``(det M / det M_ref)^(1/p)`` against the unconstrained
            approximate D-optimum on the candidates (an upper bound for any
            exact design; it can exceed one only by the tolerance of the
            reference algorithm).
        reference_log_det: ``log det`` of the approximate optimum.
        passes: Exchange passes performed.
        swaps: Accepted exchanges.
        converged: Whether a pass found no improving exchange.

    Equation:
        [EQ-MEAS-DES-010].

    References:
        [REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    design: ExactDesign
    log_det: float
    initial_log_det: float
    cost_lines: tuple[CostLine, ...]
    total_cost: float
    budget: float
    d_efficiency: float
    reference_log_det: float
    passes: int
    swaps: int
    converged: bool


@_equation("EQ-MEAS-DES-010")
def _log_det_or_floor(matrix: Matrix) -> float:
    """Return ``log det`` of an SPD matrix, or minus infinity.

    References:
        [EQ-MEAS-DES-010]. No new equation is introduced.

    """
    try:
        return log_det_spd(matrix)
    except ValueError:
        return -math.inf


@_equation("EQ-MEAS-DES-003")
@_equation("EQ-MEAS-DES-010")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-FEDOROV-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.budgeted_exchange_design",
    operation="measurement.design.budgeted_exact_design",
)
def budgeted_exchange_design(
    problem: MeasurementAwareDesignProblem,
    costs: Sequence[float],
    budget: float,
    runs: int,
    *,
    start: ExactDesign | None = None,
    max_passes: int = 100,
) -> BudgetedExchangeResult:
    """Find an exact D-efficient design with ``runs`` runs within a budget.

    The score is ``log det`` of ``sum_i f_i f_i' / s_i`` for the runs, with
    the problem's condition-dependent noise. Without ``start`` a greedy
    forward construction adds the run that raises the score most (with a tiny
    ridge while the matrix is singular), always leaving enough budget to pay
    the cheapest candidate for the remaining runs. Best-improvement exchanges
    then replace one run by another candidate whenever the total cost stays
    within the budget (EQ-MEAS-DES-010); the result is never worse than the
    start. The efficiency is computed against the unconstrained approximate
    optimum on the same candidates.

    Args:
        problem: Candidates, basis and noise variance.
        costs: Non-negative cost of one run at each candidate.
        budget: Total budget.
        runs: Number of runs, at least one.
        start: Optional feasible starting design on the candidates.
        max_passes: Positive pass limit.

    Returns:
        The design, its cost record and its D-efficiency.

    Raises:
        ValueError: If the costs are invalid, the budget cannot pay for
            ``runs`` runs, the start is infeasible or not on the candidates,
            or the settings are invalid.

    Equation:
        [EQ-MEAS-DES-010], [EQ-MEAS-DES-003].

    References:
        [REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    pool = problem.candidates
    unit = as_vector(costs, name="costs")
    if len(unit) != len(pool) or any(c < 0.0 for c in unit):
        raise ValueError("costs must be non-negative, one per candidate")
    limit = require_finite_real(budget, name="budget")
    n = require_non_negative_integer(runs, name="runs")
    passes_allowed = require_non_negative_integer(max_passes, name="max_passes")
    if n == 0 or passes_allowed == 0:
        raise ValueError("runs and max_passes must be positive")
    if len(set(pool)) != len(pool):
        raise ValueError("candidates must be distinct")
    slack = _TOLERANCE * max(1.0, abs(limit))
    cheapest = min(unit)
    if n * cheapest > limit + slack:
        raise ValueError("the budget cannot pay for the requested runs")
    index = {point: i for i, point in enumerate(pool)}
    scaled = problem.weighted_basis()
    rows = tuple(as_vector(scaled(point), name="basis value") for point in pool)
    size = len(rows[0])

    def moment(chosen: Sequence[int], ridge: float = 0.0) -> Matrix:
        """Return ``sum f f' / s`` of the chosen runs plus a ridge.

        References:
            [EQ-MEAS-DES-003]. No new equation is introduced.

        """
        return tuple(
            tuple(
                math.fsum(rows[c][a] * rows[c][b] for c in chosen)
                + (ridge if a == b else 0.0)
                for b in range(size)
            )
            for a in range(size)
        )

    def score(chosen: Sequence[int]) -> float:
        """Return the unnormalized ``log det`` of the chosen runs.

        References:
            [EQ-MEAS-DES-003]. No new equation is introduced.

        """
        return _log_det_or_floor(moment(chosen))

    if start is not None:
        current_runs: list[int] = []
        for point, count in zip(start.points, start.counts, strict=True):
            if point not in index:
                raise ValueError("the start design must lie on the candidates")
            current_runs.extend([index[point]] * count)
        if len(current_runs) != n:
            raise ValueError("the start design must have the requested runs")
        if math.fsum(unit[c] for c in current_runs) > limit + slack:
            raise ValueError("the start design exceeds the budget")
    else:
        current_runs = []
        spent = 0.0
        for placed in range(n):
            left = n - placed - 1
            best_c, best_v = -1, -math.inf
            for c in range(len(pool)):
                if spent + unit[c] + left * cheapest > limit + slack:
                    continue
                value = _log_det_or_floor(moment([*current_runs, c], 1e-9))
                if value > best_v + _TOLERANCE:
                    best_c, best_v = c, value
            if best_c < 0:
                raise ValueError("no feasible candidate remains under the budget")
            current_runs.append(best_c)
            spent += unit[best_c]
    current = score(current_runs)
    initial = current
    total = math.fsum(unit[c] for c in current_runs)
    passes = 0
    swaps = 0
    converged = False
    while passes < passes_allowed:
        passes += 1
        firsts: dict[int, int] = {}
        for position, c in enumerate(current_runs):
            firsts.setdefault(c, position)
        best = (current, -1, -1)
        for position in firsts.values():
            old = current_runs[position]
            for c in range(len(pool)):
                if c == old or total - unit[old] + unit[c] > limit + slack:
                    continue
                trial = list(current_runs)
                trial[position] = c
                value = score(trial)
                if value > best[0] + _TOLERANCE:
                    best = (value, position, c)
        if best[1] < 0:
            converged = True
            break
        total += unit[best[2]] - unit[current_runs[best[1]]]
        current_runs[best[1]] = best[2]
        current = best[0]
        swaps += 1
    tally: dict[int, int] = {}
    for c in current_runs:
        tally[c] = tally.get(c, 0) + 1
    chosen_points = tuple(pool[c] for c in sorted(tally))
    design = ExactDesign(chosen_points, tuple(tally[c] for c in sorted(tally)))
    lines = tuple(
        CostLine(pool[c], tally[c], unit[c], tally[c] * unit[c]) for c in sorted(tally)
    )
    reference = problem.d_optimal()
    efficiency = d_efficiency(design.as_approximate(), reference.design, scaled)
    shift = size * math.log(n)
    return BudgetedExchangeResult(
        design=design,
        log_det=current - shift,
        initial_log_det=initial - shift,
        cost_lines=lines,
        total_cost=math.fsum(line.subtotal for line in lines),
        budget=limit,
        d_efficiency=efficiency,
        reference_log_det=reference.log_det,
        passes=passes,
        swaps=swaps,
        converged=converged,
    )


# ---------------------------------------------------------------------------
# Sequential design
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SequentialChoice:
    """The next measurement chosen on a posterior.

    Args:
        index: Index of the chosen candidate.
        point: The chosen point.
        gain: Its expected information gain in nats.
        gains: Gain of every candidate (``-inf`` for excluded ones).

    Equation:
        [EQ-MEAS-DES-011].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """

    index: int
    point: Vector
    gain: float
    gains: tuple[float, ...]


@_equation("EQ-MEAS-DES-011")
def _prior(
    problem: MeasurementAwareDesignProblem,
    mean: Sequence[float] | None,
    covariance: Sequence[Sequence[float]],
) -> tuple[Vector, Matrix]:
    """Validate a Gaussian state against the basis length.

    References:
        [EQ-MEAS-DES-011]. No equation is evaluated.

    """
    p = len(as_vector(problem.basis(problem.candidates[0]), name="basis"))
    cov = symmetrize(as_matrix(covariance, name="covariance"), name="covariance")
    if len(cov) != p or any(len(row) != p for row in cov):
        raise ValueError("covariance must match the basis length")
    vec = tuple(0.0 for _ in range(p)) if mean is None else as_vector(mean, name="mean")
    if len(vec) != p:
        raise ValueError("mean must match the basis length")
    return vec, cov


@_equation("EQ-MEAS-DES-011")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 2.2, Eq. (3); Section 5.5, p. 290",
    review="locator_checked",
    relation="background",
    note=(
        "Gives information utility and sequential design context. The reading "
        "types and one-step acquisition procedure are local."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Sections 4 and 6, Theorem 2 and pp. 99-100 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Provides conditional information additivity and choosing by maximal "
        "expected gain. The budget, costs, candidate reading types and one-step "
        "rule are local."
    ),
)
@_scientific_method(
    "uncertis.next_measurement_choice",
    operation="measurement.design.next_reading_choice",
)
def next_measurement_choice(
    problem: MeasurementAwareDesignProblem,
    posterior_covariance: Sequence[Sequence[float]],
    *,
    excluded: Sequence[int] = (),
) -> SequentialChoice:
    """Choose the reading that maximizes the one-step information gain.

    For the reading ``y = a' theta + e``, ``e ~ N(0, s)`` and the posterior
    ``theta ~ N(m, S)`` the expected gain is ``1/2 ln(1 + a' S a / s)``; it
    does not depend on ``m``. Ties go to the lowest index.

    Args:
        problem: Candidates, basis ``a(x)`` and noise variance ``s(x)``.
        posterior_covariance: SPD current covariance ``S``.
        excluded: Candidate indices that may not be chosen.

    Returns:
        The choice and the gain of every candidate.

    Raises:
        ValueError: If the covariance does not match the basis or every
            candidate is excluded.

    Equation:
        [EQ-MEAS-DES-011].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    _, cov = _prior(problem, None, posterior_covariance)
    banned = set(excluded)
    gains: list[float] = []
    best = -1
    for i, point in enumerate(problem.candidates):
        if i in banned:
            gains.append(-math.inf)
            continue
        row = as_vector(problem.basis(point), name="basis value")
        variance = problem.variance_at(point)
        gain = 0.5 * math.log1p(dot(row, matvec(cov, row)) / variance)
        gains.append(gain)
        if best < 0 or gain > gains[best]:
            best = i
    if best < 0:
        raise ValueError("every candidate is excluded")
    return SequentialChoice(
        index=best,
        point=problem.candidates[best],
        gain=gains[best],
        gains=tuple(gains),
    )


@_equation("EQ-MEAS-DES-011")
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, p. 102 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Derives the posterior mean and variance for repeated scalar normal "
        "readings. The vector, arbitrary design-row rank-one update is not "
        "derived there."
    ),
)
@_scientific_method(
    "uncertis.linear_gaussian_posterior_update",
    operation="measurement.design.sequential_posterior_update",
)
def linear_gaussian_posterior_update(
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    row: Sequence[float],
    noise_variance: float,
    observation: float,
) -> tuple[Vector, Matrix]:
    """Update a Gaussian posterior with one linear reading.

    With ``g = S a``, ``c = s + a' S a`` and innovation ``y - a' m`` the
    posterior has mean ``m + g (y - a' m) / c`` and covariance
    ``S - g g' / c``.

    Args:
        mean: Current mean ``m``.
        covariance: Current SPD covariance ``S``.
        row: Observation row ``a``.
        noise_variance: Positive noise variance ``s``.
        observation: The reading ``y``.

    Returns:
        The updated mean and covariance.

    Raises:
        ValueError: If shapes disagree or the variance is not positive.

    Equation:
        [EQ-MEAS-DES-011].

    References:
        [REF-LINDLEY-1956].

    """
    m = as_vector(mean, name="mean")
    cov = as_matrix(covariance, name="covariance")
    a = as_vector(row, name="row")
    s = require_finite_real(noise_variance, name="noise_variance")
    y = require_finite_real(observation, name="observation")
    if len(cov) != len(m) or len(a) != len(m) or s <= 0.0:
        raise ValueError("shapes must agree and the noise variance be positive")
    g = matvec(cov, a)
    c = s + dot(a, g)
    innovation = y - dot(a, m)
    new_mean = tuple(m[i] + g[i] * innovation / c for i in range(len(m)))
    new_cov = symmetrize(
        tuple(
            tuple(cov[i][j] - g[i] * g[j] / c for j in range(len(m)))
            for i in range(len(m))
        ),
        name="posterior covariance",
    )
    return new_mean, new_cov


@dataclass(frozen=True)
class SequentialStep:
    """One step of a simulated sequential design.

    Args:
        index: Index of the chosen candidate.
        point: The chosen point.
        observation: The simulated reading.
        gain: Expected information gain of the step.
        posterior_mean: Posterior mean after the reading.
        posterior_covariance: Posterior covariance after the reading.

    Equation:
        [EQ-MEAS-DES-011].

    References:
        [REF-LINDLEY-1956].

    """

    index: int
    point: Vector
    observation: float
    gain: float
    posterior_mean: Vector
    posterior_covariance: Matrix


@dataclass(frozen=True)
class SequentialRun:
    """A simulated sequential design.

    Args:
        steps: The steps in order.
        total_gain: Sum of the step gains, equal to
            ``1/2 log det(S_0) - 1/2 log det(S_n)``.
        seed: Seed of the noise generator.

    Equation:
        [EQ-MEAS-DES-011].

    References:
        [REF-LINDLEY-1956].

    """

    steps: tuple[SequentialStep, ...]
    total_gain: float
    seed: int


@_equation("EQ-MEAS-DES-011")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.1-2.2 and 5.5",
    review="locator_checked",
    relation="background",
    note=(
        "Gives Gaussian updating and the distinction between fixed and "
        "sequential design. The simulation and metrology stopping choices are "
        "local."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Section 4, Theorem 2; Section 6, pp. 100-102 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives sequential gain and examples of Gaussian updating. The "
        "closed-loop simulation with a cost budget and two different "
        "observation protocols is local."
    ),
)
@_scientific_method(
    "uncertis.simulate_sequential_design",
    operation="measurement.design.sequential_design_simulation",
)
def simulate_sequential_design(
    problem: MeasurementAwareDesignProblem,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    truth: Sequence[float],
    steps: int,
    *,
    seed: int = 0,
    allow_repeats: bool = True,
) -> SequentialRun:
    """Simulate choose, read and update for a linear-Gaussian model.

    Each step takes the candidate of :func:`next_measurement_choice` on the
    current posterior, draws ``y = a' truth + sqrt(s) z`` from a generator
    seeded with ``seed`` and updates the posterior exactly. The posterior
    covariance does not depend on the readings, so the sequence of points is
    the same for every seed and truth; only the posterior mean and the
    readings change.

    Args:
        problem: Candidates, basis and noise variance.
        prior_mean: Prior mean.
        prior_covariance: SPD prior covariance.
        truth: The parameter vector generating the readings.
        steps: Number of readings, at least one.
        seed: Seed of the noise generator.
        allow_repeats: Whether a candidate may be used again.

    Returns:
        The simulated run.

    Raises:
        ValueError: If shapes disagree, ``steps`` is not positive, or repeats
            are forbidden and the candidates run out.

    Equation:
        [EQ-MEAS-DES-011].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    count = require_non_negative_integer(steps, name="steps")
    if count == 0:
        raise ValueError("steps must be positive")
    mean, cov = _prior(problem, prior_mean, prior_covariance)
    theta = as_vector(truth, name="truth")
    if len(theta) != len(mean):
        raise ValueError("truth must match the basis length")
    rng = random.Random(seed)
    used: list[int] = []
    log: list[SequentialStep] = []
    for _ in range(count):
        choice = next_measurement_choice(
            problem, cov, excluded=() if allow_repeats else tuple(used)
        )
        row = as_vector(problem.basis(choice.point), name="basis value")
        variance = problem.variance_at(choice.point)
        reading = dot(row, theta) + math.sqrt(variance) * rng.gauss(0.0, 1.0)
        mean, cov = linear_gaussian_posterior_update(mean, cov, row, variance, reading)
        used.append(choice.index)
        log.append(
            SequentialStep(
                index=choice.index,
                point=choice.point,
                observation=reading,
                gain=choice.gain,
                posterior_mean=mean,
                posterior_covariance=cov,
            )
        )
    return SequentialRun(
        steps=tuple(log),
        total_gain=math.fsum(step.gain for step in log),
        seed=seed,
    )
