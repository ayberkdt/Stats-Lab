"""Measurement-aware discrimination between linear-Gaussian models (experimental).

Status: experimental (research direction R-D of the measurement roadmap,
ADR-0163). Every public name in this module is experimental: names, return
types and defaults may change in any release. Nothing here claims a new
method; the criteria are the textbook T-optimality and expected
Kullback-Leibler (KL) divergence criteria evaluated on the *predictive*
distribution of the readings, so that sensor noise, a shared offset and the
quantizer are part of what is being discriminated.

Setting. Model ``k`` predicts the ``n`` readings at design points
``x_1, ..., x_n`` as ``y = F_k theta_k + b 1 + e`` with features
``F_k = [f_k(x_i)]``, a Gaussian prior ``theta_k ~ N(m_k, S_k)`` (a zero
``S_k`` means known parameters), independent noise ``e ~ N(0, R)`` with
``R = diag(s_i^2)`` and an offset ``b ~ N(0, tau^2)`` shared by every reading
and by both models (EQ-MEAS-DISC-001). The predictive law is
``N(F_k m_k, F_k S_k F_k' + R + tau^2 1 1')``.

Criteria (EQ-MEAS-DISC-001, EQ-MEAS-DISC-002). The expected KL divergence
``D(N_a || N_b)`` between the two predictive laws is the expected
log-likelihood ratio when model ``a`` is true. For known parameters and
equal covariances it equals ``1/2 sum_i (eta_a(x_i) - eta_b(x_i))^2 / s_i^2``;
minimizing it over the parameters of ``b`` gives the T-optimality criterion
``T = min_theta sum_i w_i (eta_a(x_i) - f_b(x_i)' theta)^2 / s_i^2``
for design weights ``w_i``, in closed form from the weighted normal
equations. The criterion scores discrimination only: nothing here ties it
to the precision of either model's parameters, so a design chosen for
discrimination must be checked separately for parameter estimation.

Shared offset (EQ-MEAS-DISC-003). Two models that differ by a constant shift
``delta`` in every reading have, with ``n`` readings, the divergence
``n delta^2 / (2 (s^2 + n tau^2))``, which saturates at ``delta^2 / (2 tau^2)``:
repeats cannot discriminate what the offset can absorb.

Quantization (EQ-MEAS-DISC-004). One reading stored as a code of a uniform
quantizer with step ``h`` has code probabilities ``P_a(k)`` and ``P_b(k)``;
the divergence of the codes ``sum_k P_a ln (P_a / P_b)`` never exceeds the
analog divergence (data processing), and the Bayes probability of correct
selection with equal priors is ``1/2 sum_k max(P_a(k), P_b(k))``.

Selection (EQ-MEAS-DISC-005). With equal priors the Bayes rule picks the
model with the larger marginal likelihood. For equal predictive covariances
the probability of correct selection is ``Phi(d / 2)`` with ``d`` the
Mahalanobis distance of the predictive means; in general it is estimated by
seeded simulation with its Monte Carlo standard error.

References:
    [REF-COVER-THOMAS-2006], [REF-ATKINSON-DONEV-TOBIAS-2007],
    [REF-LINDLEY-1956], [REF-PUKELSHEIM-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement
from statistics import NormalDist
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number, seeded_generator
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement.design.metrology.budgeted_sequential import _bin_probability
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    cholesky_semidefinite,
    solve_lower,
    solve_spd,
)
from uncertis.stats.information import kl_multivariate_normal

__all__ = [
    "DiscriminationDesign",
    "DiscriminationModel",
    "DiscriminationScore",
    "PredictiveLaw",
    "QuantizedDiscrimination",
    "SelectionEstimate",
    "TCriterion",
    "best_discriminating_design",
    "constant_shift_divergence",
    "discrimination_score",
    "gaussian_selection_probability",
    "predictive_law",
    "quantized_discrimination",
    "simulate_correct_selection",
    "t_criterion",
]

Criterion = Literal["symmetric", "ab", "ba"]
NoiseSpec = float | Sequence[float]

_MAX_DESIGNS = 200_000
_MAX_CODES = 2_000_000


# ---------------------------------------------------------------------------
# Models and predictive laws
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscriminationModel:
    """One linear-in-parameters candidate model with a Gaussian prior.

    Status: experimental (ADR-0163).

    Args:
        name: Label used in reports.
        features: Map from a design point ``x`` to the feature vector
            ``f(x)`` of the model.
        prior_mean: Prior mean ``m`` of the parameters.
        prior_covariance: Symmetric positive-semidefinite prior covariance
            ``S``; the zero matrix means known parameters.

    Equation:
        [EQ-MEAS-DISC-001].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-LINDLEY-1956].

    """

    name: str
    features: Callable[[float], Sequence[float]]
    prior_mean: Vector
    prior_covariance: Matrix

    @_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the prior and store it as immutable tuples.

        Raises:
            ValueError: If the prior is not a finite vector with a symmetric
                positive-semidefinite covariance of matching size.

        References:
            [REF-ATKINSON-DONEV-TOBIAS-2007]. No equation is evaluated.

        """
        mean = as_vector(self.prior_mean, name="prior_mean")
        cov = as_matrix(self.prior_covariance, name="prior_covariance")
        size = len(mean)
        if size == 0 or len(cov) != size or any(len(r) != size for r in cov):
            raise ValueError("prior_covariance must match prior_mean in size")
        scale = max((abs(v) for r in cov for v in r), default=0.0) + 1.0
        for i in range(size):
            for j in range(i):
                if abs(cov[i][j] - cov[j][i]) > 1e-12 * scale:
                    raise ValueError("prior_covariance must be symmetric")
        cholesky_semidefinite(cov)
        object.__setattr__(self, "prior_mean", mean)
        object.__setattr__(self, "prior_covariance", cov)


@dataclass(frozen=True)
class PredictiveLaw:
    """Gaussian predictive law of the readings at a design.

    Status: experimental (ADR-0163).

    Args:
        mean: ``F m``.
        covariance: ``F S F' + R + tau^2 1 1'``.

    Equation:
        [EQ-MEAS-DISC-001].

    References:
        [REF-LINDLEY-1956].

    """

    mean: Vector
    covariance: Matrix


@_equation("EQ-MEAS-DISC-001")
def _points(points: Sequence[float]) -> tuple[float, ...]:
    """Validate a non-empty list of finite design points.

    Returns:
        The points as floats.

    Raises:
        ValueError: If the list is empty or a point is not finite.

    References:
        [EQ-MEAS-DISC-001]. No equation is evaluated.

    """
    out = tuple(require_finite_real(x, name="point") for x in points)
    if not out:
        raise ValueError("at least one design point is required")
    return out


@_equation("EQ-MEAS-DISC-001")
def _noise(noise_sd: NoiseSpec, size: int) -> tuple[float, ...]:
    """Expand a scalar or per-point noise standard deviation.

    Returns:
        One positive standard deviation per point.

    Raises:
        ValueError: If a value is not positive and finite or the length
            disagrees with the number of points.

    References:
        [EQ-MEAS-DISC-001]. No equation is evaluated.

    """
    if isinstance(noise_sd, int | float):
        values: tuple[float, ...] = (float(noise_sd),) * size
    else:
        values = tuple(float(v) for v in noise_sd)
        if len(values) != size:
            raise ValueError("noise_sd must have one value per design point")
    if any(not math.isfinite(v) or v <= 0.0 for v in values):
        raise ValueError("noise_sd must be positive and finite")
    return values


@_equation("EQ-MEAS-DISC-003")
def _offset_sd(value: float) -> float:
    """Validate the shared-offset standard deviation (zero allowed).

    References:
        [EQ-MEAS-DISC-003]. No equation is evaluated.

    """
    tau = require_finite_real(value, name="shared_offset_sd")
    if tau < 0.0:
        raise ValueError("shared_offset_sd must not be negative")
    return tau


@_equation("EQ-MEAS-DISC-001")
def _feature_rows(model: DiscriminationModel, xs: Sequence[float]) -> Matrix:
    """Return the design matrix ``F`` of a model at the points.

    Raises:
        ValueError: If a feature vector has the wrong length.

    References:
        [EQ-MEAS-DISC-001]. No equation is evaluated.

    """
    size = len(model.prior_mean)
    rows = tuple(as_vector(model.features(x), name="features") for x in xs)
    if any(len(r) != size for r in rows):
        raise ValueError("feature vectors must match the prior size")
    return rows


@_equation("EQ-MEAS-DISC-001")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source(
    "REF-LINDLEY-1956",
    where=(
        "Section 3, Eq. (1); Section 6, scalar Gaussian example, p. 99 (1959 "
        "Russian translation)"
    ),
    review="locator_checked",
    relation="background",
    note=(
        "Gives prior-predictive marginalization and the Gaussian variance sum. "
        "The multiple measurement rows and shared-noise terms are "
        "model-specific."
    ),
)
@_scientific_method(
    "uncertis.predictive_law", operation="measurement.design.predictive_distribution"
)
def predictive_law(
    model: DiscriminationModel,
    points: Sequence[float],
    noise_sd: NoiseSpec,
    *,
    shared_offset_sd: float = 0.0,
) -> PredictiveLaw:
    """Return the Gaussian predictive law of the readings at a design.

    Status: experimental (ADR-0163).

    Args:
        model: Candidate model.
        points: Design points (repeats allowed).
        noise_sd: Independent noise standard deviation, one value or one
            per point.
        shared_offset_sd: Standard deviation ``tau`` of the offset shared by
            every reading; zero for none.

    Returns:
        Mean ``F m`` and covariance ``F S F' + R + tau^2 1 1'``.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-DISC-001].

    References:
        [REF-LINDLEY-1956], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    xs = _points(points)
    sds = _noise(noise_sd, len(xs))
    tau2 = _offset_sd(shared_offset_sd) ** 2
    rows = _feature_rows(model, xs)
    cov = model.prior_covariance
    size = len(model.prior_mean)
    mean = tuple(
        math.fsum(a * b for a, b in zip(r, model.prior_mean, strict=True)) for r in rows
    )
    projected = tuple(
        tuple(math.fsum(cov[a][b] * r[b] for b in range(size)) for a in range(size))
        for r in rows
    )
    n = len(xs)
    out: list[tuple[float, ...]] = []
    for i in range(n):
        line: list[float] = []
        for j in range(n):
            value = math.fsum(a * b for a, b in zip(rows[i], projected[j], strict=True))
            value += tau2
            if i == j:
                value += sds[i] ** 2
            line.append(value)
        out.append(tuple(line))
    return PredictiveLaw(mean=mean, covariance=tuple(out))


# ---------------------------------------------------------------------------
# Expected KL criterion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscriminationScore:
    """Expected KL divergences between two predictive laws.

    Status: experimental (ADR-0163).

    Args:
        kl_ab: ``D(N_a || N_b)``, the expected log-likelihood ratio when
            model ``a`` is true (nats).
        kl_ba: ``D(N_b || N_a)``.
        symmetric: ``(kl_ab + kl_ba) / 2``.

    Equation:
        [EQ-MEAS-DISC-001].

    References:
        [REF-COVER-THOMAS-2006].

    """

    kl_ab: float
    kl_ba: float
    symmetric: float


@_equation("EQ-MEAS-DISC-001")
@_source("REF-COVER-THOMAS-2006", where="Section 8.5", relation="background")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "After averaging over a prior, the source compares posterior and prior "
        "information for a single experiment. This function instead takes "
        "directional KL between two model-predictive Gaussian laws."
    ),
)
@_scientific_method(
    "uncertis.discrimination_score", operation="measurement.design.model_discrimination"
)
def discrimination_score(
    model_a: DiscriminationModel,
    model_b: DiscriminationModel,
    points: Sequence[float],
    noise_sd: NoiseSpec,
    *,
    shared_offset_sd: float = 0.0,
) -> DiscriminationScore:
    """Return the expected KL divergences between the predictive laws.

    Status: experimental (ADR-0163).

    Args:
        model_a: First candidate model.
        model_b: Second candidate model.
        points: Design points (repeats allowed).
        noise_sd: Independent noise standard deviation(s).
        shared_offset_sd: Shared-offset standard deviation.

    Returns:
        Both directed divergences and their mean.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-DISC-001].

    References:
        [REF-COVER-THOMAS-2006, Section 8.5], [REF-LINDLEY-1956].

    """
    law_a = predictive_law(model_a, points, noise_sd, shared_offset_sd=shared_offset_sd)
    law_b = predictive_law(model_b, points, noise_sd, shared_offset_sd=shared_offset_sd)
    kl_ab = kl_multivariate_normal(
        law_a.mean, law_a.covariance, law_b.mean, law_b.covariance
    )
    kl_ba = kl_multivariate_normal(
        law_b.mean, law_b.covariance, law_a.mean, law_a.covariance
    )
    return DiscriminationScore(
        kl_ab=kl_ab, kl_ba=kl_ba, symmetric=0.5 * (kl_ab + kl_ba)
    )


@_equation("EQ-MEAS-DISC-003")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.constant_shift_divergence",
    operation="measurement.design.model_discrimination",
)
def constant_shift_divergence(
    delta: float, n_readings: int, noise_sd: float, shared_offset_sd: float = 0.0
) -> float:
    """Return the divergence between models that differ by a constant shift.

    Status: experimental (ADR-0163).

    ``n delta^2 / (2 (s^2 + n tau^2))`` for ``n`` readings with independent
    noise ``s`` and a shared offset ``tau``; it tends to ``delta^2 / (2 tau^2)``
    as ``n`` grows when ``tau > 0``.

    Args:
        delta: Difference of the predicted means, equal in every reading.
        n_readings: Number of readings, at least one.
        noise_sd: Independent noise standard deviation ``s``.
        shared_offset_sd: Shared-offset standard deviation ``tau``.

    Returns:
        The divergence in nats (equal in both directions).

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-DISC-003].

    References:
        [REF-COVER-THOMAS-2006], [REF-PUKELSHEIM-2006].

    """
    d = require_finite_real(delta, name="delta")
    n = require_non_negative_integer(n_readings, name="n_readings")
    s = require_finite_real(noise_sd, name="noise_sd")
    tau = _offset_sd(shared_offset_sd)
    if n < 1 or s <= 0.0:
        raise ValueError("n_readings and noise_sd must be positive")
    return n * d * d / (2.0 * (s * s + n * tau * tau))


# ---------------------------------------------------------------------------
# T-optimality
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TCriterion:
    """The T-optimality criterion of a design for one true and one rival model.

    Status: experimental (ADR-0163).

    Args:
        value: ``min_theta sum_i w_i (eta(x_i) - f(x_i)' theta)^2 / s_i^2``.
        parameters: The minimizing parameters of the rival model.
        residuals: ``eta(x_i) - f(x_i)' theta*`` at the points.

    Equation:
        [EQ-MEAS-DISC-002].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    value: float
    parameters: Vector
    residuals: Vector


@_equation("EQ-MEAS-DISC-002")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.t_criterion", operation="measurement.design.model_discrimination"
)
def t_criterion(
    truth: Callable[[float], float],
    rival_features: Callable[[float], Sequence[float]],
    points: Sequence[float],
    noise_sd: NoiseSpec,
    *,
    weights: Sequence[float] | None = None,
) -> TCriterion:
    """Return the T-optimality criterion of a design in closed form.

    Status: experimental (ADR-0163).

    The rival model is linear in its parameters, so the inner minimization
    is weighted least squares, ``theta* = (F' W F)^-1 F' W eta`` with
    ``W = diag(w_i / s_i^2)``. For ``n`` readings with equal weights
    ``1/n`` the divergence of the true law from the best-fitting rival is
    ``n T / 2``.

    Args:
        truth: Mean response ``eta(x)`` of the true model.
        rival_features: Feature map of the rival model.
        points: Design points; repeats are allowed.
        noise_sd: Noise standard deviation(s).
        weights: Design weights, positive and summing to one; equal weights
            by default.

    Returns:
        The criterion value, the minimizing parameters and the residuals.

    Raises:
        ValueError: If an input is invalid or the rival is not identifiable
            at the points (singular normal equations).

    Equation:
        [EQ-MEAS-DISC-002].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-COVER-THOMAS-2006].

    """
    xs = _points(points)
    n = len(xs)
    sds = _noise(noise_sd, n)
    if weights is None:
        w = (1.0 / n,) * n
    else:
        w = tuple(require_finite_real(v, name="weight") for v in weights)
        if len(w) != n or any(v <= 0.0 for v in w):
            raise ValueError("weights must be positive, one per point")
        if abs(math.fsum(w) - 1.0) > 1e-12:
            raise ValueError("weights must sum to one")
    rows = tuple(as_vector(rival_features(x), name="features") for x in xs)
    size = len(rows[0])
    if size == 0 or any(len(r) != size for r in rows):
        raise ValueError("feature vectors must share a positive length")
    eta = tuple(require_finite_real(truth(x), name="truth") for x in xs)
    prec = tuple(wi / (s * s) for wi, s in zip(w, sds, strict=True))
    gram = tuple(
        tuple(
            math.fsum(prec[i] * rows[i][a] * rows[i][b] for i in range(n))
            for b in range(size)
        )
        for a in range(size)
    )
    rhs = tuple(
        math.fsum(prec[i] * rows[i][a] * eta[i] for i in range(n)) for a in range(size)
    )
    theta = solve_spd(gram, rhs)
    fitted = tuple(
        math.fsum(a * b for a, b in zip(r, theta, strict=True)) for r in rows
    )
    residuals = tuple(e - f for e, f in zip(eta, fitted, strict=True))
    value = math.fsum(p * r * r for p, r in zip(prec, residuals, strict=True))
    return TCriterion(value=value, parameters=tuple(theta), residuals=residuals)


# ---------------------------------------------------------------------------
# Design search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscriminationDesign:
    """The design that maximizes a discrimination criterion on a grid.

    Status: experimental (ADR-0163).

    Args:
        points: The chosen points, in candidate order (repeats allowed).
        value: The maximized criterion.
        score: Both divergences at the chosen design.
        criterion: ``"symmetric"``, ``"ab"`` or ``"ba"``.
        n_evaluated: Number of designs evaluated (all multisets).

    Equation:
        [EQ-MEAS-DISC-001].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    points: tuple[float, ...]
    value: float
    score: DiscriminationScore
    criterion: str
    n_evaluated: int


@_equation("EQ-MEAS-DISC-001")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-COVER-THOMAS-2006", where="Section 8.5", relation="background")
@_scientific_method(
    "uncertis.best_discriminating_design",
    operation="measurement.design.model_discrimination",
)
def best_discriminating_design(
    model_a: DiscriminationModel,
    model_b: DiscriminationModel,
    candidates: Sequence[float],
    n_runs: int,
    noise_sd: float,
    *,
    shared_offset_sd: float = 0.0,
    criterion: Criterion = "symmetric",
    max_designs: int = _MAX_DESIGNS,
) -> DiscriminationDesign:
    """Return the exact-design maximizer of the expected KL criterion.

    Status: experimental (ADR-0163).

    Every multiset of ``n_runs`` candidates is evaluated, so the result is
    exact on the grid; ties go to the first multiset in candidate order.
    The criterion scores discrimination only; it says nothing about the
    precision of either model's parameters.

    Args:
        model_a: First candidate model.
        model_b: Second candidate model.
        candidates: Distinct candidate points.
        n_runs: Number of readings, at least one.
        noise_sd: Independent noise standard deviation (one value).
        shared_offset_sd: Shared-offset standard deviation.
        criterion: ``"symmetric"`` (mean of both divergences), ``"ab"`` or
            ``"ba"``.
        max_designs: Largest number of multisets allowed.

    Returns:
        The best design with its divergences.

    Raises:
        ValueError: If an input is invalid or more than ``max_designs``
            multisets would be enumerated.

    Equation:
        [EQ-MEAS-DISC-001].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-COVER-THOMAS-2006].

    """
    integer_at_least(max_designs, "max_designs", 0)
    grid = _points(candidates)
    if len(set(grid)) != len(grid):
        raise ValueError("candidates must be distinct")
    runs = require_non_negative_integer(n_runs, name="n_runs")
    if runs < 1:
        raise ValueError("n_runs must be at least one")
    if criterion not in ("symmetric", "ab", "ba"):
        raise ValueError("criterion must be 'symmetric', 'ab' or 'ba'")
    count = math.comb(len(grid) + runs - 1, runs)
    if count > max_designs:
        raise ValueError(f"{count} designs exceed max_designs = {max_designs}")
    best: tuple[float, tuple[float, ...], DiscriminationScore] | None = None
    for combo in combinations_with_replacement(range(len(grid)), runs):
        pts = tuple(grid[i] for i in combo)
        score = discrimination_score(
            model_a, model_b, pts, noise_sd, shared_offset_sd=shared_offset_sd
        )
        value = {"symmetric": score.symmetric, "ab": score.kl_ab, "ba": score.kl_ba}[
            criterion
        ]
        if best is None or value > best[0]:
            best = (value, pts, score)
    assert best is not None
    return DiscriminationDesign(
        points=best[1],
        value=best[0],
        score=best[2],
        criterion=criterion,
        n_evaluated=count,
    )


# ---------------------------------------------------------------------------
# Probability of correct selection
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DISC-005")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The paper discusses comparing experiments through decision rules, but "
        "no equal-covariance Gaussian Bayes classification probability with "
        "model priors was located."
    ),
)
@_scientific_method(
    "uncertis.gaussian_selection_probability",
    operation="measurement.design.correct_selection_probability",
)
def gaussian_selection_probability(
    mean_a: Sequence[float],
    mean_b: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> float:
    """Return the Bayes probability of correct selection for equal covariances.

    Status: experimental (ADR-0163).

    With equal priors and predictive laws ``N(mu_a, S)`` and ``N(mu_b, S)``
    the Bayes rule is the likelihood-ratio rule and the probability of
    selecting the true model is ``Phi(d / 2)``,
    ``d^2 = (mu_a - mu_b)' S^-1 (mu_a - mu_b)``.

    Args:
        mean_a: Predictive mean of model ``a``.
        mean_b: Predictive mean of model ``b``.
        covariance: Common symmetric positive-definite covariance.

    Returns:
        A probability in ``[1/2, 1)``.

    Raises:
        ValueError: If the sizes disagree or the covariance is not SPD.

    Equation:
        [EQ-MEAS-DISC-005].

    References:
        [REF-COVER-THOMAS-2006], [REF-LINDLEY-1956].

    """
    ma = as_vector(mean_a, name="mean_a")
    mb = as_vector(mean_b, name="mean_b")
    cov = as_matrix(covariance, name="covariance")
    if len(ma) != len(mb) or len(cov) != len(ma):
        raise ValueError("means and covariance must share one dimension")
    diff = tuple(a - b for a, b in zip(ma, mb, strict=True))
    z = solve_lower(cholesky(cov), diff)
    distance = math.sqrt(math.fsum(v * v for v in z))
    return NormalDist().cdf(0.5 * distance)


@dataclass(frozen=True)
class SelectionEstimate:
    """Simulated probability of correct model selection.

    Status: experimental (ADR-0163).

    Args:
        probability: ``(p_a + p_b) / 2`` with equal priors.
        mcse: Monte Carlo standard error of ``probability``.
        p_a: Fraction of simulations from ``a`` that select ``a``.
        p_b: Fraction of simulations from ``b`` that select ``b``.
        n_simulations: Replications per true model.
        seed: Seed of the generator.

    Equation:
        [EQ-MEAS-DISC-005].

    References:
        [REF-COVER-THOMAS-2006].

    """

    probability: float
    mcse: float
    p_a: float
    p_b: float
    n_simulations: int
    seed: int


@_equation("EQ-MEAS-DISC-005")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The decision-rule discussion does not specify the simulated two-model "
        "MAP hit rate and uncertainty calculation implemented here."
    ),
)
@_scientific_method(
    "uncertis.simulate_correct_selection",
    operation="measurement.design.model_discrimination",
)
def simulate_correct_selection(
    model_a: DiscriminationModel,
    model_b: DiscriminationModel,
    points: Sequence[float],
    noise_sd: NoiseSpec,
    *,
    shared_offset_sd: float = 0.0,
    n_simulations: int = 2000,
    seed: int = 0,
) -> SelectionEstimate:
    """Estimate the probability of selecting the true model by simulation.

    Status: experimental (ADR-0163).

    Readings are drawn from the predictive law of each model in turn, the
    model with the larger marginal likelihood is selected (equal priors) and
    the fraction of correct selections is reported with its Monte Carlo
    standard error. It is an independent check, not an expected value.

    Args:
        model_a: First candidate model.
        model_b: Second candidate model.
        points: Design points.
        noise_sd: Independent noise standard deviation(s).
        shared_offset_sd: Shared-offset standard deviation.
        n_simulations: Replications per true model, at least one.
        seed: Seed of the generator.

    Returns:
        The estimate with its standard error.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-DISC-005].

    References:
        [REF-COVER-THOMAS-2006], [REF-LINDLEY-1956].

    """
    n_sim = require_non_negative_integer(n_simulations, name="n_simulations")
    if n_sim < 1:
        raise ValueError("n_simulations must be at least one")
    laws = (
        predictive_law(model_a, points, noise_sd, shared_offset_sd=shared_offset_sd),
        predictive_law(model_b, points, noise_sd, shared_offset_sd=shared_offset_sd),
    )
    lowers = tuple(cholesky(law.covariance) for law in laws)
    log_norm = tuple(
        math.fsum(math.log(lw[i][i]) for i in range(len(lw))) for lw in lowers
    )
    rng = seeded_generator(seed)
    size = len(laws[0].mean)

    def log_density(index: int, y: Sequence[float]) -> float:
        """Return the log density of the readings under one model.

        References:
            [EQ-MEAS-DISC-005]. Gaussian log density up to a shared constant.

        """
        centred = tuple(a - b for a, b in zip(y, laws[index].mean, strict=True))
        z = solve_lower(lowers[index], centred)
        return -0.5 * math.fsum(v * v for v in z) - log_norm[index]

    correct = [0, 0]
    for truth in (0, 1):
        lower = lowers[truth]
        for _ in range(n_sim):
            z = [rng.gauss(0.0, 1.0) for _ in range(size)]
            y = tuple(
                laws[truth].mean[i]
                + math.fsum(lower[i][j] * z[j] for j in range(i + 1))
                for i in range(size)
            )
            chosen = 0 if log_density(0, y) > log_density(1, y) else 1
            correct[truth] += chosen == truth
    p_a, p_b = correct[0] / n_sim, correct[1] / n_sim
    var = (p_a * (1.0 - p_a) + p_b * (1.0 - p_b)) / n_sim
    return SelectionEstimate(
        probability=0.5 * (p_a + p_b),
        mcse=0.5 * math.sqrt(var),
        p_a=p_a,
        p_b=p_b,
        n_simulations=n_sim,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantizedDiscrimination:
    """Discriminability of two means from one quantized reading.

    Status: experimental (ADR-0163).

    Args:
        step: Quantization step.
        analog_kl: ``(mu_a - mu_b)^2 / (2 s^2)``, the divergence of the
            unquantized readings.
        quantized_kl_ab: ``sum_k P_a(k) ln (P_a(k) / P_b(k))`` over the codes.
        quantized_kl_ba: The reverse divergence.
        retained_fraction: ``quantized_kl_ab / analog_kl`` (at most one).
        analog_correct_selection: ``Phi(|mu_a - mu_b| / (2 s))``.
        quantized_correct_selection: ``1/2 sum_k max(P_a(k), P_b(k))``.

    Equation:
        [EQ-MEAS-DISC-004].

    References:
        [REF-COVER-THOMAS-2006].

    """

    step: float
    analog_kl: float
    quantized_kl_ab: float
    quantized_kl_ba: float
    retained_fraction: float
    analog_correct_selection: float
    quantized_correct_selection: float


@_equation("EQ-MEAS-DISC-004")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The source compares noisier randomized experiments, but does not give "
        "the uniform quantizer's bin probabilities or KL between two quantized "
        "predictive laws."
    ),
)
@_scientific_method(
    "uncertis.quantized_discrimination",
    operation="measurement.design.model_discrimination",
)
def quantized_discrimination(
    mean_a: float,
    mean_b: float,
    sigma: float,
    step: float,
    *,
    offset: float = 0.0,
    code_min: int | None = None,
    code_max: int | None = None,
    tail_sigmas: float = 12.0,
) -> QuantizedDiscrimination:
    """Return how a uniform quantizer reduces the discrimination of two means.

    Status: experimental (ADR-0163).

    Code ``k`` covers ``[offset + (k - 1/2) step, offset + (k + 1/2) step)``;
    codes at ``code_min`` and ``code_max`` extend to minus and plus infinity.
    The sum runs over the codes within ``tail_sigmas`` standard deviations of
    either mean, whose neglected mass is below ``1e-30`` at the default.

    Args:
        mean_a: Analog mean under model ``a``.
        mean_b: Analog mean under model ``b``.
        sigma: Positive noise standard deviation, equal under both models.
        step: Positive quantization step.
        offset: Value of code zero.
        code_min: Lowest code, or ``None`` for no lower clipping.
        code_max: Highest code, or ``None`` for no upper clipping.
        tail_sigmas: Half width of the summed range in standard deviations.

    Returns:
        The analog and quantized divergences and selection probabilities.

    Raises:
        ValueError: If an input is invalid or more than two million codes
            would be summed.

    Equation:
        [EQ-MEAS-DISC-004].

    References:
        [REF-COVER-THOMAS-2006], [REF-LINDLEY-1956].

    """
    if code_min is not None:
        known_number(code_min, "code_min")
    if code_max is not None:
        known_number(code_max, "code_max")
    ma = require_finite_real(mean_a, name="mean_a")
    mb = require_finite_real(mean_b, name="mean_b")
    s = require_finite_real(sigma, name="sigma")
    h = require_finite_real(step, name="step")
    o = require_finite_real(offset, name="offset")
    reach = require_finite_real(tail_sigmas, name="tail_sigmas")
    if s <= 0.0 or h <= 0.0 or reach <= 0.0:
        raise ValueError("sigma, step and tail_sigmas must be positive")
    if code_min is not None and code_max is not None and code_min > code_max:
        raise ValueError("code_min must not exceed code_max")
    low = math.floor((min(ma, mb) - reach * s - o) / h + 0.5)
    high = math.ceil((max(ma, mb) + reach * s - o) / h - 0.5)
    if code_min is not None:
        low = max(low, code_min)
    if code_max is not None:
        high = min(high, code_max)
    if high < low:
        low = high = code_min if code_min is not None else (code_max or 0)
    if high - low + 1 > _MAX_CODES:
        raise ValueError("step is too small relative to sigma for an exact sum")
    kl_ab: list[float] = []
    kl_ba: list[float] = []
    best: list[float] = []
    for k in range(low, high + 1):
        lower = -math.inf if k == code_min else o + (k - 0.5) * h
        upper = math.inf if k == code_max else o + (k + 0.5) * h
        pa = _bin_probability((lower - ma) / s, (upper - ma) / s)
        pb = _bin_probability((lower - mb) / s, (upper - mb) / s)
        best.append(max(pa, pb))
        if pa > 0.0:
            kl_ab.append(math.inf if pb <= 0.0 else pa * math.log(pa / pb))
        if pb > 0.0:
            kl_ba.append(math.inf if pa <= 0.0 else pb * math.log(pb / pa))
    analog = (ma - mb) ** 2 / (2.0 * s * s)
    quantized_ab = max(math.fsum(kl_ab), 0.0)
    return QuantizedDiscrimination(
        step=h,
        analog_kl=analog,
        quantized_kl_ab=quantized_ab,
        quantized_kl_ba=max(math.fsum(kl_ba), 0.0),
        retained_fraction=quantized_ab / analog if analog > 0.0 else 1.0,
        analog_correct_selection=NormalDist().cdf(abs(ma - mb) / (2.0 * s)),
        quantized_correct_selection=0.5 * math.fsum(best),
    )
