"""Joint measurement-and-calibration design and dynamic observability.

Three research directions of the measurement roadmap (R-A, R-B and R-C),
restricted to the exactly solvable linear-Gaussian case. Each result is a closed form or
an exact stacked computation, checked against a brute-force route. Nothing
here claims a new method: the pieces are textbook Bayesian linear-Gaussian
design and Fisher information, put side by side so that the questions "when
does buying calibration beat repeating the measurement?" and "when does a
finite sensor bandwidth hide a direction that the ideal sensor sees?" have
checkable answers.

R-A, repeats against calibration (EQ-MEAS-DES-018 to EQ-MEAS-DES-020). The
readings are ``y_i = theta + a b + e_i`` (``n`` of them, ``e_i ~ N(0, r)``)
and the calibration readings are ``c_j = h b + d_j`` (``k`` of them,
``d_j ~ N(0, r_c)``), with ``theta ~ N(m, v)`` and a shared nuisance
``b ~ N(0, s)``. A shared offset has ``a = h = 1``; a gain error ``b`` of a
sensor read at a known nominal signal ``x`` has ``a = x`` and calibration
against a reference of known value ``x_ref`` has ``h = x_ref``. The mean of
the readings, corrected by the calibration, is sufficient for ``theta`` and
has the effective variance ``r_eff = r / n + s_k`` with
``s_k = 1 / (1 / (a^2 s) + k h^2 / (a^2 r_c))``. The information gain, the
posterior variance of ``theta`` and the value of information are all
monotone functions of ``r_eff``, which gives:

- saturation: repeats cannot push ``r_eff`` below the floor ``s_k``;
- a calibration beats a repeat exactly when ``n (n + 1) > K`` with a closed
  form ``K`` (a crossover in the number of repeats);
- under a linear cost the continuous optimum buys no calibration up to a
  critical budget ``sqrt(r r_c c_r c_c) / (a^2 s)`` and a derived share of
  calibration above it; the integer optimum is found exactly.

R-B, a state-space model with a sensor lag (EQ-MEAS-DES-021 to
EQ-MEAS-DES-023). The stacked observations of a linear Gaussian state-space
model with an unknown initial state and a shared offset are Gaussian with a
mean linear in the unknowns, so the Fisher information is
``J' C^-1 J`` exactly, with the offset either an unknown constant (Schur
complement) or marginalized (``C + s 1 1'``). A first-order sensor lag is an
augmented state, so a lagged system is the same object with one more state.
A time-domain criterion (D, A or c) ranks sampling schedules exactly on a
small candidate set, and the infinite-horizon information of a decaying mode
seen through the lag has a closed form that equals the frequency-domain
(Parseval) integral of the squared transfer function.

R-C, measured behaviour of gain estimators (EQ-MEAS-DES-024 to EQ-MEAS-DES-026). The
nested Monte Carlo estimator of the expected information gain and the Laplace value of
:mod:`uncertis.measurement.design.metrology.gain_estimators` are run on a
linear-Gaussian design whose gain is known exactly. Over seeded replications the bias,
the variance, the mean squared error and the mean squared error times the forward-model
evaluations (the cost-normalized error) are reported for several inner and outer
budgets, a log-log slope describes how a measured quantity changes with a budget, and
the probability that an estimator orders two designs as the closed forms do is estimated
by replication. These are measurements at stated budgets and seeds. They are not rate
theorems. The source read for the nested estimator, Rainforth et al. (2018), states a
mean-squared-error bound of order ``1 / N + 1 / M`` for a Lipschitz ``f`` (Theorem 1)
and a tighter bound with a term of order ``1 / M^2`` when ``f`` is twice continuously
differentiable (Theorem 3, printed bound (8), whose constants are garbled in the text
extraction that was read). The logarithm of the gain is neither Lipschitz nor bounded in
its second derivative on ``(0, inf)``, so the stated assumptions do not formally cover
it; a measured slope is compared with the stated order, not derived from it.

Main entry points:
    ``SharedNuisanceModel``, ``design_information``: effective variance,
        gain and posterior variance of ``n`` repeats and ``k`` calibrations.
    ``repeats_for_information_fraction``: saturation of repeats.
    ``compare_marginal_purchase``: calibration against one more repeat.
    ``optimal_budget_split``: the best split under a linear cost.
    ``normal_preposterior_evsi``, ``evaluate_design_value``,
    ``optimal_net_value_design``: value of information of a design.
    ``LinearStateSpaceModel``, ``with_first_order_sensor``,
    ``state_space_fisher_information``: stacked Fisher information.
    ``best_sampling_times``: exact sampling design by a time-domain
        criterion.
    ``state_space_negative_log_likelihood``: the likelihood to hand to the
        profile-likelihood adapter.
    ``lagged_modal_information``, ``lagged_modal_information_spectral``:
        infinite-horizon information of a mode seen through the lag, in the
        time and the frequency domain.
    ``eig_budget_study``: bias, variance, mean squared error and
        cost-normalized error of the nested or Laplace gain estimate.
    ``log_log_slope``: measured log-log slope of a quantity against a budget.
    ``design_ranking_probability``: probability that an estimator ranks two
        designs correctly.

Assumptions:
    Scalar quantity of interest with a normal prior, a shared nuisance that
    is normal and independent of it, independent reading and calibration
    noise, a linear-Gaussian state-space model with known transition,
    observation row and noise levels, an unknown initial state, and a sensor
    that starts at rest.

Common pitfalls:
    - The calibration readings carry no information about ``theta`` alone;
      the saturation and crossover results hold for a nuisance that is
      shared by every reading and independent of ``theta``.
    - The optimal continuous split is a relaxation. Use the integer split
      that the same function returns for an actual purchase.
    - A lagged system can have full structural observability and still have
      a practically unidentifiable direction: read the eigenvalues and the
      profile likelihood, not only the rank.
    - Frequency-domain results here are for the infinite horizon and a
      decaying mode; for a finite horizon use the stacked time-domain value.

References:
    [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995],
    [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018], [REF-PUKELSHEIM-2006],
    [REF-RAIFFA-SCHLAIFER-1961], [REF-HOWARD-1966], [REF-RAUE-ETAL-2009].

"""

from __future__ import annotations

import cmath
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
)
from uncertis.measurement.design.metrology._shared import block as _select
from uncertis.measurement.design.metrology._shared import count as _count
from uncertis.measurement.design.metrology.budgeted_sequential import (
    schur_complement_information,
)
from uncertis.measurement.design.metrology.gain import (
    MeasurementAwareDesignProblem,
    readings_for_information_fraction,
    shared_offset_information_gain,
)
from uncertis.measurement.design.metrology.gain_estimators import (
    estimate_design_information_gain,
)
from uncertis.measurement.design.optimal.classical import ExactDesign
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    cholesky_solve,
    inverse_spd,
    log_det_spd,
    numerical_rank,
    solve_lower,
    symmetric_eigen,
)

__all__ = [
    "BudgetSplit",
    "DesignInformation",
    "DesignValue",
    "EigBudgetRow",
    "EigBudgetStudy",
    "LinearStateSpaceModel",
    "LogLogSlope",
    "MarginalPurchase",
    "NetValueSearch",
    "RankingStudy",
    "SamplingDesign",
    "SaturationPoint",
    "SharedNuisanceModel",
    "StateSpaceFisher",
    "best_sampling_times",
    "calibrated_offset_variance",
    "compare_marginal_purchase",
    "design_effective_variance",
    "design_information",
    "design_ranking_probability",
    "eig_budget_study",
    "evaluate_design_value",
    "lagged_modal_information",
    "lagged_modal_information_spectral",
    "log_log_slope",
    "normal_preposterior_evsi",
    "observation_covariance",
    "optimal_budget_split",
    "optimal_net_value_design",
    "repeats_for_information_fraction",
    "response_matrix",
    "sampling_loss",
    "sensor_gain",
    "state_space_fisher_information",
    "state_space_negative_log_likelihood",
    "with_first_order_sensor",
]

_NORMAL = NormalDist()
_MAX_SUBSETS = 20000


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-018")
def _positive(value: float, name: str) -> float:
    """Return a strictly positive finite real.

    Args:
        value: Number to check.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not finite and positive.

    References:
        [EQ-MEAS-DES-018]. No mathematical equation is evaluated.

    """
    number = require_finite_real(value, name=name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


@_equation("EQ-MEAS-DES-018")
def _non_negative(value: float, name: str) -> float:
    """Return a non-negative finite real.

    Args:
        value: Number to check.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is negative or not finite.

    References:
        [EQ-MEAS-DES-018]. No mathematical equation is evaluated.

    """
    number = require_finite_real(value, name=name)
    if number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


# ---------------------------------------------------------------------------
# R-A: repeats and calibration with a shared nuisance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedNuisanceModel:
    """A scalar quantity read repeatedly through a sensor with a shared error.

    Args:
        prior_variance: Prior variance ``v > 0`` of ``theta``.
        repeat_variance: Independent variance ``r > 0`` of one reading.
        offset_variance: Prior variance ``s >= 0`` of the shared nuisance
            ``b``.
        calibration_variance: Independent variance ``r_c > 0`` of one
            calibration reading, or ``None`` when no calibration can be
            bought.
        item_loading: Coefficient ``a != 0`` of ``b`` in a reading (1 for an
            offset, the nominal signal for a gain error).
        calibration_loading: Coefficient ``h != 0`` of ``b`` in a calibration
            reading.

    Raises:
        ValueError: If a variance or a loading is out of range.

    Equation:
        [EQ-MEAS-DES-018].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """

    prior_variance: float
    repeat_variance: float
    offset_variance: float
    calibration_variance: float | None = None
    item_loading: float = 1.0
    calibration_loading: float = 1.0

    @_equation("EQ-MEAS-DES-018")
    def __post_init__(self) -> None:
        """Validate the variances and loadings.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-DES-018]. No mathematical equation is evaluated.

        """
        _positive(self.prior_variance, "prior_variance")
        _positive(self.repeat_variance, "repeat_variance")
        _non_negative(self.offset_variance, "offset_variance")
        if self.calibration_variance is not None:
            _positive(self.calibration_variance, "calibration_variance")
        for name, load in (
            ("item_loading", self.item_loading),
            ("calibration_loading", self.calibration_loading),
        ):
            if require_finite_real(load, name=name) == 0.0:
                raise ValueError(f"{name} must be nonzero")

    @property
    @_equation("EQ-MEAS-DES-018")
    def floor_variance(self) -> float:
        """Return ``a^2 s``, the variance that repeats cannot remove.

        Returns:
            The variance of ``a b`` before any calibration.

        References:
            [EQ-MEAS-DES-018]. Evaluates ``a^2 s``.

        """
        return self.item_loading**2 * self.offset_variance

    @property
    @_equation("EQ-MEAS-DES-018")
    def effective_calibration_variance(self) -> float | None:
        """Return the calibration variance seen on the scale of ``a b``.

        Returns:
            ``r_c a^2 / h^2``, or ``None`` without calibration.

        References:
            [EQ-MEAS-DES-018]. Evaluates ``r_c a^2 / h^2``.

        """
        if self.calibration_variance is None:
            return None
        ratio = self.item_loading / self.calibration_loading
        return self.calibration_variance * ratio * ratio


@_equation("EQ-MEAS-DES-018")
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, Gaussian repeated readings, p. 102 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives scalar normal precision addition for identical independent "
        "readings. Expressing the unknown as the projected calibration offset "
        "and choosing its prior are local."
    ),
)
@_scientific_method(
    "uncertis.calibrated_offset_variance",
    operation="measurement.design.calibrated_nuisance_variance",
)
def calibrated_offset_variance(model: SharedNuisanceModel, calibrations: int) -> float:
    """Return the variance of ``a b`` after ``k`` calibration readings.

    ``s_k = 1 / (1 / (a^2 s) + k / r_cc)`` with ``r_cc`` the calibration
    variance on the scale of ``a b``; ``s_0 = a^2 s`` and ``s_k = 0`` when
    there is nothing to calibrate (``s = 0``).

    Args:
        model: The sensor and prior.
        calibrations: Number ``k >= 0`` of calibration readings.

    Returns:
        The variance of the residual shared error.

    Raises:
        ValueError: If ``k`` is negative or ``k > 0`` with no calibration
            variance in the model.

    Equation:
        [EQ-MEAS-DES-018].

    References:
        [REF-LINDLEY-1956].

    """
    k = _count(calibrations, "calibrations", minimum=0)
    floor = model.floor_variance
    if k == 0 or floor == 0.0:
        if k > 0 and model.calibration_variance is None:
            raise ValueError("calibration_variance is required when calibrations > 0")
        return floor
    scale = model.effective_calibration_variance
    if scale is None:
        raise ValueError("calibration_variance is required when calibrations > 0")
    return 1.0 / (1.0 / floor + k / scale)


@_equation("EQ-MEAS-DES-018")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The Gaussian experiment examples do not compose a shared-offset "
        "posterior variance with the variance of replicate means to obtain this "
        "effective noise."
    ),
)
@_scientific_method(
    "uncertis.design_effective_variance",
    operation="measurement.design.effective_noise_variance",
)
def design_effective_variance(
    model: SharedNuisanceModel, repeats: int, calibrations: int = 0
) -> float:
    """Return the effective noise variance ``r / n + s_k`` of a design.

    Args:
        model: The sensor and prior.
        repeats: Number ``n >= 1`` of repeated readings.
        calibrations: Number ``k >= 0`` of calibration readings.

    Returns:
        The variance of the corrected mean of the readings about ``theta``.

    Raises:
        ValueError: If ``n < 1``, ``k < 0`` or calibration is not available.

    Equation:
        [EQ-MEAS-DES-018].

    References:
        [REF-LINDLEY-1956].

    """
    n = _count(repeats, "repeats", minimum=1)
    return model.repeat_variance / n + calibrated_offset_variance(model, calibrations)


@dataclass(frozen=True)
class DesignInformation:
    """Information that ``n`` repeats and ``k`` calibrations deliver.

    Args:
        repeats: Number of repeated readings.
        calibrations: Number of calibration readings.
        effective_variance: ``r / n + s_k``.
        offset_variance: ``s_k``, the floor at this ``k``.
        information_gain: ``1/2 ln(1 + v / r_eff)`` in nats, the expected
            information gain about ``theta`` with the nuisance marginalized.
        goal_variance: ``v r_eff / (v + r_eff)``, the posterior variance of
            ``theta`` (the goal-oriented criterion of EQ-MEAS-DES-014 with
            ``c = 1``).
        information_limit: ``1/2 ln(1 + v / s_k)``, the limit as ``n`` grows
            (``inf`` when ``s_k = 0``).
        saturation: ``information_gain / information_limit`` in ``(0, 1)``
            (0 when the limit is infinite).

    Equation:
        [EQ-MEAS-DES-018].

    References:
        [REF-LINDLEY-1956], [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """

    repeats: int
    calibrations: int
    effective_variance: float
    offset_variance: float
    information_gain: float
    goal_variance: float
    information_limit: float
    saturation: float


@_equation("EQ-MEAS-DES-018")
@_source("REF-ATTIA-ALEXANDERIAN-SAIBABA-2018", where=None, relation="background")
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, Gaussians, pp. 99-102 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives scalar Gaussian information and posterior variance under known "
        "noise. The library supplies the effective noise after separate offset "
        "calibration."
    ),
)
@_scientific_method(
    "uncertis.design_information", operation="measurement.design.information_gain"
)
def design_information(
    model: SharedNuisanceModel, repeats: int, calibrations: int = 0
) -> DesignInformation:
    """Return the information gain and posterior variance of a design.

    The calibration-corrected mean of the readings is sufficient for
    ``theta`` and has variance ``r_eff = r / n + s_k``, so the expected
    information gain is ``1/2 ln(1 + v / r_eff)`` and the posterior variance
    of ``theta`` is ``1 / (1 / v + 1 / r_eff)``. Both are monotone in
    ``r_eff``, and ``r_eff >= s_k`` however many repeats are bought.

    Zero repeats are refused: ``r / n`` is then undefined and there is no
    corrected mean to report an effective variance for. The function
    :func:`~uncertis.measurement.design.calibration_information_gain` accepts zero
    readings and returns zero, the limit of ``1/2 ln(1 + v / r_eff)`` as
    ``r_eff`` grows without bound, because it takes the posterior of
    ``(theta, b)`` as its starting point and needs no corrected mean. For
    ``n >= 1`` the two give the same gain.

    Args:
        model: The sensor and prior.
        repeats: Number ``n >= 1`` of repeated readings.
        calibrations: Number ``k >= 0`` of calibration readings.

    Returns:
        The effective variance, the gain, the posterior variance, the limit
        in ``n`` and the fraction of it reached.

    Raises:
        ValueError: If ``n < 1``, ``k < 0`` or calibration is not available.

    Equation:
        [EQ-MEAS-DES-018].

    References:
        [REF-LINDLEY-1956], [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """
    n = _count(repeats, "repeats", minimum=1)
    k = _count(calibrations, "calibrations", minimum=0)
    s_k = calibrated_offset_variance(model, k)
    r_eff = model.repeat_variance / n + s_k
    v = model.prior_variance
    gain = 0.5 * math.log1p(v / r_eff)
    limit = math.inf if s_k == 0.0 else 0.5 * math.log1p(v / s_k)
    return DesignInformation(
        repeats=n,
        calibrations=k,
        effective_variance=r_eff,
        offset_variance=s_k,
        information_gain=gain,
        goal_variance=v * r_eff / (v + r_eff),
        information_limit=limit,
        saturation=0.0 if math.isinf(limit) else gain / limit,
    )


@dataclass(frozen=True)
class SaturationPoint:
    """The number of repeats that reaches a fraction of the saturation limit.

    Args:
        fraction: Target fraction ``f`` of the limit.
        calibrations: Number of calibration readings.
        repeats: Smallest integer ``n`` reaching ``f`` of the limit.
        repeats_exact: Real ``n = r / (v / q - s_k)``, ``q = (1 + v / s_k)^f - 1``.
        information_gain: Gain at ``repeats``.
        information_limit: ``1/2 ln(1 + v / s_k)``.

    Equation:
        [EQ-MEAS-DES-018].

    References:
        [REF-LINDLEY-1956].

    """

    fraction: float
    calibrations: int
    repeats: int
    repeats_exact: float
    information_gain: float
    information_limit: float


@_equation("EQ-MEAS-DES-018")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The stopping example in Section 6 uses independent Gaussian "
        "observations. It does not derive this calibrated shared-offset "
        "saturation fraction and repeat count."
    ),
)
@_scientific_method(
    "uncertis.repeats_for_information_fraction",
    operation="measurement.design.repeats_for_saturation_fraction",
)
def repeats_for_information_fraction(
    model: SharedNuisanceModel, calibrations: int, fraction: float
) -> SaturationPoint:
    """Return the fewest repeats reaching a fraction of the saturation limit.

    With ``s_k`` the shared error left after ``k`` calibrations the condition
    ``1/2 ln(1 + v / (r / n + s_k)) >= f / 2 ln(1 + v / s_k)`` is
    ``n >= r / (v / q - s_k)`` with ``q = (1 + v / s_k)^f - 1``. The
    denominator is positive for every ``0 < f < 1``, and calibration lowers
    ``s_k``, which raises both the limit and the repeats needed.

    Args:
        model: The sensor and prior.
        calibrations: Number ``k >= 0`` of calibration readings.
        fraction: Target fraction ``f``, ``0 < f < 1``.

    Returns:
        The integer and real number of repeats with the gain reached.

    Raises:
        ValueError: If ``f`` is outside ``(0, 1)`` or ``s_k = 0`` (there is
            no saturation to measure).

    Equation:
        [EQ-MEAS-DES-018].

    References:
        [REF-LINDLEY-1956].

    """
    f = require_finite_real(fraction, name="fraction")
    if not 0.0 < f < 1.0:
        raise ValueError("fraction must lie in (0, 1)")
    s_k = calibrated_offset_variance(model, calibrations)
    if s_k == 0.0:
        raise ValueError("the shared error is zero: there is no saturation limit")
    v = model.prior_variance
    r = model.repeat_variance
    q = math.expm1(f * math.log1p(v / s_k))
    exact = r / (v / q - s_k)
    needed = readings_for_information_fraction(v, r, s_k, f)
    if needed is None:
        raise ValueError("no finite number of repeats reaches the fraction")
    return SaturationPoint(
        fraction=f,
        calibrations=calibrations,
        repeats=needed,
        repeats_exact=exact,
        information_gain=shared_offset_information_gain(v, r, s_k, needed),
        information_limit=0.5 * math.log1p(v / s_k),
    )


@dataclass(frozen=True)
class MarginalPurchase:
    """One more repeat against one more calibration at a given design.

    Args:
        repeats: Current number of repeats.
        calibrations: Current number of calibration readings.
        variance_drop_repeat: ``r / (n (n + 1))``, the fall of ``r_eff`` from
            one more repeat.
        variance_drop_calibration: ``s_k - s_{k+1}``, the fall from one more
            calibration.
        drop_per_cost_repeat: ``variance_drop_repeat / c_r``.
        drop_per_cost_calibration: ``variance_drop_calibration / c_c``.
        preferred: ``"calibration"``, ``"repeat"`` or ``"tie"``.
        crossover_repeats: The real ``n`` at which the two purchases tie,
            ``(-1 + sqrt(1 + 4 K)) / 2`` with
            ``K = r c_c / (c_r (s_k - s_{k+1}))``; the calibration is
            preferred for larger ``n`` (``inf`` when it removes nothing).

    Equation:
        [EQ-MEAS-DES-019].

    References:
        [REF-LINDLEY-1956].

    """

    repeats: int
    calibrations: int
    variance_drop_repeat: float
    variance_drop_calibration: float
    drop_per_cost_repeat: float
    drop_per_cost_calibration: float
    preferred: str
    crossover_repeats: float


@_equation("EQ-MEAS-DES-019")
@_source(
    "REF-LINDLEY-1956",
    where="Section 4, Theorem 2; Section 6, p. 99 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Supports incremental expected information and comparison criteria. The "
        "two marginal purchase choices and their variances and costs are local."
    ),
)
@_scientific_method(
    "uncertis.compare_marginal_purchase",
    operation="measurement.design.marginal_purchase_choice",
)
def compare_marginal_purchase(
    model: SharedNuisanceModel,
    repeats: int,
    calibrations: int,
    *,
    cost_per_repeat: float = 1.0,
    cost_per_calibration: float = 1.0,
) -> MarginalPurchase:
    """Compare one more repeat with one more calibration reading.

    Both purchases lower ``r_eff`` and every criterion of
    :func:`design_information` is monotone in it, so the better purchase per
    unit cost is the one with the larger fall of ``r_eff`` per cost. One more
    repeat lowers it by ``r / (n (n + 1))`` and one more calibration by
    ``s_k - s_{k+1} = s_k s_{k+1} / r_cc``. The calibration is preferred
    exactly when ``n (n + 1) > r c_c / (c_r (s_k - s_{k+1}))``, so beyond a
    crossover in ``n`` the next unit of money should buy calibration.

    Args:
        model: The sensor and prior; calibration must be available.
        repeats: Current ``n >= 1``.
        calibrations: Current ``k >= 0``.
        cost_per_repeat: Positive cost ``c_r`` of one repeat.
        cost_per_calibration: Positive cost ``c_c`` of one calibration.

    Returns:
        The two variance reductions, the preferred purchase and the
        crossover.

    Raises:
        ValueError: If a count or cost is out of range or the model has no
            calibration variance.

    Equation:
        [EQ-MEAS-DES-019].

    References:
        [REF-LINDLEY-1956].

    """
    n = _count(repeats, "repeats", minimum=1)
    k = _count(calibrations, "calibrations", minimum=0)
    cr = _positive(cost_per_repeat, "cost_per_repeat")
    cc = _positive(cost_per_calibration, "cost_per_calibration")
    if model.calibration_variance is None:
        raise ValueError("calibration_variance is required to compare calibration")
    drop_repeat = model.repeat_variance / (n * (n + 1))
    drop_cal = calibrated_offset_variance(model, k) - calibrated_offset_variance(
        model, k + 1
    )
    per_repeat = drop_repeat / cr
    per_cal = drop_cal / cc
    scale = max(per_repeat, per_cal)
    if abs(per_cal - per_repeat) <= 1e-12 * scale:
        label = "tie"
    else:
        label = "calibration" if per_cal > per_repeat else "repeat"
    if drop_cal == 0.0:
        crossover = math.inf
    else:
        big_k = model.repeat_variance * cc / (cr * drop_cal)
        crossover = 0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * big_k))
    return MarginalPurchase(
        repeats=n,
        calibrations=k,
        variance_drop_repeat=drop_repeat,
        variance_drop_calibration=drop_cal,
        drop_per_cost_repeat=per_repeat,
        drop_per_cost_calibration=per_cal,
        preferred=label,
        crossover_repeats=crossover,
    )


@dataclass(frozen=True)
class BudgetSplit:
    """The best split of a budget between repeats and calibration readings.

    Args:
        budget: The budget ``B``.
        cost_per_repeat: ``c_r``.
        cost_per_calibration: ``c_c``.
        critical_budget: ``sqrt(r r_cc c_r c_c) / (a^2 s)``; up to it the
            continuous optimum buys no calibration (``inf`` when no
            calibration is available or there is nothing to calibrate).
        uses_calibration: Whether the continuous optimum buys calibration
            (``budget > critical_budget``).
        repeats_continuous: Real ``n`` of the continuous optimum.
        calibrations_continuous: Real ``k`` of the continuous optimum.
        effective_variance_continuous: ``r_eff`` at the continuous optimum.
        repeats: Integer ``n`` of the best affordable design.
        calibrations: Integer ``k`` of the best affordable design.
        best: Information of the best affordable design.
        standard: Information of the design with no calibration and
            ``floor(B / c_r)`` repeats.
        gain_over_standard: ``best.information_gain - standard.information_gain``
            in nats.

    Equation:
        [EQ-MEAS-DES-019].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """

    budget: float
    cost_per_repeat: float
    cost_per_calibration: float
    critical_budget: float
    uses_calibration: bool
    repeats_continuous: float
    calibrations_continuous: float
    effective_variance_continuous: float
    repeats: int
    calibrations: int
    best: DesignInformation
    standard: DesignInformation
    gain_over_standard: float


@_equation("EQ-MEAS-DES-019")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 2.2, Eq. (3); Section 5.5",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the information-based objective used to compare designs. The "
        "split between calibration and repeats is an application-specific "
        "search."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where=(
        "Section 6, expected-information experiment selection, p. 99 (1959 "
        "Russian translation)"
    ),
    review="locator_checked",
    relation="background",
    note=(
        "Supports maximizing expected information among candidate experiments. "
        "The budget inequality, repeat/calibration enumeration and tie rules "
        "are local."
    ),
)
@_scientific_method(
    "uncertis.optimal_budget_split", operation="measurement.design.budget_allocation"
)
def optimal_budget_split(
    model: SharedNuisanceModel,
    budget: float,
    *,
    cost_per_repeat: float,
    cost_per_calibration: float,
) -> BudgetSplit:
    """Return the best split of a budget between repeats and calibration.

    Minimizing ``r_eff = r / n + 1 / (1 / f + k / r_cc)`` (``f = a^2 s``)
    over ``c_r n + c_c k = B`` with real ``n, k`` gives, from the stationarity
    ``r / (c_r n^2) = s_k^2 / (r_cc c_c)``,
    ``n = rho (1 / f + k / r_cc)``, ``rho = sqrt(r r_cc c_c / c_r)``. The
    budget line then fixes ``k = (B - B*) / (c_c + sqrt(r c_r c_c / r_cc))``
    with the critical budget ``B* = c_r rho / f``. For ``B <= B*`` the
    constrained optimum is the corner ``k = 0``, ``n = B / c_r``: the standard
    design with no calibration is optimal. The integer optimum maximizes the
    same monotone criterion over every ``k`` with ``n = floor((B - c_c k) /
    c_r)``, and is exact.

    Args:
        model: The sensor and prior.
        budget: Budget of at least one repeat.
        cost_per_repeat: Positive cost ``c_r`` of a repeat.
        cost_per_calibration: Positive cost ``c_c`` of a calibration reading.

    Returns:
        The continuous and integer optima, the critical budget and the
        comparison with the standard design.

    Raises:
        ValueError: If a cost or the budget is out of range (the budget must
            cover one repeat).

    Equation:
        [EQ-MEAS-DES-019].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    total = _positive(budget, "budget")
    cr = _positive(cost_per_repeat, "cost_per_repeat")
    cc = _positive(cost_per_calibration, "cost_per_calibration")
    n_max = math.floor(total / cr * (1.0 + 1e-12))
    if n_max < 1:
        raise ValueError("the budget does not cover one repeat")
    r = model.repeat_variance
    floor = model.floor_variance
    scale = model.effective_calibration_variance
    available = scale is not None and floor > 0.0
    if available and scale is not None:
        rho = math.sqrt(r * scale * cc / cr)
        critical = cr * rho / floor
    else:
        critical = math.inf
    uses = total > critical
    if uses and scale is not None:
        k_real = (total - critical) / (cc + math.sqrt(r * cr * cc / scale))
        n_real = (total - cc * k_real) / cr
        s_real = 1.0 / (1.0 / floor + k_real / scale)
    else:
        k_real, n_real, s_real = 0.0, total / cr, floor
    r_cont = r / n_real + s_real
    k_cap = 0
    if available:
        k_cap = max(math.floor((total - cr) / cc * (1.0 + 1e-12)), 0)
    best_key: tuple[float, float, int] | None = None
    best_pair = (n_max, 0)
    for k in range(k_cap + 1):
        n = math.floor((total - cc * k) / cr * (1.0 + 1e-12))
        if n < 1:
            break
        r_eff = design_effective_variance(model, n, k)
        cost = n * cr + k * cc
        if best_key is None or r_eff < best_key[0] * (1.0 - 1e-12):
            best_key = (r_eff, cost, k)
            best_pair = (n, k)
        elif r_eff <= best_key[0] * (1.0 + 1e-12) and (cost, k) < best_key[1:]:
            best_key = (min(r_eff, best_key[0]), cost, k)
            best_pair = (n, k)
    best = design_information(model, *best_pair)
    standard = design_information(model, n_max, 0)
    return BudgetSplit(
        budget=total,
        cost_per_repeat=cr,
        cost_per_calibration=cc,
        critical_budget=critical,
        uses_calibration=uses,
        repeats_continuous=n_real,
        calibrations_continuous=k_real,
        effective_variance_continuous=r_cont,
        repeats=best_pair[0],
        calibrations=best_pair[1],
        best=best,
        standard=standard,
        gain_over_standard=best.information_gain - standard.information_gain,
    )


@_equation("EQ-MEAS-DES-020")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.normal_preposterior_evsi",
    operation="measurement.design.value_of_information",
)
def normal_preposterior_evsi(
    prior_mean: float,
    prior_variance: float,
    effective_variance: float,
    *,
    break_even: float = 0.0,
) -> float:
    """Return the expected value of sample information of a normal reading.

    Accepting is worth ``theta - c`` and rejecting zero. With a reading of
    effective variance ``r_eff`` the posterior mean is
    ``N(m, tau^2)``, ``tau^2 = v^2 / (v + r_eff)``, before the data, and
    ``EVSI = E max(mean, 0) - max(m - c, 0)
    = tau phi(d / tau) + d Phi(d / tau) - max(d, 0)``, ``d = m - c``.

    Args:
        prior_mean: Prior mean ``m``.
        prior_variance: Prior variance ``v > 0``.
        effective_variance: ``r_eff >= 0`` (zero is perfect information).
        break_even: The value ``c`` of ``theta`` at which both actions tie.

    Returns:
        The non-negative expected value of sample information.

    Raises:
        ValueError: If a variance is out of range.

    Equation:
        [EQ-MEAS-DES-020].

    References:
        [REF-RAIFFA-SCHLAIFER-1961], [REF-HOWARD-1966].

    """
    d = require_finite_real(prior_mean, name="prior_mean") - require_finite_real(
        break_even, name="break_even"
    )
    v = _positive(prior_variance, "prior_variance")
    r = _non_negative(effective_variance, "effective_variance")
    tau = v / math.sqrt(v + r)
    z = d / tau
    value = tau * _NORMAL.pdf(z) + d * _NORMAL.cdf(z) - max(d, 0.0)
    return max(value, 0.0)


@dataclass(frozen=True)
class DesignValue:
    """The value of information and the net value of one design.

    Args:
        repeats: Number of repeats.
        calibrations: Number of calibration readings.
        effective_variance: ``r_eff``.
        information_gain: Expected information gain in nats.
        evsi: Expected value of sample information.
        cost: ``c_r n + c_c k``.
        net_value: ``evsi - cost``.

    Equation:
        [EQ-MEAS-DES-020].

    References:
        [REF-RAIFFA-SCHLAIFER-1961], [REF-HOWARD-1966].

    """

    repeats: int
    calibrations: int
    effective_variance: float
    information_gain: float
    evsi: float
    cost: float
    net_value: float


@_equation("EQ-MEAS-DES-020")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.evaluate_design_value", operation="measurement.design.design_value"
)
def evaluate_design_value(
    model: SharedNuisanceModel,
    prior_mean: float,
    repeats: int,
    calibrations: int = 0,
    *,
    break_even: float = 0.0,
    cost_per_repeat: float = 0.0,
    cost_per_calibration: float = 0.0,
) -> DesignValue:
    """Return the EVSI, cost and net value of ``n`` repeats and ``k`` calibrations.

    Args:
        model: The sensor and prior.
        prior_mean: Prior mean of ``theta``.
        repeats: Number ``n >= 1`` of repeats.
        calibrations: Number ``k >= 0`` of calibration readings.
        break_even: Value of ``theta`` at which accepting and rejecting tie.
        cost_per_repeat: Non-negative cost of a repeat.
        cost_per_calibration: Non-negative cost of a calibration reading.

    Returns:
        The effective variance, the gain, the EVSI and the net value.

    Raises:
        ValueError: If a count, cost or variance is out of range.

    Equation:
        [EQ-MEAS-DES-020].

    References:
        [REF-RAIFFA-SCHLAIFER-1961], [REF-HOWARD-1966].

    """
    cr = _non_negative(cost_per_repeat, "cost_per_repeat")
    cc = _non_negative(cost_per_calibration, "cost_per_calibration")
    info = design_information(model, repeats, calibrations)
    evsi = normal_preposterior_evsi(
        prior_mean,
        model.prior_variance,
        info.effective_variance,
        break_even=break_even,
    )
    cost = cr * repeats + cc * calibrations
    return DesignValue(
        repeats=repeats,
        calibrations=calibrations,
        effective_variance=info.effective_variance,
        information_gain=info.information_gain,
        evsi=evsi,
        cost=cost,
        net_value=evsi - cost,
    )


@dataclass(frozen=True)
class NetValueSearch:
    """The best design by net value over a grid of repeats and calibrations.

    Args:
        best: The design with the largest net value.
        best_standard: The best design with no calibration.
        worth_measuring: Whether ``best.net_value`` is positive (a design
            with ``n >= 1`` repeats beats taking no measurement).
        evaluated: Number of designs scored.

    Equation:
        [EQ-MEAS-DES-020].

    References:
        [REF-RAIFFA-SCHLAIFER-1961], [REF-HOWARD-1966].

    """

    best: DesignValue
    best_standard: DesignValue
    worth_measuring: bool
    evaluated: int


@_equation("EQ-MEAS-DES-020")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.optimal_net_value_design", operation="measurement.design.net_value_design"
)
def optimal_net_value_design(
    model: SharedNuisanceModel,
    prior_mean: float,
    *,
    cost_per_repeat: float,
    cost_per_calibration: float,
    break_even: float = 0.0,
    max_repeats: int = 100,
    max_calibrations: int = 20,
) -> NetValueSearch:
    """Return the design that maximizes EVSI minus cost on a grid.

    Every pair ``1 <= n <= max_repeats``, ``0 <= k <= max_calibrations`` is
    scored (``k = 0`` only when the model has no calibration variance); the
    EVSI is exact, so the grid search is exact on the grid.

    Args:
        model: The sensor and prior.
        prior_mean: Prior mean of ``theta``.
        cost_per_repeat: Positive cost of a repeat.
        cost_per_calibration: Positive cost of a calibration reading.
        break_even: Value of ``theta`` at which accepting and rejecting tie.
        max_repeats: Largest number of repeats considered.
        max_calibrations: Largest number of calibration readings considered.

    Returns:
        The best design, the best calibration-free design and the count.

    Raises:
        ValueError: If a cost or a limit is out of range.

    Equation:
        [EQ-MEAS-DES-020].

    References:
        [REF-RAIFFA-SCHLAIFER-1961], [REF-HOWARD-1966].

    """
    cr = _positive(cost_per_repeat, "cost_per_repeat")
    cc = _positive(cost_per_calibration, "cost_per_calibration")
    n_cap = _count(max_repeats, "max_repeats", minimum=1)
    k_cap = _count(max_calibrations, "max_calibrations", minimum=0)
    if model.calibration_variance is None:
        k_cap = 0
    best: DesignValue | None = None
    best_standard: DesignValue | None = None
    evaluated = 0
    for k in range(k_cap + 1):
        for n in range(1, n_cap + 1):
            row = evaluate_design_value(
                model,
                prior_mean,
                n,
                k,
                break_even=break_even,
                cost_per_repeat=cr,
                cost_per_calibration=cc,
            )
            evaluated += 1
            if best is None or row.net_value > best.net_value:
                best = row
            if k == 0 and (
                best_standard is None or row.net_value > best_standard.net_value
            ):
                best_standard = row
    if best is None or best_standard is None:
        raise ValueError("no design was scored")
    return NetValueSearch(best, best_standard, best.net_value > 0.0, evaluated)


# ---------------------------------------------------------------------------
# R-B: stacked Fisher information of a linear-Gaussian state-space model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearStateSpaceModel:
    """A linear-Gaussian state-space model with a scalar observation.

    ``x_{t+1} = A x_t + w_t``, ``w_t ~ N(0, Q)``, ``z_t = h x_t + b + v_t``,
    ``v_t ~ N(0, sigma^2)``, with the leading ``estimated_states`` entries of
    ``x_0`` unknown and the rest known to be zero, and ``b`` a shared offset.

    Args:
        transition: Square matrix ``A``.
        observation: Row ``h`` (length of the state).
        noise_variance: Observation noise variance ``sigma^2 > 0``.
        process_covariance: Symmetric positive semidefinite ``Q``, or
            ``None`` for a deterministic state.
        estimated_states: Number of leading states whose initial value is
            unknown (default all).

    Raises:
        ValueError: If a shape or a variance is invalid.

    Equation:
        [EQ-MEAS-DES-021].

    References:
        [REF-PUKELSHEIM-2006].

    """

    transition: Matrix
    observation: Vector
    noise_variance: float
    process_covariance: Matrix | None = None
    estimated_states: int | None = None

    @_equation("EQ-MEAS-DES-021")
    def __post_init__(self) -> None:
        """Normalize and validate the matrices.

        Raises:
            ValueError: If a shape or a variance is invalid.

        References:
            [EQ-MEAS-DES-021]. No mathematical equation is evaluated.

        """
        a = as_matrix(self.transition, name="transition", square=True)
        h = as_vector(self.observation, name="observation")
        if len(h) != len(a):
            raise ValueError("observation must match the state size")
        object.__setattr__(self, "transition", a)
        object.__setattr__(self, "observation", h)
        _positive(self.noise_variance, "noise_variance")
        if self.process_covariance is not None:
            q = as_matrix(self.process_covariance, name="process_covariance")
            if len(q) != len(a) or any(len(row) != len(a) for row in q):
                raise ValueError("process_covariance must match the state size")
            if any(
                abs(q[i][j] - q[j][i]) > 1e-12 * (1.0 + abs(q[i][j]))
                for i in range(len(a))
                for j in range(i)
            ) or any(q[i][i] < 0.0 for i in range(len(a))):
                raise ValueError("process_covariance must be symmetric and PSD")
            object.__setattr__(self, "process_covariance", q)
        count = len(a) if self.estimated_states is None else self.estimated_states
        if isinstance(count, bool) or not 1 <= count <= len(a):
            raise ValueError("estimated_states must lie in [1, state size]")
        object.__setattr__(self, "estimated_states", int(count))

    @property
    @_equation("EQ-MEAS-DES-021")
    def size(self) -> int:
        """Return the number of states.

        Returns:
            The size of ``A``.

        References:
            [EQ-MEAS-DES-021]. No mathematical equation is evaluated.

        """
        return len(self.transition)


@_equation("EQ-MEAS-DES-022")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.with_first_order_sensor",
    operation="measurement.design.sensor_lag_augmentation",
)
def with_first_order_sensor(
    model: LinearStateSpaceModel, lag: float
) -> LinearStateSpaceModel:
    """Return the model seen through a first-order sensor lag.

    The sensor state obeys ``s_t = lag s_{t-1} + (1 - lag) h x_t`` with
    ``s_{-1} = 0`` and the reading is ``z_t = s_t + b + v_t``. In the
    augmented state ``(x_t, s_{t-1})`` this is a linear system with
    ``A' = [[A, 0], [(1 - lag) h, lag]]`` and observation row
    ``((1 - lag) h, lag)``, so the lagged model is again a
    :class:`LinearStateSpaceModel` with the same unknowns (the plant's
    initial state). ``lag = 0`` is the ideal sensor; the sensor DC gain is 1
    and the gain at angular frequency ``w`` is :func:`sensor_gain`.

    Args:
        model: The plant with an ideal sensor.
        lag: Sensor pole in ``[0, 1)``.

    Returns:
        The augmented model with one more state.

    Raises:
        ValueError: If ``lag`` is outside ``[0, 1)``.

    Equation:
        [EQ-MEAS-DES-022].

    References:
        [REF-PUKELSHEIM-2006].

    """
    alpha = require_finite_real(lag, name="lag")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("lag must lie in [0, 1)")
    n = model.size
    h = model.observation
    rows = [tuple(model.transition[i]) + (0.0,) for i in range(n)]
    rows.append(tuple((1.0 - alpha) * h[j] for j in range(n)) + (alpha,))
    row_h = tuple((1.0 - alpha) * h[j] for j in range(n)) + (alpha,)
    q = model.process_covariance
    q_aug: Matrix | None = None
    if q is not None:
        q_aug = tuple(tuple(q[i]) + (0.0,) for i in range(n)) + (
            tuple(0.0 for _ in range(n + 1)),
        )
    return LinearStateSpaceModel(
        transition=tuple(rows),
        observation=row_h,
        noise_variance=model.noise_variance,
        process_covariance=q_aug,
        estimated_states=model.estimated_states,
    )


@_equation("EQ-MEAS-DES-022")
@_equation("EQ-MEAS-DES-023")
@_scientific_method(
    "uncertis.sensor_gain", operation="measurement.design.sensor_amplitude_gain"
)
def sensor_gain(lag: float, omega: float) -> float:
    """Return the amplitude gain of the first-order sensor at ``omega``.

    ``|(1 - lag) / (1 - lag e^{-i omega})|`` equals 1 at ``omega = 0`` and
    ``(1 - lag) / (1 + lag)`` at the Nyquist frequency ``omega = pi``.

    Args:
        lag: Sensor pole in ``[0, 1)``.
        omega: Angular frequency in radians per sample.

    Returns:
        The gain in ``(0, 1]``.

    Raises:
        ValueError: If ``lag`` is outside ``[0, 1)`` or ``omega`` is not
            finite.

    Equation:
        [EQ-MEAS-DES-023].

    References:
        [EQ-MEAS-DES-022].

    """
    alpha = require_finite_real(lag, name="lag")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("lag must lie in [0, 1)")
    w = require_finite_real(omega, name="omega")
    return abs((1.0 - alpha) / (1.0 - alpha * cmath.exp(-1j * w)))


@_equation("EQ-MEAS-DES-021")
def _row_powers(model: LinearStateSpaceModel, horizon: int) -> list[Vector]:
    """Return the rows ``h A^t`` for ``t = 0, ..., horizon - 1``.

    Args:
        model: The state-space model.
        horizon: Number of samples.

    Returns:
        One row vector per sample.

    References:
        [EQ-MEAS-DES-021]. Evaluates ``h A^t``.

    """
    a = model.transition
    n = model.size
    row = model.observation
    rows: list[Vector] = []
    for _ in range(horizon):
        rows.append(row)
        row = tuple(sum(row[i] * a[i][j] for i in range(n)) for j in range(n))
    return rows


@_equation("EQ-MEAS-DES-021")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.response_matrix", operation="measurement.design.state_space_response"
)
def response_matrix(model: LinearStateSpaceModel, horizon: int) -> Matrix:
    """Return the response ``J`` of the readings to the unknown initial state.

    Row ``t`` is the first ``estimated_states`` entries of ``h A^t``, so the
    noise-free reading is ``J x_0 + b 1``.

    Args:
        model: The state-space model.
        horizon: Number of samples ``T >= 1``.

    Returns:
        A ``T`` by ``estimated_states`` matrix.

    Raises:
        ValueError: If ``horizon < 1``.

    Equation:
        [EQ-MEAS-DES-021].

    References:
        [REF-PUKELSHEIM-2006].

    """
    t = _count(horizon, "horizon", minimum=1)
    p = model.estimated_states
    assert p is not None
    return tuple(tuple(row[:p]) for row in _row_powers(model, t))


@_equation("EQ-MEAS-DES-021")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.joint_calibration.observation_covariance",
    operation="measurement.design.stacked_reading_covariance",
)
def observation_covariance(model: LinearStateSpaceModel, horizon: int) -> Matrix:
    """Return the covariance of the stacked readings given the unknowns.

    ``C = sigma^2 I + sum_j g_{t-j-1} Q g_{u-j-1}'`` with ``g_m = h A^m``:
    the process noise ``w_j`` enters the state at ``j + 1`` and reaches the
    reading at ``t > j``.

    Args:
        model: The state-space model.
        horizon: Number of samples ``T >= 1``.

    Returns:
        The symmetric ``T`` by ``T`` covariance.

    Raises:
        ValueError: If ``horizon < 1``.

    Equation:
        [EQ-MEAS-DES-021].

    References:
        [REF-PUKELSHEIM-2006].

    """
    t_count = _count(horizon, "horizon", minimum=1)
    rows = _row_powers(model, t_count)
    cov = [[0.0] * t_count for _ in range(t_count)]
    for t in range(t_count):
        cov[t][t] = model.noise_variance
    q = model.process_covariance
    if q is not None:
        n = model.size
        left = [
            tuple(sum(g[i] * q[i][k] for i in range(n)) for k in range(n)) for g in rows
        ]
        for t in range(t_count):
            for u in range(t + 1):
                total = 0.0
                for j in range(u):
                    g_u = rows[u - j - 1]
                    total += sum(left[t - j - 1][k] * g_u[k] for k in range(n))
                cov[t][u] += total
                if u != t:
                    cov[u][t] += total
    return tuple(tuple(row) for row in cov)


@dataclass(frozen=True)
class StateSpaceFisher:
    """Fisher information of the initial state with the offset treated.

    Args:
        times: Sample indices used.
        offset_variance: ``None`` (unknown constant offset), ``0`` (no
            offset) or the prior variance ``s`` of a marginalized offset.
        information: Information matrix of the estimated initial states
            (offset eliminated).
        full_information: ``[J 1]' C^-1 [J 1]`` when the offset is an unknown
            constant, else ``None``.
        covariance_bound: ``information^-1``, the Cramer-Rao bound.
        log_det: ``ln det information``.
        eigenvalues: Eigenvalues of ``information`` in increasing order.
        condition_number: Largest over smallest eigenvalue.
        observability_rank: Numerical rank of ``J`` (structural
            observability of the sampled system).

    Equation:
        [EQ-MEAS-DES-021].

    References:
        [REF-PUKELSHEIM-2006].

    """

    times: tuple[int, ...]
    offset_variance: float | None
    information: Matrix
    full_information: Matrix | None
    covariance_bound: Matrix
    log_det: float
    eigenvalues: Vector
    condition_number: float
    observability_rank: int


@_equation("EQ-MEAS-DES-022")
def _times(horizon: int, times: Sequence[int] | None) -> tuple[int, ...]:
    """Return the validated sample indices.

    Args:
        horizon: Number of available samples.
        times: Requested indices (strictly increasing) or ``None`` for all.

    Returns:
        The indices as a tuple.

    Raises:
        ValueError: If an index is out of range or not increasing.

    References:
        [EQ-MEAS-DES-022]. No mathematical equation is evaluated.

    """
    if times is None:
        return tuple(range(horizon))
    chosen = tuple(_count(t, "times", minimum=0) for t in times)
    if not chosen or any(chosen[i + 1] <= chosen[i] for i in range(len(chosen) - 1)):
        raise ValueError("times must be a non-empty increasing sequence")
    if chosen[-1] >= horizon:
        raise ValueError("times must lie below the horizon")
    return chosen


@_equation("EQ-MEAS-DES-021")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The review uses information matrices for design but does not derive "
        "Fisher information for an initial state with time-correlated "
        "state-space observations."
    ),
)
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.state_space_fisher_information",
    operation="measurement.design.state_space_information",
)
def state_space_fisher_information(
    model: LinearStateSpaceModel,
    horizon: int,
    *,
    times: Sequence[int] | None = None,
    offset_variance: float | None = None,
) -> StateSpaceFisher:
    """Return the exact Fisher information of the initial state.

    The sampled readings are ``z = J x_0 + b 1 + noise`` with noise
    covariance ``C`` (:func:`observation_covariance`), so the information of
    ``(x_0, b)`` is ``[J 1]' C^-1 [J 1]``. With the offset an unknown
    constant the information of ``x_0`` is its Schur complement
    ``J' C^-1 J - J' C^-1 1 (1' C^-1 1)^-1 1' C^-1 J``; with a normal prior of
    variance ``s`` on ``b`` it is ``J' (C + s 1 1')^-1 J``, which tends to the
    Schur complement as ``s`` grows. With ``offset_variance = 0`` there is no
    offset.

    Args:
        model: The state-space model.
        horizon: Number of available samples ``T``.
        times: Strictly increasing sample indices to use (default all).
        offset_variance: ``None`` for an unknown constant offset, ``0`` for
            none, or a positive prior variance to marginalize.

    Returns:
        The information, the bound, its eigenvalues and the observability
        rank.

    Raises:
        ValueError: If an index or variance is invalid or the information of
            the unknowns is singular.

    Equation:
        [EQ-MEAS-DES-021].

    References:
        [REF-PUKELSHEIM-2006], [REF-CHALONER-VERDINELLI-1995].

    """
    t_count = _count(horizon, "horizon", minimum=1)
    chosen = _times(t_count, times)
    p = model.estimated_states
    assert p is not None
    jac = _select(response_matrix(model, t_count), chosen, range(p))
    cov = _select(observation_covariance(model, t_count), chosen, chosen)
    m = len(chosen)
    s: float | None
    if offset_variance is None:
        s = None
    else:
        s = _non_negative(offset_variance, "offset_variance")
    if s is not None and s > 0.0:
        cov = tuple(tuple(cov[i][j] + s for j in range(m)) for i in range(m))
    lower = cholesky(cov)
    ones = tuple(1.0 for _ in range(m))
    columns = [tuple(jac[i][c] for i in range(m)) for c in range(p)]
    if s is None:
        columns.append(ones)
    solved = [cholesky_solve(lower, col) for col in columns]
    q = len(columns)
    full = tuple(
        tuple(
            sum(a * b for a, b in zip(columns[i], solved[j], strict=True))
            for j in range(q)
        )
        for i in range(q)
    )
    if s is None:
        info = schur_complement_information(full, tuple(range(p))).effective_information
        full_out: Matrix | None = full
    else:
        info, full_out = full, None
    try:
        bound = inverse_spd(info)
        log_det = log_det_spd(info)
    except ValueError as error:
        raise ValueError("the information of the initial state is singular") from error
    values, _ = symmetric_eigen(info)
    ordered = tuple(sorted(values))
    if ordered[0] <= 1e-13 * ordered[-1]:
        raise ValueError("the information of the initial state is singular")
    return StateSpaceFisher(
        times=chosen,
        offset_variance=s,
        information=info,
        full_information=full_out,
        covariance_bound=bound,
        log_det=log_det,
        eigenvalues=ordered,
        condition_number=ordered[-1] / ordered[0],
        observability_rank=numerical_rank(jac),
    )


@_equation("EQ-MEAS-DES-022")
@_source("REF-ATTIA-ALEXANDERIAN-SAIBABA-2018", where=None, relation="background")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.sampling_loss", operation="measurement.design.sampling_schedule_criterion"
)
def sampling_loss(
    model: LinearStateSpaceModel,
    horizon: int,
    times: Sequence[int],
    *,
    criterion: str = "d",
    contrast: Sequence[float] | None = None,
    offset_variance: float | None = None,
) -> float:
    """Return the time-domain design loss of a sampling schedule.

    The loss is to be minimized: ``-ln det I`` (``"d"``), ``tr I^-1``
    (``"a"``) or ``c' I^-1 c`` (``"c"``), with ``I`` the information of the
    initial state of :func:`state_space_fisher_information`. A schedule with
    singular information has infinite loss.

    Args:
        model: The state-space model.
        horizon: Number of available samples.
        times: Strictly increasing sample indices.
        criterion: ``"d"``, ``"a"`` or ``"c"``.
        contrast: Vector ``c`` of the ``"c"`` criterion.
        offset_variance: As in :func:`state_space_fisher_information`.

    Returns:
        The loss.

    Raises:
        ValueError: If the criterion, contrast or schedule is invalid.

    Equation:
        [EQ-MEAS-DES-022].

    References:
        [REF-PUKELSHEIM-2006], [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """
    if criterion not in ("d", "a", "c"):
        raise ValueError("criterion must be 'd', 'a' or 'c'")
    p = model.estimated_states
    assert p is not None
    vec: Vector = ()
    if criterion == "c":
        if contrast is None:
            raise ValueError("contrast is required for the c criterion")
        vec = as_vector(contrast, name="contrast")
        if len(vec) != p:
            raise ValueError("contrast must match the estimated states")
    try:
        fisher = state_space_fisher_information(
            model, horizon, times=times, offset_variance=offset_variance
        )
    except ValueError as error:
        if any(w in str(error) for w in ("singular", "estimable")):
            return math.inf
        raise
    if criterion == "d":
        return -fisher.log_det
    bound = fisher.covariance_bound
    if criterion == "a":
        return sum(bound[i][i] for i in range(p))
    return sum(vec[i] * bound[i][j] * vec[j] for i in range(p) for j in range(p))


@dataclass(frozen=True)
class SamplingDesign:
    """The best sampling schedule found by exhaustive enumeration.

    Args:
        times: The chosen sample indices.
        criterion: ``"d"``, ``"a"`` or ``"c"``.
        loss: Loss of the chosen schedule.
        evaluated: Number of schedules scored.
        worst_loss: Largest finite loss among the schedules.

    Equation:
        [EQ-MEAS-DES-022].

    References:
        [REF-PUKELSHEIM-2006].

    """

    times: tuple[int, ...]
    criterion: str
    loss: float
    evaluated: int
    worst_loss: float


@_equation("EQ-MEAS-DES-022")
@_source("REF-ATTIA-ALEXANDERIAN-SAIBABA-2018", where=None, relation="background")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.best_sampling_times", operation="measurement.design.sampling_schedule"
)
def best_sampling_times(
    model: LinearStateSpaceModel,
    horizon: int,
    count: int,
    *,
    criterion: str = "d",
    contrast: Sequence[float] | None = None,
    offset_variance: float | None = None,
    candidates: Sequence[int] | None = None,
) -> SamplingDesign:
    """Return the sampling schedule of ``count`` samples that minimizes the loss.

    Every subset of ``count`` candidate samples is scored with
    :func:`sampling_loss`; the search is exact and limited to 20000 subsets.
    Running it on the plant with an ideal sensor and on the lagged model
    shows what a design that ignores the sensor response gives up.

    Args:
        model: The state-space model.
        horizon: Number of available samples.
        count: Number of samples to take.
        criterion: ``"d"``, ``"a"`` or ``"c"``.
        contrast: Vector ``c`` of the ``"c"`` criterion.
        offset_variance: As in :func:`state_space_fisher_information`.
        candidates: Admissible sample indices (default all below ``horizon``).

    Returns:
        The best schedule and its loss.

    Raises:
        ValueError: If the search is too large, no schedule has finite loss or
            an argument is invalid.

    Equation:
        [EQ-MEAS-DES-022].

    References:
        [REF-PUKELSHEIM-2006], [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """
    t_count = _count(horizon, "horizon", minimum=1)
    pick = _count(count, "count", minimum=1)
    pool = _times(t_count, candidates)
    if pick > len(pool):
        raise ValueError("count exceeds the number of candidates")
    if math.comb(len(pool), pick) > _MAX_SUBSETS:
        raise ValueError(f"more than {_MAX_SUBSETS} subsets to enumerate")
    best: tuple[float, tuple[int, ...]] | None = None
    worst = -math.inf
    evaluated = 0
    for subset in combinations(pool, pick):
        loss = sampling_loss(
            model,
            t_count,
            subset,
            criterion=criterion,
            contrast=contrast,
            offset_variance=offset_variance,
        )
        evaluated += 1
        if math.isfinite(loss):
            worst = max(worst, loss)
            if best is None or loss < best[0]:
                best = (loss, subset)
    if best is None:
        raise ValueError("every schedule has singular information")
    return SamplingDesign(best[1], criterion, best[0], evaluated, worst)


@_equation("EQ-MEAS-DES-021")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_source("REF-RAUE-ETAL-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.state_space_negative_log_likelihood",
    operation="measurement.design.state_space_likelihood",
)
def state_space_negative_log_likelihood(
    model: LinearStateSpaceModel,
    observations: Sequence[float],
    *,
    times: Sequence[int] | None = None,
) -> Callable[[Vector], float]:
    """Return the exact negative log-likelihood of the unknowns.

    The unknown vector is ``(x_0, b)``: the estimated initial states followed
    by an unknown constant offset. The returned function evaluates
    ``1/2 (z - J x_0 - b)' C^-1 (z - J x_0 - b) + 1/2 ln det C + T/2 ln(2 pi)``
    and can be handed to
    :func:`uncertis.measurement.inference.profile_likelihood_sbc.profile_adapter`.

    Args:
        model: The state-space model.
        observations: The readings at ``times`` (all samples by default).
        times: Strictly increasing sample indices.

    Returns:
        The function ``theta -> nll``.

    Raises:
        ValueError: If the readings do not match the schedule or a vector of
            the wrong length is evaluated.

    Equation:
        [EQ-MEAS-DES-021].

    References:
        [REF-PUKELSHEIM-2006], [REF-RAUE-ETAL-2009].

    """
    z = as_vector(observations, name="observations")
    chosen = _times(len(z) if times is None else max(times) + 1, times)
    if len(chosen) != len(z):
        raise ValueError("observations must match the sample times")
    horizon = chosen[-1] + 1
    p = model.estimated_states
    assert p is not None
    jac = _select(response_matrix(model, horizon), chosen, range(p))
    cov = _select(observation_covariance(model, horizon), chosen, chosen)
    lower = cholesky(cov)
    constant = 0.5 * log_det_spd(cov) + 0.5 * len(z) * math.log(2.0 * math.pi)

    def nll(theta: Vector) -> float:
        """Return the negative log-likelihood at ``theta = (x_0, b)``.

        Args:
            theta: The estimated initial states followed by the offset.

        Returns:
            The negative log-likelihood.

        Raises:
            ValueError: If ``theta`` has the wrong length.

        References:
            [EQ-MEAS-DES-021].

        """
        if len(theta) != p + 1:
            raise ValueError("theta must hold the initial states and the offset")
        resid = tuple(
            z[i] - sum(jac[i][c] * theta[c] for c in range(p)) - theta[p]
            for i in range(len(z))
        )
        whitened = solve_lower(lower, resid)
        return 0.5 * sum(w * w for w in whitened) + constant

    return nll


# ---------------------------------------------------------------------------
# R-B: a decaying mode seen through the sensor lag, time and frequency domain
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-023")
def _mode_arguments(mode_a: float, mode_b: float, lag: float, noise: float) -> float:
    """Validate the arguments of the modal information and return the variance.

    Args:
        mode_a: First mode ``a`` with ``|a| < 1``, ``a != lag``.
        mode_b: Second mode ``c`` with ``|c| < 1``, ``c != lag``.
        lag: Sensor pole in ``[0, 1)``.
        noise: Observation noise variance.

    Returns:
        The validated noise variance.

    Raises:
        ValueError: If a mode is not stable or equals the sensor pole.

    References:
        [EQ-MEAS-DES-023]. No mathematical equation is evaluated.

    """
    alpha = require_finite_real(lag, name="lag")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("lag must lie in [0, 1)")
    for name, value in (("mode_a", mode_a), ("mode_b", mode_b)):
        mode = require_finite_real(value, name=name)
        if abs(mode) >= 1.0:
            raise ValueError(f"{name} must satisfy |mode| < 1")
        if abs(mode - alpha) < 1e-9:
            raise ValueError(f"{name} must differ from the sensor pole")
    return _positive(noise, "noise_variance")


@_equation("EQ-MEAS-DES-023")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.lagged_modal_information",
    operation="measurement.design.modal_information",
)
def lagged_modal_information(
    mode_a: float, mode_b: float, lag: float, noise_variance: float
) -> float:
    """Return the infinite-horizon information between two decaying modes.

    For the plant ``x_t = a^t p`` seen through the lag the reading is
    ``s_t = p (1 - lag) (a^{t+1} - lag^{t+1}) / (a - lag)``. The information
    matrix entry of two mode amplitudes ``p, q`` with white noise
    ``sigma^2`` and no offset is ``sum_t s_t^a s_t^c / sigma^2``, which sums
    to ``(1 - lag)^2 / (sigma^2 (a - lag) (c - lag)) *
    [a c / (1 - a c) - a lag / (1 - a lag) - c lag / (1 - c lag)
    + lag^2 / (1 - lag^2)]``.

    Args:
        mode_a: Mode ``a`` of the first amplitude, ``|a| < 1``, ``a != lag``.
        mode_b: Mode ``c`` of the second amplitude, ``|c| < 1``, ``c != lag``.
        lag: Sensor pole in ``[0, 1)`` (0 is the ideal sensor).
        noise_variance: Observation noise variance ``sigma^2 > 0``.

    Returns:
        The information entry (the sum over all samples).

    Raises:
        ValueError: If a mode is not stable or equals the sensor pole.

    Equation:
        [EQ-MEAS-DES-023].

    References:
        [REF-PUKELSHEIM-2006].

    """
    sigma2 = _mode_arguments(mode_a, mode_b, lag, noise_variance)
    a, c, al = float(mode_a), float(mode_b), float(lag)
    bracket = (
        a * c / (1.0 - a * c)
        - a * al / (1.0 - a * al)
        - c * al / (1.0 - c * al)
        + al * al / (1.0 - al * al)
    )
    return (1.0 - al) ** 2 / ((a - al) * (c - al)) * bracket / sigma2


@_equation("EQ-MEAS-DES-023")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.lagged_modal_information_spectral",
    operation="measurement.design.modal_information",
)
def lagged_modal_information_spectral(
    mode_a: float,
    mode_b: float,
    lag: float,
    noise_variance: float,
    *,
    points: int = 4096,
) -> float:
    """Return the same information from the frequency-domain integral.

    The transfer function of an amplitude through the plant mode and the
    lag is ``G(w) = (1 - lag) / ((1 - a e^{-iw}) (1 - lag e^{-iw}))``; by
    Parseval for white noise the information is
    ``1 / (2 pi sigma^2) * integral Re(G_a conj(G_c)) dw`` over one period,
    computed with the periodic trapezoid rule on ``points`` frequencies
    (geometrically convergent for these analytic integrands).

    Args:
        mode_a: Mode ``a`` of the first amplitude.
        mode_b: Mode ``c`` of the second amplitude.
        lag: Sensor pole in ``[0, 1)``.
        noise_variance: Observation noise variance ``sigma^2 > 0``.
        points: Number of frequencies (at least 16).

    Returns:
        The information entry.

    Raises:
        ValueError: If a mode is not stable or ``points`` is too small.

    Equation:
        [EQ-MEAS-DES-023].

    References:
        [REF-PUKELSHEIM-2006].

    """
    sigma2 = _mode_arguments(mode_a, mode_b, lag, noise_variance)
    n = _count(points, "points", minimum=16)
    a, c, al = float(mode_a), float(mode_b), float(lag)
    total = 0.0
    for k in range(n):
        w = cmath.exp(-2j * math.pi * k / n)
        g_a = (1.0 - al) / ((1.0 - a * w) * (1.0 - al * w))
        g_c = (1.0 - al) / ((1.0 - c * w) * (1.0 - al * w))
        total += (g_a * g_c.conjugate()).real
    return total / (n * sigma2)


# ---------------------------------------------------------------------------
# R-C: estimators of the expected information gain, measured not proved
# ---------------------------------------------------------------------------

_ESTIMATOR_METHODS = ("nested", "laplace")


@dataclass(frozen=True, slots=True)
class EigBudgetRow:
    """Error of a gain estimator at one budget, over seeded replications.

    Args:
        outer: Outer (prior) samples ``N`` of one replication.
        inner: Inner samples ``M`` per outer sample (0 for the Laplace value).
        replications: Independent replications ``R``.
        mean: Mean of the ``R`` estimates.
        bias: ``mean - exact``.
        bias_mcse: Standard deviation of the estimates over ``sqrt(R)``.
        variance: Sample variance of the estimates (``R - 1`` divisor).
        mse: ``(1 / R) sum (estimate - exact)^2``.
        model_evaluations: Forward-model evaluations of one replication.
        cost_normalized_mse: ``mse * model_evaluations``.

    Equation:
        [EQ-MEAS-DES-024].

    References:
        [REF-RAINFORTH-ETAL-2018], [REF-RYAN-2003].

    """

    outer: int
    inner: int
    replications: int
    mean: float
    bias: float
    bias_mcse: float
    variance: float
    mse: float
    model_evaluations: int
    cost_normalized_mse: float


@dataclass(frozen=True, slots=True)
class EigBudgetStudy:
    """Bias, variance and cost-normalized error of a gain estimator.

    Args:
        rows: One row per ``(outer, inner)`` budget, in the order given.
        exact: Closed-form gain of the scored objective, in nats.
        method: ``"nested"`` or ``"laplace"``.
        objective: ``"physics-only"`` or ``"joint"``.

    Equation:
        [EQ-MEAS-DES-024].

    References:
        [REF-RAINFORTH-ETAL-2018], [REF-RYAN-2003].

    """

    rows: tuple[EigBudgetRow, ...]
    exact: float
    method: str
    objective: str


@_equation("EQ-MEAS-DES-024")
@_source(
    "REF-RAINFORTH-ETAL-2018",
    where="Theorems 1 and 3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (proceedings.mlr.press).",
)
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.eig_budget_study", operation="measurement.design.estimator_budget_study"
)
def eig_budget_study(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    budgets: Sequence[tuple[int, int]],
    *,
    method: str = "nested",
    objective: str = "physics-only",
    offset_variance: float = 0.0,
    replications: int = 30,
    seed: int | RandomStream | None = 0,
) -> EigBudgetStudy:
    """Measure bias, variance and cost-normalized error of a gain estimator.

    For each budget ``(N, M)`` the estimator is run ``R`` times on the stream
    ``seed / "budget" / b / "replication" / r`` (independent across budgets
    and replications) and compared with the closed form. The row reports the
    mean, bias, sample variance, mean squared error about the closed form and
    the mean squared error times the forward-model evaluations of one run,
    the quantity that is comparable across budgets of different cost
    (EQ-MEAS-DES-024). The numbers are measurements at the stated budgets
    and seed; the paper's bounds (Theorems 1 and 3 of
    [REF-RAINFORTH-ETAL-2018], PDF pages 3 and 4) are orders, not
    predictions of these values.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_covariance: SPD prior covariance.
        budgets: Pairs ``(outer, inner)``; ``inner`` is ignored (stored as 0)
            for the Laplace value.
        method: ``"nested"`` or ``"laplace"``.
        objective: ``"physics-only"`` or ``"joint"``.
        offset_variance: Shared offset variance.
        replications: Replications per budget (at least 2).
        seed: Integer seed or stream.

    Returns:
        The rows and the closed form.

    Raises:
        ValueError: For an unknown method, an empty budget list, a budget
            below ``outer >= 2`` or ``inner >= 1``, or fewer than two
            replications.

    Equation:
        [EQ-MEAS-DES-024].

    References:
        [REF-RAINFORTH-ETAL-2018], [REF-RYAN-2003].

    """
    if method not in _ESTIMATOR_METHODS:
        raise ValueError(f"method must be one of {_ESTIMATOR_METHODS}")
    pairs = tuple(budgets)
    if not pairs:
        raise ValueError("budgets must not be empty")
    reps = _count(replications, "replications", minimum=2)
    root = resolve_stream(seed)
    rows: list[EigBudgetRow] = []
    exact = math.nan
    for b, pair in enumerate(pairs):
        outer = _count(pair[0], "outer", minimum=2)
        inner = _count(pair[1], "inner", minimum=1 if method == "nested" else 0)
        if method == "laplace":
            inner = 0
        values: list[float] = []
        evaluations = 0
        for r in range(reps):
            estimate = estimate_design_information_gain(
                problem,
                design,
                prior_covariance,
                offset_variance=offset_variance,
                objective=objective,
                method=method,
                samples=outer,
                inner=max(inner, 1),
                seed=root.child("budget", b, "replication", r),
            )
            values.append(estimate.value)
            exact = estimate.exact
            evaluations = estimate.model_evaluations
        mean = math.fsum(values) / reps
        variance = statistics.variance(values)
        mse = math.fsum((v - exact) ** 2 for v in values) / reps
        rows.append(
            EigBudgetRow(
                outer=outer,
                inner=inner,
                replications=reps,
                mean=mean,
                bias=mean - exact,
                bias_mcse=math.sqrt(variance / reps),
                variance=variance,
                mse=mse,
                model_evaluations=evaluations,
                cost_normalized_mse=mse * evaluations,
            )
        )
    return EigBudgetStudy(
        rows=tuple(rows), exact=exact, method=method, objective=objective
    )


@dataclass(frozen=True, slots=True)
class LogLogSlope:
    """Least-squares slope of ``log y`` against ``log x``.

    Args:
        slope: Fitted slope.
        intercept: Fitted intercept of ``log y``.
        standard_error: Standard error of the slope (``nan`` for two points).
        points: Number of points used.

    Equation:
        [EQ-MEAS-DES-026].

    References:
        [REF-RAINFORTH-ETAL-2018].

    """

    slope: float
    intercept: float
    standard_error: float
    points: int


@_equation("EQ-MEAS-DES-026")
@_source("REF-RAINFORTH-ETAL-2018", where="Page 4", relation="background")
@_scientific_method(
    "uncertis.log_log_slope", operation="measurement.design.error_rate_slope"
)
def log_log_slope(x: Sequence[float], y: Sequence[float]) -> LogLogSlope:
    """Fit ``log y = a + s log x`` by least squares and report ``s``.

    This is a description of measured values, for example of the bias of the
    nested estimator against the inner sample size. It is not evidence of a
    rate: the slope depends on the range of budgets that was measured, and
    it can be set beside the order ``1 / M`` of the bias that the ``1 / M^2``
    term of Theorem 3 (bound (8), PDF page 4) of
    [REF-RAINFORTH-ETAL-2018] corresponds to, as a measurement against a
    stated order (EQ-MEAS-DES-026).

    Args:
        x: At least two distinct positive finite values.
        y: Positive finite values, one per ``x``.

    Returns:
        The slope, intercept and the standard error of the slope.

    Raises:
        ValueError: For fewer than two points, a length mismatch, a value that
            is not positive and finite, or a constant ``x``.

    Equation:
        [EQ-MEAS-DES-026].

    References:
        [REF-RAINFORTH-ETAL-2018].

    """
    xs = tuple(_positive(v, "x") for v in x)
    ys = tuple(_positive(v, "y") for v in y)
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    if len(xs) < 2:
        raise ValueError("at least two points are needed")
    lx = [math.log(v) for v in xs]
    ly = [math.log(v) for v in ys]
    n = len(lx)
    mx = math.fsum(lx) / n
    my = math.fsum(ly) / n
    sxx = math.fsum((v - mx) ** 2 for v in lx)
    if sxx <= 0.0:
        raise ValueError("x must not be constant")
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(lx, ly, strict=True))
    slope = sxy / sxx
    intercept = my - slope * mx
    if n > 2:
        rss = math.fsum(
            (b - intercept - slope * a) ** 2 for a, b in zip(lx, ly, strict=True)
        )
        error = math.sqrt(rss / (n - 2) / sxx)
    else:
        error = math.nan
    return LogLogSlope(slope, intercept, error, n)


@dataclass(frozen=True, slots=True)
class RankingStudy:
    """Probability that a gain estimator orders two designs correctly.

    Args:
        exact_a: Closed-form gain of design ``a``.
        exact_b: Closed-form gain of design ``b``.
        better: ``"a"`` or ``"b"``, the design with the larger exact gain.
        probability: Fraction of replications whose estimates order the two
            designs as the closed forms do (a tie counts one half).
        mcse: ``sqrt(p (1 - p) / R)``, the binomial standard error.
        replications: Replications ``R``.
        mean_difference: Mean of ``estimate_a - estimate_b``.
        sd_difference: Sample standard deviation of that difference.
        coupled: Whether both designs used the same stream in a replication.
        method: ``"nested"`` or ``"laplace"``.
        outer: Outer samples.
        inner: Inner samples (0 for the Laplace value).
        model_evaluations: Evaluations of one replication, both designs.

    Equation:
        [EQ-MEAS-DES-025].

    References:
        [REF-RAINFORTH-ETAL-2018], [REF-RYAN-2003].

    """

    exact_a: float
    exact_b: float
    better: str
    probability: float
    mcse: float
    replications: int
    mean_difference: float
    sd_difference: float
    coupled: bool
    method: str
    outer: int
    inner: int
    model_evaluations: int


@_equation("EQ-MEAS-DES-025")
@_source("REF-RAINFORTH-ETAL-2018", where=None, relation="background")
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.design_ranking_probability", operation="measurement.design.design_ranking"
)
def design_ranking_probability(
    problem: MeasurementAwareDesignProblem,
    design_a: Sequence[object] | ExactDesign,
    design_b: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    *,
    method: str = "nested",
    outer: int = 100,
    inner: int = 10,
    objective: str = "physics-only",
    offset_variance: float = 0.0,
    replications: int = 100,
    coupled: bool = False,
    seed: int | RandomStream | None = 0,
) -> RankingStudy:
    """Estimate how often the estimator ranks two designs correctly.

    Each replication estimates the gain of both designs and records whether
    ``estimate_a > estimate_b`` agrees with ``exact_a > exact_b`` (a tie of
    the estimates counts one half). Replication ``r`` uses the streams
    ``seed / "a" / r`` and ``seed / "b" / r``, or the single stream
    ``seed / "pair" / r`` for both designs when ``coupled`` is true (common
    random numbers), which usually raises the probability because the
    estimation errors then share their prior draws (EQ-MEAS-DES-025).

    Args:
        problem: Candidates, basis and noise variance.
        design_a: First design.
        design_b: Second design.
        prior_covariance: SPD prior covariance.
        method: ``"nested"`` or ``"laplace"``.
        outer: Outer samples of one estimate.
        inner: Inner samples of one nested estimate.
        objective: ``"physics-only"`` or ``"joint"``.
        offset_variance: Shared offset variance.
        replications: Replications (at least 2).
        coupled: Use common random numbers across the two designs.
        seed: Integer seed or stream.

    Returns:
        The probability, its binomial standard error and the closed forms.

    Raises:
        ValueError: For an unknown method, fewer than two replications or
            two designs whose closed-form gains are equal (no correct order).

    Equation:
        [EQ-MEAS-DES-025].

    References:
        [REF-RAINFORTH-ETAL-2018], [REF-RYAN-2003].

    """
    if method not in _ESTIMATOR_METHODS:
        raise ValueError(f"method must be one of {_ESTIMATOR_METHODS}")
    reps = _count(replications, "replications", minimum=2)
    n_outer = _count(outer, "outer", minimum=2)
    n_inner = _count(inner, "inner", minimum=1 if method == "nested" else 0)
    root = resolve_stream(seed)

    def run(
        design: Sequence[object] | ExactDesign, stream: RandomStream
    ) -> tuple[float, float, int]:
        """Return one gain estimate, its closed form and its evaluations.

        References:
            [EQ-MEAS-DES-024].

        """
        estimate = estimate_design_information_gain(
            problem,
            design,
            prior_covariance,
            offset_variance=offset_variance,
            objective=objective,
            method=method,
            samples=n_outer,
            inner=max(n_inner, 1),
            seed=stream,
        )
        return estimate.value, estimate.exact, estimate.model_evaluations

    differences: list[float] = []
    exact_a = exact_b = math.nan
    evaluations = 0
    for r in range(reps):
        if coupled:
            stream_a = stream_b = root.child("pair", r)
        else:
            stream_a, stream_b = root.child("a", r), root.child("b", r)
        value_a, exact_a, evals_a = run(design_a, stream_a)
        value_b, exact_b, evals_b = run(design_b, stream_b)
        evaluations = evals_a + evals_b
        differences.append(value_a - value_b)
    if exact_a == exact_b:
        raise ValueError("the two designs have equal closed-form gains")
    sign = 1.0 if exact_a > exact_b else -1.0
    correct = math.fsum(
        1.0 if d * sign > 0.0 else (0.5 if d == 0.0 else 0.0) for d in differences
    )
    p = correct / reps
    return RankingStudy(
        exact_a=exact_a,
        exact_b=exact_b,
        better="a" if sign > 0.0 else "b",
        probability=p,
        mcse=math.sqrt(p * (1.0 - p) / reps),
        replications=reps,
        mean_difference=math.fsum(differences) / reps,
        sd_difference=statistics.stdev(differences),
        coupled=coupled,
        method=method,
        outer=n_outer,
        inner=0 if method == "laplace" else n_inner,
        model_evaluations=evaluations,
    )
