"""Kalman filtering, Rauch-Tung-Striebel smoothing, and steady-state gains.

The Kalman filter is the exact sequential Bayesian update for the
linear-Gaussian state-space model: the *prediction* step pushes the current
Gaussian belief through the dynamics (covariance propagation plus process
noise), and the *measurement update* conditions that prediction on one new
observation. The filter answers ``p(x_k | y_1:k)``; the RTS smoother runs a
backward pass to answer ``p(x_k | y_1:T)``, which uses future data and is
therefore never less certain than the filter.

Covariance updates use the Joseph form, which stays symmetric positive
semidefinite under rounding and under any (even suboptimal) gain.
"""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.inverse.filtering.state_space import (
    LinearGaussianStateSpace,
    _control_plan,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    add,
    as_vector,
    cholesky,
    cholesky_solve,
    identity,
    inverse_spd,
    matmul,
    matvec,
    sandwich,
    solve_lower,
    symmetric_eigen,
    transpose,
)

_LOG_TWO_PI = math.log(2.0 * math.pi)

_EPSILON = sys.float_info.epsilon
# Below this ``R_ii / S_ii`` the sum ``H P H' + R`` can no longer hold ``R``
# (``S_ii == (H P H')_ii`` in doubles) and the update is recomputed in
# information form.
_REFORMULATION_RATIO = 2.0**-53
# Only steps with a ratio below this are examined for lost digits: a noise
# variance of a millionth of ``S`` or more leaves the update insensitive to
# the representation of the predicted covariance.
_SCREEN_RATIO = 1e-6
# Estimated relative error of the filtered covariance above which
# ``KalmanConditioningWarning`` is issued.
_LOSS_TOLERANCE = 1e-8
# Eigenvalues of a singular predicted covariance within
# ``64 n eps lambda_max`` of zero are taken as rounding by the smoother.
_RANGE_TOLERANCE_FACTOR = 64.0
# Largest relative part of a smoother cross-covariance outside the range of
# the predicted covariance that is still taken for rounding.
_RANGE_RESIDUAL = 1.5e-8

Observation = Sequence[float] | None


class KalmanConditioningWarning(UserWarning):
    """Warn that a measurement update has lost digits of the filtered covariance.

    Raised by :func:`kalman_filter` for a step whose smallest ratio
    ``R_ii / S_ii`` of a noise variance to the innovation variance
    ``S = H P^- H' + R`` is below ``1e-6`` and whose estimated relative error
    ``eps * nu`` exceeds ``1e-8``, or whose ratio is below ``2**-53`` (so that
    ``S`` cannot hold ``R``) while the information form is unavailable.
    Here ``nu = max_i P_ii (P^-1)_ii`` measures how close the predicted
    covariance ``P^-`` is to singular after scaling its diagonal to one: the
    prediction ``F P F' + Q`` stores entries of the size of its largest
    variance with relative error ``eps``, so a direction that a precise sensor
    then reveals, and whose variance is ``1/nu`` of the diagonal, is known to
    about ``eps * nu`` only. The estimate is a lower bound of the loss of the
    covariance form and of the information form alike; a diffuse prior
    (for example ``P_0 = 1e12 I``) followed by a precise sensor is the
    typical cause. The tolerance ``1e-8`` on ``eps * nu`` was chosen from the
    model ``F = [[1, 1], [0, 1]]``, ``H = [1, 0]``, ``R = 0.5`` with
    ``P_0 = p I``: the final filtered covariance is exact to ``1e-11`` up to
    ``p = 1e7`` (no warning), off by ``2e-10`` at ``p = 1e8`` and by ``1.4e-7``
    at ``p = 1e12`` (warning), so the estimate errs on the safe side by about
    two orders of magnitude.

    References:
        [REF-HIGHAM-2002, Chapter 1], [REF-SIMON-2006, Chapter 6].

    """


@dataclass(frozen=True, slots=True)
class GaussianState:
    """Gaussian belief ``N(mean, covariance)`` about one state.

    Args:
        mean: State mean vector.
        covariance: Symmetric positive-semidefinite covariance.

    References:
        [REF-SARKKA-2013, Chapter 4].

    """

    mean: Vector
    covariance: Matrix

    @property
    @_source(
        "REF-SARKKA-2013",
        where="Chapter 4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def variances(self) -> Vector:
        """Return the marginal variances (covariance diagonal).

        References:
            [REF-SARKKA-2013, Chapter 4].

        """
        return tuple(self.covariance[i][i] for i in range(len(self.mean)))

    @property
    @_source(
        "REF-SARKKA-2013",
        where="Chapter 4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def standard_deviations(self) -> Vector:
        """Return marginal standard deviations.

        References:
            [REF-SARKKA-2013, Chapter 4].

        """
        return tuple(math.sqrt(max(value, 0.0)) for value in self.variances)


@dataclass(frozen=True, slots=True)
class MeasurementUpdate:
    """Outcome of one Gaussian measurement update.

    Args:
        state: Posterior (filtered) Gaussian state.
        innovation: Residual ``y - y_hat``.
        innovation_covariance: ``S = H P H' + R`` (or its sigma-point analog).
        gain: Kalman gain ``K``.
        log_likelihood: ``log N(y; y_hat, S)``.

    References:
        [REF-KALMAN-1960], [REF-SARKKA-2013, Chapter 4].

    """

    state: GaussianState
    innovation: Vector
    innovation_covariance: Matrix
    gain: Matrix
    log_likelihood: float


@dataclass(frozen=True, slots=True)
class KalmanFilterResult:
    """Complete forward-pass record of a Gaussian filter.

    Args:
        filtered: Filtered states ``p(x_k | y_1:k)`` for ``k = 0..T``; index 0
            is the prior ``N(m_0, P_0)``.
        predicted: Predicted states ``p(x_k | y_1:k-1)`` for ``k = 1..T``.
        cross_covariances: ``Cov(x_(k-1), x_k | y_1:k-1)`` for ``k = 1..T``;
            ``P_(k-1) F'`` for linear dynamics. Used by the RTS smoother.
        innovations: Innovation per step, ``None`` for a missing observation.
        innovation_covariances: Innovation covariance per step or ``None``.
        gains: Gain per step or ``None``.
        log_likelihood_terms: ``log p(y_k | y_1:k-1)`` per step (0 if missing).
        method: Filter name such as ``"kalman"`` or ``"extended"``.
        min_noise_ratio: Smallest ``R_ii / S_ii`` over all observed steps and
            observation components, where ``S = H P^- H' + R`` is the
            innovation covariance; ``None`` when no observation was processed
            or the filter does not track it (extended and unscented
            filters). Near one the noise dominates; a value near the unit
            roundoff means ``S`` cannot represent ``R``.
        information_form_steps: Steps ``k = 1..T`` whose ratio was below
            ``2**-53`` and whose filtered state and gain were recomputed in
            information form, ``P^+ = ((P^-)^-1 + H' R^-1 H)^-1``.
        degraded_steps: Steps ``k = 1..T`` whose filtered covariance is
            estimated to have lost digits (see
            :class:`KalmanConditioningWarning`); a warning was issued.

    References:
        [REF-SARKKA-2013, Chapters 4 and 12].

    """

    filtered: tuple[GaussianState, ...]
    predicted: tuple[GaussianState, ...]
    cross_covariances: tuple[Matrix, ...]
    innovations: tuple[Vector | None, ...]
    innovation_covariances: tuple[Matrix | None, ...]
    gains: tuple[Matrix | None, ...]
    log_likelihood_terms: tuple[float, ...]
    method: str
    min_noise_ratio: float | None = None
    information_form_steps: tuple[int, ...] = ()
    degraded_steps: tuple[int, ...] = ()

    @property
    @_source(
        "REF-SARKKA-2013",
        where="Chapter 4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def steps(self) -> int:
        """Return the number of filtered time steps ``T``.

        References:
            [REF-SARKKA-2013, Chapter 4].

        """
        return len(self.predicted)

    @property
    @_equation("EQ-FILT-KF-004")
    @_source(
        "REF-SARKKA-2013",
        where="Section 4.3, Theorem 4.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (users.aalto.fi). Earlier "
            "locator: Chapter 12."
        ),
    )
    def log_likelihood(self) -> float:
        """Return ``log p(y_1:T)`` by the innovation (prediction-error) form.

        Equation:
            [EQ-FILT-KF-004].

        References:
            [REF-SARKKA-2013, Section 4.3, Theorem 4.2].

        """
        return math.fsum(self.log_likelihood_terms)

    @property
    @_source(
        "REF-SARKKA-2013",
        where="Chapter 4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def means(self) -> tuple[Vector, ...]:
        """Return filtered means for ``k = 0..T``.

        References:
            [REF-SARKKA-2013, Chapter 4].

        """
        return tuple(state.mean for state in self.filtered)


@dataclass(frozen=True, slots=True)
class SmootherResult:
    """Backward-pass record of a Rauch-Tung-Striebel smoother.

    Args:
        smoothed: Smoothed states ``p(x_k | y_1:T)`` for ``k = 0..T``.
        gains: Smoother gains ``G_k`` for ``k = 0..T-1``.

    References:
        [REF-RAUCH-TUNG-STRIEBEL-1965], [REF-SARKKA-2013, Chapter 8].

    """

    smoothed: tuple[GaussianState, ...]
    gains: tuple[Matrix, ...]

    @property
    @_source(
        "REF-SARKKA-2013",
        where="Chapter 8",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def means(self) -> tuple[Vector, ...]:
        """Return smoothed means for ``k = 0..T``.

        References:
            [REF-SARKKA-2013, Chapter 8].

        """
        return tuple(state.mean for state in self.smoothed)


@dataclass(frozen=True, slots=True)
class SteadyStateKalman:
    """Limit of the Riccati recursion for a time-invariant model.

    Args:
        predicted_covariance: Fixed point ``P^-`` of the predicted covariance.
        filtered_covariance: Corresponding filtered covariance ``P``.
        gain: Steady-state Kalman gain ``K``.
        iterations: Riccati iterations performed.
        converged: Whether the relative change met the tolerance.

    References:
        [REF-SIMON-2006, Chapter 7], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001,
        Chapter 5].

    """

    predicted_covariance: Matrix
    filtered_covariance: Matrix
    gain: Matrix
    iterations: int
    converged: bool


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _require_state(state: GaussianState, size: int) -> GaussianState:
    """Validate a Gaussian state's type and dimension.

    Args:
        state: Candidate state.
        size: Required dimension.

    Returns:
        The unchanged state.

    Raises:
        TypeError: If ``state`` is not a :class:`GaussianState`.
        ValueError: If the dimension differs.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if not isinstance(state, GaussianState):
        raise TypeError("state must be a GaussianState")
    if len(state.mean) != size or len(state.covariance) != size:
        raise ValueError(f"state must have dimension {size}")
    return state


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _observation_vector(observation: Sequence[float], size: int) -> Vector:
    """Validate one observation vector.

    Args:
        observation: Candidate observation.
        size: Required observation dimension.

    Returns:
        Finite observation vector.

    Raises:
        ValueError: If the length differs.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    vector = as_vector(observation, name="observation")
    if len(vector) != size:
        raise ValueError(f"observation must have length {size}")
    return vector


@_equation("EQ-DIST-MVN-001")
@_equation("EQ-FILT-KF-004")
@_source("REF-MARDIA-KENT-BIBBY-1979", where="Chapter 1", relation="background")
@_source(
    "REF-SARKKA-2013",
    where="Section 12.3, Theorem 12.3, Eq. (12.38)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the quadratic and log-determinant terms of the zero-mean "
        "Gaussian innovation log density."
    ),
)
def gaussian_log_density(residual: Vector, covariance: Matrix) -> float:
    """Return ``log N(residual; 0, covariance)`` through a Cholesky factor.

    Args:
        residual: Residual vector.
        covariance: Positive-definite covariance of matching dimension.

    Returns:
        Natural log-density.

    Raises:
        ValueError: If the covariance is not positive definite.

    Equation:
        [EQ-DIST-MVN-001], [EQ-FILT-KF-004].

    References:
        [REF-MARDIA-KENT-BIBBY-1979, Chapter 1], [REF-SARKKA-2013, Chapter 12].

    """
    lower = cholesky(covariance)
    whitened = solve_lower(lower, residual)
    log_det = 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))
    quadratic = math.fsum(value * value for value in whitened)
    return -0.5 * (len(residual) * _LOG_TWO_PI + log_det + quadratic)


@_equation("EQ-FILT-KF-002")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, Theorem 4.2.7; Section 3.1, Algorithms 3.1.1-3.1.2",
    review="locator_checked",
    relation="background",
    note=(
        "Gives Cholesky factorization and the two triangular solves used to "
        "apply the inverse innovation covariance."
    ),
)
@_source(
    "REF-SARKKA-2013",
    where="Section 4.3, Theorem 4.2, Eq. (4.21)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the gain as cross-covariance times inverse innovation "
        "covariance. The implementation obtains it through Cholesky solves."
    ),
)
def gain_from_cross_covariance(cross: Matrix, innovation_covariance: Matrix) -> Matrix:
    """Return ``K = C S^-1`` by Cholesky solves, never by explicit inversion.

    Args:
        cross: ``n`` by ``m`` state-observation cross-covariance ``C``.
        innovation_covariance: ``m`` by ``m`` positive-definite ``S``.

    Returns:
        ``n`` by ``m`` gain.

    Raises:
        ValueError: If ``S`` is not positive definite.

    Equation:
        [EQ-FILT-KF-002].

    References:
        [REF-SARKKA-2013, Chapter 4], [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    lower = cholesky(innovation_covariance)
    return tuple(cholesky_solve(lower, row) for row in cross)


@_equation("EQ-FILT-KF-002")
@_equation("EQ-FILT-KF-003")
@_equation("EQ-FILT-KF-004")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where="Chapter 5", relation="background")
@_source(
    "REF-KALMAN-1960",
    where="Theorem 3, Eqs. (28)-(32)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the linear gain-and-covariance update background. Applying it "
        "after nonlinear model linearization needs a separate attribution."
    ),
)
@_source("REF-SIMON-2006", where="Chapter 5", relation="background")
def linear_gaussian_update(
    predicted: GaussianState,
    observation: Sequence[float],
    predicted_observation: Vector,
    observation_matrix: Matrix,
    observation_covariance: Matrix,
) -> MeasurementUpdate:
    """Condition a Gaussian prediction on a linear(ized) observation.

    ``S = H P H' + R``, ``K = P H' S^-1``, ``m+ = m + K (y - y_hat)``, and the
    Joseph form ``P+ = (I - K H) P (I - K H)' + K R K'``.

    Args:
        predicted: Predicted state ``N(m, P)``.
        observation: Observation ``y``.
        predicted_observation: ``y_hat`` (``H m`` or ``h(m)``).
        observation_matrix: ``H`` (exact or a Jacobian).
        observation_covariance: Positive-definite ``R``.

    Returns:
        Filtered state, innovation, ``S``, gain, and log-likelihood term.

    Raises:
        ValueError: If shapes disagree or ``S`` is not positive definite.

    Equation:
        [EQ-FILT-KF-002], [EQ-FILT-KF-003], [EQ-FILT-KF-004].

    References:
        [REF-KALMAN-1960], [REF-SIMON-2006, Chapter 5],
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001, Chapter 5].

    """
    size = len(predicted.mean)
    y = _observation_vector(observation, len(observation_matrix))
    if len(observation_matrix[0]) != size:
        raise ValueError("observation matrix columns must equal state dimension")
    innovation = tuple(a - b for a, b in zip(y, predicted_observation, strict=True))
    innovation_covariance = add(
        sandwich(observation_matrix, predicted.covariance), observation_covariance
    )
    cross = matmul(predicted.covariance, transpose(observation_matrix))
    gain = gain_from_cross_covariance(cross, innovation_covariance)
    correction = matvec(gain, innovation)
    mean = tuple(a + b for a, b in zip(predicted.mean, correction, strict=True))
    residual_map = add(identity(size), matmul(gain, observation_matrix), scale=-1.0)
    covariance = add(
        sandwich(residual_map, predicted.covariance),
        sandwich(gain, observation_covariance),
    )
    log_likelihood = gaussian_log_density(innovation, innovation_covariance)
    return MeasurementUpdate(
        GaussianState(mean, covariance),
        innovation,
        innovation_covariance,
        gain,
        log_likelihood,
    )


@_equation("EQ-FILT-KF-001")
@_source(
    "REF-KALMAN-1960",
    where="Theorem 3, Eqs. (29)-(32)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives transition of the estimate and covariance with additive process "
        "noise. The library separates prediction and conditioning into "
        "different calls."
    ),
)
@_source(
    "REF-SARKKA-2013",
    where="Section 4.3, Theorem 4.2, Eq. (4.20)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the one-step affine Gaussian prediction moments for the linear "
        "state update."
    ),
)
@_scientific_method(
    "uncertis.kalman_predict", operation="inverse.filtering.gaussian_prediction"
)
def kalman_predict(
    model: LinearGaussianStateSpace,
    state: GaussianState,
    control: Sequence[float] | None = None,
) -> GaussianState:
    """Propagate a Gaussian belief one step through linear dynamics.

    ``m^- = F m + B u`` and ``P^- = F P F' + Q``.

    Args:
        model: Linear-Gaussian model.
        state: Filtered state at time ``k-1``.
        control: Optional control ``u_k``.

    Returns:
        Predicted state at time ``k``.

    Raises:
        TypeError: If the model or state has the wrong type.
        ValueError: If dimensions disagree.

    Equation:
        [EQ-FILT-KF-001].

    References:
        [REF-KALMAN-1960], [REF-SARKKA-2013, Chapter 4].

    """
    if not isinstance(model, LinearGaussianStateSpace):
        raise TypeError("model must be a LinearGaussianStateSpace")
    _require_state(state, model.state_dimension)
    mean = model.transition(state.mean, control)
    covariance = add(
        sandwich(model.transition_matrix, state.covariance), model.process_covariance
    )
    return GaussianState(mean, covariance)


@_equation("EQ-FILT-KF-002")
@_equation("EQ-FILT-KF-003")
@_equation("EQ-FILT-KF-004")
@_source(
    "REF-KALMAN-1960",
    where="Theorem 3, Eqs. (28)-(32)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives gain-based linear conditioning in the paper's notation. The "
        "modern separate measurement-noise covariance requires its own source."
    ),
)
@_source("REF-SIMON-2006", where="Chapter 5", relation="background")
@_scientific_method(
    "uncertis.kalman_update", operation="inverse.filtering.measurement_update"
)
def kalman_update(
    model: LinearGaussianStateSpace,
    predicted: GaussianState,
    observation: Sequence[float],
) -> MeasurementUpdate:
    """Condition a predicted state on one linear-Gaussian observation.

    Args:
        model: Linear-Gaussian model supplying ``H`` and ``R``.
        predicted: Predicted state at time ``k``.
        observation: Observation ``y_k``.

    Returns:
        Measurement update with the Joseph-form filtered covariance.

    Raises:
        TypeError: If the model or state has the wrong type.
        ValueError: If dimensions disagree.

    Equation:
        [EQ-FILT-KF-002], [EQ-FILT-KF-003], [EQ-FILT-KF-004].

    References:
        [REF-KALMAN-1960], [REF-SIMON-2006, Chapter 5].

    """
    if not isinstance(model, LinearGaussianStateSpace):
        raise TypeError("model must be a LinearGaussianStateSpace")
    _require_state(predicted, model.state_dimension)
    return linear_gaussian_update(
        predicted,
        observation,
        model.observe(predicted.mean),
        model.observation_matrix,
        model.observation_covariance,
    )


@_equation("EQ-FILT-KF-002")
@_source("REF-HIGHAM-2002", where="Chapter 1", relation="background")
@_source("REF-SARKKA-2013", where="Chapter 4", relation="background")
def _noise_ratio(noise: Matrix, innovation_covariance: Matrix) -> float:
    """Return the smallest ratio ``R_ii / S_ii`` of a noise variance to ``S``.

    Args:
        noise: Observation noise covariance ``R``.
        innovation_covariance: Innovation covariance ``S = H P H' + R``.

    Returns:
        ``min_i R_ii / S_ii``, in ``[0, 1]`` for a positive semidefinite
        ``H P H'`` up to rounding.

    Equation:
        [EQ-FILT-KF-002].

    References:
        [REF-HIGHAM-2002, Chapter 1], [REF-SARKKA-2013, Chapter 4].

    """
    return min(noise[i][i] / innovation_covariance[i][i] for i in range(len(noise)))


@_equation("EQ-LINALG-002")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
@_source("REF-HIGHAM-2002", where="Chapter 9", relation="background")
def _prediction_information(covariance: Matrix) -> tuple[Matrix | None, float]:
    """Return ``P^-1`` and the diagonal-scaled closeness to singular of ``P``.

    ``nu = max_i P_ii (P^-1)_ii`` equals the largest ``1 / (1 - R_i^2)`` over
    the multiple correlations ``R_i`` of one state with the others; it is one
    for a diagonal matrix of any scale and grows without bound as ``P`` tends
    to a singular matrix, whatever the units of the states.

    Args:
        covariance: Predicted covariance ``P``.

    Returns:
        The inverse and ``nu``, or ``(None, inf)`` when ``P`` is not
        numerically positive definite.

    Equation:
        [EQ-LINALG-002].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2], [REF-HIGHAM-2002, Chapter 9].

    """
    try:
        inverse = inverse_spd(covariance)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None, math.inf
    spread = max(covariance[i][i] * inverse[i][i] for i in range(len(covariance)))
    if not math.isfinite(spread):
        return None, math.inf
    return inverse, spread


@_equation("EQ-FILT-KF-002")
@_source(
    "REF-SARKKA-2013",
    where="Section 4.3, Eq. (4.21)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (users.aalto.fi). Earlier "
        "locator: Chapter 4."
    ),
)
@_source("REF-SIMON-2006", where="Chapter 6", relation="background")
def _information_update(
    model: LinearGaussianStateSpace,
    predicted: GaussianState,
    innovation: Vector,
    prior_information: Matrix,
) -> tuple[GaussianState, Matrix] | None:
    """Condition a prediction on an observation in information form.

    ``P^+ = (P^-1 + H' R^-1 H)^-1``, ``K = P^+ H' R^-1`` and
    ``m^+ = m + K (y - H m)``. Every term is added, never subtracted, so a
    noise variance below the rounding of ``H P H'`` costs no digits, whereas
    the covariance form forms ``S = H P H' + R`` and ``I - K H`` with absolute
    error ``eps`` where the small posterior entries are of the size of
    ``R / S``.

    Args:
        model: Linear-Gaussian model supplying ``H`` and ``R``.
        predicted: Predicted state ``N(m, P^-)``.
        innovation: Innovation ``y - H m``.
        prior_information: ``(P^-)^-1``.

    Returns:
        The filtered state and the gain, or ``None`` when the noise
        covariance or the posterior information matrix is not (numerically)
        positive definite or the result overflows.

    Equation:
        [EQ-FILT-KF-002].

    References:
        [REF-SIMON-2006, Chapter 6], [REF-SARKKA-2013, Section 4.3, Eq. (4.21)].

    """
    observation = model.observation_matrix
    try:
        noise_information = inverse_spd(model.observation_covariance)
        information = add(
            prior_information, sandwich(transpose(observation), noise_information)
        )
        covariance = inverse_spd(information)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    gain = matmul(matmul(covariance, transpose(observation)), noise_information)
    correction = matvec(gain, innovation)
    mean = tuple(a + b for a, b in zip(predicted.mean, correction, strict=True))
    if not all(math.isfinite(v) for v in mean) or not all(
        math.isfinite(v) for row in covariance for v in row
    ):
        return None
    return GaussianState(mean, covariance), gain


@_equation("EQ-FILT-BAYES-001")
@_equation("EQ-FILT-KF-001")
@_equation("EQ-FILT-KF-002")
@_equation("EQ-FILT-KF-003")
@_equation("EQ-FILT-KF-004")
@_source(
    "REF-KALMAN-1960",
    where="Theorem 3, Eqs. (28)-(32)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives optimal linear filtering in the article's state-transition form. "
        "The library's separate measurement covariance and likelihood are "
        "covered by later sources."
    ),
)
@_source(
    "REF-SARKKA-2013",
    where="Section 4.3, Theorem 4.2, Eqs. (4.19)-(4.21); Section 12.3, Eq. (12.38)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the linear Gaussian filtering recursion and the accumulation of "
        "innovation likelihood."
    ),
)
@_scientific_method(
    "uncertis.kalman_filter", operation="inverse.filtering.linear_gaussian_filter"
)
def kalman_filter(
    model: LinearGaussianStateSpace,
    observations: Sequence[Observation],
    *,
    controls: Sequence[Sequence[float] | None] | None = None,
) -> KalmanFilterResult:
    """Run the Kalman filter over an observation sequence.

    A ``None`` observation is treated as missing: the update is skipped, the
    filtered state equals the prediction, and the likelihood term is zero.

    The update is the Joseph covariance form. Its loss is visible in the
    smallest ratio ``R_ii / S_ii`` of a noise variance to the innovation
    variance ``S = H P^- H' + R``, recorded in ``min_noise_ratio``:

    * Below ``2**-53`` the sum ``S`` cannot hold ``R`` and ``1 - K H`` rounds
      to a wrong value (with ``P_0 = I`` and ``R = 1e-30`` the small
      filtered variance is 1.4e-2 off). The step is then recomputed in
      information form, which adds positive terms only (error ``5e-16``
      in the same example) and is listed in ``information_form_steps``.
    * A diffuse prior (``P_0 = 1e12 I`` or larger) followed by a precise
      sensor loses digits before the update, in the prediction
      ``F P F' + Q``: the entries of size ``1e12`` carry an absolute error of
      ``1e-4`` while the direction that the sensor reveals has variance of
      order one, so neither update form recovers them. For a step with a
      ratio below ``1e-6`` the loss is estimated as ``eps * nu`` with
      ``nu = max_i P_ii (P^-1)_ii`` (the diagonal-scaled closeness of the
      predicted covariance to singular); above ``1e-8``, or when the
      information form is unavailable because the predicted or noise
      covariance is singular, the step is listed in ``degraded_steps`` and
      :class:`KalmanConditioningWarning` is issued.

    Steps with a ratio of ``1e-6`` or more take the Joseph form unchanged and
    are bit-identical to earlier results. For an observation of dimension above
    one the log-likelihood term is still computed from ``S``.

    Args:
        model: Linear-Gaussian model.
        observations: Observations ``y_1, ..., y_T`` (``None`` if missing).
        controls: Optional controls ``u_1, ..., u_T``.

    Returns:
        Filtered and predicted states, innovations, gains, and the
        innovation-form log marginal likelihood, with ``min_noise_ratio``,
        ``information_form_steps`` and ``degraded_steps`` as the record of
        the conditioning of the updates.

    Raises:
        TypeError: If the model has the wrong type.
        ValueError: If observations are empty or misshapen.

    Warns:
        KalmanConditioningWarning: If a step is estimated to have lost digits.

    Equation:
        [EQ-FILT-BAYES-001], [EQ-FILT-KF-001], [EQ-FILT-KF-002],
        [EQ-FILT-KF-003], [EQ-FILT-KF-004].

    References:
        [REF-KALMAN-1960], [REF-SARKKA-2013, Chapters 4 and 12].

    """
    if not isinstance(model, LinearGaussianStateSpace):
        raise TypeError("model must be a LinearGaussianStateSpace")
    data = tuple(observations)
    if not data:
        raise ValueError("observations must be non-empty")
    plan = _control_plan(controls, len(data))
    state = GaussianState(model.initial_mean, model.initial_covariance)
    filtered = [state]
    predicted_states: list[GaussianState] = []
    cross_covariances: list[Matrix] = []
    innovations: list[Vector | None] = []
    innovation_covariances: list[Matrix | None] = []
    gains: list[Matrix | None] = []
    terms: list[float] = []
    smallest_ratio: float | None = None
    reformulated: list[int] = []
    degraded: list[int] = []
    worst_loss = 0.0
    worst_ratio = 1.0
    for step, (observation, control) in enumerate(zip(data, plan, strict=True), 1):
        predicted = kalman_predict(model, state, control)
        cross_covariances.append(
            matmul(state.covariance, transpose(model.transition_matrix))
        )
        predicted_states.append(predicted)
        if observation is None:
            state = predicted
            innovations.append(None)
            innovation_covariances.append(None)
            gains.append(None)
            terms.append(0.0)
        else:
            update = kalman_update(model, predicted, observation)
            ratio = _noise_ratio(
                model.observation_covariance, update.innovation_covariance
            )
            if smallest_ratio is None or ratio < smallest_ratio:
                smallest_ratio = ratio
            if ratio < _SCREEN_RATIO:
                prior_information, spread = _prediction_information(
                    predicted.covariance
                )
                loss = _EPSILON * spread
                if ratio < _REFORMULATION_RATIO:
                    alternative = (
                        None
                        if prior_information is None
                        else _information_update(
                            model, predicted, update.innovation, prior_information
                        )
                    )
                    if alternative is None:
                        loss = math.inf
                    else:
                        reformulated.append(step)
                        update = replace(
                            update, state=alternative[0], gain=alternative[1]
                        )
                if loss > _LOSS_TOLERANCE and (
                    math.isfinite(loss) or ratio < _REFORMULATION_RATIO
                ):
                    degraded.append(step)
                    worst_loss = max(worst_loss, loss)
                    worst_ratio = min(worst_ratio, ratio)
            state = update.state
            innovations.append(update.innovation)
            innovation_covariances.append(update.innovation_covariance)
            gains.append(update.gain)
            terms.append(update.log_likelihood)
        filtered.append(state)
    if degraded:
        warnings.warn(
            f"the filtered covariance at step(s) {degraded} has lost digits: "
            f"the noise variance is down to {worst_ratio:.3g} of the "
            "innovation variance and the estimated relative error is "
            f"{worst_loss:.3g} (a singular predicted or noise covariance "
            "makes it infinite); a diffuse prior followed by a precise "
            "sensor needs an exact diffuse initialisation",
            KalmanConditioningWarning,
            stacklevel=2,
        )
    return KalmanFilterResult(
        tuple(filtered),
        tuple(predicted_states),
        tuple(cross_covariances),
        tuple(innovations),
        tuple(innovation_covariances),
        tuple(gains),
        tuple(terms),
        "kalman",
        smallest_ratio,
        tuple(reformulated),
        tuple(degraded),
    )


@_equation("EQ-FILT-RTS-001")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.5", relation="background")
@_source(
    "REF-SARKKA-2013",
    where="Section 8.2, Theorem 8.2",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (users.aalto.fi). Earlier "
        "locator: Chapter 8."
    ),
)
def _range_gain(cross: Matrix, covariance: Matrix, step: int) -> Matrix:
    """Return ``C P^+`` for a singular positive-semidefinite ``P``.

    ``P = V diag(lambda) V'`` is split at the floor ``64 n eps lambda_max``:
    eigenvalues above it span the range, those within it are rounding noise
    of a zero eigenvalue, and the gain is ``C V_r diag(1/lambda_r) V_r'``.
    The rows of ``C = P_f F'`` lie in that range because
    ``P = F P_f F' + Q`` with ``Q`` positive semidefinite, so the gain does
    not depend on the null directions.

    Args:
        cross: ``n`` by ``n`` cross-covariance ``C``.
        covariance: Predicted covariance ``P`` of step ``step``.
        step: One-based step, used in messages.

    Returns:
        The ``n`` by ``n`` smoother gain.

    Raises:
        ValueError: If ``P`` has an eigenvalue below ``-64 n eps lambda_max``
            or is not finite, or a row of ``C`` has a relative part above
            ``1.5e-8`` outside the range of ``P``.

    Equation:
        [EQ-FILT-RTS-001].

    References:
        [REF-SARKKA-2013, Chapter 8], [REF-GOLUB-VANLOAN-2013, Section 5.5].

    """
    size = len(covariance)
    try:
        values, vectors = symmetric_eigen(covariance)
    except ValueError as error:
        raise ValueError(
            f"predicted covariance at step {step} is not positive definite"
        ) from error
    top = max(abs(values[0]), abs(values[-1]))
    floor = _RANGE_TOLERANCE_FACTOR * size * _EPSILON * top
    if values[0] < -floor:
        raise ValueError(
            f"predicted covariance at step {step} is not positive semidefinite: "
            f"smallest eigenvalue {values[0]:.3g} against largest {top:.3g}"
        )
    kept = [j for j, value in enumerate(values) if value > floor]
    scale = max((abs(v) for row in cross for v in row), default=0.0)
    gain = []
    for row in cross:
        coords = tuple(
            math.fsum(row[i] * vectors[i][j] for i in range(size)) for j in kept
        )
        projected = tuple(
            math.fsum(vectors[i][j] * c for c, j in zip(coords, kept, strict=True))
            for i in range(size)
        )
        if any(
            abs(a - b) > _RANGE_RESIDUAL * scale
            for a, b in zip(row, projected, strict=True)
        ):
            raise ValueError(
                f"the cross-covariance at step {step} has a component outside "
                "the range of the singular predicted covariance"
            )
        weighted = tuple(c / values[j] for c, j in zip(coords, kept, strict=True))
        gain.append(
            tuple(
                math.fsum(
                    vectors[i][j] * w for w, j in zip(weighted, kept, strict=True)
                )
                for i in range(size)
            )
        )
    return tuple(gain)


@_equation("EQ-FILT-RTS-001")
@_source("REF-RAUCH-TUNG-STRIEBEL-1965", where=None, relation="background")
@_source(
    "REF-SARKKA-2013",
    where="Section 8.2, Theorem 8.2, Eq. (8.6)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the smoother gain and the backward conditional mean and "
        "covariance recursion."
    ),
)
@_scientific_method(
    "uncertis.kalman.rts_smoother",
    operation="inverse.filtering.fixed_interval_smoothing",
)
def rts_smoother(result: KalmanFilterResult) -> SmootherResult:
    """Run the Rauch-Tung-Striebel backward pass on a filter result.

    ``G_k = C_(k+1) (P^-_(k+1))^-1``,
    ``m^s_k = m_k + G_k (m^s_(k+1) - m^-_(k+1))``, and
    ``P^s_k = P_k + G_k (P^s_(k+1) - P^-_(k+1)) G_k'``, where
    ``C_(k+1) = Cov(x_k, x_(k+1) | y_1:k)`` equals ``P_k F'`` for linear
    dynamics. The same recursion smooths extended (Jacobian) and unscented
    (sigma-point cross-covariance) filter outputs.

    A predicted covariance that is singular (a state with no prior variance
    and no process noise, ``Q = 0`` with a singular ``P_0``) is allowed: the
    gain needs ``C P^+`` only on the range of the predicted covariance, where
    the rows of ``C`` lie, and is solved there through an eigendecomposition
    that treats eigenvalues within ``64 n eps lambda_max`` of zero as zero.
    A positive-definite predicted covariance takes the Cholesky solve as
    before.

    The backward pass inherits the loss of the forward pass and can amplify
    it. When the forward record lists ``degraded_steps``, one
    ``KalmanConditioningWarning`` says so. A predicted covariance that is
    numerically singular at or after a degraded step is refused: the
    singularity can then be an artefact of the lost digits, and the solve on
    the range would return moments without meaning.

    Args:
        result: Forward-pass record from a Gaussian filter.

    Returns:
        Smoothed states for ``k = 0..T`` and smoother gains.

    Raises:
        ValueError: If a predicted covariance has an eigenvalue below
            ``-64 n eps lambda_max`` (not positive semidefinite), a
            cross-covariance has a relative part above ``1.5e-8`` outside the
            range of a singular predicted covariance, or a predicted
            covariance is numerically singular at or after a degraded step
            of the forward pass.

    Equation:
        [EQ-FILT-RTS-001].

    References:
        [REF-RAUCH-TUNG-STRIEBEL-1965], [REF-SARKKA-2013, Chapters 8-9].

    """
    steps = result.steps
    degraded = tuple(getattr(result, "degraded_steps", ()))
    smoothed: list[GaussianState] = [result.filtered[-1]]
    gains: list[Matrix] = []
    for k in range(steps - 1, -1, -1):
        filtered = result.filtered[k]
        predicted = result.predicted[k]
        following = smoothed[0]
        try:
            gain = gain_from_cross_covariance(
                result.cross_covariances[k], predicted.covariance
            )
        except ValueError:
            earlier = [step for step in degraded if step <= k + 1]
            if earlier:
                raise ValueError(
                    f"the predicted covariance of step {k + 1} is numerically "
                    f"singular and the forward pass lost digits at step(s) "
                    f"{earlier}: the singularity cannot be told from that loss, "
                    "so the smoother gain is not defined; use an exact diffuse "
                    "initialisation or a proper prior"
                ) from None
            gain = _range_gain(result.cross_covariances[k], predicted.covariance, k + 1)
        mean_shift = matvec(
            gain,
            tuple(a - b for a, b in zip(following.mean, predicted.mean, strict=True)),
        )
        mean = tuple(a + b for a, b in zip(filtered.mean, mean_shift, strict=True))
        covariance = add(
            filtered.covariance,
            sandwich(gain, add(following.covariance, predicted.covariance, scale=-1.0)),
        )
        smoothed.insert(0, GaussianState(mean, covariance))
        gains.insert(0, gain)
    if degraded:
        warnings.warn(
            f"the forward pass lost digits at step(s) {list(degraded)}; the "
            "smoothed moments inherit that loss and can amplify it",
            KalmanConditioningWarning,
            stacklevel=2,
        )
    return SmootherResult(tuple(smoothed), tuple(gains))


@_equation("EQ-FILT-KF-005")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where="Chapter 5", relation="background")
@_source("REF-SIMON-2006", where="Chapter 7", relation="background")
@_scientific_method(
    "uncertis.steady_state_kalman", operation="inverse.filtering.steady_state_filter"
)
def steady_state_kalman(
    model: LinearGaussianStateSpace,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 10_000,
) -> SteadyStateKalman:
    """Iterate the discrete Riccati recursion to its fixed point.

    ``P^-_(k+1) = F (P^-_k - P^-_k H' S_k^-1 H P^-_k) F' + Q`` starting from
    ``P^-_1 = F P_0 F' + Q``. Convergence requires the usual detectability and
    stabilizability conditions; ``converged=False`` is reported rather than
    raised when the iteration limit is hit.

    Args:
        model: Time-invariant linear-Gaussian model.
        tolerance: Relative change that declares convergence: the largest
            entry change of ``P^-`` divided by its largest entry magnitude,
            so the criterion does not depend on the units of the state.
        max_iterations: Maximum number of Riccati iterations.

    Returns:
        Steady-state predicted/filtered covariances and gain.

    Raises:
        TypeError: If the model has the wrong type.
        ValueError: If ``tolerance`` or ``max_iterations`` is invalid.

    Equation:
        [EQ-FILT-KF-005].

    References:
        [REF-SIMON-2006, Chapter 7], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001,
        Chapter 5].

    """
    if not isinstance(model, LinearGaussianStateSpace):
        raise TypeError("model must be a LinearGaussianStateSpace")
    if not tolerance > 0.0:
        raise ValueError("tolerance must be positive")
    if isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    predicted = add(
        sandwich(model.transition_matrix, model.initial_covariance),
        model.process_covariance,
    )
    observation = model.observation_matrix
    zero = tuple(0.0 for _ in range(model.observation_dimension))
    for iteration in range(1, max_iterations + 1):
        update = linear_gaussian_update(
            GaussianState(model.initial_mean, predicted),
            zero,
            zero,
            observation,
            model.observation_covariance,
        )
        following = add(
            sandwich(model.transition_matrix, update.state.covariance),
            model.process_covariance,
        )
        # Purely relative: an absolute floor (such as max(1, |P|)) would let
        # covariances far below one in magnitude "converge" on the first step.
        scale = max(abs(v) for row in following for v in row)
        change = max(
            abs(a - b)
            for row_a, row_b in zip(following, predicted, strict=True)
            for a, b in zip(row_a, row_b, strict=True)
        )
        predicted = following
        if change <= tolerance * scale:
            final = linear_gaussian_update(
                GaussianState(model.initial_mean, predicted),
                zero,
                zero,
                observation,
                model.observation_covariance,
            )
            return SteadyStateKalman(
                predicted, final.state.covariance, final.gain, iteration, True
            )
    final = linear_gaussian_update(
        GaussianState(model.initial_mean, predicted),
        zero,
        zero,
        observation,
        model.observation_covariance,
    )
    return SteadyStateKalman(
        predicted, final.state.covariance, final.gain, max_iterations, False
    )
