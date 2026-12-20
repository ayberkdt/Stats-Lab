"""Fisher information of parameters in the observation matrix and the prior.

Experimental.

:mod:`uncertis.inverse.filtering.state_space_information` treats a linear Gaussian
state-space model whose parameters ``theta`` enter the transition ``F``, the
process covariance ``Q`` and the noise covariance ``R`` while the observation
matrix ``H`` and the prior ``x_0 ~ N(m_0, P_0)`` are known. This module lets
``theta`` enter every one of the six objects,

``x_t = F(theta) x_{t-1} + w_t``, ``w_t ~ N(0, Q(theta))``,
``y_t = H(theta) x_t + v_t``, ``v_t ~ N(0, R(theta))``,
``x_0 ~ N(m_0(theta), P_0(theta))``,

so that the gain or position of a sensor, the prior mean of a bias and the
prior spread of an initial state can be parameters. Everything is derived
here from the innovation form of the likelihood and checked against the dense
stacked Gaussian information:

- the covariance recursion is differentiated with the extra terms of a
  parameter in ``H`` and in ``P_0`` ([EQ-MEAS-DES-090]); the derivative of the
  filtered mean starts from ``d m_0 / d theta`` instead of zero;
- the Fisher information is the sum over the readings of the second moment of
  the derivative of the innovation, ``d nu_i = -(dH_i m^- + H g_i)``, plus the
  trace term of the innovation covariance ([EQ-MEAS-DES-091]); the second
  moment is propagated exactly through the system that generates the
  readings, in an augmented vector that holds the state, the filter mean and
  its derivatives, so the stacked covariance is never formed;
- the score is the gradient of the log-likelihood along one record
  ([EQ-MEAS-DES-092]), with mean zero and covariance equal to the
  information at the true parameter.

When ``H``, ``m_0`` and ``P_0`` are constants the model is the one of
:class:`~uncertis.inverse.filtering.StateSpaceParameterModel` and every quantity equals
its result; constants are given as plain matrices and vectors.

Steps and controls ([EQ-MEAS-DES-141]). ``F``, ``Q``, ``H``, ``R`` and the
control matrix ``B`` may depend on the step as well as on ``theta``: pass a
:class:`PerStep` in place of the object, either one entry per step or a
function of ``(theta, k)``. The recursion then reads ``x_k = F_k x_{k-1} +
B_k u_k + w_k``, ``w_k ~ N(0, Q_k)`` and ``y_k = H_k x_k + v_k`` with the
steps counted from one, and the prior ``m_0``, ``P_0`` stays that of
``x_0``. A known control sequence ``u_1, ..., u_T`` is passed to
``log_likelihood``, ``score``, ``information`` and ``simulate`` with the
keyword ``controls``, in the form of
``kalman_filter(..., controls=...)`` (one vector or ``None`` per step). A model
none of whose objects is a :class:`PerStep` and that is called without
controls takes the code path of the model without steps, so its results are
those of that model bit for bit.

Common pitfalls:
    - The prior is part of the model: a parameter in ``m_0`` or ``P_0``
      changes the law of the first state, and the information counts that
      change through the readings only, so a prior parameter that no reading
      can see (a state that is never observed) gives a singular matrix.
    - A parameter that enters ``H`` and ``m_0`` only through the product
      ``H m_0`` cannot be separated by one reading; the information matrix
      is then singular (rank one in that pair), which is the exact answer and
      not a numerical failure.
    - Central differences use the step ``step * (1 + |theta_i|)``; pass exact
      derivatives when the model has them.
    - The information is local: it depends on ``theta`` through all six
      objects, so a design that is best at one value need not be best at
      another.
    - The controls are known and fixed: the information is that of ``theta``
      for the record generated with those controls. A parameter that enters
      only the control matrix has information only through a nonzero control
      (one that also enters ``F``, ``H`` or a covariance has information
      without it). For a record that follows the controlled model the law of
      the innovation does not depend on the control, but its derivative with
      respect to a parameter of ``B`` does.
    - The prior ``m_0``, ``P_0`` and their derivatives cannot be a
      :class:`PerStep`; the constructor refuses it.
    - A :class:`PerStep` object counts its entries against the number of
      readings, or against ``steps`` for the information; a sequence that is
      too long is refused as well as one that is too short.
    - Only the models with linear maps are covered. Nonlinear filters and
      the derivatives of smoothers are not.

Layer: ``filtering`` (6); it uses the public Kalman filter of this package and
the private matrix helpers of
:mod:`uncertis.inverse.filtering.state_space_information`.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-SARKKA-2013], [REF-PUKELSHEIM-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._dense import dot as _dot
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.inverse._shared import matvec as _matvec
from uncertis.inverse.filtering.kalman import (
    GaussianState,
    KalmanFilterResult,
    Observation,
    kalman_filter,
    kalman_predict,
    kalman_update,
)
from uncertis.inverse.filtering.state_space import (
    LinearGaussianStateSpace,
    StateSpaceSimulation,
    _control_plan,
    _gaussian_draw,
    simulate,
)
from uncertis.inverse.filtering.state_space_information import (
    _block_get,
    _block_set,
    _central_matrices,
    _identity_rows,
    _mask,
    _mm,
    _plus,
    _Rows,
    _sym,
    _tr,
    _trace_product,
    _zeros,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    inverse_spd,
    matmul,
    transpose,
)

__all__ = [
    "ModelDerivatives",
    "PerStep",
    "StateSpaceObservationModel",
]

MatrixFunction = Callable[[Sequence[float]], Sequence[Sequence[float]]]
MatrixDerivatives = Callable[[Sequence[float]], Sequence[Sequence[Sequence[float]]]]
VectorFunction = Callable[[Sequence[float]], Sequence[float]]
VectorDerivatives = Callable[[Sequence[float]], Sequence[Sequence[float]]]
Controls = Sequence[Sequence[float] | None] | None


@dataclass(frozen=True)
class PerStep:
    """A model object that changes with the step.

    Give either ``items``, one entry per step, or ``function``, a function of
    the parameter and the one-based step. As a model object an entry is a
    constant matrix or a function of ``theta``; ``function`` returns a matrix.
    As the exact derivative of such an object an entry is a function of
    ``theta`` returning the ``p`` derivative matrices, or ``None`` for central
    differences at that step, and ``function`` returns the ``p`` matrices.

    Args:
        items: One entry per step ``1, ..., T``; the count is checked against
            the number of readings.
        function: Function ``(theta, k)`` of the parameter and the step.

    Raises:
        ValueError: If neither or both of ``items`` and ``function`` are
            given, ``items`` is empty or ``function`` is not callable.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """

    items: Sequence[object] | None = None
    function: Callable[[Sequence[float], int], object] | None = None

    @_equation("EQ-MEAS-DES-141")
    def __post_init__(self) -> None:
        """Validate that exactly one of the two forms is given.

        Raises:
            ValueError: If neither or both of ``items`` and ``function`` are
                given, ``items`` is empty or ``function`` is not callable.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        if (self.items is None) == (self.function is None):
            raise ValueError("give exactly one of items and function")
        if self.items is not None:
            items = tuple(self.items)
            if not items:
                raise ValueError("items must not be empty")
            object.__setattr__(self, "items", items)
        elif not callable(self.function):
            raise ValueError("function must be callable")


MatrixSpec = MatrixFunction | Sequence[Sequence[float]] | PerStep
VectorSpec = VectorFunction | Sequence[float]
DerivativeSpec = MatrixDerivatives | PerStep | None


@_equation("EQ-MEAS-DES-090")
def _central_vectors(
    function: VectorFunction, theta: Vector, step: float
) -> tuple[Vector, ...]:
    """Return the central-difference derivatives of a vector function.

    Args:
        function: Parameter to vector.
        theta: Point of evaluation.
        step: Relative step, positive.

    Returns:
        One vector per parameter, ``(f(theta + h e_i) - f(theta - h e_i)) /
        (2 h)`` with ``h = step (1 + |theta_i|)``.

    References:
        [EQ-MEAS-DES-090]. The central difference quotient.

    """
    out: list[Vector] = []
    for i, value in enumerate(theta):
        h = step * (1.0 + abs(value))
        up = list(theta)
        down = list(theta)
        up[i] = value + h
        down[i] = value - h
        plus = as_vector(function(up), name="vector function")
        minus = as_vector(function(down), name="vector function")
        out.append(tuple((a - b) / (2.0 * h) for a, b in zip(plus, minus, strict=True)))
    return tuple(out)


@_equation("EQ-MEAS-DES-090")
def _check_shapes(
    derivatives: Sequence[Sequence[Sequence[float]]],
    rows: int,
    cols: int,
    name: str,
) -> None:
    """Require every derivative matrix to have the shape of its object.

    Args:
        derivatives: The ``p`` derivative matrices of one object.
        rows: Row count of the object.
        cols: Column count of the object.
        name: Name used in the error message.

    Raises:
        ValueError: If a derivative matrix has another shape.

    References:
        [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

    """
    for i, matrix in enumerate(derivatives):
        if len(matrix) != rows or any(len(row) != cols for row in matrix):
            raise ValueError(f"{name} derivative {i} must have shape {rows} by {cols}")


@_equation("EQ-MEAS-DES-090")
def _check_derivatives(der: ModelDerivatives, model: LinearGaussianStateSpace) -> None:
    """Require every derivative to have the shape of its model object.

    The shapes are read from the model already evaluated at the parameter, so
    no model function is called again.

    Args:
        der: Derivatives of the model objects.
        model: Model at the same parameter value.

    Raises:
        ValueError: If a derivative matrix or vector has another shape.

    References:
        [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

    """
    n = model.state_dimension
    m = model.observation_dimension
    _check_shapes(der.transition, n, n, "transition")
    _check_shapes(der.process_covariance, n, n, "process_covariance")
    _check_shapes(der.observation_covariance, m, m, "observation_covariance")
    _check_shapes(der.observation_matrix, m, n, "observation_matrix")
    _check_shapes(der.initial_covariance, n, n, "initial_covariance")
    if any(len(v) != n for v in der.initial_mean):
        raise ValueError(f"initial_mean derivative must have length {n}")
    if model.control_matrix is not None:
        _check_shapes(
            der.control_matrix, n, len(model.control_matrix[0]), "control_matrix"
        )


@_equation("EQ-FILT-KF-004")
def _run_filter(
    model: LinearGaussianStateSpace,
    data: Sequence[Observation],
    controls: Controls = None,
) -> KalmanFilterResult:
    """Run the Kalman filter and name the step of a refused innovation matrix.

    Args:
        model: Model at one parameter value.
        data: One observation vector or ``None`` per step.
        controls: Optional known controls, one vector or ``None`` per step.

    Returns:
        The filter result of the data.

    Raises:
        ValueError: If the data are invalid, or, naming the one-based step,
            if an innovation covariance is not positive definite or
            overflows (a non-finite sum in the log-density).

    References:
        [EQ-FILT-KF-004]. No mathematical equation is evaluated.

    """
    try:
        return kalman_filter(model, data, controls=controls)
    except ValueError as error:
        if not any(key in str(error) for key in ("positive definite", "fsum")):
            raise
        for count in range(1, len(data) + 1):
            try:
                kalman_filter(
                    model,
                    data[:count],
                    controls=None if controls is None else tuple(controls)[:count],
                )
            except ValueError as inner:
                if "fsum" in str(inner):
                    raise ValueError(
                        f"the log-density is not finite (overflow) at step {count}"
                    ) from inner
                if "positive definite" in str(inner):
                    raise ValueError(
                        "innovation covariance is not positive definite "
                        f"at step {count}"
                    ) from error
                raise
        raise


@_equation("EQ-FILT-KF-001")
@_equation("EQ-FILT-KF-002")
@_equation("EQ-FILT-KF-004")
def _run_stepwise_filter(
    models: Sequence[LinearGaussianStateSpace],
    data: Sequence[Observation],
    controls: Controls = None,
) -> KalmanFilterResult:
    """Run the Kalman filter with one model per step.

    The recursion is that of :func:`~uncertis.inverse.filtering.kalman_filter`, built
    from the same prediction and update functions, with the model of step
    ``k`` used for the prediction and the update of reading ``k``; the prior
    is that of the first model.

    Args:
        models: One model per step, all with the same prior.
        data: One observation vector or ``None`` per step.
        controls: Optional known controls, one vector or ``None`` per step.

    Returns:
        The filter result of the data.

    Raises:
        ValueError: If the data are empty or invalid, or, naming the
            one-based step, if an innovation covariance is not positive
            definite, overflows, or a control or a reading is invalid.

    References:
        [EQ-FILT-KF-001], [EQ-FILT-KF-002], [EQ-FILT-KF-004].

    """
    if not data:
        raise ValueError("observations must be non-empty")
    plan = _control_plan(controls, len(data))
    first = models[0]
    state = GaussianState(first.initial_mean, first.initial_covariance)
    filtered = [state]
    predicted_states: list[GaussianState] = []
    cross_covariances: list[Matrix] = []
    innovations: list[Vector | None] = []
    innovation_covariances: list[Matrix | None] = []
    gains: list[Matrix | None] = []
    terms: list[float] = []
    for t, (observation, control) in enumerate(zip(data, plan, strict=True)):
        model = models[t]
        try:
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
                state = update.state
                innovations.append(update.innovation)
                innovation_covariances.append(update.innovation_covariance)
                gains.append(update.gain)
                terms.append(update.log_likelihood)
        except ValueError as error:
            text = str(error)
            if "fsum" in text:
                raise ValueError(
                    f"the log-density is not finite (overflow) at step {t + 1}"
                ) from error
            if "positive definite" in text:
                raise ValueError(
                    f"innovation covariance is not positive definite at step {t + 1}"
                ) from error
            raise ValueError(f"{text} (step {t + 1})") from error
        filtered.append(state)
    return KalmanFilterResult(
        tuple(filtered),
        tuple(predicted_states),
        tuple(cross_covariances),
        tuple(innovations),
        tuple(innovation_covariances),
        tuple(gains),
        tuple(terms),
        "kalman",
    )


@_equation("EQ-FILT-KF-004")
def _filter_models(
    models: Sequence[LinearGaussianStateSpace],
    data: Sequence[Observation],
    controls: Controls = None,
) -> KalmanFilterResult:
    """Run the filter with the plain routine when one model serves every step.

    Args:
        models: One model per step; the same object repeated when the model
            does not depend on the step.
        data: One observation vector or ``None`` per step.
        controls: Optional known controls.

    Returns:
        The filter result of the data.

    Raises:
        ValueError: As :func:`_run_filter` and :func:`_run_stepwise_filter`.

    References:
        [EQ-FILT-KF-004]. No mathematical equation is evaluated.

    """
    if all(model is models[0] for model in models):
        return _run_filter(models[0], data, controls)
    return _run_stepwise_filter(models, data, controls)


@dataclass(frozen=True, slots=True)
class ModelDerivatives:
    """Derivatives of the model objects with respect to every parameter.

    Attributes:
        transition: ``p`` matrices ``dF / dtheta_i``.
        process_covariance: ``p`` matrices ``dQ / dtheta_i``.
        observation_covariance: ``p`` matrices ``dR / dtheta_i``.
        observation_matrix: ``p`` matrices ``dH / dtheta_i``.
        initial_mean: ``p`` vectors ``d m_0 / dtheta_i``.
        initial_covariance: ``p`` matrices ``dP_0 / dtheta_i``.
        control_matrix: ``p`` matrices ``dB / dtheta_i``; empty when the model
            has no control matrix.

    References:
        [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

    """

    transition: tuple[Matrix, ...]
    process_covariance: tuple[Matrix, ...]
    observation_covariance: tuple[Matrix, ...]
    observation_matrix: tuple[Matrix, ...]
    initial_mean: tuple[Vector, ...]
    initial_covariance: tuple[Matrix, ...]
    control_matrix: tuple[Matrix, ...] = ()


@dataclass(frozen=True)
class _Step:
    """Filter quantities of one step with a reading.

    Attributes:
        s_inverse: Inverse innovation covariance.
        d_s: Derivatives ``dS / dtheta_i``.
        gain: Kalman gain ``K``.
        d_gain: Derivatives ``dK / dtheta_i``.

    References:
        [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

    """

    s_inverse: _Rows
    d_s: tuple[_Rows, ...]
    gain: _Rows
    d_gain: tuple[_Rows, ...]


_STEP_FIELDS = (
    "transition",
    "process_covariance",
    "observation_covariance",
    "observation_matrix",
    "control_matrix",
)


@dataclass(frozen=True)
class StateSpaceObservationModel:
    """Linear Gaussian state-space model with parameters in every object.

    ``x_t = F(theta) x_{t-1} + B(theta) u_t + w_t``, ``w_t ~ N(0, Q(theta))``,
    ``y_t = H(theta) x_t + v_t``, ``v_t ~ N(0, R(theta))`` and
    ``x_0 ~ N(m_0(theta), P_0(theta))``. Each of the objects is a function of
    ``theta`` or a constant (a plain matrix or vector), whose derivative is
    then zero. ``F``, ``Q``, ``H``, ``R`` and ``B`` may also be a
    :class:`PerStep`, which makes them depend on the step; the control matrix
    and the controls are optional.

    Args:
        transition: Function from ``theta`` to the ``n`` by ``n`` matrix
            ``F``, or a constant matrix, or a :class:`PerStep` of these.
        process_covariance: Function from ``theta`` to the positive
            semidefinite ``Q``, or a constant, or a :class:`PerStep`.
        observation_covariance: Function from ``theta`` to the positive
            definite ``R`` (``m`` by ``m``), or a constant, or a
            :class:`PerStep`.
        observation_matrix: Function from ``theta`` to the ``m`` by ``n``
            matrix ``H``, or a constant, or a :class:`PerStep`.
        initial_mean: Function from ``theta`` to the prior mean ``m_0``
            (length ``n``), or a constant.
        initial_covariance: Function from ``theta`` to the prior covariance
            ``P_0`` (``n`` by ``n``), or a constant.
        n_parameters: Length ``p`` of ``theta``.
        transition_derivatives: Optional function returning the ``p``
            matrices ``dF / dtheta_i``; central differences when omitted. A
            :class:`PerStep` of such functions when ``transition`` is one.
        process_covariance_derivatives: Optional exact ``dQ / dtheta_i``.
        observation_covariance_derivatives: Optional exact ``dR / dtheta_i``.
        observation_matrix_derivatives: Optional exact ``dH / dtheta_i``.
        initial_mean_derivatives: Optional function returning the ``p``
            vectors ``d m_0 / dtheta_i``.
        initial_covariance_derivatives: Optional exact ``dP_0 / dtheta_i``.
        step: Relative step of the central differences, positive.
        control_matrix: Optional ``n`` by ``q`` control matrix ``B``: a
            function of ``theta``, a constant or a :class:`PerStep`.
        control_matrix_derivatives: Optional exact ``dB / dtheta_i``.

    Raises:
        ValueError: If ``n_parameters`` or ``step`` is invalid, a constant has
            the wrong shape, or an exact derivative is a :class:`PerStep`
            while its object is not (or the reverse).

    References:
        [EQ-MEAS-DES-091], [EQ-MEAS-DES-141], [REF-SARKKA-2013].

    """

    transition: MatrixSpec
    process_covariance: MatrixSpec
    observation_covariance: MatrixSpec
    observation_matrix: MatrixSpec
    initial_mean: VectorSpec
    initial_covariance: MatrixFunction | Sequence[Sequence[float]]
    n_parameters: int
    transition_derivatives: DerivativeSpec = None
    process_covariance_derivatives: DerivativeSpec = None
    observation_covariance_derivatives: DerivativeSpec = None
    observation_matrix_derivatives: DerivativeSpec = None
    initial_mean_derivatives: VectorDerivatives | None = None
    initial_covariance_derivatives: MatrixDerivatives | None = None
    step: float = 1e-6
    control_matrix: MatrixSpec | None = None
    control_matrix_derivatives: DerivativeSpec = None

    @_equation("EQ-MEAS-DES-091")
    def __post_init__(self) -> None:
        """Validate the parameter count, the step and the constants.

        Raises:
            ValueError: If ``n_parameters`` or ``step`` is invalid, a
                constant has the wrong shape, an exact derivative and its
                object disagree on being a :class:`PerStep`, or a
                :class:`PerStep` is given for the prior or its derivatives.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        if (
            isinstance(self.n_parameters, bool)
            or not isinstance(self.n_parameters, int)
            or self.n_parameters < 1
        ):
            raise ValueError("n_parameters must be a positive integer")
        if not (math.isfinite(self.step) and self.step > 0.0):
            raise ValueError("step must be positive and finite")
        for name in (
            "initial_mean",
            "initial_covariance",
            "initial_mean_derivatives",
            "initial_covariance_derivatives",
        ):
            if isinstance(getattr(self, name), PerStep):
                raise ValueError(
                    f"{name} cannot be a PerStep: the prior m_0, P_0 does not "
                    "depend on the step"
                )
        for name in (
            "transition",
            "process_covariance",
            "observation_covariance",
            "observation_matrix",
            "initial_covariance",
        ):
            spec = getattr(self, name)
            if not callable(spec) and not isinstance(spec, PerStep):
                object.__setattr__(self, name, as_matrix(spec, name=name))
        if not callable(self.initial_mean):
            object.__setattr__(
                self, "initial_mean", as_vector(self.initial_mean, name="initial_mean")
            )
        control = self.control_matrix
        if (
            control is not None
            and not callable(control)
            and not isinstance(control, PerStep)
        ):
            object.__setattr__(
                self, "control_matrix", as_matrix(control, name="control_matrix")
            )
        for name in _STEP_FIELDS:
            spec = getattr(self, name)
            exact = getattr(self, f"{name}_derivatives", None)
            if exact is None:
                continue
            if isinstance(spec, PerStep) != isinstance(exact, PerStep):
                raise ValueError(
                    f"{name}_derivatives must be a PerStep exactly when "
                    f"{name} is a PerStep"
                )

    @property
    @_equation("EQ-MEAS-DES-141")
    def is_time_varying(self) -> bool:
        """Return whether any object depends on the step.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        return any(isinstance(getattr(self, name), PerStep) for name in _STEP_FIELDS)

    @_equation("EQ-MEAS-DES-091")
    def _theta(self, theta: Sequence[float]) -> Vector:
        """Validate a parameter vector.

        Args:
            theta: Candidate parameter vector.

        Returns:
            The vector as floats.

        Raises:
            ValueError: If the length is not ``n_parameters`` or an entry is
                not finite.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        values = as_vector(theta, name="theta")
        if len(values) != self.n_parameters:
            raise ValueError(f"theta must have length {self.n_parameters}")
        return values

    @_equation("EQ-MEAS-DES-141")
    def _check_lengths(self, steps: int) -> None:
        """Require every sequence of per-step entries to have ``steps`` entries.

        Args:
            steps: Number of steps (readings).

        Raises:
            ValueError: If a :class:`PerStep` object or exact derivative holds
                another number of entries.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        for name in _STEP_FIELDS:
            for label, spec in (
                (name, getattr(self, name)),
                (f"{name}_derivatives", getattr(self, f"{name}_derivatives", None)),
            ):
                if (
                    isinstance(spec, PerStep)
                    and spec.items is not None
                    and len(spec.items) != steps
                ):
                    raise ValueError(
                        f"{label} has {len(spec.items)} entries for {steps} steps"
                    )

    @_equation("EQ-MEAS-DES-141")
    def _raw_step(self, spec: PerStep, point: Vector, name: str, k: int) -> object:
        """Return the entry of a :class:`PerStep` object at one step.

        Args:
            spec: The per-step object.
            point: Parameter vector.
            name: Name used in error messages.
            k: One-based step.

        Returns:
            The matrix, as returned by the entry or the function.

        Raises:
            ValueError: If the sequence has no entry for the step.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        if spec.function is not None:
            return spec.function(point, k)
        items = cast("Sequence[object]", spec.items)
        if not 1 <= k <= len(items):
            raise ValueError(f"{name} has no entry for step {k}")
        item = items[k - 1]
        if callable(item):
            return item(point)
        return item

    @_equation("EQ-MEAS-DES-091")
    def _matrix_at(self, spec: MatrixSpec, theta: Vector, name: str) -> Matrix:
        """Evaluate a matrix object at one parameter value.

        Args:
            spec: Function of ``theta`` or constant matrix.
            theta: Parameter vector.
            name: Name used in error messages.

        Returns:
            The matrix.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        if callable(spec):
            return as_matrix(spec(theta), name=name)
        return as_matrix(cast("Sequence[Sequence[float]]", spec), name=name)

    @_equation("EQ-MEAS-DES-141")
    def _step_matrix(
        self,
        spec: MatrixSpec,
        point: Vector,
        name: str,
        k: int,
        cache: dict[str, Matrix],
    ) -> Matrix:
        """Evaluate a matrix object at one parameter value and step.

        An object that does not depend on the step is evaluated once and kept
        in ``cache``.

        Args:
            spec: Function of ``theta``, constant or :class:`PerStep`.
            point: Parameter vector.
            name: Name used in error messages and as the cache key.
            k: One-based step.
            cache: Matrices already evaluated at this parameter value.

        Returns:
            The matrix.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        if isinstance(spec, PerStep):
            raw = self._raw_step(spec, point, name, k)
            return as_matrix(
                cast("Sequence[Sequence[float]]", raw), name=f"{name} at step {k}"
            )
        if name not in cache:
            cache[name] = self._matrix_at(spec, point, name)
        return cache[name]

    @_equation("EQ-MEAS-DES-090")
    def _matrix_derivatives(
        self,
        spec: MatrixSpec,
        exact: MatrixDerivatives | None,
        theta: Vector,
        name: str,
    ) -> tuple[Matrix, ...]:
        """Return the derivatives of one matrix object.

        Args:
            spec: Function of ``theta`` or constant matrix.
            exact: Optional exact derivative function.
            theta: Parameter vector.
            name: Name used in error messages.

        Returns:
            ``p`` matrices: zeros for a constant, the exact ones when given
            and central differences otherwise.

        Raises:
            ValueError: If the exact function returns the wrong number of
                matrices.

        References:
            [EQ-MEAS-DES-090]. The central difference quotient when no exact
            derivative is given.

        """
        if not callable(spec):
            base = as_matrix(cast("Sequence[Sequence[float]]", spec), name=name)
            zero = tuple(tuple(0.0 for _ in row) for row in base)
            return (zero,) * self.n_parameters
        if exact is None:
            mats = _central_matrices(spec, theta, self.step)
        else:
            mats = tuple(as_matrix(m, name=f"{name} derivative") for m in exact(theta))
            if len(mats) != self.n_parameters:
                raise ValueError("one derivative matrix per parameter is needed")
        return mats

    @_equation("EQ-MEAS-DES-090")
    @_equation("EQ-MEAS-DES-141")
    def _step_derivatives(
        self,
        spec: MatrixSpec,
        exact: DerivativeSpec,
        point: Vector,
        name: str,
        k: int,
        cache: dict[str, tuple[Matrix, ...]],
    ) -> tuple[Matrix, ...]:
        """Return the derivatives of one matrix object at one step.

        An object that does not depend on the step is differentiated once and
        kept in ``cache``. For a :class:`PerStep` object the exact derivative
        of the step is used when given; otherwise the entry at the step is
        differentiated by central differences when it is a function, and is
        zero when it is a constant matrix.

        Args:
            spec: Function of ``theta``, constant or :class:`PerStep`.
            exact: Exact derivatives, a :class:`PerStep` of them or ``None``.
            point: Parameter vector.
            name: Name used in error messages and as the cache key.
            k: One-based step.
            cache: Derivatives already evaluated at this parameter value.

        Returns:
            ``p`` matrices.

        Raises:
            ValueError: If the exact derivative returns the wrong number of
                matrices.

        References:
            [EQ-MEAS-DES-090], [EQ-MEAS-DES-141]. The central difference
            quotient when no exact derivative is given.

        """
        if not isinstance(spec, PerStep):
            if name not in cache:
                cache[name] = self._matrix_derivatives(
                    spec, cast("MatrixDerivatives | None", exact), point, name
                )
            return cache[name]
        label = f"{name} at step {k}"
        if isinstance(exact, PerStep):
            supplied = self._raw_step_derivative(exact, point, name, k)
            if supplied is not None:
                mats = tuple(
                    as_matrix(m, name=f"{label} derivative")
                    for m in cast("Sequence[Sequence[Sequence[float]]]", supplied)
                )
                if len(mats) != self.n_parameters:
                    raise ValueError("one derivative matrix per parameter is needed")
                return mats
        if spec.function is not None:
            function = spec.function

            def at_step(theta: Sequence[float]) -> Sequence[Sequence[float]]:
                """Return the matrix of this step at ``theta``.

                Args:
                    theta: Parameter vector.

                Returns:
                    The matrix.

                References:
                    [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

                """
                return cast("Sequence[Sequence[float]]", function(theta, k))

            return _central_matrices(at_step, point, self.step)
        item = self._raw_item(spec, name, k)
        if not callable(item):
            base = as_matrix(cast("Sequence[Sequence[float]]", item), name=label)
            zero = tuple(tuple(0.0 for _ in row) for row in base)
            return (zero,) * self.n_parameters
        return _central_matrices(cast("MatrixFunction", item), point, self.step)

    @_equation("EQ-MEAS-DES-141")
    def _raw_item(self, spec: PerStep, name: str, k: int) -> object:
        """Return the entry of a sequence-form :class:`PerStep` at one step.

        Args:
            spec: The per-step object, in the form with ``items``.
            name: Name used in error messages.
            k: One-based step.

        Returns:
            The entry, a function or a matrix, without calling it.

        Raises:
            ValueError: If the sequence has no entry for the step.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        items = cast("Sequence[object]", spec.items)
        if not 1 <= k <= len(items):
            raise ValueError(f"{name} has no entry for step {k}")
        return items[k - 1]

    @_equation("EQ-MEAS-DES-141")
    def _raw_step_derivative(
        self, exact: PerStep, point: Vector, name: str, k: int
    ) -> object:
        """Return the exact derivatives supplied for one step, or ``None``.

        Args:
            exact: The per-step exact derivatives.
            point: Parameter vector.
            name: Name used in error messages.
            k: One-based step.

        Returns:
            The ``p`` matrices of the step, or ``None`` for a step whose entry
            is ``None`` (central differences).

        Raises:
            ValueError: If the sequence has no entry for the step.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        if exact.function is not None:
            return exact.function(point, k)
        item = self._raw_item(exact, f"{name}_derivatives", k)
        if item is None:
            return None
        if not callable(item):
            raise ValueError(f"{name}_derivatives entries must be functions or None")
        return item(point)

    @_equation("EQ-MEAS-DES-091")
    def _mean_at(self, point: Vector) -> Vector:
        """Evaluate the prior mean at one parameter value.

        Args:
            point: Parameter vector.

        Returns:
            The mean ``m_0``.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        if callable(self.initial_mean):
            return as_vector(self.initial_mean(point), name="initial_mean")
        return as_vector(self.initial_mean, name="initial_mean")

    @_equation("EQ-MEAS-DES-091")
    @_equation("EQ-MEAS-DES-141")
    def _model_at(
        self,
        point: Vector,
        k: int,
        cache: dict[str, Matrix],
        mean_cache: list[Vector],
        observation_rows: int | None,
    ) -> LinearGaussianStateSpace:
        """Build the model of one step at one parameter value.

        Args:
            point: Parameter vector.
            k: One-based step.
            cache: Matrices already evaluated at this parameter value.
            mean_cache: Empty, or the prior mean already evaluated.
            observation_rows: The row count ``m`` of ``H`` fixed by the first
                step, or ``None`` to take it from this step.

        Returns:
            The model with ``F_k``, ``Q_k``, ``H_k``, ``R_k``, ``B_k`` and
            the prior.

        Raises:
            ValueError: If an object that depends on the step has the wrong
                shape at this step (the message names the step) or a model
                object is invalid.

        References:
            [EQ-MEAS-DES-091], [EQ-MEAS-DES-141].

        """
        if not mean_cache:
            mean_cache.append(self._mean_at(point))
        mean = mean_cache[0]
        transition = self._step_matrix(self.transition, point, "transition", k, cache)
        process = self._step_matrix(
            self.process_covariance, point, "process_covariance", k, cache
        )
        observation = self._step_matrix(
            self.observation_matrix, point, "observation_matrix", k, cache
        )
        noise = self._step_matrix(
            self.observation_covariance, point, "observation_covariance", k, cache
        )
        initial = self._matrix_at(
            cast("MatrixSpec", self.initial_covariance), point, "initial_covariance"
        )
        control = (
            None
            if self.control_matrix is None
            else self._step_matrix(
                self.control_matrix, point, "control_matrix", k, cache
            )
        )
        n = len(mean)
        m = len(observation) if observation_rows is None else observation_rows
        for name, value, rows, cols in (
            ("transition", transition, n, n),
            ("process_covariance", process, n, n),
            ("observation_matrix", observation, m, n),
            ("observation_covariance", noise, m, m),
        ):
            if isinstance(getattr(self, name), PerStep) and (
                len(value) != rows or len(value[0]) != cols
            ):
                raise ValueError(f"{name} must have shape {rows} by {cols} (step {k})")
        try:
            return LinearGaussianStateSpace(
                transition, process, observation, noise, mean, initial, control
            )
        except ValueError as error:
            if self.is_time_varying:
                raise ValueError(f"{error} (step {k})") from error
            raise

    @_equation("EQ-MEAS-DES-141")
    def _step_index(self, step: int | None) -> int:
        """Validate the step argument of :meth:`at` and :meth:`derivatives`.

        Args:
            step: One-based step or ``None``.

        Returns:
            The step, ``1`` when the model does not depend on the step and
            none is given.

        Raises:
            ValueError: If the model depends on the step and ``step`` is
                missing, or if a given ``step`` is not an integer at least 1.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        if step is None:
            if self.is_time_varying:
                raise ValueError("the model depends on the step; pass step >= 1")
            return 1
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError("step must be an integer at least 1")
        return step

    @_equation("EQ-MEAS-DES-091")
    @_equation("EQ-MEAS-DES-141")
    @_source(
        "REF-SARKKA-2013",
        where="Section 4.3, Eq. (4.17)",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def at(
        self, theta: Sequence[float], step: int | None = None
    ) -> LinearGaussianStateSpace:
        """Return the state-space model at one parameter value.

        Args:
            theta: Parameter vector.
            step: One-based step, required when the model depends on the
                step. When given it must be an integer at least 1 even for a
                model that does not depend on the step (the model of every
                step is then the same). A function-form :class:`PerStep` has
                no length, so it accepts any step; a sequence form has
                entries for ``1, ..., T`` only.

        Returns:
            The :class:`~uncertis.inverse.filtering.LinearGaussianStateSpace` with
            ``F``, ``Q``, ``H``, ``R``, ``m_0`` and ``P_0`` at ``theta`` and
            at the step, and the control matrix ``B`` when the model has one.

        Raises:
            ValueError: If ``theta`` or an object is invalid, or the model
                depends on the step and ``step`` is missing or out of range.

        References:
            [EQ-MEAS-DES-091], [EQ-MEAS-DES-141],
            [REF-SARKKA-2013, Section 4.3, Eq. (4.17)].

        """
        point = self._theta(theta)
        k = self._step_index(step)
        return self._model_at(point, k, {}, [], None)

    @_equation("EQ-MEAS-DES-091")
    @_equation("EQ-MEAS-DES-141")
    def _models(
        self, theta: Sequence[float], steps: int
    ) -> tuple[LinearGaussianStateSpace, ...]:
        """Return the model of every step at one parameter value.

        Args:
            theta: Parameter vector.
            steps: Number of steps (readings), at least one.

        Returns:
            ``steps`` models; the same object repeated when no object depends
            on the step.

        Raises:
            ValueError: If ``theta`` or an object is invalid, a per-step
                sequence has another length than ``steps`` or a per-step
                object has the wrong shape (naming the step).

        References:
            [EQ-MEAS-DES-091], [EQ-MEAS-DES-141].

        """
        point = self._theta(theta)
        if not self.is_time_varying:
            return (self._model_at(point, 1, {}, [], None),) * max(steps, 1)
        if steps < 1:
            raise ValueError("observations must be non-empty")
        self._check_lengths(steps)
        cache: dict[str, Matrix] = {}
        mean_cache: list[Vector] = []
        first = self._model_at(point, 1, cache, mean_cache, None)
        rows = first.observation_dimension
        models = [first]
        for k in range(2, steps + 1):
            models.append(self._model_at(point, k, cache, mean_cache, rows))
        return tuple(models)

    @_equation("EQ-MEAS-DES-090")
    @_equation("EQ-MEAS-DES-141")
    def _derivatives_at(
        self,
        point: Vector,
        k: int,
        cache: dict[str, tuple[Matrix, ...]],
        initial: tuple[tuple[Vector, ...], tuple[Matrix, ...]] | None,
    ) -> tuple[ModelDerivatives, tuple[tuple[Vector, ...], tuple[Matrix, ...]]]:
        """Return the derivatives of the objects at one step.

        Args:
            point: Parameter vector.
            k: One-based step.
            cache: Derivatives already evaluated at this parameter value.
            initial: The derivatives of the prior mean and covariance when
                already evaluated, else ``None``.

        Returns:
            The derivatives and the derivatives of the prior (to be passed
            again for the next step).

        Raises:
            ValueError: If a derivative function returns the wrong number of
                vectors or matrices.

        References:
            [EQ-MEAS-DES-090], [EQ-MEAS-DES-141].

        """
        if initial is None:
            if not callable(self.initial_mean):
                n = len(as_vector(self.initial_mean, name="initial_mean"))
                d_mean: tuple[Vector, ...] = ((0.0,) * n,) * self.n_parameters
            elif self.initial_mean_derivatives is None:
                d_mean = _central_vectors(self.initial_mean, point, self.step)
            else:
                d_mean = tuple(
                    as_vector(v, name="initial_mean derivative")
                    for v in self.initial_mean_derivatives(point)
                )
                if len(d_mean) != self.n_parameters:
                    raise ValueError("one derivative vector per parameter is needed")
            initial = (d_mean, ())
        d_mean = initial[0]
        transition = self._step_derivatives(
            self.transition, self.transition_derivatives, point, "transition", k, cache
        )
        process = self._step_derivatives(
            self.process_covariance,
            self.process_covariance_derivatives,
            point,
            "process_covariance",
            k,
            cache,
        )
        noise = self._step_derivatives(
            self.observation_covariance,
            self.observation_covariance_derivatives,
            point,
            "observation_covariance",
            k,
            cache,
        )
        observation = self._step_derivatives(
            self.observation_matrix,
            self.observation_matrix_derivatives,
            point,
            "observation_matrix",
            k,
            cache,
        )
        if initial[1]:
            d_initial = initial[1]
        else:
            d_initial = self._matrix_derivatives(
                cast("MatrixSpec", self.initial_covariance),
                self.initial_covariance_derivatives,
                point,
                "initial_covariance",
            )
        control: tuple[Matrix, ...] = ()
        if self.control_matrix is not None:
            control = self._step_derivatives(
                self.control_matrix,
                self.control_matrix_derivatives,
                point,
                "control_matrix",
                k,
                cache,
            )
        return (
            ModelDerivatives(
                transition,
                process,
                noise,
                observation,
                d_mean,
                d_initial,
                control,
            ),
            (d_mean, d_initial),
        )

    @_equation("EQ-MEAS-DES-090")
    @_equation("EQ-MEAS-DES-141")
    def derivatives(
        self, theta: Sequence[float], step: int | None = None
    ) -> ModelDerivatives:
        """Return the derivatives of the model objects for every parameter.

        Args:
            theta: Parameter vector.
            step: One-based step, required when the model depends on the
                step. When given it must be an integer at least 1 even for a
                model that does not depend on the step (the model of every
                step is then the same). A function-form :class:`PerStep` has
                no length, so it accepts any step; a sequence form has
                entries for ``1, ..., T`` only.

        Returns:
            A :class:`ModelDerivatives`, exact when supplied, zero for a
            constant and central differences otherwise.

        Raises:
            ValueError: If ``theta`` or a derivative has the wrong shape, or
                the model depends on the step and ``step`` is missing.

        References:
            [EQ-MEAS-DES-090], [EQ-MEAS-DES-141]. The central difference
            quotient when no exact derivative is given.

        """
        point = self._theta(theta)
        k = self._step_index(step)
        return self._derivatives_at(point, k, {}, None)[0]

    @_equation("EQ-MEAS-DES-090")
    @_equation("EQ-MEAS-DES-141")
    def _step_derivatives_all(
        self,
        theta: Sequence[float],
        models: Sequence[LinearGaussianStateSpace],
    ) -> tuple[ModelDerivatives, ...]:
        """Return the derivatives of every step, checked against the models.

        Args:
            theta: Parameter vector.
            models: The models of the steps at ``theta``.

        Returns:
            One :class:`ModelDerivatives` per step; the same object repeated
            when no object depends on the step.

        Raises:
            ValueError: If a derivative has the wrong shape or count; for a
                model that depends on the step the message names the step.

        References:
            [EQ-MEAS-DES-090], [EQ-MEAS-DES-141].

        """
        point = self._theta(theta)
        if not self.is_time_varying:
            der = self._derivatives_at(point, 1, {}, None)[0]
            _check_derivatives(der, models[0])
            return (der,) * len(models)
        cache: dict[str, tuple[Matrix, ...]] = {}
        initial = None
        out: list[ModelDerivatives] = []
        for k, model in enumerate(models, start=1):
            try:
                der, initial = self._derivatives_at(point, k, cache, initial)
                _check_derivatives(der, model)
            except ValueError as error:
                raise ValueError(f"{error} (step {k})") from error
            out.append(der)
        return tuple(out)

    @_equation("EQ-MEAS-DES-090")
    @_equation("EQ-MEAS-DES-141")
    def _tangent(
        self,
        theta: Sequence[float],
        data: Sequence[Observation],
        controls: Controls = None,
    ) -> tuple[tuple[_Step | None, ...], KalmanFilterResult]:
        """Differentiate the covariance recursion along a schedule.

        Args:
            theta: Parameter vector.
            data: One observation vector or ``None`` per step.
            controls: Optional known controls; they enter the filter mean and
                not the covariance recursion.

        Returns:
            The per-step filter quantities (``None`` for a step without a
            reading) and the filter result of the data.

        References:
            [EQ-MEAS-DES-090]. ``dP-_t = dF P F' + F dP F' + F P dF' + dQ``,
            ``dS = dH P- H' + H dP- H' + H P- dH' + dR``,
            ``dK = (dP- H' + P- dH' - K dS) S^-1`` and
            ``dP = (I - K H) dP- - (dK H + K dH) P-``, started from
            ``dP_0 = d P_0 / dtheta``, with the matrices of step ``t`` at
            step ``t`` ([EQ-MEAS-DES-141]).

        """
        models = self._models(theta, len(data))
        ders = self._step_derivatives_all(theta, models)
        ss = models[0]
        n = ss.state_dimension
        p = self.n_parameters
        result = _filter_models(models, data, controls)
        d_p: list[_Rows] = [
            [list(r) for r in ders[0].initial_covariance[i]] for i in range(p)
        ]
        steps: list[_Step | None] = []
        for t, row in enumerate(data):
            f = models[t].transition_matrix
            f_t = _tr(f)
            h = models[t].observation_matrix
            h_t = _tr(h)
            der = ders[t]
            d_h = der.observation_matrix
            p_prev = result.filtered[t].covariance
            p_pred = result.predicted[t].covariance
            d_pred: list[_Rows] = []
            for i in range(p):
                left = _mm(_mm(der.transition[i], p_prev), f_t)
                middle = _mm(_mm(f, d_p[i]), f_t)
                d_pred.append(
                    _sym(
                        _plus(
                            _plus(left, _tr(left)),
                            _plus(middle, der.process_covariance[i]),
                        )
                    )
                )
            if row is None:
                steps.append(None)
                d_p = d_pred
                continue
            innovation_covariance = result.innovation_covariances[t]
            gain_matrix = result.gains[t]
            assert innovation_covariance is not None
            assert gain_matrix is not None
            s_inverse = [list(r) for r in inverse_spd(innovation_covariance)]
            gain = [list(r) for r in gain_matrix]
            d_s: list[_Rows] = []
            d_k: list[_Rows] = []
            new_d_p: list[_Rows] = []
            residual = _plus(_identity_rows(n), _mm(gain, h), -1.0)
            for i in range(p):
                side = _mm(_mm(d_h[i], p_pred), h_t)
                d_s_i = _plus(
                    _plus(side, _tr(side)),
                    _plus(_mm(_mm(h, d_pred[i]), h_t), der.observation_covariance[i]),
                )
                numerator = _plus(
                    _plus(_mm(d_pred[i], h_t), _mm(p_pred, _tr(d_h[i]))),
                    _mm(gain, d_s_i),
                    -1.0,
                )
                d_k_i = _mm(numerator, s_inverse)
                sensitivity = _plus(_mm(d_k_i, h), _mm(gain, d_h[i]))
                new_d_p.append(
                    _sym(
                        _plus(
                            _mm(residual, d_pred[i]),
                            _mm(sensitivity, p_pred),
                            -1.0,
                        )
                    )
                )
                d_s.append(d_s_i)
                d_k.append(d_k_i)
            d_p = new_d_p
            steps.append(_Step(s_inverse, tuple(d_s), gain, tuple(d_k)))
        return tuple(steps), result

    @_equation("EQ-MEAS-DES-090")
    @_equation("EQ-MEAS-DES-091")
    @_equation("EQ-MEAS-DES-141")
    def information(
        self,
        theta: Sequence[float],
        steps: int,
        observed: Sequence[int] | None = None,
        *,
        controls: Controls = None,
    ) -> Matrix:
        """Return the exact Fisher information of ``theta``.

        ``I_ij = sum_t { E[(dnu_t/dtheta_i)' S_t^-1 (dnu_t/dtheta_j)]
        + 1/2 tr(S_t^-1 dS_t/dtheta_i S_t^-1 dS_t/dtheta_j) }`` over the
        steps with a reading, with ``dnu_i = -(dH_i m^- + H g_i)``. The first
        term is the second moment of ``dnu``, propagated exactly through the
        system that generates the readings. Known controls shift the state,
        the filter mean and its derivatives by ``B u``, ``B u`` and
        ``dB_i u`` at each step; the second moment then carries one more
        coordinate, the constant one ([EQ-MEAS-DES-141]).

        Args:
            theta: Parameter vector at which the information is evaluated.
            steps: Number of transitions ``T``.
            observed: One-based indices of the steps with a reading
                (strictly increasing); all steps when omitted.
            controls: Optional known controls ``u_1, ..., u_T``, one vector or
                ``None`` per step, as for ``kalman_filter``.

        Returns:
            The ``p`` by ``p`` symmetric information matrix.

        Raises:
            ValueError: If ``steps`` or ``observed`` is invalid, a per-step
                sequence or the controls do not have ``steps`` entries, or an
                object has the wrong shape at a step (named).

        References:
            [EQ-MEAS-DES-091], [EQ-MEAS-DES-090], [EQ-MEAS-DES-141].

        """
        mask = _mask(steps, observed)
        controls = None if controls is None else tuple(controls)
        models = self._models(theta, steps)
        ss = models[0]
        zero = tuple(0.0 for _ in range(ss.observation_dimension))
        data = [zero if flag else None for flag in mask]
        records, _ = self._tangent(theta, data, controls)
        ders = self._step_derivatives_all(theta, models)
        plan = _control_plan(controls, steps)
        shifts = [
            None if control is None else as_vector(control, name="control")
            for control in plan
        ]
        extra = 1 if any(shift is not None for shift in shifts) else 0
        n = ss.state_dimension
        m = ss.observation_dimension
        p = self.n_parameters
        size = n * (2 + p)
        total = size + extra
        m0 = ss.initial_mean
        start = [*m0, *m0]
        for i in range(p):
            start.extend(ders[0].initial_mean[i])
        if extra:
            start.append(1.0)
        second = [[a * b for b in start] for a in start]
        for a in range(n):
            for b in range(n):
                second[a][b] += ss.initial_covariance[a][b]
        info = [[0.0] * p for _ in range(p)]
        for t, record in enumerate(records):
            model = models[t]
            der = ders[t]
            f = model.transition_matrix
            h = model.observation_matrix
            h_t = _tr(h)
            d_h = der.observation_matrix
            r_cov = model.observation_covariance
            predict = _zeros(total, total)
            _block_set(predict, 0, 0, f)
            _block_set(predict, n, n, f)
            for i in range(p):
                _block_set(predict, (2 + i) * n, n, der.transition[i])
                _block_set(predict, (2 + i) * n, (2 + i) * n, f)
            if extra:
                predict[size][size] = 1.0
                shift = shifts[t]
                if shift is not None:
                    effect = model.control_effect(shift)
                    for row in range(n):
                        predict[row][size] = effect[row]
                        predict[n + row][size] = effect[row]
                    for i in range(p):
                        d_effect = _matvec(der.control_matrix[i], shift)
                        for row in range(n):
                            predict[(2 + i) * n + row][size] = d_effect[row]
            noise = _zeros(total, total)
            _block_set(noise, 0, 0, model.process_covariance)
            second = _plus(_mm(_mm(predict, second), _tr(predict)), noise)
            if record is None:
                continue
            m_mm = _block_get(second, n, n, n, n)
            for i in range(p):
                for j in range(i, p):
                    g_ij = _block_get(second, (2 + i) * n, (2 + j) * n, n, n)
                    mg_j = _block_get(second, n, (2 + j) * n, n, n)
                    g_im = _block_get(second, (2 + i) * n, n, n, n)
                    cross = _plus(
                        _plus(
                            _mm(_mm(d_h[i], m_mm), _tr(d_h[j])),
                            _mm(_mm(d_h[i], mg_j), h_t),
                        ),
                        _plus(
                            _mm(_mm(h, g_im), _tr(d_h[j])),
                            _mm(_mm(h, g_ij), h_t),
                        ),
                    )
                    mean_term = _trace_product(record.s_inverse, cross)
                    left = _mm(record.s_inverse, record.d_s[i])
                    right = _mm(record.s_inverse, record.d_s[j])
                    value = mean_term + 0.5 * _trace_product(left, right)
                    info[i][j] += value
                    if j != i:
                        info[j][i] += value
            update = _identity_rows(total)
            correction = _mm(record.gain, h)
            for row in range(n):
                for col in range(n):
                    update[n + row][col] += correction[row][col]
                    update[n + row][n + col] -= correction[row][col]
            for i in range(p):
                d_kh = _mm(record.d_gain[i], h)
                k_dh = _mm(record.gain, d_h[i])
                for row in range(n):
                    for col in range(n):
                        update[(2 + i) * n + row][col] += d_kh[row][col]
                        update[(2 + i) * n + row][n + col] -= (
                            d_kh[row][col] + k_dh[row][col]
                        )
                        update[(2 + i) * n + row][(2 + i) * n + col] -= correction[row][
                            col
                        ]
            v_map = _zeros(total, m)
            _block_set(v_map, n, 0, record.gain)
            for i in range(p):
                _block_set(v_map, (2 + i) * n, 0, record.d_gain[i])
            second = _plus(
                _mm(_mm(update, second), _tr(update)),
                _mm(_mm(v_map, r_cov), _tr(v_map)),
            )
        return tuple(tuple(row) for row in info)

    @_equation("EQ-FILT-KF-004")
    @_equation("EQ-MEAS-DES-092")
    @_equation("EQ-MEAS-DES-141")
    def log_likelihood(
        self,
        theta: Sequence[float],
        observations: Sequence[Observation],
        *,
        controls: Controls = None,
    ) -> float:
        """Return the log-likelihood of one record by the Kalman filter.

        Args:
            theta: Parameter vector.
            observations: One observation vector or ``None`` per step.
            controls: Optional known controls ``u_1, ..., u_T``, one vector or
                ``None`` per step.

        Returns:
            ``log p(y | theta)`` of the readings present.

        Raises:
            ValueError: If the record is empty or misshapen, a per-step
                sequence or the controls do not have one entry per reading,
                or an innovation covariance is refused (the step is named).

        References:
            [EQ-FILT-KF-004], [EQ-MEAS-DES-092], [EQ-MEAS-DES-141].

        """
        data = tuple(observations)
        controls = None if controls is None else tuple(controls)
        return _filter_models(
            self._models(theta, len(data)), data, controls
        ).log_likelihood

    @_equation("EQ-MEAS-DES-090")
    @_equation("EQ-MEAS-DES-092")
    @_equation("EQ-MEAS-DES-141")
    def score(
        self,
        theta: Sequence[float],
        observations: Sequence[Observation],
        *,
        controls: Controls = None,
    ) -> Vector:
        """Return the gradient of the log-likelihood along one record.

        ``d ell / d theta_i = sum_t { -dnu_i' S^-1 nu - 1/2 tr(S^-1 dS_i)
        + 1/2 nu' S^-1 dS_i S^-1 nu }`` with ``dnu_i = -(dH_i m^- + H g_i)``
        and ``g_i`` the derivative of the predicted mean, propagated along
        the record from ``d m_0 / d theta``. With a known control the
        derivative of the predicted mean gains the term ``dB_i u_t``
        ([EQ-MEAS-DES-141]).

        Args:
            theta: Parameter vector.
            observations: One observation vector or ``None`` per step.
            controls: Optional known controls ``u_1, ..., u_T``, one vector or
                ``None`` per step, as for ``kalman_filter``.

        Returns:
            The score vector of length ``p``.

        Raises:
            ValueError: If the record is empty or misshapen, a per-step
                sequence or the controls do not have one entry per reading,
                or an object has the wrong shape or an innovation covariance
                is refused at a step (named).

        References:
            [EQ-MEAS-DES-092], [EQ-MEAS-DES-090], [EQ-MEAS-DES-141].

        """
        data = tuple(observations)
        controls = None if controls is None else tuple(controls)
        records, result = self._tangent(theta, data, controls)
        models = self._models(theta, len(data))
        ders = self._step_derivatives_all(theta, models)
        plan = _control_plan(controls, len(data))
        p = self.n_parameters
        d_m: list[list[float]] = [list(ders[0].initial_mean[i]) for i in range(p)]
        total = [0.0] * p
        for t, record in enumerate(records):
            h = models[t].observation_matrix
            f = models[t].transition_matrix
            der = ders[t]
            m_prev = result.filtered[t].mean
            m_pred = result.predicted[t].mean
            g = [
                [
                    a + b
                    for a, b in zip(
                        _matvec(der.transition[i], m_prev),
                        _matvec(f, d_m[i]),
                        strict=True,
                    )
                ]
                for i in range(p)
            ]
            control = plan[t]
            if control is not None:
                vector = as_vector(control, name="control")
                g = [
                    [
                        a + b
                        for a, b in zip(
                            g[i], _matvec(der.control_matrix[i], vector), strict=True
                        )
                    ]
                    for i in range(p)
                ]
            if record is None:
                d_m = g
                continue
            nu = result.innovations[t]
            assert nu is not None
            s_nu = _matvec(record.s_inverse, nu)
            new_d_m: list[list[float]] = []
            for i in range(p):
                d_nu = [
                    -(a + b)
                    for a, b in zip(
                        _matvec(der.observation_matrix[i], m_pred),
                        _matvec(h, g[i]),
                        strict=True,
                    )
                ]
                d_s_s_nu = _matvec(record.d_s[i], s_nu)
                total[i] += (
                    -_dot(d_nu, s_nu)
                    - 0.5 * _trace_product(record.s_inverse, record.d_s[i])
                    + 0.5 * _dot(s_nu, d_s_s_nu)
                )
                correction = _matvec(record.d_gain[i], nu)
                feedback = _matvec(record.gain, d_nu)
                new_d_m.append(
                    [
                        a + b + c
                        for a, b, c in zip(g[i], correction, feedback, strict=True)
                    ]
                )
            d_m = new_d_m
        return tuple(total)

    @_equation("EQ-FILT-SSM-001")
    @_equation("EQ-MEAS-DES-092")
    @_equation("EQ-MEAS-DES-141")
    def simulate(
        self,
        theta: Sequence[float],
        steps: int,
        observed: Sequence[int] | None = None,
        *,
        seed: int | RandomStream | None = None,
        controls: Controls = None,
    ) -> tuple[Observation, ...]:
        """Draw one record of readings at ``theta``.

        A model that depends on the step is simulated by the same draws as
        :func:`~uncertis.inverse.filtering.simulate` (the child streams ``"initial"``,
        ``"process"`` and ``"measurement"``), with the factors of the step.

        Args:
            theta: True parameter vector.
            steps: Number of transitions ``T``.
            observed: One-based indices of the steps with a reading.
            seed: Integer seed or stream.
            controls: Optional known controls ``u_1, ..., u_T``.

        Returns:
            One entry per step, ``None`` where there is no reading.

        Raises:
            ValueError: If ``steps`` or ``observed`` is invalid, or the
                controls or a per-step sequence do not have ``steps``
                entries.

        References:
            [EQ-FILT-SSM-001], [EQ-MEAS-DES-092], [EQ-MEAS-DES-141].

        """
        mask = _mask(steps, observed)
        controls = None if controls is None else tuple(controls)
        if self.is_time_varying:
            draw = self._simulate_steps(theta, steps, seed, controls)
        else:
            draw = simulate(self.at(theta), steps, seed=seed, controls=controls)
        return tuple(
            tuple(row) if flag else None
            for flag, row in zip(mask, draw.observations, strict=True)
        )

    @_equation("EQ-FILT-SSM-001")
    @_equation("EQ-MEAS-DES-141")
    def _simulate_steps(
        self,
        theta: Sequence[float],
        steps: int,
        seed: int | RandomStream | None,
        controls: Controls,
    ) -> StateSpaceSimulation:
        """Simulate states and readings of a model that depends on the step.

        Args:
            theta: True parameter vector.
            steps: Number of transitions ``T``.
            seed: Integer seed or stream.
            controls: Optional known controls.

        Returns:
            The states and readings.

        Raises:
            ValueError: If the controls or a per-step sequence do not have
                ``steps`` entries.

        References:
            [EQ-FILT-SSM-001], [EQ-MEAS-DES-141].

        """
        models = self._models(theta, steps)
        plan = _control_plan(controls, steps)
        stream = resolve_stream(seed)
        initial_gauss = stream.child("initial").generator().gauss
        process_gauss = stream.child("process").generator().gauss
        measurement_gauss = stream.child("measurement").generator().gauss
        first = models[0]
        zero_state = tuple(0.0 for _ in range(first.state_dimension))
        zero_observation = tuple(0.0 for _ in range(first.observation_dimension))
        state = _gaussian_draw(initial_gauss, first.initial_mean, first._initial_factor)
        states = [state]
        observations: list[Vector] = []
        for model, control in zip(models, plan, strict=True):
            noise = _gaussian_draw(process_gauss, zero_state, model._process_factor)
            mean = model.transition(state, control)
            state = tuple(a + b for a, b in zip(mean, noise, strict=True))
            error = _gaussian_draw(
                measurement_gauss, zero_observation, model._observation_factor
            )
            observation = tuple(
                a + b for a, b in zip(model.observe(state), error, strict=True)
            )
            states.append(state)
            observations.append(observation)
        return StateSpaceSimulation(tuple(states), tuple(observations))
