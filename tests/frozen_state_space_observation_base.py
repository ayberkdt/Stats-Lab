"""Fisher information of parameters in the observation matrix and the prior.

Frozen copy of the observation-information model before ADR-0370.

This is ``uncertis.inverse.filtering.state_space_observation_information`` as of
commit fc630761, with the relative imports made absolute and this paragraph
added. Nothing else is changed. ``tests/test_state_space_stepwise_information.py``
compares the current model, bit for bit, against the model defined here, so
that a time-invariant model without controls keeps the results of the base.
It is a test fixture, not part of the package.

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

from uncertis.core._dense import dot as _dot
from uncertis.core.random_streams import RandomStream
from uncertis.inverse._shared import matvec as _matvec
from uncertis.inverse.filtering.kalman import (
    KalmanFilterResult,
    Observation,
    kalman_filter,
)
from uncertis.inverse.filtering.state_space import LinearGaussianStateSpace, simulate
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
)

__all__ = [
    "ModelDerivatives",
    "StateSpaceObservationModel",
]

MatrixFunction = Callable[[Sequence[float]], Sequence[Sequence[float]]]
MatrixDerivatives = Callable[[Sequence[float]], Sequence[Sequence[Sequence[float]]]]
VectorFunction = Callable[[Sequence[float]], Sequence[float]]
VectorDerivatives = Callable[[Sequence[float]], Sequence[Sequence[float]]]
MatrixSpec = MatrixFunction | Sequence[Sequence[float]]
VectorSpec = VectorFunction | Sequence[float]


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


def _check_derivatives(der: ModelDerivatives, model: LinearGaussianStateSpace) -> None:
    """Require every derivative to have the shape of its model object.

    The shapes are read from the model already evaluated at the parameter, so
    no model function is called again.

    Args:
        der: Derivatives of the six objects.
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


def _run_filter(
    model: LinearGaussianStateSpace, data: Sequence[Observation]
) -> KalmanFilterResult:
    """Run the Kalman filter and name the step of a refused innovation matrix.

    Args:
        model: Model at one parameter value.
        data: One observation vector or ``None`` per step.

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
        return kalman_filter(model, data)
    except ValueError as error:
        if not any(key in str(error) for key in ("positive definite", "fsum")):
            raise
        for count in range(1, len(data) + 1):
            try:
                kalman_filter(model, data[:count])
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


@dataclass(frozen=True, slots=True)
class ModelDerivatives:
    """Derivatives of the six model objects with respect to every parameter.

    Attributes:
        transition: ``p`` matrices ``dF / dtheta_i``.
        process_covariance: ``p`` matrices ``dQ / dtheta_i``.
        observation_covariance: ``p`` matrices ``dR / dtheta_i``.
        observation_matrix: ``p`` matrices ``dH / dtheta_i``.
        initial_mean: ``p`` vectors ``d m_0 / dtheta_i``.
        initial_covariance: ``p`` matrices ``d P_0 / dtheta_i``.

    References:
        [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

    """

    transition: tuple[Matrix, ...]
    process_covariance: tuple[Matrix, ...]
    observation_covariance: tuple[Matrix, ...]
    observation_matrix: tuple[Matrix, ...]
    initial_mean: tuple[Vector, ...]
    initial_covariance: tuple[Matrix, ...]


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


@dataclass(frozen=True)
class StateSpaceObservationModel:
    """Linear Gaussian state-space model with parameters in every object.

    ``x_t = F(theta) x_{t-1} + w_t``, ``w_t ~ N(0, Q(theta))``,
    ``y_t = H(theta) x_t + v_t``, ``v_t ~ N(0, R(theta))`` and
    ``x_0 ~ N(m_0(theta), P_0(theta))``. Each of the six objects is a
    function of ``theta`` or a constant (a plain matrix or vector), whose
    derivative is then zero.

    Args:
        transition: Function from ``theta`` to the ``n`` by ``n`` matrix
            ``F``, or a constant matrix.
        process_covariance: Function from ``theta`` to the positive
            semidefinite ``Q``, or a constant.
        observation_covariance: Function from ``theta`` to the positive
            definite ``R`` (``m`` by ``m``), or a constant.
        observation_matrix: Function from ``theta`` to the ``m`` by ``n``
            matrix ``H``, or a constant.
        initial_mean: Function from ``theta`` to the prior mean ``m_0``
            (length ``n``), or a constant.
        initial_covariance: Function from ``theta`` to the prior covariance
            ``P_0`` (``n`` by ``n``), or a constant.
        n_parameters: Length ``p`` of ``theta``.
        transition_derivatives: Optional function returning the ``p``
            matrices ``dF / dtheta_i``; central differences when omitted.
        process_covariance_derivatives: Optional exact ``dQ / dtheta_i``.
        observation_covariance_derivatives: Optional exact ``dR / dtheta_i``.
        observation_matrix_derivatives: Optional exact ``dH / dtheta_i``.
        initial_mean_derivatives: Optional function returning the ``p``
            vectors ``d m_0 / dtheta_i``.
        initial_covariance_derivatives: Optional exact ``dP_0 / dtheta_i``.
        step: Relative step of the central differences, positive.

    Raises:
        ValueError: If ``n_parameters`` or ``step`` is invalid or a constant
            has the wrong shape.

    References:
        [EQ-MEAS-DES-091], [REF-SARKKA-2013].

    """

    transition: MatrixSpec
    process_covariance: MatrixSpec
    observation_covariance: MatrixSpec
    observation_matrix: MatrixSpec
    initial_mean: VectorSpec
    initial_covariance: MatrixSpec
    n_parameters: int
    transition_derivatives: MatrixDerivatives | None = None
    process_covariance_derivatives: MatrixDerivatives | None = None
    observation_covariance_derivatives: MatrixDerivatives | None = None
    observation_matrix_derivatives: MatrixDerivatives | None = None
    initial_mean_derivatives: VectorDerivatives | None = None
    initial_covariance_derivatives: MatrixDerivatives | None = None
    step: float = 1e-6

    def __post_init__(self) -> None:
        """Validate the parameter count, the step and the constants.

        Raises:
            ValueError: If ``n_parameters`` or ``step`` is invalid or a
                constant has the wrong shape.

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
            "transition",
            "process_covariance",
            "observation_covariance",
            "observation_matrix",
            "initial_covariance",
        ):
            spec = getattr(self, name)
            if not callable(spec):
                object.__setattr__(self, name, as_matrix(spec, name=name))
        if not callable(self.initial_mean):
            object.__setattr__(
                self, "initial_mean", as_vector(self.initial_mean, name="initial_mean")
            )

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
        return as_matrix(spec, name=name)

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
            base = as_matrix(spec, name=name)
            zero = tuple(tuple(0.0 for _ in row) for row in base)
            return (zero,) * self.n_parameters
        if exact is None:
            mats = _central_matrices(spec, theta, self.step)
        else:
            mats = tuple(as_matrix(m, name=f"{name} derivative") for m in exact(theta))
            if len(mats) != self.n_parameters:
                raise ValueError("one derivative matrix per parameter is needed")
        return mats

    def at(self, theta: Sequence[float]) -> LinearGaussianStateSpace:
        """Return the state-space model at one parameter value.

        Args:
            theta: Parameter vector.

        Returns:
            The :class:`~uncertis.inverse.filtering.LinearGaussianStateSpace` with
            ``F``, ``Q``, ``H``, ``R``, ``m_0`` and ``P_0`` at ``theta``.

        Raises:
            ValueError: If ``theta`` or an object is invalid.

        References:
            [EQ-MEAS-DES-091], [REF-SARKKA-2013].

        """
        point = self._theta(theta)
        if callable(self.initial_mean):
            mean = as_vector(self.initial_mean(point), name="initial_mean")
        else:
            mean = as_vector(self.initial_mean, name="initial_mean")
        return LinearGaussianStateSpace(
            self._matrix_at(self.transition, point, "transition"),
            self._matrix_at(self.process_covariance, point, "process_covariance"),
            self._matrix_at(self.observation_matrix, point, "observation_matrix"),
            self._matrix_at(
                self.observation_covariance, point, "observation_covariance"
            ),
            mean,
            self._matrix_at(self.initial_covariance, point, "initial_covariance"),
        )

    def derivatives(self, theta: Sequence[float]) -> ModelDerivatives:
        """Return the derivatives of the six objects for every parameter.

        Args:
            theta: Parameter vector.

        Returns:
            A :class:`ModelDerivatives`, exact when supplied, zero for a
            constant and central differences otherwise.

        Raises:
            ValueError: If ``theta`` or a derivative has the wrong shape.

        References:
            [EQ-MEAS-DES-090]. The central difference quotient when no exact
            derivative is given.

        """
        point = self._theta(theta)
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
        return ModelDerivatives(
            self._matrix_derivatives(
                self.transition, self.transition_derivatives, point, "transition"
            ),
            self._matrix_derivatives(
                self.process_covariance,
                self.process_covariance_derivatives,
                point,
                "process_covariance",
            ),
            self._matrix_derivatives(
                self.observation_covariance,
                self.observation_covariance_derivatives,
                point,
                "observation_covariance",
            ),
            self._matrix_derivatives(
                self.observation_matrix,
                self.observation_matrix_derivatives,
                point,
                "observation_matrix",
            ),
            d_mean,
            self._matrix_derivatives(
                self.initial_covariance,
                self.initial_covariance_derivatives,
                point,
                "initial_covariance",
            ),
        )

    def _tangent(
        self, theta: Sequence[float], data: Sequence[Observation]
    ) -> tuple[tuple[_Step | None, ...], KalmanFilterResult]:
        """Differentiate the covariance recursion along a schedule.

        Args:
            theta: Parameter vector.
            data: One observation vector or ``None`` per step.

        Returns:
            The per-step filter quantities (``None`` for a step without a
            reading) and the filter result of the data.

        References:
            [EQ-MEAS-DES-090]. ``dP-_t = dF P F' + F dP F' + F P dF' + dQ``,
            ``dS = dH P- H' + H dP- H' + H P- dH' + dR``,
            ``dK = (dP- H' + P- dH' - K dS) S^-1`` and
            ``dP = (I - K H) dP- - (dK H + K dH) P-``, started from
            ``dP_0 = d P_0 / dtheta``.

        """
        ss = self.at(theta)
        der = self.derivatives(theta)
        _check_derivatives(der, ss)
        n = ss.state_dimension
        p = self.n_parameters
        h = ss.observation_matrix
        h_t = _tr(h)
        f = ss.transition_matrix
        f_t = _tr(f)
        d_h = der.observation_matrix
        result = _run_filter(ss, data)
        d_p: list[_Rows] = [
            [list(r) for r in der.initial_covariance[i]] for i in range(p)
        ]
        steps: list[_Step | None] = []
        for t, row in enumerate(data):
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

    def information(
        self,
        theta: Sequence[float],
        steps: int,
        observed: Sequence[int] | None = None,
    ) -> Matrix:
        """Return the exact Fisher information of ``theta``.

        ``I_ij = sum_t { E[(dnu_t/dtheta_i)' S_t^-1 (dnu_t/dtheta_j)]
        + 1/2 tr(S_t^-1 dS_t/dtheta_i S_t^-1 dS_t/dtheta_j) }`` over the
        steps with a reading, with ``dnu_i = -(dH_i m^- + H g_i)``. The first
        term is the second moment of ``dnu``, propagated exactly through the
        system that generates the readings.

        Args:
            theta: Parameter vector at which the information is evaluated.
            steps: Number of transitions ``T``.
            observed: One-based indices of the steps with a reading
                (strictly increasing); all steps when omitted.

        Returns:
            The ``p`` by ``p`` symmetric information matrix.

        Raises:
            ValueError: If ``steps`` or ``observed`` is invalid.

        References:
            [EQ-MEAS-DES-091], [EQ-MEAS-DES-090].

        """
        mask = _mask(steps, observed)
        ss = self.at(theta)
        zero = tuple(0.0 for _ in range(ss.observation_dimension))
        data = [zero if flag else None for flag in mask]
        records, _ = self._tangent(theta, data)
        der = self.derivatives(theta)
        n = ss.state_dimension
        m = ss.observation_dimension
        p = self.n_parameters
        size = n * (2 + p)
        f = ss.transition_matrix
        h = ss.observation_matrix
        h_t = _tr(h)
        d_h = der.observation_matrix
        r_cov = ss.observation_covariance
        m0 = ss.initial_mean
        start = [*m0, *m0]
        for i in range(p):
            start.extend(der.initial_mean[i])
        second = [[a * b for b in start] for a in start]
        for a in range(n):
            for b in range(n):
                second[a][b] += ss.initial_covariance[a][b]
        predict = _zeros(size, size)
        _block_set(predict, 0, 0, f)
        _block_set(predict, n, n, f)
        for i in range(p):
            _block_set(predict, (2 + i) * n, n, der.transition[i])
            _block_set(predict, (2 + i) * n, (2 + i) * n, f)
        noise = _zeros(size, size)
        _block_set(noise, 0, 0, ss.process_covariance)
        info = [[0.0] * p for _ in range(p)]
        for record in records:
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
            update = _identity_rows(size)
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
            v_map = _zeros(size, m)
            _block_set(v_map, n, 0, record.gain)
            for i in range(p):
                _block_set(v_map, (2 + i) * n, 0, record.d_gain[i])
            second = _plus(
                _mm(_mm(update, second), _tr(update)),
                _mm(_mm(v_map, r_cov), _tr(v_map)),
            )
        return tuple(tuple(row) for row in info)

    def log_likelihood(
        self, theta: Sequence[float], observations: Sequence[Observation]
    ) -> float:
        """Return the log-likelihood of one record by the Kalman filter.

        Args:
            theta: Parameter vector.
            observations: One observation vector or ``None`` per step.

        Returns:
            ``log p(y | theta)`` of the readings present.

        Raises:
            ValueError: If the record is empty or misshapen.

        References:
            [EQ-FILT-KF-004], [EQ-MEAS-DES-092].

        """
        return _run_filter(self.at(theta), tuple(observations)).log_likelihood

    def score(
        self, theta: Sequence[float], observations: Sequence[Observation]
    ) -> Vector:
        """Return the gradient of the log-likelihood along one record.

        ``d ell / d theta_i = sum_t { -dnu_i' S^-1 nu - 1/2 tr(S^-1 dS_i)
        + 1/2 nu' S^-1 dS_i S^-1 nu }`` with ``dnu_i = -(dH_i m^- + H g_i)``
        and ``g_i`` the derivative of the predicted mean, propagated along
        the record from ``d m_0 / d theta``.

        Args:
            theta: Parameter vector.
            observations: One observation vector or ``None`` per step.

        Returns:
            The score vector of length ``p``.

        Raises:
            ValueError: If the record is empty or misshapen.

        References:
            [EQ-MEAS-DES-092], [EQ-MEAS-DES-090].

        """
        data = tuple(observations)
        records, result = self._tangent(theta, data)
        der = self.derivatives(theta)
        ss = self.at(theta)
        p = self.n_parameters
        h = ss.observation_matrix
        f = ss.transition_matrix
        d_m: list[list[float]] = [list(der.initial_mean[i]) for i in range(p)]
        total = [0.0] * p
        for t, record in enumerate(records):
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

    def simulate(
        self,
        theta: Sequence[float],
        steps: int,
        observed: Sequence[int] | None = None,
        *,
        seed: int | RandomStream | None = None,
    ) -> tuple[Observation, ...]:
        """Draw one record of readings at ``theta``.

        Args:
            theta: True parameter vector.
            steps: Number of transitions ``T``.
            observed: One-based indices of the steps with a reading.
            seed: Integer seed or stream.

        Returns:
            One entry per step, ``None`` where there is no reading.

        Raises:
            ValueError: If ``steps`` or ``observed`` is invalid.

        References:
            [EQ-FILT-SSM-001], [EQ-MEAS-DES-092].

        """
        mask = _mask(steps, observed)
        draw = simulate(self.at(theta), steps, seed=seed)
        return tuple(
            tuple(row) if flag else None
            for flag, row in zip(mask, draw.observations, strict=True)
        )
