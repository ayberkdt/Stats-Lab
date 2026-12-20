"""Fisher information of parameters in a linear Gaussian state-space model.

Experimental.

The parameters ``theta`` of ``x_t = F(theta) x_{t-1} + w_t``, ``w_t ~
N(0, Q(theta))``, ``y_t = H x_t + v_t``, ``v_t ~ N(0, R(theta))``, with a
known prior ``x_0 ~ N(m_0, P_0)`` and a known observation matrix ``H``, enter
the readings through the transition, the process covariance and the noise
covariance. Their exact Fisher information is derived here from the
innovation form of the likelihood [EQ-MEAS-DES-061]:

- :class:`StateSpaceParameterModel` holds ``F``, ``Q`` and ``R`` as functions
  of ``theta``, with exact derivatives when the caller has them and central
  differences otherwise;
- ``information`` differentiates the Kalman covariance recursion
  [EQ-MEAS-DES-060] and propagates the second moment of the derivative of
  the filtered mean through the data-generating system [EQ-MEAS-DES-062],
  which gives the mean term ``E[(dnu_i)' S^-1 dnu_j]`` exactly, and adds the
  trace term ``1/2 tr(S^-1 dS_i S^-1 dS_j)`` of every innovation covariance
  ``S_t``. The result equals the dense Gaussian information
  ``mu_i' R^-1 mu_j + 1/2 tr(R^-1 R_i R^-1 R_j)`` of the stacked readings
  [EQ-MEAS-DES-002], which is the formula of
  :func:`~uncertis.measurement.design.gaussian_fisher_information`, and does not form
  the stacked covariance;
- ``score`` is the gradient of the log-likelihood along one record
  [EQ-MEAS-DES-063]; it has mean zero and covariance equal to the
  information at the true parameter;
- :func:`rank_state_space_designs` orders candidate sampling schedules, or
  candidate sensors with their own ``H``, by the D criterion ``ln det I`` and
  the A criterion ``tr(I^-1)`` [EQ-MEAS-DES-064].

Steps without a reading (a sampling schedule) skip the measurement update,
so the same recursion scores any subset of the ``T`` transitions.

Common pitfalls:
    - The information is local: it depends on ``theta`` through ``F``,
      ``Q`` and ``R`` themselves, so a schedule that is best at one value
      need not be best at another.
    - The prior ``m_0, P_0`` and the matrix ``H`` are known and do not carry
      parameters; a parameter in ``H`` is expressed by comparing candidate
      sensors, each with its own ``H``.
    - Central differences use the step ``step * (1 + |theta_i|)``; pass exact
      derivatives when the model has them.
    - A parameter that the schedule cannot identify gives a singular
      information matrix, ``-inf`` for the D criterion and ``inf`` for the A
      criterion, so such a design never wins.

Layer: ``filtering`` (6); it uses the public Kalman filter of this package and
the information criteria of ``design`` (5).

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-SARKKA-2013], [REF-PUKELSHEIM-2006],
    [REF-KAIPIO-SOMERSALO-2007].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._dense import dot as _dot
from uncertis.core.random_streams import RandomStream
from uncertis.inverse._shared import matvec as _matvec
from uncertis.inverse.filtering.kalman import (
    KalmanFilterResult,
    Observation,
    kalman_filter,
)
from uncertis.inverse.filtering.state_space import LinearGaussianStateSpace, simulate
from uncertis.measurement.design.information.covariance import DesignScore, _score
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    inverse_spd,
)

__all__ = [
    "StateSpaceDesign",
    "StateSpaceParameterModel",
    "rank_state_space_designs",
    "sampling_schedules",
]

_MAX_SCHEDULES = 20000

MatrixFunction = Callable[[Sequence[float]], Sequence[Sequence[float]]]
MatrixDerivatives = Callable[[Sequence[float]], Sequence[Sequence[Sequence[float]]]]

_Rows = list[list[float]]


@_equation("EQ-MEAS-DES-062")
def _zeros(rows: int, cols: int) -> _Rows:
    """Return a zero matrix as a list of rows.

    Args:
        rows: Number of rows.
        cols: Number of columns.

    Returns:
        The zero matrix.

    References:
        [EQ-MEAS-DES-062]. No mathematical equation is evaluated.

    """
    return [[0.0] * cols for _ in range(rows)]


@_equation("EQ-MEAS-DES-062")
def _mm(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> _Rows:
    """Return the product ``A B`` of two compatible matrices.

    Args:
        left: Matrix with ``k`` columns.
        right: Matrix with ``k`` rows.

    Returns:
        The product, summed with :func:`math.fsum`.

    References:
        [EQ-MEAS-DES-062]. The matrix product.

    """
    columns = list(zip(*right, strict=True))
    return [
        [math.fsum(a * b for a, b in zip(row, col, strict=True)) for col in columns]
        for row in left
    ]


@_equation("EQ-MEAS-DES-062")
def _tr(matrix: Sequence[Sequence[float]]) -> _Rows:
    """Return the transpose.

    Args:
        matrix: Rectangular matrix.

    Returns:
        The transpose.

    References:
        [EQ-MEAS-DES-062]. No mathematical equation is evaluated.

    """
    return [list(col) for col in zip(*matrix, strict=True)]


@_equation("EQ-MEAS-DES-062")
def _plus(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
    scale: float = 1.0,
) -> _Rows:
    """Return ``A + scale * B``.

    Args:
        left: Matrix.
        right: Matrix of the same shape.
        scale: Multiplier of ``right``.

    Returns:
        The sum.

    References:
        [EQ-MEAS-DES-062]. No mathematical equation is evaluated.

    """
    return [
        [a + scale * b for a, b in zip(r1, r2, strict=True)]
        for r1, r2 in zip(left, right, strict=True)
    ]


@_equation("EQ-MEAS-DES-060")
def _sym(matrix: Sequence[Sequence[float]]) -> _Rows:
    """Return the symmetric part ``(A + A') / 2``.

    Args:
        matrix: Square matrix.

    Returns:
        The symmetrized matrix.

    References:
        [EQ-MEAS-DES-060]. The recursion is symmetric in exact arithmetic;
        this removes round-off asymmetry.

    """
    transposed = _tr(matrix)
    return [
        [0.5 * (a + b) for a, b in zip(r1, r2, strict=True)]
        for r1, r2 in zip(matrix, transposed, strict=True)
    ]


@_equation("EQ-MEAS-DES-061")
def _trace_product(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> float:
    """Return ``tr(A B)`` without forming the product.

    Args:
        left: ``m`` by ``k`` matrix.
        right: ``k`` by ``m`` matrix.

    Returns:
        The trace of the product.

    References:
        [EQ-MEAS-DES-061]. ``tr(A B) = sum_ab A_ab B_ba``.

    """
    return math.fsum(
        left[a][b] * right[b][a] for a in range(len(left)) for b in range(len(right))
    )


@_equation("EQ-MEAS-DES-062")
def _block_set(
    big: _Rows, row: int, col: int, block: Sequence[Sequence[float]]
) -> None:
    """Write a block into a larger matrix in place.

    Args:
        big: Matrix to modify.
        row: First row of the block.
        col: First column of the block.
        block: Block to write.

    References:
        [EQ-MEAS-DES-062]. No mathematical equation is evaluated.

    """
    for i, line in enumerate(block):
        for j, value in enumerate(line):
            big[row + i][col + j] = value


@_equation("EQ-MEAS-DES-062")
def _block_get(
    big: Sequence[Sequence[float]], row: int, col: int, rows: int, cols: int
) -> _Rows:
    """Read a block of a larger matrix.

    Args:
        big: Source matrix.
        row: First row of the block.
        col: First column of the block.
        rows: Number of rows.
        cols: Number of columns.

    Returns:
        The block as a new matrix.

    References:
        [EQ-MEAS-DES-062]. No mathematical equation is evaluated.

    """
    return [list(big[row + i][col : col + cols]) for i in range(rows)]


@_equation("EQ-MEAS-DES-062")
def _identity_rows(size: int) -> _Rows:
    """Return the identity as a list of rows.

    Args:
        size: Dimension.

    Returns:
        The identity matrix.

    References:
        [EQ-MEAS-DES-062]. No mathematical equation is evaluated.

    """
    out = _zeros(size, size)
    for i in range(size):
        out[i][i] = 1.0
    return out


@_equation("EQ-MEAS-DES-060")
def _central_matrices(
    function: MatrixFunction, theta: Vector, step: float
) -> tuple[Matrix, ...]:
    """Return the central-difference derivatives of a matrix function.

    Args:
        function: Parameter to matrix.
        theta: Point of evaluation.
        step: Relative step, positive.

    Returns:
        One matrix per parameter, ``(f(theta + h e_i) - f(theta - h e_i)) /
        (2 h)`` with ``h = step (1 + |theta_i|)``.

    References:
        [EQ-MEAS-DES-060]. The central difference quotient.

    """
    out: list[Matrix] = []
    for i, value in enumerate(theta):
        h = step * (1.0 + abs(value))
        up = list(theta)
        down = list(theta)
        up[i] = value + h
        down[i] = value - h
        plus = as_matrix(function(up), name="matrix function")
        minus = as_matrix(function(down), name="matrix function")
        out.append(
            tuple(
                tuple((a - b) / (2.0 * h) for a, b in zip(r1, r2, strict=True))
                for r1, r2 in zip(plus, minus, strict=True)
            )
        )
    return tuple(out)


@dataclass(frozen=True)
class _Step:
    """Filter quantities of one step with a reading.

    Attributes:
        s_inverse: Inverse innovation covariance.
        d_s: Derivatives ``dS / dtheta_i``.
        gain: Kalman gain ``K``.
        d_gain: Derivatives ``dK / dtheta_i``.

    References:
        [EQ-MEAS-DES-060]. No mathematical equation is evaluated.

    """

    s_inverse: _Rows
    d_s: tuple[_Rows, ...]
    gain: _Rows
    d_gain: tuple[_Rows, ...]


@dataclass(frozen=True)
class StateSpaceParameterModel:
    """Linear Gaussian state-space model with parameters in ``F``, ``Q``, ``R``.

    ``x_t = F(theta) x_{t-1} + w_t``, ``w_t ~ N(0, Q(theta))``,
    ``y_t = H x_t + v_t``, ``v_t ~ N(0, R(theta))``, ``x_0 ~ N(m_0, P_0)``;
    ``H``, ``m_0`` and ``P_0`` are known.

    Args:
        transition: Function from ``theta`` to the ``n`` by ``n`` matrix ``F``.
        process_covariance: Function from ``theta`` to the positive
            semidefinite ``Q``.
        observation_covariance: Function from ``theta`` to the positive
            definite ``R`` (``m`` by ``m``).
        observation_matrix: ``m`` by ``n`` matrix ``H``.
        initial_mean: Prior mean ``m_0`` (length ``n``).
        initial_covariance: Prior covariance ``P_0`` (``n`` by ``n``).
        n_parameters: Length ``p`` of ``theta``.
        transition_derivatives: Optional function returning the ``p``
            matrices ``dF / dtheta_i``; central differences when omitted.
        process_covariance_derivatives: Optional function returning the
            ``p`` matrices ``dQ / dtheta_i``.
        observation_covariance_derivatives: Optional function returning the
            ``p`` matrices ``dR / dtheta_i``.
        step: Relative step of the central differences, positive.

    Raises:
        ValueError: If a shape, ``n_parameters`` or ``step`` is invalid.

    References:
        [EQ-MEAS-DES-061], [REF-SARKKA-2013].

    """

    transition: MatrixFunction
    process_covariance: MatrixFunction
    observation_covariance: MatrixFunction
    observation_matrix: Matrix
    initial_mean: Vector
    initial_covariance: Matrix
    n_parameters: int
    transition_derivatives: MatrixDerivatives | None = None
    process_covariance_derivatives: MatrixDerivatives | None = None
    observation_covariance_derivatives: MatrixDerivatives | None = None
    step: float = 1e-6

    @_equation("EQ-MEAS-DES-061")
    def __post_init__(self) -> None:
        """Normalize and validate the fixed matrices.

        Raises:
            ValueError: If a shape, ``n_parameters`` or ``step`` is invalid.

        References:
            [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

        """
        if (
            isinstance(self.n_parameters, bool)
            or not isinstance(self.n_parameters, int)
            or self.n_parameters < 1
        ):
            raise ValueError("n_parameters must be a positive integer")
        if not (math.isfinite(self.step) and self.step > 0.0):
            raise ValueError("step must be positive and finite")
        h = as_matrix(self.observation_matrix, name="observation_matrix")
        p0 = as_matrix(self.initial_covariance, name="initial_covariance", square=True)
        m0 = as_vector(self.initial_mean, name="initial_mean")
        if len(h[0]) != len(p0) or len(m0) != len(p0):
            raise ValueError(
                "observation_matrix, initial_mean and "
                "initial_covariance must share the state size"
            )
        object.__setattr__(self, "observation_matrix", h)
        object.__setattr__(self, "initial_covariance", p0)
        object.__setattr__(self, "initial_mean", m0)

    @_equation("EQ-MEAS-DES-061")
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
            [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

        """
        values = as_vector(theta, name="theta")
        if len(values) != self.n_parameters:
            raise ValueError(f"theta must have length {self.n_parameters}")
        return values

    @_equation("EQ-MEAS-DES-061")
    @_source(
        "REF-SARKKA-2013",
        where="Section 4.3, Eq. (4.17)",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def at(self, theta: Sequence[float]) -> LinearGaussianStateSpace:
        """Return the state-space model at one parameter value.

        Args:
            theta: Parameter vector.

        Returns:
            The :class:`~uncertis.inverse.filtering.LinearGaussianStateSpace` with
            ``F(theta)``, ``Q(theta)`` and ``R(theta)``.

        Raises:
            ValueError: If ``theta`` or a matrix is invalid.

        References:
            [EQ-MEAS-DES-061], [REF-SARKKA-2013, Section 4.3, Eq. (4.17)].

        """
        point = self._theta(theta)
        return LinearGaussianStateSpace(
            as_matrix(self.transition(point), name="transition", square=True),
            as_matrix(self.process_covariance(point), name="process_covariance"),
            self.observation_matrix,
            as_matrix(
                self.observation_covariance(point), name="observation_covariance"
            ),
            self.initial_mean,
            self.initial_covariance,
        )

    @_equation("EQ-MEAS-DES-060")
    def derivatives(
        self, theta: Sequence[float]
    ) -> tuple[tuple[Matrix, ...], tuple[Matrix, ...], tuple[Matrix, ...]]:
        """Return ``dF``, ``dQ`` and ``dR`` for every parameter.

        Args:
            theta: Parameter vector.

        Returns:
            Three tuples of ``p`` matrices, exact when supplied and central
            differences otherwise.

        Raises:
            ValueError: If ``theta`` or a derivative has the wrong shape.

        References:
            [EQ-MEAS-DES-060]. The central difference quotient when no
            exact derivative is given.

        """
        point = self._theta(theta)
        out: list[tuple[Matrix, ...]] = []
        for function, exact in (
            (self.transition, self.transition_derivatives),
            (self.process_covariance, self.process_covariance_derivatives),
            (self.observation_covariance, self.observation_covariance_derivatives),
        ):
            if exact is None:
                out.append(_central_matrices(function, point, self.step))
            else:
                mats = tuple(as_matrix(m, name="derivative") for m in exact(point))
                if len(mats) != self.n_parameters:
                    raise ValueError("one derivative matrix per parameter is needed")
                out.append(mats)
        return out[0], out[1], out[2]

    @_equation("EQ-MEAS-DES-060")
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
            [EQ-MEAS-DES-060]. ``dP-_t = dF P F' + F dP F' + F P dF' + dQ``,
            ``dS = H dP- H' + dR``, ``dK = (dP- H' - K dS) S^-1`` and
            ``dP = (I - K H) dP- - dK H P-``.

        """
        ss = self.at(theta)
        d_f, d_q, d_r = self.derivatives(theta)
        n = ss.state_dimension
        p = self.n_parameters
        h = ss.observation_matrix
        h_t = _tr(h)
        f = ss.transition_matrix
        f_t = _tr(f)
        result = kalman_filter(ss, data)
        d_p: list[_Rows] = [_zeros(n, n) for _ in range(p)]
        steps: list[_Step | None] = []
        for t, row in enumerate(data):
            p_prev = result.filtered[t].covariance
            p_pred = result.predicted[t].covariance
            d_pred: list[_Rows] = []
            for i in range(p):
                left = _mm(_mm(d_f[i], p_prev), f_t)
                middle = _mm(_mm(f, d_p[i]), f_t)
                d_pred.append(
                    _sym(_plus(_plus(left, _tr(left)), _plus(middle, d_q[i])))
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
                d_s_i = _plus(_mm(_mm(h, d_pred[i]), h_t), d_r[i])
                d_k_i = _mm(
                    _plus(_mm(d_pred[i], h_t), _mm(gain, d_s_i), -1.0), s_inverse
                )
                new_d_p.append(
                    _sym(
                        _plus(
                            _mm(residual, d_pred[i]),
                            _mm(_mm(d_k_i, h), p_pred),
                            -1.0,
                        )
                    )
                )
                d_s.append(d_s_i)
                d_k.append(d_k_i)
            d_p = new_d_p
            steps.append(_Step(s_inverse, tuple(d_s), gain, tuple(d_k)))
        return tuple(steps), result

    @_equation("EQ-MEAS-DES-060")
    @_equation("EQ-MEAS-DES-061")
    @_equation("EQ-MEAS-DES-062")
    def information(
        self,
        theta: Sequence[float],
        steps: int,
        observed: Sequence[int] | None = None,
    ) -> Matrix:
        """Return the exact Fisher information of ``theta``.

        ``I_ij = sum_t { E[(dnu_t/dtheta_i)' S_t^-1 (dnu_t/dtheta_j)]
        + 1/2 tr(S_t^-1 dS_t/dtheta_i S_t^-1 dS_t/dtheta_j) }`` over the
        steps with a reading. The first term is evaluated from the second
        moment of the derivative of the predicted mean, propagated through
        the system that generates the readings.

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
            [EQ-MEAS-DES-061], [EQ-MEAS-DES-062], [EQ-MEAS-DES-060].

        """
        mask = _mask(steps, observed)
        ss = self.at(theta)
        zero = tuple(0.0 for _ in range(ss.observation_dimension))
        data = [zero if flag else None for flag in mask]
        records, _ = self._tangent(theta, data)
        d_f, _, _ = self.derivatives(theta)
        n = ss.state_dimension
        m = ss.observation_dimension
        p = self.n_parameters
        size = n * (2 + p)
        f = ss.transition_matrix
        h = ss.observation_matrix
        h_t = _tr(h)
        r_cov = ss.observation_covariance
        m0 = ss.initial_mean
        second = _zeros(size, size)
        outer = [[a * b for b in m0] for a in m0]
        _block_set(second, 0, 0, _plus(ss.initial_covariance, outer))
        _block_set(second, 0, n, outer)
        _block_set(second, n, 0, outer)
        _block_set(second, n, n, outer)
        predict = _zeros(size, size)
        _block_set(predict, 0, 0, f)
        _block_set(predict, n, n, f)
        for i in range(p):
            _block_set(predict, (2 + i) * n, n, d_f[i])
            _block_set(predict, (2 + i) * n, (2 + i) * n, f)
        noise = _zeros(size, size)
        _block_set(noise, 0, 0, ss.process_covariance)
        info = [[0.0] * p for _ in range(p)]
        for record in records:
            second = _plus(_mm(_mm(predict, second), _tr(predict)), noise)
            if record is None:
                continue
            for i in range(p):
                for j in range(i, p):
                    block = _block_get(second, (2 + i) * n, (2 + j) * n, n, n)
                    sandwiched = _mm(_mm(h, block), h_t)
                    mean_term = _trace_product(record.s_inverse, sandwiched)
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
                for row in range(n):
                    for col in range(n):
                        update[(2 + i) * n + row][col] += d_kh[row][col]
                        update[(2 + i) * n + row][n + col] -= d_kh[row][col]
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

    @_equation("EQ-FILT-KF-004")
    @_equation("EQ-MEAS-DES-063")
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
            [EQ-FILT-KF-004], [EQ-MEAS-DES-063].

        """
        return kalman_filter(self.at(theta), observations).log_likelihood

    @_equation("EQ-MEAS-DES-060")
    @_equation("EQ-MEAS-DES-063")
    def score(
        self, theta: Sequence[float], observations: Sequence[Observation]
    ) -> Vector:
        """Return the gradient of the log-likelihood along one record.

        ``d ell / d theta_i = sum_t { (H g_i)' S^-1 nu - 1/2 tr(S^-1 dS_i)
        + 1/2 nu' S^-1 dS_i S^-1 nu }`` with ``g_i`` the derivative of the
        predicted mean, propagated along the record.

        Args:
            theta: Parameter vector.
            observations: One observation vector or ``None`` per step.

        Returns:
            The score vector of length ``p``.

        Raises:
            ValueError: If the record is empty or misshapen.

        References:
            [EQ-MEAS-DES-063], [EQ-MEAS-DES-060].

        """
        data = tuple(observations)
        records, result = self._tangent(theta, data)
        d_f, _, _ = self.derivatives(theta)
        ss = self.at(theta)
        n = ss.state_dimension
        p = self.n_parameters
        h = ss.observation_matrix
        f = ss.transition_matrix
        d_m: list[list[float]] = [[0.0] * n for _ in range(p)]
        total = [0.0] * p
        for t, record in enumerate(records):
            m_prev = result.filtered[t].mean
            g = [
                [
                    a + b
                    for a, b in zip(
                        _matvec(d_f[i], m_prev), _matvec(f, d_m[i]), strict=True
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
                hg = _matvec(h, g[i])
                d_s_s_nu = _matvec(record.d_s[i], s_nu)
                total[i] += (
                    _dot(hg, s_nu)
                    - 0.5 * _trace_product(record.s_inverse, record.d_s[i])
                    + 0.5 * _dot(s_nu, d_s_s_nu)
                )
                correction = _matvec(record.d_gain[i], nu)
                feedback = _matvec(record.gain, hg)
                new_d_m.append(
                    [
                        a + b - c
                        for a, b, c in zip(g[i], correction, feedback, strict=True)
                    ]
                )
            d_m = new_d_m
        return tuple(total)

    @_equation("EQ-FILT-SSM-001")
    @_equation("EQ-MEAS-DES-063")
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
            [EQ-FILT-SSM-001], [EQ-MEAS-DES-063].

        """
        mask = _mask(steps, observed)
        draw = simulate(self.at(theta), steps, seed=seed)
        return tuple(
            tuple(row) if flag else None
            for flag, row in zip(mask, draw.observations, strict=True)
        )


@_equation("EQ-MEAS-DES-064")
def _mask(steps: int, observed: Sequence[int] | None) -> tuple[bool, ...]:
    """Return the reading indicator of every step.

    Args:
        steps: Number of transitions, a positive integer.
        observed: One-based indices of the steps with a reading, strictly
            increasing, or ``None`` for every step.

    Returns:
        One boolean per step.

    Raises:
        ValueError: If ``steps`` is not a positive integer or an index is out
            of range, repeated or out of order.

    References:
        [EQ-MEAS-DES-064]. No mathematical equation is evaluated.

    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if observed is None:
        return (True,) * steps
    indices = tuple(observed)
    if any(isinstance(i, bool) or not isinstance(i, int) for i in indices):
        raise ValueError("observed must hold integers")
    if any(not 1 <= i <= steps for i in indices):
        raise ValueError("observed indices must lie in 1..steps")
    if any(b <= a for a, b in itertools.pairwise(indices)):
        raise ValueError("observed indices must be strictly increasing")
    chosen = set(indices)
    return tuple((t + 1) in chosen for t in range(steps))


@dataclass(frozen=True)
class StateSpaceDesign:
    """One candidate design: a sensor model and the steps that are read.

    Attributes:
        model: The model, whose ``H`` is the candidate sensor.
        observed: One-based indices of the steps with a reading, or
            ``None`` for every step.

    References:
        [EQ-MEAS-DES-064]. No mathematical equation is evaluated.

    """

    model: StateSpaceParameterModel
    observed: tuple[int, ...] | None = None


@_equation("EQ-MEAS-DES-064")
@_scientific_method(
    "uncertis.sampling_schedules",
    operation="inverse.design.reading_schedule_enumeration",
)
def sampling_schedules(steps: int, count: int) -> tuple[tuple[int, ...], ...]:
    """Return every choice of ``count`` reading times among ``steps``.

    Args:
        steps: Number of transitions ``T``.
        count: Number of readings, between 1 and ``steps``.

    Returns:
        The ``C(T, count)`` increasing index tuples in lexicographic order.

    Raises:
        ValueError: If the arguments are invalid or the number of schedules
            exceeds 20000.

    References:
        [EQ-MEAS-DES-064]. The number of schedules is a binomial coefficient.

    """
    _mask(steps, None)
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count must be an integer")
    if not 1 <= count <= steps:
        raise ValueError("count must lie in 1..steps")
    if math.comb(steps, count) > _MAX_SCHEDULES:
        raise ValueError(f"more than {_MAX_SCHEDULES} schedules")
    return tuple(itertools.combinations(range(1, steps + 1), count))


@_equation("EQ-MEAS-DES-064")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.rank_state_space_designs", operation="measurement.design.rank_candidates"
)
def rank_state_space_designs(
    candidates: dict[str, StateSpaceDesign],
    theta: Sequence[float],
    steps: int,
    *,
    criterion: str = "D",
) -> tuple[DesignScore, ...]:
    """Order candidate sensors and sampling schedules by D or A optimality.

    Args:
        candidates: Label mapped to a :class:`StateSpaceDesign`.
        theta: Parameter vector at which the information is evaluated.
        steps: Number of transitions ``T`` shared by the candidates.
        criterion: ``"D"`` (largest ``ln det I`` first) or ``"A"`` (smallest
            ``tr(I^-1)`` first).

    Returns:
        One :class:`~uncertis.measurement.design.DesignScore` per candidate, best first;
        ties keep the input order.

    Raises:
        ValueError: If there is no candidate or the criterion is unknown.

    References:
        [EQ-MEAS-DES-064], [REF-PUKELSHEIM-2006].

    """
    if not candidates:
        raise ValueError("at least one candidate design is needed")
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    scores = [
        _score(name, design.model.information(theta, steps, design.observed))
        for name, design in candidates.items()
    ]
    if criterion == "D":
        scores.sort(key=lambda s: -s.d_value)
    else:
        scores.sort(key=lambda s: s.a_value)
    return tuple(scores)
