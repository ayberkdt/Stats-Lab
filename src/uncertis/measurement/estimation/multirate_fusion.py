"""Rauch-Tung-Striebel smoothing and asynchronous multi-rate fusion.

Extensions of :mod:`uncertis.measurement.estimation.consistency` for work package 11:

- the fixed-interval Rauch-Tung-Striebel smoother on top of
  :func:`uncertis.measurement.estimation.consistency.linear_kalman_filter`, and a batch
  generalized-least-squares solution of the same linear-Gaussian problem in
  information form that serves as its independent check
  [EQ-MEAS-FUS-011], [EQ-MEAS-FUS-012];
- the exact discretization of the constant-velocity (white-acceleration) and
  the first-order (Ornstein-Uhlenbeck) continuous models over an arbitrary
  interval [EQ-MEAS-FUS-013];
- asynchronous multi-rate fusion: measurements of several sensors, each at
  its own irregular times and with its own observation matrix and noise
  covariance, processed in time order with the exact discretization between
  arrival times, followed by smoothing [EQ-MEAS-FUS-014].

Conventions. The state before the first prediction of ``linear_kalman_filter``
is ``x_0`` and the ``k``-th observation belongs to ``x_k = F x_(k-1) + w_k``,
so a run of ``n`` observations has the states ``x_0 .. x_n``; the smoother
returns all ``n + 1`` of them. In the asynchronous routine the state at the
initial time is ``x_0`` and each further distinct measurement time is one
step. Measurements that share a time are processed one after another from the
same predicted state, which for independent sensor errors equals one joint
update; measurements before the initial time are refused.

Not provided: non-Gaussian smoothers, state-dependent noise, correlated
errors between sensors, and an automatic treatment of outliers or dropout
beyond the fact that a sensor with no measurement at a time simply does not
update. Nonlinear Gaussian smoothers are in
:mod:`uncertis.measurement.estimation.unscented_smoother` and
:mod:`uncertis.measurement.estimation.cubature_smoother`. A singular process
covariance (a zero interval) is handled
by merging measurements at equal times, and the batch solution requires every
step to have a positive-definite process covariance.

References:
    [EQ-MEAS-FUS-011], [EQ-MEAS-FUS-012], [EQ-MEAS-FUS-013],
    [EQ-MEAS-FUS-014], [REF-RAUCH-TUNG-STRIEBEL-1965],
    [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._dense import symmetric_part as _sym
from uncertis.measurement.estimation._shared import matrix as _matrix
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.measurement.estimation.consistency import KalmanRun
from uncertis.numerics.linalg import (
    inverse_spd,
    matmul,
    matvec,
    solve_spd,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "AsyncFusion",
    "Innovation",
    "SensorMeasurement",
    "SmoothedRun",
    "async_fusion",
    "batch_gls_smoother",
    "constant_velocity_discretization",
    "first_order_discretization",
    "rts_smoother",
]


@_equation("EQ-MEAS-FUS-011")
def _plus(a: Matrix, b: Matrix, sign: float = 1.0) -> Matrix:
    """Return ``a + sign * b`` for equally shaped matrices.

    Args:
        a: First matrix.
        b: Second matrix.
        sign: Multiplier of ``b``.

    Returns:
        The sum.

    References:
        [EQ-MEAS-FUS-011]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(x + sign * y for x, y in zip(ra, rb, strict=True))
        for ra, rb in zip(a, b, strict=True)
    )


# ------------------------------------------------------------ smoother


@dataclass(frozen=True)
class SmoothedRun:
    """Fixed-interval smoothed moments of a linear-Gaussian state-space run.

    Attributes:
        means: Smoothed means ``E[x_k | z_1 .. z_n]`` for ``k = 0 .. n``.
        covariances: The corresponding covariances.
        gains: Smoother gains ``C_k`` for ``k = 0 .. n - 1``.

    References:
        [EQ-MEAS-FUS-011].

    """

    means: tuple[Vector, ...]
    covariances: tuple[Matrix, ...]
    gains: tuple[Matrix, ...]


@_equation("EQ-MEAS-FUS-011")
@_source("REF-RAUCH-TUNG-STRIEBEL-1965", where=None, relation="background")
def _rts_core(
    transitions: Sequence[Matrix],
    filtered_means: Sequence[Vector],
    filtered_covariances: Sequence[Matrix],
    predicted_means: Sequence[Vector],
    predicted_covariances: Sequence[Matrix],
) -> SmoothedRun:
    """Run the backward Rauch-Tung-Striebel recursion.

    Index ``k = 0 .. n`` runs over the states; ``transitions[k]`` is the map
    from ``x_k`` to ``x_(k+1)``, and the ``k = 0`` entries of the filtered and
    predicted moments are the prior moments of ``x_0``.

    Args:
        transitions: ``F_(k+1)`` for ``k = 0 .. n - 1``.
        filtered_means: ``m_k`` for ``k = 0 .. n`` (``m_0`` the prior).
        filtered_covariances: ``P_k`` for ``k = 0 .. n``.
        predicted_means: ``m_k^-`` for ``k = 0 .. n`` (index 0 unused).
        predicted_covariances: ``P_k^-`` for ``k = 0 .. n`` (index 0 unused).

    Returns:
        The smoothed moments of all ``n + 1`` states.

    References:
        [EQ-MEAS-FUS-011], [REF-RAUCH-TUNG-STRIEBEL-1965].

    """
    n = len(filtered_means) - 1
    means: list[Vector] = [filtered_means[n]]
    covs: list[Matrix] = [filtered_covariances[n]]
    gains: list[Matrix] = []
    for k in range(n - 1, -1, -1):
        pf = filtered_covariances[k]
        f = transitions[k]
        gain = matmul(
            matmul(pf, transpose(f)), inverse_spd(predicted_covariances[k + 1])
        )
        gains.append(gain)
        delta = tuple(
            a - b for a, b in zip(means[-1], predicted_means[k + 1], strict=True)
        )
        correction = matvec(gain, delta)
        means.append(
            tuple(a + b for a, b in zip(filtered_means[k], correction, strict=True))
        )
        diff = _plus(covs[-1], predicted_covariances[k + 1], -1.0)
        covs.append(_sym(_plus(pf, matmul(matmul(gain, diff), transpose(gain)))))
    means.reverse()
    covs.reverse()
    gains.reverse()
    return SmoothedRun(tuple(means), tuple(covs), tuple(gains))


@_equation("EQ-MEAS-FUS-011")
@_source("REF-RAUCH-TUNG-STRIEBEL-1965", where=None, relation="background")
@_scientific_method(
    "uncertis.multirate_fusion.rts_smoother",
    operation="measurement.fusion.fixed_interval_smoothing",
)
def rts_smoother(
    transition: Sequence[Sequence[float]],
    run: KalmanRun,
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
) -> SmoothedRun:
    """Smooth the output of ``linear_kalman_filter`` backwards in time.

    With ``C_k = P_k F' (P_(k+1)^-)^-1``, ``m_k^s = m_k + C_k (m_(k+1)^s -
    m_(k+1)^-)`` and ``P_k^s = P_k + C_k (P_(k+1)^s - P_(k+1)^-) C_k'``,
    starting from the last filtered moments. The initial state ``x_0`` is
    smoothed as well (its filtered moments are the prior).

    Args:
        transition: The ``F`` given to the filter.
        run: The :class:`KalmanRun` of that filter.
        initial_mean: The prior mean given to the filter.
        initial_covariance: The prior covariance given to the filter.

    Returns:
        The :class:`SmoothedRun` for ``x_0 .. x_n``.

    Raises:
        ValueError: If shapes disagree, the run is empty, or a predicted
            covariance is not positive definite.

    Equation:
        [EQ-MEAS-FUS-011].

    References:
        [EQ-MEAS-FUS-011], [REF-RAUCH-TUNG-STRIEBEL-1965].

    """
    f = _matrix(transition, "transition")
    m0 = _vector(initial_mean, "initial_mean")
    p0 = _matrix(initial_covariance, "initial_covariance")
    n = len(run.filtered_means)
    if n < 1 or len(f) != len(m0) or len(p0) != len(m0):
        raise ValueError("run must be non-empty and shapes must agree")
    return _rts_core(
        (f,) * n,
        (m0, *run.filtered_means),
        (p0, *run.filtered_covariances),
        (m0, *run.predicted_means),
        (p0, *run.predicted_covariances),
    )


# --------------------------------------------------------- batch solve

Block = tuple[Sequence[Sequence[float]], Sequence[float], Sequence[Sequence[float]]]


@_equation("EQ-MEAS-FUS-012")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.batch_gls_smoother",
    operation="measurement.estimation.linear_gaussian_smoothing",
)
def batch_gls_smoother(
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    transitions: Sequence[Sequence[Sequence[float]]],
    process_covariances: Sequence[Sequence[Sequence[float]]],
    blocks: Sequence[Sequence[Block]],
) -> tuple[tuple[Vector, ...], tuple[Matrix, ...]]:
    """Return the batch posterior of a linear-Gaussian state-space problem.

    The unknowns are ``x_0 .. x_n`` with the Gaussian prior
    ``x_0 ~ N(m_0, P_0)``, the transitions ``x_k = F_k x_(k-1) + w_k``,
    ``w_k ~ N(0, Q_k)``, and observation blocks ``z = H x_k + e``,
    ``e ~ N(0, R)`` attached to ``x_k``. The joint information matrix is
    assembled densely, ``Lambda = sum A' W A`` over the prior, transition and
    observation rows, and the posterior is ``Lambda^-1 eta`` with the
    diagonal blocks of ``Lambda^-1`` as covariances. It shares no code with
    the filter or the smoother, apart from the dense Cholesky solver.

    Args:
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``.
        transitions: ``F_1 .. F_n``.
        process_covariances: ``Q_1 .. Q_n``, each positive definite.
        blocks: For ``k = 0 .. n`` a sequence (possibly empty) of
            ``(H, z, R)`` observation blocks of ``x_k``.

    Returns:
        The posterior means and covariances of ``x_0 .. x_n``.

    Raises:
        ValueError: If shapes disagree or a matrix is not positive definite.

    Equation:
        [EQ-MEAS-FUS-012].

    References:
        [EQ-MEAS-FUS-012], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    m0 = _vector(initial_mean, "initial_mean")
    p0 = _matrix(initial_covariance, "initial_covariance")
    nx = len(m0)
    n = len(transitions)
    if len(process_covariances) != n or len(blocks) != n + 1:
        raise ValueError("need n transitions, n process covariances, n + 1 blocks")
    size = (n + 1) * nx
    lam = [[0.0] * size for _ in range(size)]
    eta = [0.0] * size

    def add(row: int, col: int, mat: Matrix) -> None:
        """Add a block to the information matrix.

        Args:
            row: Block row index.
            col: Block column index.
            mat: The ``nx x nx`` block.

        References:
            [EQ-MEAS-FUS-012]. No mathematical equation is evaluated.

        """
        for i in range(nx):
            for j in range(nx):
                lam[row * nx + i][col * nx + j] += mat[i][j]

    p0_inv = inverse_spd(p0)
    add(0, 0, p0_inv)
    for i, v in enumerate(matvec(p0_inv, m0)):
        eta[i] += v
    for k in range(1, n + 1):
        f = _matrix(transitions[k - 1], "transition")
        s = inverse_spd(_matrix(process_covariances[k - 1], "process_covariance"))
        ft = transpose(f)
        add(k, k, s)
        add(k - 1, k - 1, matmul(matmul(ft, s), f))
        add(k, k - 1, tuple(tuple(-v for v in row) for row in matmul(s, f)))
        add(k - 1, k, tuple(tuple(-v for v in row) for row in matmul(ft, s)))
    for k, group in enumerate(blocks):
        for h_raw, z_raw, r_raw in group:
            h = _matrix(h_raw, "observation")
            z = _vector(z_raw, "value")
            r_inv = inverse_spd(_matrix(r_raw, "covariance"))
            ht = transpose(h)
            add(k, k, matmul(matmul(ht, r_inv), h))
            for i, v in enumerate(matvec(ht, matvec(r_inv, z))):
                eta[k * nx + i] += v
    info = tuple(tuple(row) for row in lam)
    solution = solve_spd(info, tuple(eta))
    cov = inverse_spd(info)
    means = tuple(tuple(solution[k * nx : (k + 1) * nx]) for k in range(n + 1))
    covs = tuple(
        tuple(tuple(cov[k * nx + i][k * nx + j] for j in range(nx)) for i in range(nx))
        for k in range(n + 1)
    )
    return means, covs


# ------------------------------------------------ exact discretization


@_equation("EQ-MEAS-FUS-013")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.constant_velocity_discretization",
    operation="measurement.estimation.model_discretization",
)
def constant_velocity_discretization(dt: float, q: float) -> tuple[Matrix, Matrix]:
    """Return the exact transition and process covariance of a CV model.

    The state is ``(position, velocity)`` with ``x' = v``, ``v' = w`` and
    white acceleration of spectral density ``q`` (units of velocity squared
    per time). Over an interval ``dt``,
    ``F = [[1, dt], [0, 1]]`` and
    ``Q = q [[dt^3 / 3, dt^2 / 2], [dt^2 / 2, dt]]``.

    Args:
        dt: Interval, non-negative.
        q: Acceleration spectral density, non-negative.

    Returns:
        ``(F, Q)``.

    Raises:
        ValueError: If ``dt`` or ``q`` is negative or not finite.

    Equation:
        [EQ-MEAS-FUS-013].

    References:
        [EQ-MEAS-FUS-013], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    h = require_finite_real(dt, name="dt")
    density = require_finite_real(q, name="q")
    if h < 0.0 or density < 0.0:
        raise ValueError("dt and q must be non-negative")
    f = ((1.0, h), (0.0, 1.0))
    cov = (
        (density * h**3 / 3.0, density * h**2 / 2.0),
        (density * h**2 / 2.0, density * h),
    )
    return f, cov


@_equation("EQ-MEAS-FUS-013")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.first_order_discretization",
    operation="measurement.estimation.model_discretization",
)
def first_order_discretization(
    dt: float, tau: float, q: float
) -> tuple[Matrix, Matrix]:
    """Return the exact transition and process covariance of a first-order model.

    The scalar state obeys ``x' = -x / tau + w`` with white ``w`` of spectral
    density ``q``. Over ``dt``, ``F = exp(-dt / tau)`` and
    ``Q = q tau (1 - exp(-2 dt / tau)) / 2``, evaluated with ``expm1`` so
    that small ``dt / tau`` keeps its precision.

    Args:
        dt: Interval, non-negative.
        tau: Time constant, positive.
        q: Spectral density of the driving noise, non-negative.

    Returns:
        ``(F, Q)`` as ``1 x 1`` matrices.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-MEAS-FUS-013].

    References:
        [EQ-MEAS-FUS-013], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    h = require_finite_real(dt, name="dt")
    t = require_finite_real(tau, name="tau")
    density = require_finite_real(q, name="q")
    if h < 0.0 or t <= 0.0 or density < 0.0:
        raise ValueError("dt and q must be non-negative and tau positive")
    f = math.exp(-h / t)
    cov = -density * t * math.expm1(-2.0 * h / t) / 2.0
    return (((f,),), ((cov,),))


# ---------------------------------------------- asynchronous fusion


@dataclass(frozen=True)
class SensorMeasurement:
    """One measurement of one sensor at its own time.

    Attributes:
        time: Measurement time, in the unit of the model's intervals.
        sensor: Sensor label.
        value: Measured vector ``z``.
        observation: ``H`` (rows of the vector, columns of the state).
        covariance: Error covariance ``R`` of this measurement.

    References:
        [EQ-MEAS-FUS-014].

    """

    time: float
    sensor: str
    value: tuple[float, ...]
    observation: tuple[tuple[float, ...], ...]
    covariance: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Innovation:
    """Innovation of one processed measurement.

    Attributes:
        time: Measurement time.
        sensor: Sensor label.
        innovation: ``v = z - H m^-``.
        covariance: ``S = H P^- H' + R``.
        nis: ``v' S^-1 v``.

    References:
        [EQ-MEAS-FUS-014].

    """

    time: float
    sensor: str
    innovation: Vector
    covariance: Matrix
    nis: float


@dataclass(frozen=True)
class AsyncFusion:
    """Filtered and smoothed moments at the distinct measurement times.

    Attributes:
        times: Initial time followed by the distinct measurement times, in
            increasing order.
        predicted_means: Mean after the prediction to each time (index 0 is
            the prior).
        predicted_covariances: The corresponding covariances.
        filtered_means: Mean after all measurements of each time.
        filtered_covariances: The corresponding covariances.
        smoothed_means: Fixed-interval smoothed means.
        smoothed_covariances: The corresponding covariances.
        innovations: One record per processed measurement, in processing
            order (time, then input order).

    References:
        [EQ-MEAS-FUS-014].

    """

    times: tuple[float, ...]
    predicted_means: tuple[Vector, ...]
    predicted_covariances: tuple[Matrix, ...]
    filtered_means: tuple[Vector, ...]
    filtered_covariances: tuple[Matrix, ...]
    smoothed_means: tuple[Vector, ...]
    smoothed_covariances: tuple[Matrix, ...]
    innovations: tuple[Innovation, ...]


@_equation("EQ-MEAS-FUS-014")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
def _joseph_update(
    mean: Vector, cov: Matrix, h: Matrix, z: Vector, r: Matrix
) -> tuple[Vector, Matrix, Vector, Matrix]:
    """Return the Kalman update of one measurement block (Joseph form).

    Args:
        mean: Predicted mean.
        cov: Predicted covariance.
        h: Observation matrix.
        z: Measured vector.
        r: Measurement covariance.

    Returns:
        The updated mean and covariance, the innovation and its covariance.

    Raises:
        ValueError: If the innovation covariance is not positive definite.

    References:
        [EQ-MEAS-FUS-014], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    nx = len(mean)
    hp = matmul(h, cov)
    s = _sym(_plus(matmul(hp, transpose(h)), r))
    hm = matvec(h, mean)
    v = tuple(a - b for a, b in zip(z, hm, strict=True))
    gain = tuple(
        solve_spd(s, tuple(hp[i][c] for i in range(len(h)))) for c in range(nx)
    )
    update = matvec(gain, v)
    new_mean = tuple(a + b for a, b in zip(mean, update, strict=True))
    kh = matmul(gain, h)
    imkh = tuple(
        tuple((1.0 if i == j else 0.0) - kh[i][j] for j in range(nx)) for i in range(nx)
    )
    joseph = matmul(matmul(imkh, cov), transpose(imkh))
    krk = matmul(matmul(gain, r), transpose(gain))
    return new_mean, _sym(_plus(joseph, krk)), v, s


@_equation("EQ-MEAS-FUS-013")
@_equation("EQ-MEAS-FUS-014")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.async_fusion", operation="measurement.fusion.fixed_interval_smoothing"
)
def async_fusion(
    measurements: Sequence[SensorMeasurement],
    discretize: Callable[[float], tuple[Matrix, Matrix]],
    initial_time: float,
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
) -> AsyncFusion:
    """Fuse asynchronous measurements of several sensors and smooth them.

    The measurements are sorted by time (stably, so equal times keep the
    input order). Between two distinct times ``t_(k-1)`` and ``t_k`` the state
    is propagated with ``(F, Q) = discretize(t_k - t_(k-1))``, which must be
    the exact discretization of the continuous model, for example
    :func:`constant_velocity_discretization` or
    :func:`first_order_discretization`; every measurement at ``t_k`` then
    updates the state in turn. Measurements at the initial time update the
    prior without a prediction. The backward pass is the recursion of
    :func:`rts_smoother` with the time-varying transitions.

    Args:
        measurements: The measurements of all sensors, any order.
        discretize: Map from an interval to ``(F, Q)``.
        initial_time: Time of the prior.
        initial_mean: Prior mean.
        initial_covariance: Prior covariance.

    Returns:
        The :class:`AsyncFusion`.

    Raises:
        ValueError: If a measurement precedes the initial time, a shape
            disagrees with the state, or a covariance is not positive
            definite.

    Equation:
        [EQ-MEAS-FUS-014].

    References:
        [EQ-MEAS-FUS-014], [EQ-MEAS-FUS-013],
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    t0 = require_finite_real(initial_time, name="initial_time")
    mean = _vector(initial_mean, "initial_mean")
    cov = _matrix(initial_covariance, "initial_covariance")
    nx = len(mean)
    if len(cov) != nx or len(cov[0]) != nx:
        raise ValueError("initial_covariance must be nx x nx")
    ordered = sorted(
        measurements, key=lambda item: require_finite_real(item.time, name="time")
    )
    if any(item.time < t0 for item in ordered):
        raise ValueError("measurements must not precede the initial time")
    times = [t0]
    groups: list[list[SensorMeasurement]] = [[]]
    for item in ordered:
        if item.time > times[-1]:
            times.append(float(item.time))
            groups.append([])
        groups[-1].append(item)
    transitions: list[Matrix] = []
    pred_m: list[Vector] = [mean]
    pred_c: list[Matrix] = [cov]
    filt_m: list[Vector] = []
    filt_c: list[Matrix] = []
    innovations: list[Innovation] = []
    for k, group in enumerate(groups):
        if k > 0:
            f_raw, q_raw = discretize(times[k] - times[k - 1])
            f = _matrix(f_raw, "transition")
            q = _matrix(q_raw, "process_covariance")
            if len(f) != nx or len(q) != nx:
                raise ValueError("discretization must return nx x nx matrices")
            transitions.append(f)
            mean = matvec(f, mean)
            cov = _sym(_plus(matmul(matmul(f, cov), transpose(f)), q))
            pred_m.append(mean)
            pred_c.append(cov)
        for item in group:
            h = _matrix(item.observation, "observation")
            z = _vector(item.value, "value")
            r = _matrix(item.covariance, "covariance")
            if len(h[0]) != nx or len(h) != len(z) or len(r) != len(z):
                raise ValueError("observation, value and covariance shapes disagree")
            mean, cov, v, s = _joseph_update(mean, cov, h, z, r)
            nis = sum(a * b for a, b in zip(v, solve_spd(s, v), strict=True))
            innovations.append(Innovation(float(item.time), item.sensor, v, s, nis))
        filt_m.append(mean)
        filt_c.append(cov)
    smooth = _rts_core(transitions, filt_m, filt_c, pred_m, pred_c)
    return AsyncFusion(
        tuple(times),
        tuple(pred_m),
        tuple(pred_c),
        tuple(filt_m),
        tuple(filt_c),
        smooth.means,
        smooth.covariances,
        tuple(innovations),
    )
