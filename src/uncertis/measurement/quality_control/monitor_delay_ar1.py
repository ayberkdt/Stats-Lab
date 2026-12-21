"""Run length and detection delay of CUSUM and EWMA charts under AR(1) readings.

The Brook-Evans chain of :mod:`uncertis.measurement.quality_control.monitors` assumes
independent standardized readings [EQ-MEAS-QC-012]. When the readings are a
stationary Gaussian AR(1) process, ``z_t = phi z_{t-1} + sqrt(1 - phi^2) e_t``
with unit marginal variance, the chart statistic alone is not a Markov chain,
but the pair ``(y, z)`` of the statistic and the last noise value is. Let
``u(y, z)`` be the mean number of further readings up to and including the
signal. It solves the integral equation (derived here, [EQ-MEAS-QC-050])

``u(y, z) = 1 + integral of g(z' | z) 1{no signal} u(y', z') dz'``,

with ``g(. | z) = N(phi z, 1 - phi^2)`` and ``y' = f(y, z' + delta)`` the
chart update of the reading ``z' + delta``. The equation is solved by a
Nystroem method (derived here): both coordinates carry Chebyshev nodes with
barycentric Lagrange interpolation, the integral over ``z'`` is split at the
points where the update reaches a limit or the CUSUM reflection, and each
piece is integrated by Gauss-Legendre quadrature, so the unknowns are the
values of ``u`` at the node pairs and the system is ``(I - P) u = 1``. For an
analytic ``u`` the error falls geometrically with the number of nodes; the
convergence is checked in the tests, not assumed [EQ-MEAS-QC-051].

A conditional expected detection delay is the mean number of readings after a
sustained mean shift ``delta`` of the readings that begins after ``tau``
in-control readings, given that no signal came earlier [EQ-MEAS-QC-052]. With
``tau = 0`` it is the zero-state average run length of the shifted process
(and the in-control average run length at ``delta = 0``). The chart of
one-step prediction errors ``e_t = z_t - phi z_{t-1}``, standardized by
``sqrt(1 - phi^2)``, is a chart of independent readings for a known ``phi``;
a persistent shift ``delta`` of the readings is seen by it first as
``delta / sqrt(1 - phi^2)`` and afterwards only as
``delta (1 - phi) / sqrt(1 - phi^2)`` [EQ-MEAS-QC-053]. The charts are the
upper one-sided CUSUM and the two-sided EWMA; the two-sided CUSUM under
AR(1) readings is in :mod:`uncertis.measurement.quality_control.monitor_two_sided_ar1`.

Experimental (unreleased; ADR-0233).

References:
    [REF-BROOK-EVANS-1972], [REF-PAGE-1954], [REF-ROBERTS-1959]. Equations
    [EQ-MEAS-QC-050], [EQ-MEAS-QC-051], [EQ-MEAS-QC-052], [EQ-MEAS-QC-053].

"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _check_count
from uncertis.numerics.linalg.dense import lu_solve_probability_scale

__all__ = [
    "cusum_arl_ar1",
    "cusum_delay_ar1",
    "cusum_residual_delay",
    "ewma_arl_ar1",
    "ewma_delay_ar1",
    "ewma_residual_delay",
]

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_RESIDUAL_SPAN = 8.0
_RESIDUAL_QUAD = 64


@_equation("EQ-MEAS-QC-051")
def _legendre(order: int, x: float) -> tuple[float, float]:
    """Return ``P_n(x)`` and ``P_n'(x)``.

    Args:
        order: Degree ``n >= 1``.
        x: Argument in ``(-1, 1)``.

    Returns:
        The polynomial and its derivative.

    References:
        [EQ-MEAS-QC-051]. Recurrence ``(k + 1) P_{k+1} = (2 k + 1) x P_k - k
        P_{k-1}`` and ``(x^2 - 1) P_n' = n (x P_n - P_{n-1})``.

    """
    p_prev, p = 1.0, x
    for m in range(1, order):
        p_prev, p = p, ((2 * m + 1) * x * p - m * p_prev) / (m + 1)
    return p, order * (x * p - p_prev) / (x * x - 1.0)


@_equation("EQ-MEAS-QC-051")
def _gauss_legendre(order: int) -> tuple[list[float], list[float]]:
    """Return the Gauss-Legendre rule on ``[-1, 1]``.

    Args:
        order: Number of nodes, at least 1.

    Returns:
        Nodes in ascending order and the weights.

    References:
        [EQ-MEAS-QC-051]. Newton iteration on ``P_n``; the weights are
        ``2 / ((1 - x^2) P_n'(x)^2)``.

    """
    nodes = [0.0] * order
    weights = [0.0] * order
    for k in range(order):
        x = math.cos(math.pi * (k + 0.75) / (order + 0.5))
        for _ in range(100):
            p, dp = _legendre(order, x)
            step = p / dp
            x -= step
            if abs(step) < 1e-15:
                break
        _, dp = _legendre(order, x)
        nodes[order - 1 - k] = x
        weights[order - 1 - k] = 2.0 / ((1.0 - x * x) * dp * dp)
    return nodes, weights


@dataclass(frozen=True)
class _Interp:
    """Chebyshev nodes of the first kind on an interval with barycentric weights.

    Attributes:
        low: Left end of the interval.
        high: Right end of the interval.
        nodes: The nodes mapped to the interval.
        bary: Barycentric weights ``(-1)^k sin((2 k + 1) pi / (2 n))``.

    References:
        [EQ-MEAS-QC-051]. No mathematical equation is evaluated.

    """

    low: float
    high: float
    nodes: tuple[float, ...]
    bary: tuple[float, ...]

    @_equation("EQ-MEAS-QC-051")
    def basis(self, x: float) -> list[float]:
        """Return the Lagrange basis values at one point.

        Args:
            x: Point in the interval (a point slightly outside is
                extrapolated by the same polynomial).

        Returns:
            ``L_k(x)`` for every node, summing to one.

        References:
            [EQ-MEAS-QC-051]. Evaluates the barycentric form
            ``L_k(x) = (b_k / (x - x_k)) / sum_m (b_m / (x - x_m))``.

        """
        terms = []
        for index, (node, weight) in enumerate(zip(self.nodes, self.bary, strict=True)):
            gap = x - node
            if abs(gap) < 1e-14 * (self.high - self.low):
                return [1.0 if k == index else 0.0 for k in range(len(self.nodes))]
            terms.append(weight / gap)
        total = math.fsum(terms)
        return [t / total for t in terms]


@_equation("EQ-MEAS-QC-051")
def _chebyshev(count: int, low: float, high: float) -> _Interp:
    """Build Chebyshev nodes on ``[low, high]``.

    Args:
        count: Number of nodes, at least 1.
        low: Left end.
        high: Right end.

    Returns:
        The node set with barycentric weights.

    References:
        [EQ-MEAS-QC-051]. Nodes ``cos((2 k + 1) pi / (2 n))`` mapped affinely.

    """
    mid, half = 0.5 * (low + high), 0.5 * (high - low)
    angles = [(2 * k + 1) * math.pi / (2 * count) for k in range(count)]
    nodes = tuple(mid + half * math.cos(a) for a in angles)
    bary = tuple((-1.0) ** k * math.sin(a) for k, a in enumerate(angles))
    return _Interp(low, high, nodes, bary)


@dataclass(frozen=True)
class _Problem:
    """Chart, node sets and quadrature of one delay problem.

    Attributes:
        kind: ``"ewma"`` or ``"cusum"``.
        smoothing: EWMA weight ``lambda`` (unused for the CUSUM).
        allowance: CUSUM reference value ``k`` (unused for the EWMA).
        limit: EWMA half-width ``H`` or CUSUM threshold ``h``.
        y: Interpolation nodes of the statistic.
        z: Interpolation nodes of the last noise value (one node at zero for
            the residual chart, which has no memory).
        span: Half-width of the integration range of the next noise value.
        quad: Gauss-Legendre points per integration piece.

    References:
        [EQ-MEAS-QC-051]. No mathematical equation is evaluated.

    """

    kind: str
    smoothing: float
    allowance: float
    limit: float
    y: _Interp
    z: _Interp
    span: float
    quad: int

    @property
    @_equation("EQ-MEAS-QC-051")
    def size(self) -> int:
        """Return the number of unknowns ``n_y n_z``.

        References:
            [EQ-MEAS-QC-051]. No mathematical equation is evaluated.

        """
        return len(self.y.nodes) * len(self.z.nodes)

    @property
    @_equation("EQ-MEAS-QC-011")
    def start(self) -> float:
        """Return the statistic at which the chart starts.

        References:
            [EQ-MEAS-QC-011]. No mathematical equation is evaluated; both
            charts start at zero.

        """
        return 0.0


@_equation("EQ-MEAS-QC-011")
def _ewma_problem(
    smoothing: float, width: float, n_y: int, n_z: int, span: float, quad: int
) -> _Problem:
    """Build an EWMA problem on the in-control band.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        n_y: Number of statistic nodes.
        n_z: Number of noise nodes.
        span: Half-width of the noise range.
        quad: Quadrature points per piece.

    Returns:
        The problem with band ``(-H, H)``, ``H = L sqrt(lambda / (2 - lambda))``.

    References:
        [EQ-MEAS-QC-011].

    """
    half = width * math.sqrt(smoothing / (2.0 - smoothing))
    return _Problem(
        "ewma",
        smoothing,
        0.0,
        half,
        _chebyshev(n_y, -half, half),
        _chebyshev(n_z, -span, span),
        span,
        quad,
    )


@_equation("EQ-MEAS-QC-011")
def _cusum_problem(
    allowance: float, threshold: float, n_y: int, n_z: int, span: float, quad: int
) -> _Problem:
    """Build an upper one-sided CUSUM problem on ``[0, h]``.

    Args:
        allowance: Reference value ``k``.
        threshold: Threshold ``h``.
        n_y: Number of statistic nodes.
        n_z: Number of noise nodes.
        span: Half-width of the noise range.
        quad: Quadrature points per piece.

    Returns:
        The problem.

    References:
        [EQ-MEAS-QC-011].

    """
    return _Problem(
        "cusum",
        0.0,
        allowance,
        threshold,
        _chebyshev(n_y, 0.0, threshold),
        _chebyshev(n_z, -span, span),
        span,
        quad,
    )


@_equation("EQ-MEAS-QC-051")
def _pieces(prob: _Problem, y: float, shift: float) -> list[tuple[float, float, bool]]:
    """Return the integration pieces of the next noise value.

    Args:
        prob: The problem.
        y: Current statistic.
        shift: Mean shift added to the reading.

    Returns:
        Triples ``(lo, hi, reflected)``: the noise values ``z'`` in
        ``[lo, hi]`` keep the chart running; ``reflected`` marks the CUSUM
        piece that is reset to zero.

    References:
        [EQ-MEAS-QC-051]. EWMA: ``|(1 - lambda) y + lambda (z' + delta)| < H``;
        CUSUM: ``y + z' + delta - k`` below zero (reset) or in ``(0, h)``.

    """
    c = prob.span
    if prob.kind == "ewma":
        lam, big_h = prob.smoothing, prob.limit
        lo = (-big_h - (1.0 - lam) * y) / lam - shift
        hi = (big_h - (1.0 - lam) * y) / lam - shift
        return [(max(lo, -c), min(hi, c), False)]
    edge = prob.allowance - y - shift
    top = prob.limit + edge
    return [(-c, min(edge, c), True), (max(edge, -c), min(top, c), False)]


@_equation("EQ-MEAS-QC-011")
def _updated(prob: _Problem, y: float, z_next: float, shift: float) -> float:
    """Return the statistic after one reading that does not signal.

    Args:
        prob: The problem.
        y: Current statistic.
        z_next: Next noise value.
        shift: Mean shift of the reading.

    Returns:
        ``(1 - lambda) y + lambda r`` or ``max(0, y + r - k)`` with
        ``r = z_next + shift``.

    References:
        [EQ-MEAS-QC-011]. Evaluates the monitor update.

    """
    r = z_next + shift
    if prob.kind == "ewma":
        return (1.0 - prob.smoothing) * y + prob.smoothing * r
    return max(0.0, y + r - prob.allowance)


@_equation("EQ-MEAS-QC-051")
def _tensors(
    prob: _Problem,
    rule: tuple[list[float], list[float]],
    y: float,
    shift: float,
) -> list[tuple[float, float, list[float]]]:
    """Return quadrature points with their interpolation vectors.

    Args:
        prob: The problem.
        rule: Gauss-Legendre nodes and weights on ``[-1, 1]``.
        y: Current statistic.
        shift: Mean shift of the reading.

    Returns:
        Triples ``(z', w, e)``: noise value, quadrature weight and the
        vector ``e_{j n_z + b} = L_j(y') M_b(z')`` that interpolates a table
        of node values at ``(y', z')``.

    References:
        [EQ-MEAS-QC-051]. Evaluates the product Lagrange basis.

    """
    nodes, weights = rule
    out: list[tuple[float, float, list[float]]] = []
    for lo, hi, reflected in _pieces(prob, y, shift):
        if hi <= lo:
            continue
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        for t, w in zip(nodes, weights, strict=True):
            z_next = mid + half * t
            y_next = 0.0 if reflected else _updated(prob, y, z_next, shift)
            y_next = min(max(y_next, prob.y.low), prob.y.high)
            by = prob.y.basis(y_next)
            bz = prob.z.basis(z_next) if len(prob.z.nodes) > 1 else [1.0]
            vec = [a * b for a in by for b in bz]
            out.append((z_next, half * w, vec))
    return out


@_equation("EQ-MEAS-QC-050")
def _density(z_next: float, mean: float, sd: float) -> float:
    """Return the normal density of the next noise value.

    Args:
        z_next: Argument.
        mean: Conditional mean.
        sd: Conditional standard deviation.

    Returns:
        ``N(mean, sd^2)`` density at ``z_next``.

    References:
        [EQ-MEAS-QC-050]. Evaluates ``exp(-((x - m) / s)^2 / 2) / (s sqrt(2 pi))``.

    """
    d = (z_next - mean) / sd
    return math.exp(-0.5 * d * d) / (sd * _SQRT_2PI)


@_equation("EQ-MEAS-QC-051")
def _combine(
    tens: list[tuple[float, float, list[float]]], mean: float, sd: float, size: int
) -> list[float]:
    """Return the row ``sum_q w_q g(z_q) e_q``.

    Args:
        tens: Quadrature points with interpolation vectors.
        mean: Conditional mean of the next noise value.
        sd: Conditional standard deviation.
        size: Length of the vectors.

    Returns:
        The weighted sum of the interpolation vectors.

    References:
        [EQ-MEAS-QC-051]. Evaluates the quadrature of the integral equation.

    """
    row = [0.0] * size
    for z_next, w, vec in tens:
        coef = w * _density(z_next, mean, sd)
        if coef > 1e-300:
            row = [r + coef * v for r, v in zip(row, vec, strict=True)]
    return row


@_equation("EQ-MEAS-QC-051")
def _matrix(prob: _Problem, phi: float, shift: float) -> list[list[float]]:
    """Return the Nystroem matrix ``P`` of the (statistic, noise) chain.

    Args:
        prob: The problem.
        phi: AR(1) coefficient (zero for the residual chart).
        shift: Mean shift of the readings.

    Returns:
        ``P`` with row ``i n_z + a`` the interpolation row of the node pair.

    References:
        [EQ-MEAS-QC-051].

    """
    rule = _gauss_legendre(prob.quad)
    sd = math.sqrt(1.0 - phi * phi)
    rows: list[list[float]] = []
    for y in prob.y.nodes:
        tens = _tensors(prob, rule, y, shift)
        for z in prob.z.nodes:
            mean = phi * z if len(prob.z.nodes) > 1 else 0.0
            rows.append(_combine(tens, mean, sd, prob.size))
    return rows


@_equation("EQ-MEAS-QC-051")
def _initial(prob: _Problem, shift: float) -> list[float]:
    """Return the functional that maps node values to the first-step mean.

    Args:
        prob: The problem.
        shift: Mean shift of the first reading.

    Returns:
        The row ``sum_q w_q g(z_q) e_q`` from the start statistic with the
        stationary ``N(0, 1)`` first noise value.

    References:
        [EQ-MEAS-QC-051]. The first noise value is ``N(0, 1)``.

    """
    tens = _tensors(prob, _gauss_legendre(prob.quad), prob.start, shift)
    return _combine(tens, 0.0, 1.0, prob.size)


# Smallest run length the solution may show at a node: the exact function is at
# least one, and a converged grid reproduces that to about 1e-12 (measured).
_RUN_LENGTH_FLOOR = 1.0 - 1e-6


@_equation("EQ-MEAS-QC-012")
@_equation("EQ-MEAS-QC-051")
def _remaining(matrix: list[list[float]]) -> list[float]:
    """Solve ``(I - P) u = 1``.

    The exact mean number of further readings is at least one at every state.
    A grid too coarse to resolve the statistic gives a Nystroem matrix ``P``
    whose interpolation weights are no longer a usable approximation of a
    sub-stochastic kernel; the system may then be solvable and still return a
    negative or fractional run length. A solution with a node value below one
    is therefore refused rather than passed on. The check is necessary, not
    sufficient: a grid can pass it and still be unconverged, which only a
    refinement sweep shows.

    Args:
        matrix: The matrix ``P``.

    Returns:
        ``u`` at the node pairs.

    Raises:
        ValueError: If a node value of ``u`` is below ``1 - 1e-6``, which means
            the discretisation is too coarse; increase ``n_states``, ``n_z``
            or ``quad``.

    References:
        [EQ-MEAS-QC-051]. Same linear system as [EQ-MEAS-QC-012].

    """
    size = len(matrix)
    system = tuple(
        tuple((1.0 if i == j else 0.0) - matrix[i][j] for j in range(size))
        for i in range(size)
    )
    solution = list(lu_solve_probability_scale(system, (1.0,) * size))
    if min(solution) < _RUN_LENGTH_FLOOR:
        raise ValueError(
            "the grid is too coarse: the discretised chain gives a run length "
            f"{min(solution):.6g} below one; increase n_states, n_z or quad"
        )
    return solution


@_equation("EQ-MEAS-QC-052")
def _apply(matrix: list[list[float]], vec: list[float]) -> list[float]:
    """Return ``P v``.

    Args:
        matrix: The matrix ``P``.
        vec: A vector of node values.

    Returns:
        The product.

    References:
        [EQ-MEAS-QC-052]. Evaluates one backward step of the chain.

    """
    return [math.fsum(a * b for a, b in zip(row, vec, strict=True)) for row in matrix]


@_equation("EQ-MEAS-QC-052")
def _delay(
    prob: _Problem,
    phi_cond: float,
    change_time: int,
    first_shift: float,
    later_shift: float,
) -> float:
    """Return the conditional expected delay after the change.

    Args:
        prob: The problem.
        phi_cond: Coefficient in the conditional mean of the next noise.
        change_time: Number of in-control readings before the shift.
        first_shift: Shift seen by the first changed reading.
        later_shift: Shift seen by every later reading.

    Returns:
        ``E[T - tau | T > tau]`` for ``tau >= 1``; the average run length for
        ``tau = 0``.

    Raises:
        ValueError: If the in-control chart cannot stay in control up to
            ``change_time``.

    References:
        [EQ-MEAS-QC-052]. Evaluates ``pi P0^(tau - 1) g / (pi P0^(tau - 1)
        1)`` with ``g = 1 + M u`` the mean delay after the first changed
        reading.

    """
    rest = _matrix(prob, phi_cond, later_shift)
    u = _remaining(rest)
    if change_time == 0:
        return 1.0 + math.fsum(
            a * b for a, b in zip(_initial(prob, first_shift), u, strict=True)
        )
    if first_shift == later_shift:
        g = list(u)
    else:
        first = _matrix(prob, phi_cond, first_shift)
        g = [1.0 + v for v in _apply(first, u)]
    pre = _matrix(prob, phi_cond, 0.0)
    ones = [1.0] * prob.size
    for _ in range(change_time - 1):
        g = _apply(pre, g)
        ones = _apply(pre, ones)
    init = _initial(prob, 0.0)
    num = math.fsum(a * b for a, b in zip(init, g, strict=True))
    den = math.fsum(a * b for a, b in zip(init, ones, strict=True))
    if den <= 0.0:
        raise ValueError("no probability of staying in control up to change_time")
    return num / den


@_equation("EQ-MEAS-QC-018")
def _check_phi(phi: float) -> float:
    """Validate the AR(1) coefficient.

    Args:
        phi: Coefficient.

    Returns:
        The finite coefficient in ``(-1, 1)``.

    Raises:
        ValueError: If it is outside ``(-1, 1)``.

    References:
        [EQ-MEAS-QC-018]. No mathematical equation is evaluated.

    """
    phi = require_finite_real(phi, name="phi")
    if not -1.0 < phi < 1.0:
        raise ValueError("phi must lie strictly between -1 and 1")
    return phi


@_equation("EQ-MEAS-QC-051")
def _check_span(z_span: float) -> float:
    """Validate the half-width of the noise range.

    Args:
        z_span: Half-width.

    Returns:
        The finite positive value.

    Raises:
        ValueError: If it is not positive.

    References:
        [EQ-MEAS-QC-051]. No mathematical equation is evaluated.

    """
    span = require_finite_real(z_span, name="z_span")
    if span <= 0.0:
        raise ValueError("z_span must be positive")
    return span


@_equation("EQ-MEAS-QC-052")
def _check_time(change_time: int) -> None:
    """Validate the number of in-control readings before the change.

    Args:
        change_time: Count.

    Raises:
        ValueError: If it is not a non-negative integer.

    References:
        [EQ-MEAS-QC-052]. No mathematical equation is evaluated.

    """
    if (
        isinstance(change_time, bool)
        or not isinstance(change_time, int)
        or change_time < 0
    ):
        raise ValueError("change_time must be a non-negative integer")


@_equation("EQ-MEAS-QC-011")
def _check_ewma(smoothing: float, width: float) -> tuple[float, float]:
    """Validate the EWMA design.

    Args:
        smoothing: ``lambda``.
        width: ``L``.

    Returns:
        The finite pair.

    Raises:
        ValueError: If ``lambda`` is outside ``(0, 1]`` or ``L <= 0``.

    References:
        [EQ-MEAS-QC-011]. No mathematical equation is evaluated.

    """
    lam = require_finite_real(smoothing, name="smoothing")
    big_l = require_finite_real(width, name="width")
    if not 0.0 < lam <= 1.0 or big_l <= 0.0:
        raise ValueError("need 0 < smoothing <= 1 and width > 0")
    return lam, big_l


@_equation("EQ-MEAS-QC-011")
def _check_cusum(k: float, h: float) -> tuple[float, float]:
    """Validate the CUSUM design.

    Args:
        k: Reference value.
        h: Threshold.

    Returns:
        The finite pair.

    Raises:
        ValueError: If ``k < 0`` or ``h <= 0``.

    References:
        [EQ-MEAS-QC-011]. No mathematical equation is evaluated.

    """
    k = require_finite_real(k, name="k")
    h = require_finite_real(h, name="h")
    if k < 0.0 or h <= 0.0:
        raise ValueError("need k >= 0 and h > 0")
    return k, h


@_equation("EQ-MEAS-QC-050")
@_equation("EQ-MEAS-QC-052")
@_scientific_method(
    "uncertis.ewma_delay_ar1", operation="measurement.quality_control.detection_delay"
)
def ewma_delay_ar1(
    smoothing: float,
    width: float,
    *,
    phi: float,
    shift: float = 0.0,
    change_time: int = 0,
    n_states: int = 14,
    n_z: int = 12,
    z_span: float = 6.0,
    quad: int = 48,
) -> float:
    """Conditional expected detection delay of the EWMA under AR(1) readings.

    The readings are ``z_t + shift`` for ``t > change_time`` and ``z_t``
    before, with ``z_t`` a stationary unit-variance AR(1) process. The result
    is the mean number of readings after ``change_time`` up to and including
    the signal, given that no signal came earlier; for ``change_time = 0`` it
    is the average run length from the zero state.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0`` (limits ``L sqrt(lambda / (2 - lambda))``).
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Sustained mean shift of the readings in baseline standard
            deviations (either sign; the chart is symmetric).
        change_time: Number of in-control readings before the shift.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value, at least 2.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        The delay in readings.

    Raises:
        ValueError: If a parameter is out of range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-050], [EQ-MEAS-QC-052].

    """
    lam, big_l = _check_ewma(smoothing, width)
    phi = _check_phi(phi)
    delta = require_finite_real(shift, name="shift")
    _check_time(change_time)
    prob = _ewma_problem(
        lam,
        big_l,
        _check_count(n_states, "n_states", 1),
        _check_count(n_z, "n_z", 2),
        _check_span(z_span),
        _check_count(quad, "quad", 2),
    )
    return _delay(prob, phi, change_time, delta, delta)


@_equation("EQ-MEAS-QC-050")
@_scientific_method(
    "uncertis.ewma_arl_ar1", operation="measurement.quality_control.average_run_length"
)
def ewma_arl_ar1(
    smoothing: float,
    width: float,
    *,
    phi: float,
    shift: float = 0.0,
    n_states: int = 14,
    n_z: int = 12,
    z_span: float = 6.0,
    quad: int = 48,
) -> float:
    """Average run length of the EWMA under AR(1) readings.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Mean shift of the readings from the first reading on.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value, at least 2.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        The average run length from the zero state with a stationary start.

    Raises:
        ValueError: If a parameter is out of range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-050].

    """
    return ewma_delay_ar1(
        smoothing,
        width,
        phi=phi,
        shift=shift,
        change_time=0,
        n_states=n_states,
        n_z=n_z,
        z_span=z_span,
        quad=quad,
    )


@_equation("EQ-MEAS-QC-050")
@_equation("EQ-MEAS-QC-052")
@_scientific_method(
    "uncertis.cusum_delay_ar1",
    operation="measurement.quality_control.cusum_detection_performance",
)
def cusum_delay_ar1(
    k: float,
    h: float,
    *,
    phi: float,
    shift: float = 0.0,
    change_time: int = 0,
    n_states: int = 14,
    n_z: int = 12,
    z_span: float = 6.0,
    quad: int = 48,
) -> float:
    """Conditional expected detection delay of the upper CUSUM under AR(1).

    Args:
        k: Reference value, ``>= 0``.
        h: Threshold, ``> 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Sustained mean shift of the readings; a positive value moves
            towards the signal.
        change_time: Number of in-control readings before the shift.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value, at least 2.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        The delay in readings (the average run length for
        ``change_time = 0``).

    Raises:
        ValueError: If a parameter is out of range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-050], [EQ-MEAS-QC-052].

    """
    allowance, threshold = _check_cusum(k, h)
    phi = _check_phi(phi)
    delta = require_finite_real(shift, name="shift")
    _check_time(change_time)
    prob = _cusum_problem(
        allowance,
        threshold,
        _check_count(n_states, "n_states", 1),
        _check_count(n_z, "n_z", 2),
        _check_span(z_span),
        _check_count(quad, "quad", 2),
    )
    return _delay(prob, phi, change_time, delta, delta)


@_equation("EQ-MEAS-QC-050")
@_scientific_method(
    "uncertis.cusum_arl_ar1",
    operation="measurement.quality_control.cusum_detection_performance",
)
def cusum_arl_ar1(
    k: float,
    h: float,
    *,
    phi: float,
    shift: float = 0.0,
    n_states: int = 14,
    n_z: int = 12,
    z_span: float = 6.0,
    quad: int = 48,
) -> float:
    """Average run length of the upper CUSUM under AR(1) readings.

    Args:
        k: Reference value, ``>= 0``.
        h: Threshold, ``> 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Mean shift of the readings from the first reading on.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value, at least 2.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        The average run length from the zero state with a stationary start.

    Raises:
        ValueError: If a parameter is out of range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-050].

    """
    return cusum_delay_ar1(
        k,
        h,
        phi=phi,
        shift=shift,
        change_time=0,
        n_states=n_states,
        n_z=n_z,
        z_span=z_span,
        quad=quad,
    )


@_equation("EQ-MEAS-QC-053")
def _residual_shifts(phi: float, shift: float, change_time: int) -> tuple[float, float]:
    """Return the shifts the residual chart sees after the change.

    Args:
        phi: AR(1) coefficient.
        shift: Sustained shift of the readings.
        change_time: Number of in-control readings before the shift.

    Returns:
        The standardized shift of the first changed residual and that of every
        later one.

    References:
        [EQ-MEAS-QC-053]. Evaluates ``delta / s`` (``delta`` when
        ``change_time = 0``, the first residual being the reading itself) and
        ``delta (1 - phi) / s`` with ``s = sqrt(1 - phi^2)``.

    """
    s = math.sqrt(1.0 - phi * phi)
    first = shift if change_time == 0 else shift / s
    return first, shift * (1.0 - phi) / s


@_equation("EQ-MEAS-QC-053")
def _residual_problem(prob: _Problem) -> _Problem:
    """Return the memoryless version of a problem for independent residuals.

    Args:
        prob: A problem built with the residual noise nodes.

    Returns:
        The same chart with one noise node.

    References:
        [EQ-MEAS-QC-053]. No mathematical equation is evaluated.

    """
    return _Problem(
        prob.kind,
        prob.smoothing,
        prob.allowance,
        prob.limit,
        prob.y,
        _chebyshev(1, -prob.span, prob.span),
        prob.span,
        prob.quad,
    )


@_equation("EQ-MEAS-QC-053")
@_scientific_method(
    "uncertis.ewma_residual_delay",
    operation="measurement.quality_control.detection_delay",
)
def ewma_residual_delay(
    smoothing: float,
    width: float,
    *,
    phi: float,
    shift: float = 0.0,
    change_time: int = 0,
    n_states: int = 24,
) -> float:
    """Return the detection delay of an EWMA chart of prediction errors.

    The chart monitors ``e_t = (z_t - phi z_{t-1}) / sqrt(1 - phi^2)`` (the
    first residual is the first reading), which are independent standard
    normal in control for the known ``phi``. A sustained reading shift
    ``shift`` appears as a shift of ``shift / sqrt(1 - phi^2)`` in the first
    changed residual (the reading itself when ``change_time = 0``) and of
    ``shift (1 - phi) / sqrt(1 - phi^2)`` afterwards.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``, known.
        shift: Sustained mean shift of the readings.
        change_time: Number of in-control readings before the shift.
        n_states: Number of Chebyshev nodes of the statistic.

    Returns:
        The delay in readings; the in-control value is the independent
        average run length of :func:`uncertis.measurement.ewma_arl`.

    Raises:
        ValueError: If a parameter is out of range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-053].

    """
    lam, big_l = _check_ewma(smoothing, width)
    phi = _check_phi(phi)
    delta = require_finite_real(shift, name="shift")
    _check_time(change_time)
    first, later = _residual_shifts(phi, delta, change_time)
    prob = _residual_problem(
        _ewma_problem(
            lam,
            big_l,
            _check_count(n_states, "n_states", 1),
            2,
            _RESIDUAL_SPAN,
            _RESIDUAL_QUAD,
        )
    )
    return _delay(prob, 0.0, change_time, first, later)


@_equation("EQ-MEAS-QC-053")
@_scientific_method(
    "uncertis.cusum_residual_delay",
    operation="measurement.quality_control.detection_delay",
)
def cusum_residual_delay(
    k: float,
    h: float,
    *,
    phi: float,
    shift: float = 0.0,
    change_time: int = 0,
    n_states: int = 24,
) -> float:
    """Return the detection delay of an upper CUSUM chart of prediction errors.

    See :func:`ewma_residual_delay` for the residual and its shift.

    Args:
        k: Reference value, ``>= 0``.
        h: Threshold, ``> 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``, known.
        shift: Sustained mean shift of the readings.
        change_time: Number of in-control readings before the shift.
        n_states: Number of Chebyshev nodes of the statistic.

    Returns:
        The delay in readings; the in-control value is the independent
        average run length of :func:`uncertis.measurement.cusum_arl`.

    Raises:
        ValueError: If a parameter is out of range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-053].

    """
    allowance, threshold = _check_cusum(k, h)
    phi = _check_phi(phi)
    delta = require_finite_real(shift, name="shift")
    _check_time(change_time)
    first, later = _residual_shifts(phi, delta, change_time)
    prob = _residual_problem(
        _cusum_problem(
            allowance,
            threshold,
            _check_count(n_states, "n_states", 1),
            2,
            _RESIDUAL_SPAN,
            _RESIDUAL_QUAD,
        )
    )
    return _delay(prob, 0.0, change_time, first, later)
