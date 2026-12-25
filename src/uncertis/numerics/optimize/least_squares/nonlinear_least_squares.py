"""Levenberg-Marquardt nonlinear least squares and its Gauss-Newton covariance."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    dot,
    norm,
)
from uncertis.numerics.optimize._common import VectorFunction
from uncertis.numerics.optimize.finite_differences import central_jacobian
from uncertis.numerics.optimize.results import LeastSquaresResult

_EPS = 2.220446049250313e-16
_TINY = 2.2250738585072014e-308
_SMALLEST_NORMAL = _TINY
# Trust-region constants of More (1978): initial radius factor, the radius
# test ``|phi| <= 0.1 Delta`` and the acceptance ratio.
_RADIUS_FACTOR = 100.0
_RADIUS_SLACK = 0.1
_ACCEPT_RATIO = 1e-4
_MAX_PARAMETER_ITERATIONS = 10
# Smallest damping when J is rank deficient (dimensionless: R and D scale alike).
_RANK_DEFICIENT_DAMPING = math.sqrt(_EPS)
# Default relative factor of the central differences, eps^(1/3).
_CENTRAL_STEP = _EPS ** (1.0 / 3.0)


@_equation("EQ-OPT-LM-001")
@_source(
    "REF-MORE-1978",
    where="Section 2, Algorithm (2.5)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (www.osti.gov).",
)
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 10.3, Lemma 10.2 and Eqs. (10.31)-(10.35)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the trust-region and damped least-squares characterizations of "
        "Levenberg-Marquardt."
    ),
)
@_scientific_method(
    "uncertis.least_squares", operation="numerics.optimization.nonlinear_least_squares"
)
def least_squares(
    residual: VectorFunction,
    x0: Sequence[float],
    *,
    jacobian: Callable[[Vector], Sequence[Sequence[float]]] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 1000,
    typical_scale: float | Sequence[float] | None = None,
) -> LeastSquaresResult:
    """Minimize ``0.5 ||r(x)||^2`` by More's trust-region Levenberg-Marquardt.

    Each iteration factors ``J = QR`` once, then finds the damping ``lambda``
    for which the scaled step ``||D p||`` matches the trust radius ``Delta``
    by a safeguarded Newton iteration on ``||D p(lambda)|| - Delta``, each trial
    solving ``[R; sqrt(lambda) D] p = [Q'(-r); 0]`` in the least-squares sense.
    ``D`` is the running maximum of the Jacobian column norms, so the method
    does not depend on the units of the parameters.

    The solve stops when the actual and predicted relative reductions of
    ``||r||^2`` are at most ``tolerance`` (or at rounding level), when the
    radius falls to ``tolerance ||D x||`` (or to rounding level of ``x``), or
    when ``r`` is exactly orthogonal to every Jacobian column. A reduction
    test does not stop the solve when the radius cut a step that the model
    predicted well; the radius grows instead.

    A stop is reported as convergence only if the largest cosine between
    ``r`` and a Jacobian column at the final point is at most
    ``10 sqrt(tolerance)``, or at most ``10 nu / ||r||``, where ``nu`` is the
    rounding noise of ``r`` measured by moving ``x`` four units in the last
    place (two extra residual evaluations). At a minimum the cosine is
    bounded by the square root of the predicted Gauss-Newton reduction, so a
    larger value means the iterates stalled rather than reached a minimum.
    A parameter whose column has fallen to rounding level of its largest norm
    along the path, and which moves ``r`` by less than rounding when changed
    by its own size, is reported as unidentified (a plateau). At a degenerate
    minimum, where a column vanishes at the solution, the first-order check
    fails, and the message names the parameter whose column has fallen.

    Without ``jacobian``, a claimed convergence is also checked against the
    error of the difference Jacobian: a Richardson-extrapolated Jacobian
    (one more difference Jacobian) gives a second Gauss-Newton step, and if
    the two steps ``p_h`` and ``p_R`` satisfy
    ``||D_R (p_R - p_h)|| > sqrt(tolerance) ||D_R x||``, with ``D_R`` the
    column norms of the Richardson Jacobian, the solve
    is reported as not converged. The message says to pass ``jacobian``, or
    ``typical_scale`` for small parameters.

    Args:
        residual: Vector residual function with fixed output length.
        x0: Finite starting point.
        jacobian: Optional analytic Jacobian; central differences otherwise.
        tolerance: Relative tolerance in ``(0, 1)`` for the reduction and
            step tests; its square root bounds the first-order and
            difference-Jacobian checks.
        max_iterations: Maximum trial steps, accepted or rejected. At the
            limit the result has ``converged=False`` and its message gives
            the first-order measure reached, which tells a run that is
            still descending from one that is far from a minimum.
        typical_scale: Typical magnitude of each parameter for the finite
            differences (default ``1``, see :func:`central_jacobian`). Pass the
            expected size of coefficients far below one, such as the ``1e-7``
            terms of a rational model; it has no effect with ``jacobian``.

    Returns:
        Least-squares result with the Jacobian at the final point.

    Raises:
        ValueError: If ``x0`` is empty, there are fewer residuals than
            parameters, or ``tolerance`` lies outside ``(0, 1)``.

    Equation:
        [EQ-OPT-LM-001].

    References:
        [REF-MORE-1978, Section 2, Algorithm (2.5)],
        [REF-NOCEDAL-WRIGHT-2006, Section 10.3].

    """
    if typical_scale is not None:
        finite_entries((typical_scale,), "typical_scale")
    integer_at_least(max_iterations, "max_iterations")
    x = as_vector(x0, name="x0")
    if not x:
        raise ValueError("x0 must be non-empty")
    tolerance = require_finite_real(tolerance, name="tolerance")
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must lie strictly between zero and one")
    n = len(x)
    evaluations = 0

    def r(point: Vector) -> Vector:
        """Evaluate and count the residual vector.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. No equation is evaluated.

        """
        nonlocal evaluations
        evaluations += 1
        return as_vector(residual(point), name="residual")

    def jac(point: Vector) -> Matrix:
        """Evaluate and count the Jacobian.

        References:
            [EQ-OPT-FD-001], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

        """
        nonlocal evaluations
        if jacobian is not None:
            evaluations += 1
            return tuple(as_vector(row, name="jacobian row") for row in jacobian(point))
        matrix, used = central_jacobian(residual, point, typical_scale=typical_scale)
        evaluations += used
        return matrix

    residuals = r(x)
    if len(residuals) < n:
        raise ValueError("least squares needs at least as many residuals as parameters")
    fnorm = norm(residuals)
    j = jac(x)
    diag: list[float] = []
    delta = 0.0
    parameter = 0.0
    trials = 0

    def rounding_noise() -> float:
        """Measure the rounding noise of ``r`` at ``x``.

        Each coordinate is moved by four units in the last place, up and
        down. What the Jacobian does not explain of the change in ``r`` is
        rounding in the user's residual, and the larger of the two is
        returned. A residual that rounds coarsely (a large common offset, a
        location parameter far from zero) shows a large value.

        References:
            [REF-MORE-1978]. No equation is evaluated.

        """
        largest = 0.0
        for sign in (1.0, -1.0):
            shift = tuple(sign * 4.0 * math.ulp(v) if v else 0.0 for v in x)
            if not any(shift):
                return 0.0
            try:
                moved = r(tuple(a + b for a, b in zip(x, shift, strict=True)))
            except (ValueError, ArithmeticError):
                continue
            explained = [math.fsum(map(mul, row, shift)) for row in j]
            largest = max(
                largest,
                math.hypot(
                    *(
                        new - old - lin
                        for new, old, lin in zip(
                            moved, residuals, explained, strict=True
                        )
                    )
                ),
            )
        return largest

    def jacobian_error() -> float:
        """Estimate how far the difference Jacobian moves the solution.

        The central difference at step ``h`` has a truncation error of order
        ``h^2``; with the same rule at ``h / 2``, ``J_R = (4 J(h/2) - J(h)) / 3``
        removes the leading term. The Gauss-Newton steps ``p_h`` and ``p_R``
        from ``J(h)`` and ``J_R`` then differ by about the error that ``J(h)``
        puts into the solution, and ``||D_R (p_R - p_h)|| / ||D_R x||`` is
        returned, ``D_R`` being the column norms of ``J_R``. Costs one more
        difference Jacobian. Returns zero when either Jacobian is rank
        deficient or the second one cannot be formed.

        References:
            [EQ-OPT-FD-001], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

        """
        nonlocal evaluations
        try:
            half, used = central_jacobian(
                residual,
                x,
                relative_step=0.5 * _CENTRAL_STEP,
                typical_scale=typical_scale,
            )
        except (ValueError, ArithmeticError):
            return 0.0
        evaluations += used
        refined = [
            [(4.0 * b - a) / 3.0 for a, b in zip(row, row_half, strict=True)]
            for row, row_half in zip(j, half, strict=True)
        ]
        target = [-value for value in residuals]
        steps = []
        for matrix in (j, refined):
            upper, projected = _qr_reduce(matrix, target)
            column = [math.hypot(*(row[i] for row in matrix)) for i in range(n)]
            if not all(
                abs(upper[i][i]) > 10.0 * n * _EPS * column[i] for i in range(n)
            ):
                return 0.0
            steps.append(_back_substitute(upper, projected))
        scale = [math.hypot(*(row[i] for row in refined)) for i in range(n)]
        size = _scaled_norm(scale, x) or math.hypot(*scale)
        difference = [b - a for a, b in zip(steps[0], steps[1], strict=True)]
        return _scaled_norm(scale, difference) / size

    def finish(converged: bool, message: str) -> LeastSquaresResult:
        """Package the state, checking a claimed minimum before reporting it.

        References:
            [REF-MORE-1978]. No equation is evaluated.

        """
        if converged and fnorm > 0.0:
            flat = _flat_parameter(j, diag, x, residuals)
            cosine = _largest_cosine(j, residuals, fnorm)
            if flat is not None:
                converged = False
                message = (
                    f"parameter {flat} has no effect on the residual at working "
                    "precision; the point is a plateau or a degenerate minimum "
                    f"at which parameter {flat} is not identified, not an "
                    "identified minimum"
                )
            elif cosine > 10.0 * math.sqrt(tolerance) and (
                cosine > 10.0 * rounding_noise() / fnorm
            ):
                converged = False
                column, ratio = _worst_column(j, residuals, fnorm, diag)
                if ratio <= math.sqrt(tolerance):
                    message = (
                        f"{message}, but r is not orthogonal to the Jacobian "
                        f"columns (largest cosine {cosine:.1e}); the column of "
                        f"parameter {column} has fallen to {ratio:.1e} of its "
                        "largest norm, so the point may be a degenerate minimum "
                        f"at which parameter {column} is not identified, or a "
                        "stall; it is not reported as converged"
                    )
                else:
                    message = (
                        f"{message}, but r is not orthogonal to the Jacobian "
                        f"columns (largest cosine {cosine:.1e}); the iterates "
                        "stalled before a minimum"
                    )
            elif jacobian is None:
                # The checks above used the difference Jacobian that drove the
                # iterates, so its truncation error can move the point it
                # accepts. Estimate that error with a Richardson Jacobian.
                error = jacobian_error()
                if error > math.sqrt(tolerance):
                    converged = False
                    message = (
                        f"{message}, but the finite-difference Jacobian is not "
                        "accurate enough here: a Richardson-extrapolated "
                        "Jacobian moves the Gauss-Newton solution by "
                        f"{error:.1e} of |x| (scaled), more than sqrt(tolerance); "
                        "pass jacobian, or typical_scale for small parameters"
                    )
        return LeastSquaresResult(
            x,
            residuals,
            0.5 * fnorm * fnorm,
            j,
            trials,
            evaluations,
            converged,
            message,
        )

    if fnorm == 0.0:
        return finish(True, "residual is zero")
    while True:
        columns = [math.hypot(*(row[i] for row in j)) for i in range(n)]
        if not diag:
            diag = [value if value > 0.0 else 1.0 for value in columns]
            xnorm = _scaled_norm(diag, x)
            # A zero start states no scale; take one per parameter, as the
            # finite differences do.
            delta = _RADIUS_FACTOR * (xnorm if xnorm > 0.0 else math.hypot(*diag))
        else:
            diag = [max(d, value) for d, value in zip(diag, columns, strict=True)]
            xnorm = _scaled_norm(diag, x)
        if _largest_cosine(j, residuals, fnorm) == 0.0:
            # Exact orthogonality only: a cosine below a tolerance can come
            # from one heavily weighted residual row and is not a minimum.
            return finish(True, "r is orthogonal to the Jacobian columns")
        upper, projected = _qr_reduce(j, [-value for value in residuals])
        full_rank = all(
            abs(upper[i][i]) > 10.0 * n * _EPS * columns[i] for i in range(n)
        )
        while True:
            if trials >= max_iterations:
                cosine = _largest_cosine(j, residuals, fnorm)
                return finish(
                    False,
                    f"iteration limit reached after {trials} trial steps; the "
                    "largest cosine between r and a Jacobian column is "
                    f"{cosine:.1e}, and a minimum needs at most "
                    f"{10.0 * math.sqrt(tolerance):.1e}",
                )
            first = trials == 0
            trials += 1
            step, parameter = _trust_region_step(
                upper, projected, diag, delta, parameter, full_rank
            )
            pnorm = _scaled_norm(diag, step)
            if first:
                delta = min(delta, pnorm)
            candidate = tuple(a + b for a, b in zip(x, step, strict=True))
            try:
                candidate_residuals = r(candidate)
                candidate_norm = norm(candidate_residuals)
            except (ValueError, ArithmeticError):
                # A trial point outside the residual's domain (non-finite
                # output, overflow, division by zero) is a rejected step.
                candidate_residuals, candidate_norm = residuals, math.inf
            actual = (
                1.0 - (candidate_norm / fnorm) ** 2
                if _RADIUS_SLACK * candidate_norm < fnorm
                else -1.0
            )
            linear = _triangular_norm(upper, step) / fnorm
            damping = math.sqrt(parameter) * pnorm / fnorm
            predicted = linear * linear + 2.0 * damping * damping
            directional = -(linear * linear + damping * damping)
            ratio = actual / predicted if predicted != 0.0 else 0.0
            if ratio <= 0.25:
                shrink = (
                    0.5
                    if actual >= 0.0
                    else 0.5 * directional / (directional + 0.5 * actual)
                )
                if _RADIUS_SLACK * candidate_norm >= fnorm or shrink < 0.1:
                    shrink = 0.1
                delta = shrink * min(delta, pnorm / 0.1)
                parameter /= shrink
            elif parameter == 0.0 or ratio >= 0.75:
                delta = pnorm / 0.5
                parameter *= 0.5
            accepted = ratio >= _ACCEPT_RATIO
            if accepted:
                x, residuals, fnorm = candidate, candidate_residuals, candidate_norm
                xnorm = _scaled_norm(diag, x)
                j = jac(x)
                if fnorm == 0.0:
                    return finish(True, "residual is zero")
            # A reduction that is small only because the radius cut a step the
            # model predicted well is not convergence: the radius grows next.
            cut = parameter > 0.0 and ratio >= 0.75
            small_change = abs(actual) <= tolerance and predicted <= tolerance
            if small_change and 0.5 * ratio <= 1.0 and not cut:
                return finish(True, "relative reduction tolerance met")
            if delta <= tolerance * xnorm:
                return finish(True, "step tolerance met")
            rounding = abs(actual) <= _EPS and predicted <= _EPS
            if rounding and 0.5 * ratio <= 1.0 and not cut:
                return finish(True, "no reduction above rounding level is possible")
            if delta <= _EPS * xnorm:
                return finish(True, "trust radius at rounding level of x")
            if accepted:
                break


@_source("REF-MORE-1978", where=None, relation="background")
def _scaled_norm(diag: Sequence[float], vector: Sequence[float]) -> float:
    """Return ``||D v||``.

    References:
        [REF-MORE-1978]. No equation is evaluated.

    """
    return math.hypot(*(d * v for d, v in zip(diag, vector, strict=True)))


@_source("REF-MORE-1978", where=None, relation="background")
def _triangular_norm(
    upper: Sequence[Sequence[float]], vector: Sequence[float]
) -> float:
    """Return ``||R v||`` for upper-triangular ``R``, which equals ``||J v||``.

    References:
        [REF-MORE-1978]. No equation is evaluated.

    """
    size = len(vector)
    return math.hypot(
        *(
            math.fsum(upper[i][k] * vector[k] for k in range(i, size))
            for i in range(size)
        )
    )


@_source("REF-MORE-1978", where=None, relation="background")
def _largest_cosine(j: Matrix, residuals: Vector, fnorm: float) -> float:
    """Return ``max_i |J_i' r| / (||J_i|| ||r||)`` over nonzero columns.

    References:
        [REF-MORE-1978]. No equation is evaluated.

    """
    largest = 0.0
    for i in range(len(j[0])):
        column = tuple(row[i] for row in j)
        size = math.hypot(*column)
        if size > 0.0:
            largest = max(largest, abs(dot(column, residuals)) / (size * fnorm))
    return largest


@_source("REF-MORE-1978", where=None, relation="background")
def _worst_column(
    j: Matrix, residuals: Vector, fnorm: float, diag: Sequence[float]
) -> tuple[int, float]:
    """Return the column of largest cosine and its norm over its running max.

    References:
        [REF-MORE-1978]. No equation is evaluated.

    """
    best, index, ratio = -1.0, 0, 1.0
    for i, scale in enumerate(diag):
        column = tuple(row[i] for row in j)
        size = math.hypot(*column)
        if size > 0.0:
            cosine = abs(dot(column, residuals)) / (size * fnorm)
            if cosine > best:
                best, index, ratio = cosine, i, size / scale
    return index, ratio


@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.2", relation="background")
def _qr_reduce(
    rows: Sequence[Sequence[float]], rhs: Sequence[float]
) -> tuple[list[list[float]], list[float]]:
    """Return ``R`` and the first ``n`` entries of ``Q' b`` for ``A = QR``.

    Householder reflections are applied to the columns of ``A`` and to ``b``
    together, so ``Q`` is never formed.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 5.2]. No equation is evaluated.

    """
    size = len(rows[0])
    work = [[row[k] for row in rows] for k in range(size)]
    target = list(rhs)
    for k in range(size):
        segment = work[k][k:]
        length = math.hypot(*segment)
        if length == 0.0:
            continue
        alpha = -length if segment[0] >= 0.0 else length
        vector = list(segment)
        vector[0] -= alpha
        vector_norm = math.hypot(*vector)
        if vector_norm == 0.0:
            continue
        vector = [value / vector_norm for value in vector]
        for column in [*work[k:], target]:
            tail = column[k:]
            projection = 2.0 * math.fsum(map(mul, vector, tail))
            if projection != 0.0:
                column[k:] = [
                    c - projection * v for c, v in zip(tail, vector, strict=True)
                ]
    upper = [[work[k][i] if k >= i else 0.0 for k in range(size)] for i in range(size)]
    return upper, target[:size]


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _back_substitute(
    upper: Sequence[Sequence[float]], rhs: Sequence[float]
) -> list[float]:
    """Solve ``R p = b`` for upper-triangular ``R``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1]. No equation is evaluated.

    """
    size = len(rhs)
    solution = [0.0] * size
    for i in range(size - 1, -1, -1):
        tail = math.fsum(upper[i][k] * solution[k] for k in range(i + 1, size))
        solution[i] = (rhs[i] - tail) / upper[i][i]
    return solution


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _forward_transposed(
    upper: Sequence[Sequence[float]], rhs: Sequence[float]
) -> list[float]:
    """Solve ``R' s = b`` for upper-triangular ``R``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1]. No equation is evaluated.

    """
    solution: list[float] = []
    for i in range(len(rhs)):
        head = math.fsum(upper[k][i] * solution[k] for k in range(i))
        solution.append((rhs[i] - head) / upper[i][i])
    return solution


@_source(
    "REF-MORE-1978",
    where="Section 2, Eq. (2.4)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (www.osti.gov).",
)
def _trust_region_step(
    upper: Sequence[Sequence[float]],
    projected: Sequence[float],
    diag: Sequence[float],
    delta: float,
    parameter: float,
    full_rank: bool,
) -> tuple[list[float], float]:
    """Return the Levenberg-Marquardt step for radius ``delta`` and its ``lambda``.

    The Gauss-Newton step is taken when it lies within ``1.1 delta``.
    Otherwise ``lambda`` solves ``phi(lambda) = ||D p(lambda)|| - delta = 0``
    to ``|phi| <= 0.1 delta`` by More's safeguarded Newton iteration
    ``lambda <- lambda + phi / (delta ||q||^2)`` with
    ``q = R_lambda^(-T) D (D p) / ||D p||``, kept inside the bracket
    ``[l, u]`` with ``u = ||D^-1 J' r|| / delta``.

    References:
        [REF-MORE-1978, Section 2, Eq. (2.4)]. No equation is evaluated.

    """
    size = len(diag)
    lower_bound = 0.0
    if full_rank:
        step = _back_substitute(upper, projected)
        dnorm = _scaled_norm(diag, step)
        excess = dnorm - delta
        if excess <= _RADIUS_SLACK * delta:
            return step, 0.0
        weight = [d * (d * v / dnorm) for d, v in zip(diag, step, strict=True)]
        q = _forward_transposed(upper, weight)
        lower_bound = excess / delta / math.fsum(v * v for v in q)
    gradient = [
        math.fsum(upper[k][i] * projected[k] for k in range(i + 1)) / diag[i]
        for i in range(size)
    ]
    upper_bound = math.hypot(*gradient) / delta
    if upper_bound == 0.0:
        upper_bound = _TINY / min(delta, 0.1)
    if not full_rank:
        # Without a Gauss-Newton step, rounding left in the null-space rows of
        # R would be divided by sqrt(lambda) D as lambda -> 0 and move the
        # unidentified parameters; a floor of sqrt(eps) keeps them in place.
        lower_bound = max(lower_bound, _RANK_DEFICIENT_DAMPING)
        upper_bound = max(upper_bound, lower_bound)
    parameter = min(max(parameter, lower_bound), upper_bound)
    previous: float | None = None
    for iteration in range(_MAX_PARAMETER_ITERATIONS):
        if parameter == 0.0:
            parameter = max(_TINY, 0.001 * upper_bound)
        root = math.sqrt(parameter)
        rows = [list(row) for row in upper] + [
            [root * diag[i] if k == i else 0.0 for k in range(size)]
            for i in range(size)
        ]
        augmented, target = _qr_reduce(rows, [*projected, *([0.0] * size)])
        step = _back_substitute(augmented, target)
        dnorm = _scaled_norm(diag, step)
        excess = dnorm - delta
        if (
            # A vanished step (the damping underflowed it) cannot be refined.
            dnorm == 0.0
            or abs(excess) <= _RADIUS_SLACK * delta
            or (
                lower_bound == 0.0 and previous is not None and excess <= previous < 0.0
            )
            or iteration == _MAX_PARAMETER_ITERATIONS - 1
        ):
            return step, parameter
        weight = [d * (d * v / dnorm) for d, v in zip(diag, step, strict=True)]
        q = _forward_transposed(augmented, weight)
        curvature = math.fsum(v * v for v in q)
        if curvature == 0.0:
            return step, parameter
        correction = excess / delta / curvature
        if excess > 0.0:
            lower_bound = max(lower_bound, parameter)
        elif excess < 0.0:
            upper_bound = min(upper_bound, parameter)
        parameter = max(lower_bound, parameter + correction)
        previous = excess
    return step, parameter  # pragma: no cover - the loop returns on its last pass


@_source("REF-MORE-1978", where=None, relation="background")
def _flat_parameter(
    j: Matrix, diag: Sequence[float], x: Vector, residuals: Vector
) -> int | None:
    """Return the index of a parameter the residual has stopped seeing, if any.

    A parameter is flat when two things hold. Its Jacobian column has fallen
    to rounding level of the largest norm that column reached along the path,
    so the residual stopped responding to it (a decay rate driven to a
    plateau). And moving it by its own size changes ``r`` by less than
    rounding of ``||r||``. The first test alone misfires after a far start,
    where a column can shrink by many orders on the way to a well-identified
    minimum; the second alone misfires for a parameter whose estimate is
    near zero.

    References:
        [REF-MORE-1978]. No equation is evaluated.

    """
    level = _EPS * norm(residuals)
    for i, scale in enumerate(diag):
        column = math.hypot(*(row[i] for row in j))
        if column <= _EPS * scale and column * abs(x[i]) <= level:
            return i
    return None


@_equation("EQ-OPT-LM-002")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 10.3, Eq. (10.24)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Gauss-Newton normal matrix. The inverse-matrix sampling "
        "covariance and residual-variance estimate are statistical results."
    ),
)
@_source("REF-SEBER-WILD-2003", where="Section 2.1", relation="background")
@_scientific_method(
    "uncertis.gauss_newton_covariance",
    operation="numerics.optimize.parameter_covariance",
)
def gauss_newton_covariance(
    result: LeastSquaresResult, *, noise_variance: float | None = None
) -> Matrix:
    """Return the Gauss-Newton parameter covariance ``s^2 (J'J)^-1``.

    The inverse is formed as ``R^-1 R^-T`` from the Householder factor
    ``J = QR``, not by inverting ``J'J``: forming the Gram matrix squares the
    condition number, and on badly scaled problems costs several digits of
    the standard errors. The estimand is unchanged.

    Args:
        result: Converged least-squares result.
        noise_variance: Known residual variance; if omitted it is estimated as
            ``||r||^2 / (m - n)``.

    Returns:
        Asymptotic parameter covariance under local linearity.

    Raises:
        ValueError: If ``m <= n`` without a known variance, ``m < n``, ``J``
            is not finite or is rank deficient (a diagonal entry of ``R`` at
            most ``10 n eps`` times its column norm), or a variance falls
            outside the normal binary64 range.

    Equation:
        [EQ-OPT-LM-002].

    References:
        [REF-SEBER-WILD-2003, Section 2.1], [REF-NOCEDAL-WRIGHT-2006, Chapter 10].

    """
    m, n = len(result.residuals), len(result.x)
    if noise_variance is None:
        if m <= n:
            raise ValueError(
                "estimating noise variance requires more residuals than parameters"
            )
        variance = 2.0 * result.cost / (m - n)
    else:
        variance = require_finite_real(noise_variance, name="noise_variance")
        if variance <= 0.0:
            raise ValueError("noise_variance must be positive")
    j = result.jacobian
    if m < n:
        raise ValueError(
            "the covariance needs at least as many residuals as parameters"
        )
    if not all(math.isfinite(value) for row in j for value in row):
        raise ValueError("the Jacobian must be finite")
    upper, _ = _qr_reduce(j, [0.0] * m)
    for i in range(n):
        column = math.hypot(*(row[i] for row in j))
        if not abs(upper[i][i]) > 10.0 * n * _EPS * column:
            raise ValueError(
                f"the Jacobian is rank deficient in column {i}; the covariance "
                "of the parameters is not defined"
            )
    inverse_columns = [
        _back_substitute(upper, [1.0 if k == i else 0.0 for k in range(n)])
        for i in range(n)
    ]
    # Row a of R^-1 is (inverse_columns[0][a], ..., inverse_columns[n-1][a]).
    rows = [[inverse_columns[k][a] for k in range(n)] for a in range(n)]
    covariance = tuple(
        tuple(variance * math.fsum(map(mul, rows[a], rows[b])) for b in range(n))
        for a in range(n)
    )
    for i in range(n):
        if not _SMALLEST_NORMAL <= covariance[i][i] < math.inf:
            raise ValueError(
                f"the variance of parameter {i} lies outside the binary64 range; "
                "rescale the parameters"
            )
    return covariance
