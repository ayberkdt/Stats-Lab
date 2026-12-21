"""Opt-in checked linear solve that reports what is known about its error (provisional).

``solve_linear_checked`` solves ``A x = b`` by binary64 LU, forms exact
rational residuals, and bounds the error by an exact rational computation
(Neumann series). It fills
:class:`~uncertis.numerics.evidence.NumericalEvidence`. Two further pilots
of the same interface live next to the routines they check:
``uncertis.numerics.optimize.least_squares_checked`` and
``uncertis.stats.distributions.normal_upper_tail_checked``; the argument
checks of the three are defined here.

Every function takes ``mode``: ``"standard"`` runs the existing routine and
claims nothing, ``"checked"`` adds the independent check and never replaces
the value, ``"reference"`` computes the value itself with more care where that
is possible. Everything is deterministic. This interface is provisional: no
existing function calls it and no default of an existing function changes.

References:
    [REF-HIGHAM-2002], [REF-GOLUB-VANLOAN-2013], [REF-PYTHON-FRACTIONS].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real
from uncertis.numerics.evidence import NumericalEvidence, PrecisionStep
from uncertis.numerics.linalg.dense import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    lu_solve,
    scaled_residual,
)

MODES = ("standard", "checked", "reference")

# Decimal digits that every binary64 value carries (the guaranteed part of 15.95).
_BINARY64_DIGITS = 15
_EPS = 2.220446049250313e-16
_SMALLEST_SUBNORMAL = 5e-324

_SCOPE_LINEAR = (
    "The statement is about the linear system with the binary64 entries as given; "
    "rounding that happened before the call (decimal input, measured data) is "
    "outside it."
)


@_source("REF-HIGHAM-2002", where=None, relation="background")
def _require_mode(mode: object) -> str:
    """Return ``mode`` if it is one of :data:`MODES`.

    Args:
        mode: Candidate mode.

    Returns:
        The mode string.

    Raises:
        ValueError: If ``mode`` is not one of ``"standard"``, ``"checked"``,
            ``"reference"``.

    References:
        [REF-HIGHAM-2002]. No equation is evaluated.

    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return str(mode)


@_source("REF-HIGHAM-2002", where=None, relation="background")
def _require_tolerance(tolerance: object) -> float | None:
    """Return a positive finite tolerance, or ``None``.

    Args:
        tolerance: ``None`` or a positive finite real.

    Returns:
        The tolerance as a float, or ``None``.

    Raises:
        ValueError: If the tolerance is not a positive finite number.

    References:
        [REF-HIGHAM-2002]. No equation is evaluated.

    """
    if tolerance is None:
        return None
    try:
        value = require_finite_real(tolerance, name="tolerance")
    except TypeError as error:
        raise ValueError("tolerance must be a positive finite number") from error
    if not value > 0.0:
        raise ValueError("tolerance must be a positive finite number")
    return value


@_source("REF-HIGHAM-2002", where=None, relation="background")
def _require_count(value: object, name: str, minimum: int) -> int:
    """Return an integer count of at least ``minimum``.

    Args:
        value: Candidate integer (a bool is refused).
        name: Parameter name used in the error message.
        minimum: Smallest accepted value.

    Returns:
        The integer.

    Raises:
        ValueError: If ``value`` is not an integer of at least ``minimum``.

    References:
        [REF-HIGHAM-2002]. No equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


@_source("REF-HIGHAM-2002", where="Chapter 2", relation="background")
def _fraction_up(value: Fraction) -> float:
    """Return the smallest double that is at least ``value``.

    Args:
        value: A rational number.

    Returns:
        ``float(value)``, stepped up by one unit in the last place when the
        nearest double lies below ``value``.

    Raises:
        ValueError: If the value exceeds the double range.

    References:
        [REF-HIGHAM-2002, Chapter 2]. No equation is evaluated.

    """
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("the bound is not representable in binary64") from error
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    if math.isinf(result):
        raise ValueError("the bound is not representable in binary64")
    return result


@_source("REF-HIGHAM-2002", where="Chapter 2", relation="background")
def _fraction_float(value: Fraction) -> float:
    """Return ``value`` rounded to the nearest double.

    Args:
        value: A rational number.

    Returns:
        The correctly rounded double.

    Raises:
        ValueError: If the value exceeds the double range.

    References:
        [REF-HIGHAM-2002, Chapter 2]. No equation is evaluated.

    """
    try:
        return float(value)
    except OverflowError as error:
        raise ValueError("the exact value is not representable in binary64") from error


# --------------------------------------------------------------------------- #
# Linear systems.
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CheckedLinearSolve:
    """Solution of a linear system with its numerical evidence (provisional).

    Args:
        solution: The returned binary64 solution ``x``.
        error_bound: Upper bound of ``||x* - x||_inf`` where ``x*`` is the
            exact solution of the system as given, or ``None`` when no bound
            is available.
        evidence: The evidence record.

    References:
        [REF-HIGHAM-2002]. No equation is evaluated.

    """

    solution: tuple[float, ...]
    error_bound: float | None
    evidence: NumericalEvidence


@_source(
    "REF-PYTHON-FRACTIONS",
    where='Section "classmethod from_float(f)"',
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (docs.python.org).",
)
def _dyadic_vector(values: Sequence[float]) -> tuple[list[int], int]:
    """Return integers ``n_i`` and a shift ``s`` with ``values[i] = n_i / 2**s``.

    Args:
        values: Finite binary64 numbers.

    Returns:
        The integers and the common shift; the representation is exact.

    References:
        [REF-PYTHON-FRACTIONS, Section "classmethod from_float(f)"]. No equation is
        evaluated.

    """
    ratios = [value.as_integer_ratio() for value in values]
    shift = max(den.bit_length() - 1 for _, den in ratios)
    return [num << (shift - (den.bit_length() - 1)) for num, den in ratios], shift


@_source(
    "REF-PYTHON-FRACTIONS",
    where='Section "fractions — Rational numbers": class fractions.Fraction(number)',
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (docs.python.org).",
)
def _dyadic_matrix(rows: Matrix) -> tuple[list[list[int]], int]:
    """Return an integer matrix and a shift with ``rows = integers / 2**shift``.

    Args:
        rows: Finite binary64 matrix.

    Returns:
        The integer rows and the common shift; the representation is exact.

    References:
        [REF-PYTHON-FRACTIONS]. No equation is evaluated.

    """
    flat, shift = _dyadic_vector([value for row in rows for value in row])
    width = len(rows[0])
    return [flat[i * width : (i + 1) * width] for i in range(len(rows))], shift


@_source("REF-HIGHAM-2002", where="Chapter 12", relation="background")
def _exact_residual(
    a_int: list[list[int]], a_shift: int, x: Vector, b_int: list[int], b_shift: int
) -> tuple[list[int], int]:
    """Return ``b - A x`` exactly as integers over ``2**shift``.

    Args:
        a_int: Integer matrix of ``A * 2**a_shift``.
        a_shift: Shift of ``A``.
        x: Binary64 vector.
        b_int: Integer vector of ``b * 2**b_shift``.
        b_shift: Shift of ``b``.

    Returns:
        The integer vector ``r_int`` and ``shift`` with ``r = r_int / 2**shift``.

    References:
        [REF-HIGHAM-2002, Chapter 12]. No equation is evaluated.

    """
    x_int, x_shift = _dyadic_vector(x)
    shift = max(b_shift, a_shift + x_shift)
    product_shift = shift - a_shift - x_shift
    rhs_shift = shift - b_shift
    out = []
    for row, target in zip(a_int, b_int, strict=True):
        total = sum(map(mul, row, x_int))
        out.append((target << rhs_shift) - (total << product_shift))
    return out, shift


@_source(
    "REF-PYTHON-FRACTIONS",
    where="Python 3.12 fractions: fractions.Fraction",
    review="locator_checked",
    relation="background",
)
def _max_abs(ints: Sequence[int], shift: int) -> Fraction:
    """Return ``max |n_i| / 2**shift`` exactly.

    Args:
        ints: Integers.
        shift: Power of two of the denominator.

    Returns:
        The exact maximum magnitude.

    References:
        [REF-PYTHON-FRACTIONS]. No equation is evaluated.

    """
    return Fraction(max(abs(n) for n in ints), 1 << shift)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 2.2", relation="background")
def _float_norm(values: Sequence[float]) -> float:
    """Return the infinity norm of a float vector.

    Args:
        values: Finite numbers.

    Returns:
        ``max |v_i|``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.2]. No equation is evaluated.

    """
    return max(abs(v) for v in values)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 2.3", relation="background")
def _float_matrix_norm(rows: Sequence[Sequence[float]]) -> float:
    """Return the infinity norm (largest absolute row sum) of a float matrix.

    Args:
        rows: Finite rows.

    Returns:
        ``max_i sum_j |a_ij|`` with each row sum correctly rounded.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.3]. No equation is evaluated.

    """
    return max(math.fsum(abs(v) for v in row) for row in rows)


@_equation("EQ-LINALG-FACT-001")
@_source("REF-HIGHAM-2002", where="Chapter 7", relation="background")
def _scaled_residual_exact(
    r_norm: Fraction, a_norm: Fraction, x: Vector, b: Vector
) -> float:
    """Return ``||r|| / (||A|| ||x|| + ||b||)`` from exact norms, as a double.

    Args:
        r_norm: Exact infinity norm of the residual.
        a_norm: Exact infinity norm of ``A``.
        x: Solution.
        b: Right-hand side.

    Returns:
        The normwise backward error of the returned solution, or ``0.0`` when
        the denominator vanishes.

    References:
        [EQ-LINALG-FACT-001], [REF-HIGHAM-2002, Chapter 7].

    """
    denominator = a_norm * Fraction(_float_norm(x)) + Fraction(_float_norm(b))
    if denominator == 0:
        return 0.0
    return _fraction_float(r_norm / denominator)


@_source("REF-GOLUB-VANLOAN-2013", where="Chapter 3", relation="background")
def _check_linear_inputs(
    matrix: object, right_hand_side: object
) -> tuple[Matrix, Vector]:
    """Validate the system and return it as tuples of floats.

    Args:
        matrix: Square matrix.
        right_hand_side: Right-hand side of matching length.

    Returns:
        ``(A, b)``.

    Raises:
        ValueError: If the matrix is not square and finite, the right-hand
            side is not finite, or the lengths disagree.

    References:
        [REF-GOLUB-VANLOAN-2013, Chapter 3]. No equation is evaluated.

    """
    a = as_matrix(matrix, name="matrix", square=True)  # type: ignore[arg-type]
    b = as_vector(right_hand_side, name="right_hand_side")  # type: ignore[arg-type]
    if len(b) != len(a):
        raise ValueError("right_hand_side must match the matrix size")
    return a, b


@_equation("EQ-LINALG-004")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
def _lu_or_refuse(a: Matrix, b: Vector) -> Vector:
    """Solve by the library LU, naming ``mode="reference"`` when it refuses.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The binary64 solution.

    Raises:
        ValueError: If the library solver calls the matrix singular to working
            precision; the message names the reference mode.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4], [EQ-LINALG-004].

    """
    try:
        return lu_solve(a, b)
    except ValueError as error:
        raise ValueError(
            f"{error}; no binary64 solution exists to check, use mode='reference' "
            "for an exact solve"
        ) from error


@_equation("EQ-LINALG-004")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 3.5, pp. 137-143",
    review="locator_checked",
    relation="background",
    note=(
        "Gives residual-based accuracy estimation and refinement. The numerical "
        "certificate and acceptance test need their own justification."
    ),
)
@_source("REF-HIGHAM-2002", where="Chapters 7 and 12", relation="background")
@_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
@_scientific_method(
    "uncertis.solve_linear_checked",
    operation="numerics.linalg.linear_system_certificate",
)
def solve_linear_checked(
    matrix: Sequence[Sequence[float]],
    right_hand_side: Sequence[float],
    *,
    tolerance: float | None = None,
    mode: str = "checked",
    max_refinements: int = 5,
    max_exact_size: int = 40,
) -> CheckedLinearSolve:
    """Solve ``A x = b`` and report how far ``x`` can be from the exact solution.

    Provisional. The tolerance is relative to ``output_scale = ||x||_inf``.

    ``"standard"``: ``lu_solve`` of :mod:`uncertis.numerics.linalg.dense`; the
    normwise backward error of its solution is the ``residual`` of the
    evidence; ``error_kind="not_available"``, ``status="estimated"``. A
    residual is not an error bound and no claim is made.

    ``"checked"``: ``x`` by ``lu_solve``; the exact rational residual
    ``r = b - A x`` (``fractions``-exact for binary64 inputs); up to
    ``max_refinements`` steps ``d = lu_solve(A, float(r))``, ``x <- x + d``,
    each kept only if it reduces ``||r||_inf`` in exact comparison. Then an
    approximate inverse ``R`` from the same float routine and, exactly,
    ``G = I - R A`` and ``alpha = ||G||_inf``. If ``alpha < 1`` then ``R A``
    is invertible, so ``A`` and ``R`` are, ``A^{-1} = (I - G)^{-1} R`` and
    ``x* - x = (I - G)^{-1} R r``, hence
    ``||x* - x||_inf <= ||R r||_inf / (1 - alpha)`` (Neumann series), all in
    exact rational arithmetic; the bound is rounded up to a double and
    reported with ``error_kind="rigorous_bound"``. The status is ``bounded``
    when the bound meets the tolerance (or none was requested) and
    ``limit_reached`` otherwise; the bound is reported in both cases. If
    ``alpha >= 1`` no bound is claimed: the error value is the estimate
    ``||R||_inf ||r||_inf`` and the status is ``limit_reached``, with a
    warning that names ``mode="reference"``.

    ``"reference"``: exact fraction-free elimination in integers with an exact
    pivot test; each component is rounded to the nearest double and
    ``error_bound`` is the exact ``max |float(x_i) - x_i|`` rounded up.

    A matrix that ``lu_solve`` calls singular to working precision (a pivot at
    most ``1e-14 max|A_ij|``) is a ``ValueError`` in ``standard`` and
    ``checked`` mode, because no binary64 solution exists to check; the
    message names ``mode="reference"``, which refuses only an exactly singular
    matrix. The exact work is cubic with operands that grow with the size, so
    sizes above ``max_exact_size`` are refused in ``checked`` and
    ``reference`` mode; there is no silent downgrade.

    Args:
        matrix: Square finite matrix.
        right_hand_side: Finite vector of matching length.
        tolerance: Relative tolerance on ``||x* - x||_inf / ||x||_inf``, or
            ``None``. A positive finite number otherwise.
        mode: ``"standard"``, ``"checked"`` or ``"reference"``.
        max_refinements: Largest number of refinement steps tried (``>= 0``).
        max_exact_size: Largest order handled by the exact modes (``>= 1``).

    Returns:
        :class:`CheckedLinearSolve` with the solution, the bound (or ``None``)
        and the evidence.

    Raises:
        ValueError: If the mode or a numeric argument is invalid, the matrix is
            not square and finite, the order exceeds ``max_exact_size`` in an
            exact mode, the matrix is singular to working precision in
            ``standard`` or ``checked`` mode, or exactly singular in
            ``reference`` mode.

    Equation:
        [EQ-LINALG-004].

    References:
        [REF-HIGHAM-2002, Chapters 7 and 12], [REF-GOLUB-VANLOAN-2013,
        Section 3.5], [REF-PYTHON-FRACTIONS].

    """
    mode = _require_mode(mode)
    tol = _require_tolerance(tolerance)
    refinements = _require_count(max_refinements, "max_refinements", 0)
    limit = _require_count(max_exact_size, "max_exact_size", 1)
    a, b = _check_linear_inputs(matrix, right_hand_side)
    if mode == "standard":
        return _linear_standard(a, b, tol)
    if len(a) > limit:
        raise ValueError(
            f"matrix order {len(a)} exceeds max_exact_size={limit}: exact rational "
            "work is cubic with growing operands"
        )
    if mode == "reference":
        return _linear_reference(a, b, tol)
    return _linear_checked(a, b, tol, refinements)


@_equation("EQ-LINALG-FACT-001")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
def _linear_standard(a: Matrix, b: Vector, tol: float | None) -> CheckedLinearSolve:
    """Run ``standard`` mode: the library solve and its float residual only.

    Args:
        a: Square matrix.
        b: Right-hand side.
        tol: Requested tolerance or ``None``.

    Returns:
        The solve with ``status="estimated"`` and no error claim.

    Raises:
        ValueError: If the library solver refuses the matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4], [EQ-LINALG-FACT-001].

    """
    x = lu_solve(a, b)
    eta = scaled_residual(a, x, b).backward_error
    evidence = NumericalEvidence(
        method="LU with partial pivoting; no error claim",
        implementation="uncertis.numerics.checked.solve_linear_checked",
        dtype="binary64",
        requested_tolerance=tol,
        output_scale=_float_norm(x),
        assumptions_checked=(),
        status="estimated",
        error_kind="not_available",
        error_value=None,
        residual=eta,
        condition_estimate=None,
        rank=None,
        convergence_reason=None,
        precision_history=(
            PrecisionStep(
                "binary64 LU solve", _BINARY64_DIGITS, None, "not_available", True
            ),
        ),
        fallback=None,
        counts={"lu_solves": 1},
        warnings=(
            "the residual is a backward-error measure and does not bound the error "
            "of the solution",
        ),
        scope=_SCOPE_LINEAR,
    )
    return CheckedLinearSolve(x, None, evidence)


@_source(
    "REF-PYTHON-FRACTIONS",
    where="Python 3.12 fractions: fractions.Fraction",
    review="locator_checked",
    relation="background",
)
def _bound_meets(bound: float, tol: float | None, scale: float) -> bool:
    """Return whether ``bound <= tol * scale`` in floats and in exact arithmetic.

    Args:
        bound: Error bound.
        tol: Requested relative tolerance or ``None``.
        scale: Output scale.

    Returns:
        ``True`` when no tolerance was requested or the bound meets it under
        both the float product and the exact product.

    References:
        [REF-PYTHON-FRACTIONS]. No equation is evaluated.

    """
    if tol is None:
        return True
    return bound <= tol * scale and Fraction(bound) <= Fraction(tol) * Fraction(scale)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.5", relation="background")
@_source("REF-HIGHAM-2002", where="Chapters 7 and 12", relation="background")
def _linear_checked(
    a: Matrix, b: Vector, tol: float | None, max_refinements: int
) -> CheckedLinearSolve:
    """Run ``checked`` mode: refinement and the exact Neumann-series bound.

    Args:
        a: Square matrix.
        b: Right-hand side.
        tol: Requested tolerance or ``None``.
        max_refinements: Largest number of refinement attempts.

    Returns:
        The solve; ``bounded`` or ``limit_reached`` with a rigorous bound, or
        ``limit_reached`` with an estimate when ``||I - R A||_inf >= 1``.

    Raises:
        ValueError: If the library solver refuses the matrix.

    References:
        [REF-HIGHAM-2002, Chapters 7 and 12], [REF-GOLUB-VANLOAN-2013,
        Section 3.5].

    """
    n = len(a)
    a_int, a_shift = _dyadic_matrix(a)
    b_int, b_shift = _dyadic_vector(b)
    a_norm = Fraction(max(sum(abs(v) for v in row) for row in a_int), 1 << a_shift)
    x = _lu_or_refuse(a, b)
    if not all(math.isfinite(v) for v in x):
        raise ValueError(
            "the binary64 solve overflowed: the solution is not representable in "
            "binary64, so there is no value to check"
        )
    solves = 1
    r_int, r_shift = _exact_residual(a_int, a_shift, x, b_int, b_shift)
    r_norm = _max_abs(r_int, r_shift)
    history = [
        PrecisionStep(
            f"binary64 LU solve, exact residual {float(r_norm):.3g}",
            _BINARY64_DIGITS,
            None,
            "not_available",
            True,
        )
    ]
    attempts = 0
    while attempts < max_refinements and r_norm != 0:
        attempts += 1
        correction = lu_solve(
            a, tuple(_fraction_float(Fraction(v, 1 << r_shift)) for v in r_int)
        )
        solves += 1
        trial = tuple(xi + di for xi, di in zip(x, correction, strict=True))
        if not all(math.isfinite(v) for v in trial):
            history.append(
                PrecisionStep(
                    f"refinement {attempts} rejected: non-finite",
                    _BINARY64_DIGITS,
                    None,
                    "not_available",
                    False,
                )
            )
            break
        t_int, t_shift = _exact_residual(a_int, a_shift, trial, b_int, b_shift)
        t_norm = _max_abs(t_int, t_shift)
        better = t_norm < r_norm
        history.append(
            PrecisionStep(
                f"refinement {attempts}, exact residual {float(t_norm):.3g}",
                None,
                None,
                "not_available",
                better,
            )
        )
        if not better:
            break
        x, r_int, r_shift, r_norm = trial, t_int, t_shift, t_norm
    columns = [
        lu_solve(a, tuple(1.0 if i == j else 0.0 for i in range(n))) for j in range(n)
    ]
    solves += n
    inverse = tuple(tuple(columns[j][i] for j in range(n)) for i in range(n))
    condition = _float_matrix_norm(inverse) * _float_matrix_norm(a)
    if all(math.isfinite(v) for row in inverse for v in row):
        inv_int, inv_shift = _dyadic_matrix(inverse)
        k = inv_shift + a_shift
        a_columns = list(zip(*a_int, strict=True))
        one = 1 << k
        worst = 0
        for i, row in enumerate(inv_int):
            total = 0
            for j, column in enumerate(a_columns):
                entry = sum(map(mul, row, column))
                total += abs((one if i == j else 0) - entry)
            worst = max(worst, total)
        alpha_float = float(Fraction(worst, one))
    else:
        # An entry of the approximate inverse overflowed: there is no R to
        # form I - R A with, so no bound.
        inv_int, inv_shift, one, worst, alpha_float = [], 0, 1, 1, math.inf
    scale = _float_norm(x)
    scaled = _scaled_residual_exact(r_norm, a_norm, x, b)
    counts = {
        "exact_residuals": attempts + 1,
        "float_lu_solves": solves,
        "refinement_attempts": attempts,
    }
    if worst >= one:
        # ||A^-1 r|| is about ||R|| ||r||: an estimate of the error, not a bound.
        try:
            estimate = _float_matrix_norm(inverse) * float(r_norm)
        except OverflowError:
            estimate = math.inf
        usable = math.isfinite(estimate)
        if math.isinf(alpha_float):
            cause = "the approximate inverse overflowed in binary64"
        else:
            cause = "||I - R A||_inf >= 1 in exact arithmetic"
        history.append(
            PrecisionStep(
                f"exact rational ||I - R A||_inf = {alpha_float:.3g}, no bound",
                None,
                estimate if usable else None,
                "estimated" if usable else "not_available",
                False,
            )
        )
        evidence = NumericalEvidence(
            method="LU, exact residual, exact Neumann-series bound (not applicable)",
            implementation="uncertis.numerics.checked.solve_linear_checked",
            dtype="binary64",
            requested_tolerance=tol,
            output_scale=scale,
            assumptions_checked=("inputs are binary64 values taken as exact",),
            status="limit_reached",
            error_kind="estimated" if usable else "not_available",
            error_value=estimate if usable else None,
            residual=scaled,
            condition_estimate=condition,
            rank=None,
            convergence_reason=None,
            precision_history=tuple(history),
            fallback=None,
            counts=counts,
            warnings=(
                f"{cause}: the matrix is too ill-conditioned for a bound in this "
                "arithmetic; an error value, if given, is an estimate, not a bound; "
                "use mode='reference' for an exact solve",
            ),
            scope=_SCOPE_LINEAR,
        )
        return CheckedLinearSolve(x, None, evidence)
    rr_int = [sum(map(mul, row, r_int)) for row in inv_int]
    rr_norm = Fraction(max(abs(v) for v in rr_int), 1 << (inv_shift + r_shift))
    bound = _fraction_up(rr_norm * Fraction(one, one - worst))
    meets = _bound_meets(bound, tol, scale)
    history.append(
        PrecisionStep(
            f"exact rational Neumann bound, ||I - R A||_inf = {alpha_float:.3g}",
            None,
            bound,
            "rigorous_bound",
            True,
        )
    )
    warnings: tuple[str, ...] = ()
    if not meets:
        warnings = (
            "the rigorous bound is larger than the requested tolerance times the "
            "scale of the solution",
        )
    evidence = NumericalEvidence(
        method="LU, exact residual, exact Neumann-series bound",
        implementation="uncertis.numerics.checked.solve_linear_checked",
        dtype="binary64",
        requested_tolerance=tol,
        output_scale=scale,
        assumptions_checked=(
            "inputs are binary64 values taken as exact",
            "||I - R A||_inf < 1 in exact rational arithmetic",
        ),
        status="bounded" if meets else "limit_reached",
        error_kind="rigorous_bound",
        error_value=bound,
        residual=scaled,
        condition_estimate=condition,
        rank=n,
        convergence_reason=None,
        precision_history=tuple(history),
        fallback=None,
        counts=counts,
        warnings=warnings,
        scope=_SCOPE_LINEAR,
    )
    return CheckedLinearSolve(x, bound, evidence)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.2", relation="background")
@_source(
    "REF-PYTHON-FRACTIONS",
    where="Python 3.12 fractions: fractions.Fraction",
    review="locator_checked",
    relation="background",
)
def _bareiss_solve(a_int: list[list[int]], rhs: list[int]) -> list[Fraction]:
    """Solve the integer system ``A x = rhs`` exactly by fraction-free elimination.

    Args:
        a_int: Integer square matrix.
        rhs: Integer right-hand side.

    Returns:
        The exact solution as fractions.

    Raises:
        ValueError: If the matrix is exactly singular.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.2], [REF-PYTHON-FRACTIONS].

    """
    n = len(a_int)
    work = [row[:] + [value] for row, value in zip(a_int, rhs, strict=True)]
    previous = 1
    for k in range(n):
        if work[k][k] == 0:
            for i in range(k + 1, n):
                if work[i][k] != 0:
                    work[k], work[i] = work[i], work[k]
                    break
            else:
                raise ValueError("the matrix is exactly singular")
        pivot = work[k][k]
        pivot_row = work[k]
        for i in range(k + 1, n):
            row = work[i]
            lead = row[k]
            for j in range(k + 1, n + 1):
                row[j] = (row[j] * pivot - lead * pivot_row[j]) // previous
            row[k] = 0
        previous = pivot
    solution = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        total = Fraction(work[i][n])
        for j in range(i + 1, n):
            total -= work[i][j] * solution[j]
        solution[i] = total / work[i][i]
    return solution


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.2", relation="background")
@_source(
    "REF-PYTHON-FRACTIONS",
    where="Python 3.12 fractions: fractions.Fraction",
    review="locator_checked",
    relation="background",
)
def _linear_reference(a: Matrix, b: Vector, tol: float | None) -> CheckedLinearSolve:
    """Run ``reference`` mode: the exact solution rounded to doubles.

    Args:
        a: Square matrix.
        b: Right-hand side.
        tol: Requested tolerance or ``None``.

    Returns:
        The correctly rounded exact solution with the exact rounding error as
        a rigorous bound.

    Raises:
        ValueError: If the matrix is exactly singular or the solution does not
            fit in binary64.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.2], [REF-PYTHON-FRACTIONS].

    """
    n = len(a)
    a_int, a_shift = _dyadic_matrix(a)
    b_int, b_shift = _dyadic_vector(b)
    shift = max(a_shift, b_shift)
    scaled_a = [[v << (shift - a_shift) for v in row] for row in a_int]
    scaled_b = [v << (shift - b_shift) for v in b_int]
    exact = _bareiss_solve(scaled_a, scaled_b)
    x = tuple(_fraction_float(value) for value in exact)
    worst = max(abs(Fraction(xi) - qi) for xi, qi in zip(x, exact, strict=True))
    bound = _fraction_up(worst)
    scale = _float_norm(x)
    r_int, r_shift = _exact_residual(a_int, a_shift, x, b_int, b_shift)
    a_norm = Fraction(max(sum(abs(v) for v in row) for row in a_int), 1 << a_shift)
    scaled = _scaled_residual_exact(_max_abs(r_int, r_shift), a_norm, x, b)
    meets = _bound_meets(bound, tol, scale)
    warnings: tuple[str, ...] = ()
    if not meets:
        warnings = (
            "a component far below the scale of the solution is not resolved to the "
            "requested relative tolerance by binary64",
        )
    evidence = NumericalEvidence(
        method="exact rational elimination, components rounded to binary64",
        implementation="uncertis.numerics.checked.solve_linear_checked",
        dtype="binary64",
        requested_tolerance=tol,
        output_scale=scale,
        assumptions_checked=(
            "inputs are binary64 values taken as exact",
            "exact rational elimination with an exact pivot test",
        ),
        status="bounded" if meets else "limit_reached",
        error_kind="rigorous_bound",
        error_value=bound,
        residual=scaled,
        condition_estimate=None,
        rank=n,
        convergence_reason=None,
        precision_history=(
            PrecisionStep(
                "exact rational elimination", None, bound, "rigorous_bound", True
            ),
        ),
        fallback=None,
        counts={"exact_eliminations": 1},
        warnings=warnings,
        scope=_SCOPE_LINEAR,
    )
    return CheckedLinearSolve(x, bound, evidence)


# --------------------------------------------------------------------------- #
# Nonlinear least squares.
# --------------------------------------------------------------------------- #
