"""Derivative products without forming a Jacobian, and a strict kink policy.

Three matrix-free products of a vector function ``F`` (or a scalar ``f``) at a
point ``x``, each returned in a small immutable record that also states the
method and the work done:

``jacobian_vector_product``
    ``J(x) v``, by **one forward pass** with the single-tangent seeds
    ``x_i + v_i eps`` (:class:`~uncertis.numerics.Dual`); no Jacobian and no
    tape are built, and the cost is a small multiple of one evaluation
    whatever the dimension [EQ-AD-PROD-001].
``value_and_vjp``
    ``F(x)`` and ``J(x)' w`` from one recording and one reverse sweep
    (:func:`~uncertis.numerics.vector_jacobian_product`, called unchanged)
    [EQ-AD-REVERSE-001].
``value_and_hvp``
    ``f(x)`` and ``H(x) v`` from one forward-over-reverse sweep
    (:func:`~uncertis.numerics.hessian_vector_product`, called unchanged)
    [EQ-AD-FOR-001].

Strict kink policy
    :func:`strict_kinks` is a context manager under which ``abs`` at exactly 0
    and ``hypot`` at the origin raise
    :class:`~uncertis.numerics.NonDifferentiableError` in forward mode and in
    reverse mode, instead of returning the convention "derivative 0"
    [EQ-AD-PROD-002]. The switch is a context variable, never a global flag,
    and it is restored on exit even after an exception. A thread started
    inside the block starts with an empty context and does not see it (unless
    the interpreter copies the context into new threads); an ``asyncio`` task
    created inside the block inherits it; a generator suspended inside the
    block keeps it on while the caller runs; leaving the block from a
    different context raises ``ValueError`` and leaves it on. Outside the
    context nothing changes. ``admath`` and the variables define no ``max``,
    ``min``, ``sign`` or clipping function, so ``abs`` and ``hypot`` are the
    only primitives the policy covers. Not detected: Python's built-in
    ``max`` and ``min`` (``max(x, -x)`` is ``|x|`` and returns a tie
    convention at 0), a comparison such as ``if v > 0`` (which selects a
    branch and differentiates the branch taken), and ``0.0 ** v`` at
    ``v = 0`` (discontinuous; both modes return 0).

Assumptions:
    The function is written with arithmetic operators, comparisons, ``abs``
    and :class:`~uncertis.numerics.admath`, so that duals and tape variables
    pass through it; otherwise :class:`~uncertis.numerics.AutodiffUnsupportedError`
    is raised by the underlying drivers. The products are exact derivatives of
    the program that was run, up to rounding, not finite-difference
    approximations.

Common pitfalls:
    - ``function_evaluations`` counts calls of the user function, not
      elementary operations; a reverse sweep is counted separately in
      ``backward_sweeps``.
    - Under ``strict_kinks`` only ``abs`` and ``hypot`` at exactly the kink
      raise; the built-in ``max``/``min``, branches on comparisons and
      ``0.0 ** v`` at 0 are not detected, and a NaN argument is not a kink.
    - ``strict_kinks`` is a context variable: a ``with`` block that contains
      ``yield`` in a generator keeps the policy on in the caller.

Experimental (unreleased; ADR-0343).

References:
    [REF-GRIEWANK-WALTHER-2008, Chapters 3 and 14], [REF-PEARLMUTTER-1994],
    [REF-BAYDIN-ETAL-2018, Section 3.2].

"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real
from uncertis.numerics.autodiff._kink_policy import _STRICT_KINKS
from uncertis.numerics.autodiff.forward import (
    Dual,
    _differentiation,
    _directional_seeds,
    _first_order,
    _point,
    _primal,
)
from uncertis.numerics.autodiff.reverse import (
    ReverseVariable,
    hessian_vector_product,
    vector_jacobian_product,
)

__all__ = [
    "DerivativeProduct",
    "jacobian_vector_product",
    "strict_kinks",
    "value_and_hvp",
    "value_and_vjp",
]

_KINDS = ("jvp", "vjp", "hvp")


@dataclass(frozen=True, slots=True)
class DerivativeProduct:
    """One matrix-free derivative product with the work that produced it.

    Attributes:
        kind: ``"jvp"`` (``J v``), ``"vjp"`` (``J' w``) or ``"hvp"``
            (``H v``).
        method: Plain-language name of the algorithm that ran.
        value: Function value at ``x``: a float for a scalar function
            (``"hvp"``) and a tuple of floats for a vector function.
        product: The product, as a tuple of floats (length ``d`` for
            ``"vjp"`` and ``"hvp"``, the number of outputs for ``"jvp"``).
        function_evaluations: Calls of the user function.
        backward_sweeps: Reverse sweeps over the recorded tape (0 for the
            forward product, and for a scalar function whose output does not
            depend on ``x``; the vector-Jacobian driver always sweeps once).

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation is
        evaluated.

    """

    kind: str
    method: str
    value: float | tuple[float, ...]
    product: tuple[float, ...]
    function_evaluations: int
    backward_sweeps: int

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __post_init__(self) -> None:
        """Reject an unknown product kind.

        Raises:
            ValueError: If ``kind`` is not ``"jvp"``, ``"vjp"`` or ``"hvp"``.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {self.kind!r}")


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _real_vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Validate a finite real sequence (``direction`` or ``cotangent``).

    Raises:
        TypeError: If ``values`` is not a sequence of real numbers.
        ValueError: If an entry is not finite.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    return tuple(
        require_finite_real(v, name=f"{name}[{i}]") for i, v in enumerate(values)
    )


@_equation("EQ-AD-PROD-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4 and p. 37",
    review="equation_read",
    relation="background",
    note=(
        "Gives the one-seed forward evaluation of a primal and its "
        "Jacobian-vector product."
    ),
)
@_scientific_method(
    "uncertis.jacobian_vector_product", operation="numerics.autodiff.derivative_product"
)
def jacobian_vector_product(
    function: Callable[[tuple[Dual, ...]], Sequence[float | Dual]],
    x: Sequence[float],
    direction: Sequence[float],
) -> DerivativeProduct:
    """Return ``F(x)`` and ``J(x) v`` from one forward pass.

    The function is called **once** with the seeds ``x_i + v_i eps``, one
    tangent in total. The tangent of output ``k`` is ``(J v)_k``, so the
    Jacobian is never built and the work does not grow with the number of
    inputs beyond the cost of the one evaluation on dual numbers.

    Args:
        function: Function of a tuple of numbers returning a sequence of
            numbers or duals, written with operators and ``admath``.
        x: Finite evaluation point of dimension ``d``.
        direction: Direction ``v`` of the same length.

    Returns:
        A :class:`DerivativeProduct` with ``kind="jvp"``, ``value = F(x)``
        and ``product = J v``; ``function_evaluations`` is 1.

    Raises:
        ValueError: If ``direction`` has the wrong length or is not finite.
        TypeError: If the function does not return a sequence of numbers.
        AutodiffUnsupportedError: If the function does not support duals.
        NonDifferentiableError: Under :func:`strict_kinks`, at ``abs`` or
            ``hypot`` at a kink.

    Equation:
        [EQ-AD-PROD-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    point = _point(x)
    vector = _point(direction, "direction")
    if len(vector) != len(point):
        raise ValueError("direction must have the same length as x")
    seeds = _directional_seeds(point, [(v,) for v in vector])
    with _differentiation(seeds[0].order):
        outputs = function(seeds)
    if isinstance(outputs, str | bytes) or not isinstance(outputs, Sequence):
        raise TypeError("function must return a sequence")
    pairs = [_first_order(item, 1, seeds[0].order) for item in outputs]
    return DerivativeProduct(
        kind="jvp",
        method="forward mode, one dual tangent",
        value=tuple(value for value, _ in pairs),
        product=tuple(tangent[0] for _, tangent in pairs),
        function_evaluations=1,
        backward_sweeps=0,
    )


@_equation("EQ-AD-REVERSE-001")
@_source("REF-BAYDIN-ETAL-2018", where="Section 3.2", relation="background")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-41",
    review="equation_read",
    relation="background",
    note=(
        "Gives the reverse weighted-output derivative and accumulation through "
        "the recorded operations."
    ),
)
@_scientific_method(
    "uncertis.value_and_vjp", operation="numerics.autodiff.derivative_product"
)
def value_and_vjp(
    function: Callable[[tuple[ReverseVariable, ...]], Sequence[object]],
    x: Sequence[float],
    cotangent: Sequence[float],
) -> DerivativeProduct:
    """Return ``F(x)`` and ``J(x)' w`` from one recording and one sweep.

    A thin wrapper of :func:`~uncertis.numerics.vector_jacobian_product`,
    which is called unchanged; the wrapper only reads the primal values of
    the outputs the recording produced, so no extra evaluation is made.

    Args:
        function: Function returning a sequence of numbers or variables.
        x: Finite evaluation point of dimension ``d``.
        cotangent: Weights ``w``, one per output.

    Returns:
        A :class:`DerivativeProduct` with ``kind="vjp"``, ``value = F(x)``
        and ``product = J' w``; one function evaluation and one sweep.

    Raises:
        ValueError: If ``cotangent`` does not match the number of outputs or
            is not finite.
        TypeError: If the function does not return a sequence.
        AutodiffUnsupportedError: If the function does not support reverse
            variables.
        NonDifferentiableError: At a point with an unbounded derivative
            (``sqrt(0)``) in any mode, and at a kink under
            :func:`strict_kinks`.

    Equation:
        [EQ-AD-REVERSE-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-BAYDIN-ETAL-2018,
        Section 3.2].

    """
    _real_vector(cotangent, "cotangent")
    seen: list[Sequence[object]] = []

    def recorded(variables: tuple[ReverseVariable, ...]) -> Sequence[object]:
        """Call the user function and keep its outputs.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        outputs = function(variables)
        seen.append(outputs)
        return outputs

    product = vector_jacobian_product(recorded, x, cotangent)
    return DerivativeProduct(
        kind="vjp",
        method="reverse mode, one recording and one sweep",
        value=tuple(float(cast(float, _primal(item))) for item in seen[0]),
        product=product,
        function_evaluations=len(seen),
        backward_sweeps=1,
    )


@_equation("EQ-AD-FOR-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 5.3, Table 5.6 and Eq. (5.12)",
    review="equation_read",
    relation="background",
    note="Gives the tangent of a reverse adjoint for a Hessian-vector product.",
)
@_source("REF-PEARLMUTTER-1994", where=None, relation="background")
@_scientific_method(
    "uncertis.value_and_hvp", operation="numerics.autodiff.derivative_product"
)
def value_and_hvp(
    function: Callable[[tuple[ReverseVariable, ...]], object],
    x: Sequence[float],
    direction: Sequence[float],
) -> DerivativeProduct:
    """Return ``f(x)`` and ``H(x) v`` of a scalar function (at most one sweep).

    A thin wrapper of :func:`~uncertis.numerics.hessian_vector_product`,
    called unchanged; the wrapper reads the primal value of the output the
    recording produced. The Hessian is never formed.

    Args:
        function: Scalar function written with operators and ``admath``.
        x: Finite evaluation point.
        direction: Vector ``v`` of the same length as ``x``.

    Returns:
        A :class:`DerivativeProduct` with ``kind="hvp"``, ``value = f(x)``
        and ``product = H v``; one function evaluation and at most one
        sweep (none when the output does not depend on ``x``).

    Raises:
        ValueError: If ``direction`` has the wrong length or is not finite.
        AutodiffUnsupportedError: If the function does not support reverse
            variables.
        NonDifferentiableError: At a point with an unbounded derivative
            (``x ** 0.5`` at 0), and at a kink under :func:`strict_kinks`.
            ``admath.sqrt`` at 0 raises ``ZeroDivisionError`` here, because
            the recording runs on duals.

    Equation:
        [EQ-AD-FOR-001].

    References:
        [REF-PEARLMUTTER-1994], [REF-GRIEWANK-WALTHER-2008, Chapter 5].

    """
    seen: list[object] = []

    def recorded(variables: tuple[ReverseVariable, ...]) -> object:
        """Call the user function and keep its output.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        output = function(variables)
        seen.append(output)
        return output

    product = hessian_vector_product(recorded, x, direction)
    return DerivativeProduct(
        kind="hvp",
        method="forward over reverse, one recording and at most one sweep",
        value=float(cast(float, _primal(seen[0]))),
        product=product,
        function_evaluations=len(seen),
        # the driver sweeps only when the output depends on the inputs
        backward_sweeps=1 if isinstance(seen[0], ReverseVariable) else 0,
    )


@_equation("EQ-AD-PROD-002")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Chapter 14",
    review="locator_checked",
    relation="background",
    note=(
        "The chapter concerns nonsmooth differentiation. No passage was accessible "
        "that supported raising Python exceptions for both of these kinks. Locator "
        "read in the archived copy saved by hand."
    ),
)
@contextmanager
def strict_kinks() -> Iterator[None]:
    """Make ``abs`` at 0 and ``hypot`` at the origin raise instead of return 0.

    Inside the ``with`` block, forward mode (:class:`~uncertis.numerics.Dual`)
    and reverse mode (:class:`~uncertis.numerics.ReverseVariable`) raise
    :class:`~uncertis.numerics.NonDifferentiableError` when ``abs`` is
    evaluated at exactly 0 or ``hypot`` at all-zero coordinates, where the
    default policy returns the convention "derivative 0". The previous policy
    is restored when the block ends, also after an exception, and blocks may
    be nested. The switch is a context variable: a thread started inside the
    block starts with an empty context and does not see it (unless the
    interpreter copies the context into new threads), an ``asyncio`` task
    created inside the block inherits it, a generator suspended inside the
    block keeps it on in the caller, and leaving the block from a different
    context raises ``ValueError`` and leaves it on. A NaN argument is not a
    kink and does not raise.

    Yields:
        ``None``.

    Raises:
        NonDifferentiableError: From inside the block, at a kink.

    Equation:
        [EQ-AD-PROD-002].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 14].

    """
    token = _STRICT_KINKS.set(True)
    try:
        yield
    finally:
        _STRICT_KINKS.reset(token)
