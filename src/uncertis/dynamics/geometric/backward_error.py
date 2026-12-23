"""The Hamiltonian that a symplectic method really follows.

A composition of kicks and drifts is a product of exact flows. The formula of
Baker, Campbell and Hausdorff writes the product as a single flow, that of a
modified Hamiltonian ``H + h^r H_r + ...``. Its terms are nested Poisson brackets
of ``T`` and ``V`` ([EQ-GEO-BEA-001]). They are formed here on the recorded
program of the Hamiltonian, so the result is an ordinary Hamiltonian system that
can be evaluated, differentiated and integrated.

Main entry points:
    ``modified_hamiltonian``: the truncated modified Hamiltonian of a method.

Assumptions:
    ``H = T(p) + V(q)`` with as many derivatives as brackets are taken.

Common pitfalls:
    - The series does not converge in general. For a small enough step the first
      terms describe the method up to an error of the next power of the step; a
      longer series is not always better.

References:
    [EQ-GEO-BEA-001], [REF-HAIRER-LUBICH-WANNER-2006].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.geometric.hamiltonian import (
    SYMPLECTIC_METHODS,
    HamiltonianSystem,
)
from uncertis.numerics.autodiff.graph import (
    ExpressionGraph,
    Program,
    trace_program,
)

__all__ = ["modified_hamiltonian"]

# A polynomial in the two letters T and V that do not commute.
Words = dict[str, float]


@_equation("EQ-GEO-BEA-001")
def _times(a: Mapping[str, float], b: Mapping[str, float], longest: int) -> Words:
    """Return the product of two polynomials in the letters, truncated.

    References:
        [EQ-GEO-BEA-001]. Words are joined, longer ones are dropped.

    """
    total: Words = {}
    for left, x in a.items():
        for right, y in b.items():
            if len(left) + len(right) <= longest:
                word = left + right
                total[word] = total.get(word, 0.0) + x * y
    return total


@_equation("EQ-GEO-BEA-001")
def _logarithm(weights: Sequence[float], longest: int) -> Words:
    """Return the logarithm of a composition of Verlet steps.

    Equation:
        [EQ-GEO-BEA-001].

    References:
        [EQ-GEO-BEA-001]. ``log(1 + X) = X - X^2/2 + ...`` is summed.

    """
    product: Words = {"": 1.0}
    for w in weights:
        for letter, size in (("V", 0.5 * w), ("T", w), ("V", 0.5 * w)):
            factor = {
                letter * k: size**k / math.factorial(k) for k in range(longest + 1)
            }
            product = _times(product, factor, longest)
    product[""] = 0.0
    total: Words = {}
    power: Words = {"": 1.0}
    for k in range(1, longest + 1):
        power = _times(power, product, longest)
        for word, value in power.items():
            total[word] = total.get(word, 0.0) - (-1.0) ** k / k * value
    return total


@_equation("EQ-GEO-BEA-001")
def _bracket(
    graph: ExpressionGraph, left: Sequence[int], right: Sequence[int]
) -> int:
    """Return the node of the Poisson bracket of two functions.

    Args:
        graph: The recording.
        left: Nodes of the gradient of the first function.
        right: Nodes of the gradient of the second one.

    References:
        [EQ-GEO-BEA-001]. ``sum f_q g_p - f_p g_q`` is recorded.

    """
    degrees = len(left) // 2
    total = graph.constant(0)
    for i in range(degrees):
        j = degrees + i
        total = graph.add(total, graph.mul(left[i], right[j]))
        total = graph.sub(total, graph.mul(left[j], right[i]))
    return total


@_equation("EQ-GEO-BEA-001")
@_source("REF-HAIRER-LUBICH-WANNER-2006", where="Section IX.4", relation="background")
def modified_hamiltonian(
    system: HamiltonianSystem,
    *,
    step: float,
    method: str = "verlet",
    order: int = 4,
) -> HamiltonianSystem:
    """Return the truncated modified Hamiltonian of a symplectic method.

    The numerical solution of :func:`integrate_symplectic` keeps the energy of
    the result up to a term of size ``step^(order + 2)``, and lies on its exact
    flow up to an error of the same size.

    Args:
        system: A separable system.
        step: The step of the method.
        method: One of ``SYMPLECTIC_METHODS``.
        order: Highest power of the step that is kept: 2, 4 or 6.

    Returns:
        A Hamiltonian system, in general no longer separable.

    Raises:
        ValueError: If the system does not separate or an argument is unknown.

    Equation:
        [EQ-GEO-BEA-001].

    References:
        [EQ-GEO-BEA-001], [REF-HAIRER-LUBICH-WANNER-2006, Section IX.4].

    """
    if not system.separable:
        raise ValueError("the Hamiltonian is not of the form T(p) + V(q)")
    if method not in SYMPLECTIC_METHODS:
        raise ValueError(f"method must be one of {sorted(SYMPLECTIC_METHODS)}")
    if order not in (2, 4, 6):
        raise ValueError("order must be 2, 4 or 6")
    d = system.degrees
    words = _logarithm(SYMPLECTIC_METHODS[method][1], order + 1)
    recorded = trace_program(lambda z: system.program.evaluate(z)[0], 2 * d)
    graph = recorded.graph
    slope = graph.adjoints(recorded.outputs[0], 2 * d)
    blank = [graph.constant(0)] * d
    # H_p depends on p only and H_q on q only: the gradients of T and V.
    letters = {"T": [*blank, *slope[d:]], "V": [*slope[:d], *blank]}
    known: dict[str, int] = {}

    @_equation("EQ-GEO-BEA-001")
    def nested(word: str) -> int:
        """Return the node of ``{w1, {w2, ... {w_(n-1), w_n}}}``.

        References:
            [EQ-GEO-BEA-001]. Common tails are formed once.

        """
        if word not in known:
            tail = (
                letters[word[1]]
                if len(word) == 2
                else graph.adjoints(nested(word[1:]), 2 * d)
            )
            known[word] = _bracket(graph, letters[word[0]], tail)
        return known[word]

    total = recorded.outputs[0]
    for word, value in sorted(words.items(), key=lambda item: (len(item[0]), item)):
        size = len(word)
        if size >= 3 and word[-1] != word[-2] and abs(value) > 1e-14:
            factor = graph.constant(value * step ** (size - 1) / size)
            total = graph.add(total, graph.mul(factor, nested(word)))
    result = Program(graph, 2 * d, (total,), True)
    return HamiltonianSystem(lambda q, p: result.evaluate([*q, *p])[0], d)
