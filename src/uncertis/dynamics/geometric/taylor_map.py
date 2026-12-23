"""Taylor maps that keep the symplectic structure.

The final state of a motion is a function of the initial one. Its Taylor polynomial
moves a whole cloud of states, or its mean and covariance, without a further
integration. A general integrator gives a polynomial that slowly creates or destroys
volume in the phase space. When the steps of a symplectic method run on truncated
series instead of numbers, the polynomial satisfies ``M'(z)' J M'(z) = J`` for all terms
that it can represent, up to rounding and after any number of steps
([EQ-GEO-SYM-003]).

Main entry points:
    ``symplectic_map``: the :class:`~uncertis.numerics.TaylorMap` of a motion.
    ``symplectic_defect``: how far any Taylor map is from a symplectic one.

Assumptions:
    A Hamiltonian ``T(p) + V(q)`` and a constant step, as in
    :func:`~uncertis.dynamics.geometric.integrate_symplectic`.

Common pitfalls:
    - The map belongs to the integrator. Its structure is exact, its accuracy is that
      of the step.
    - A polynomial is a local statement. Compare two orders before it is used at a
      distance from its centre; there the omitted terms also break the structure.

References:
    [EQ-GEO-SYM-003], [REF-BERZ-1999], [REF-HAIRER-LUBICH-WANNER-2006].

"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.dynamics.geometric.hamiltonian import (
    HamiltonianSystem,
    joined_kicks,
    splitting_weights,
)
from uncertis.numerics.differential_algebra import (
    DEFAULT_MAX_COEFFICIENTS,
    MonomialBasis,
    TaylorMap,
    TruncatedSeries,
    monomial_basis,
)

__all__ = ["symplectic_defect", "symplectic_map"]


@_equation("EQ-GEO-SYM-003")
@_source("REF-BERZ-1999", where=None, relation="background")
@_source("REF-HAIRER-LUBICH-WANNER-2006", where=None, relation="background")
def symplectic_map(
    system: HamiltonianSystem,
    coordinates: Sequence[float],
    momenta: Sequence[float],
    *,
    step: float,
    count: int,
    order: int = 3,
    method: str = "suzuki4",
    max_coefficients: int = DEFAULT_MAX_COEFFICIENTS,
) -> TaylorMap:
    """Return the Taylor map of a symplectic integration around one motion.

    Args:
        system: A system with ``H = T(p) + V(q)``.
        coordinates: Initial ``q`` of the motion in the centre.
        momenta: Its initial ``p``.
        step: The constant step; negative for backward time.
        count: Number of steps.
        order: Degree of the polynomials.
        method: As in :func:`~uncertis.dynamics.geometric.integrate_symplectic`.
        max_coefficients: Largest number of coefficients per series.

    Returns:
        The final ``(q, p)`` as polynomials in the deviations from the initial
        ``(q, p)``.

    Raises:
        ArithmeticError: If a coefficient stops being finite.
        ValueError: If the Hamiltonian does not separate, or an argument is out of
            range.

    Equation:
        [EQ-GEO-SYM-003].

    References:
        [EQ-GEO-SYM-003], [REF-BERZ-1999], [REF-HAIRER-LUBICH-WANNER-2006].

    """
    weights = splitting_weights(system, coordinates, momenta, step, method)
    kicks = joined_kicks(weights)
    d = system.degrees
    center = [float(v) for v in (*coordinates, *momenta)]
    basis = monomial_basis(
        2 * d, integer_at_least(order, "order"), max_coefficients=max_coefficients
    )
    state: list[Any] = [
        TruncatedSeries.variable(basis, i, value) for i, value in enumerate(center)
    ]
    q, p = state[:d], state[d:]
    velocity, slope = system.part(True), system.part(False)
    blank = [0.0] * d

    @_equation("EQ-GEO-SYM-003")
    def moved(old: Sequence[Any], factor: float, rates: Sequence[Any]) -> list[Any]:
        """Return the series after one kick or drift.

        References:
            [EQ-GEO-SYM-003]. One factor of the composition is applied.

        """
        return [a + factor * b for a, b in zip(old, rates, strict=True)]

    force = slope.evaluate([*q, *blank])
    for _ in range(integer_at_least(count, "count")):
        for kick, drift in zip(kicks, weights, strict=False):
            p = moved(p, -step * kick, force)
            q = moved(q, step * drift, velocity.evaluate([*blank, *p]))
            force = slope.evaluate([*q, *blank])
        p = moved(p, -step * kicks[-1], force)
    return TaylorMap(center, [*q, *p])


@_equation("EQ-GEO-SYM-003")
@_source("REF-BERZ-1999", where=None, relation="background")
def symplectic_defect(expansion: TaylorMap) -> float:
    """Return the largest relative coefficient of ``M'(z)' J M'(z) - J``.

    Every coefficient is a sum of products. The largest one of each degree is divided by
    the largest sum of the absolute values of such products, which is the size of the
    rounding errors times ``2**53``. For a map of the degree ``p`` the terms up to the
    degree ``p - 1`` are compared; the omitted terms of the map do not enter them.

    Args:
        expansion: A map from ``(q, p)`` to ``(q, p)``, for example from
            :func:`symplectic_map` or :func:`~uncertis.numerics.flow_expansion`.

    Returns:
        A number between zero and one; zero up to rounding for a symplectic map.

    Raises:
        ValueError: If the map does not have an even number of variables and as many
            components, or has the degree zero.

    Equation:
        [EQ-GEO-SYM-003].

    References:
        [EQ-GEO-SYM-003], [REF-BERZ-1999].

    """
    n = expansion.input_dimension
    if n % 2 or expansion.output_dimension != n or expansion.order < 1:
        raise ValueError(
            "the map must send (q, p) to (q, p) with a degree of one or more"
        )
    d = n // 2
    basis = monomial_basis(n, expansion.order - 1)
    rows = [
        [_derivative(part, j, basis) for j in range(n)] for part in expansion.components
    ]
    sizes = [[_positive(entry, basis) for entry in row] for row in rows]
    errors = [0.0] * expansion.order
    scales = [1.0] + [0.0] * (expansion.order - 1)
    for a in range(n):
        for b in range(a + 1, n):
            unit = 1.0 if b == a + d else 0.0
            total: Any = TruncatedSeries.constant(basis, -unit)
            size: Any = TruncatedSeries.constant(basis, unit)
            for i in range(d):
                q, p = rows[i], rows[i + d]
                total = total + q[a] * p[b] - p[a] * q[b]
                q, p = sizes[i], sizes[i + d]
                size = size + q[a] * p[b] + p[a] * q[b]
            for alpha, value in total.coefficients().items():
                errors[sum(alpha)] = max(errors[sum(alpha)], abs(float(value)))
            for alpha, value in size.coefficients().items():
                scales[sum(alpha)] = max(scales[sum(alpha)], float(value))
    return max(e / s if s else 0.0 for e, s in zip(errors, scales, strict=True))


@_equation("EQ-GEO-SYM-003")
def _positive(series: TruncatedSeries, basis: MonomialBasis) -> TruncatedSeries:
    """Return the series with the absolute values of the coefficients.

    References:
        [EQ-GEO-SYM-003]. The size of the products is measured with it.

    """
    terms: dict[Sequence[int], float | Fraction] = {
        alpha: abs(float(v)) for alpha, v in series.coefficients().items()
    }
    return TruncatedSeries(basis, terms or {(0,) * series.dimension: 0.0})


@_equation("EQ-GEO-SYM-003")
def _derivative(
    series: TruncatedSeries, variable: int, basis: MonomialBasis
) -> TruncatedSeries:
    """Return the derivative of a series by one variable in a basis of lower degree.

    References:
        [EQ-GEO-SYM-003]. The exponents are lowered.

    """
    terms: dict[Sequence[int], float | Fraction] = {}
    for alpha, value in series.coefficients().items():
        k = alpha[variable]
        if k:
            lower = (*alpha[:variable], k - 1, *alpha[variable + 1 :])
            terms[lower] = k * float(value)
    return TruncatedSeries(basis, terms or {(0,) * series.dimension: 0.0})
