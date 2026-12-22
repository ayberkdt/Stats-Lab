"""Exact derivative callables for a state-space model from dual numbers.

Experimental.

:class:`~uncertis.inverse.filtering.StateSpaceObservationModel` takes the model
objects ``F(theta)``, ``Q(theta)``, ``H(theta)``, ``R(theta)``, ``m_0(theta)``
and ``P_0(theta)`` as functions and, for each of them, an optional function
returning the exact derivatives with respect to every parameter; without one it
falls back to central differences. This module builds that second function from
the first. The model function is called once with the parameters replaced by
forward-mode dual numbers (:class:`~uncertis.numerics.Dual`) that carry one
seed direction per parameter; the tangent part of every entry of the returned
matrix is its exact partial derivative ([EQ-FILT-KF-006]). The model function
must be written with arithmetic operators and :data:`uncertis.numerics.admath`
so that the duals pass through it; a ``math`` function raises
:class:`~uncertis.numerics.AutodiffUnsupportedError`.

Common pitfalls:
    - The derivative is exact for the program that was run, up to rounding.
      A branch on a comparison of ``theta`` differentiates the branch taken.
    - An entry that does not depend on ``theta`` may be a plain float; its
      derivative is zero.
    - Nested duals (a second derivative inside the model function) are
      refused: the products here are first derivatives.

Layer: ``filtering`` (6); it uses the public dual numbers of
:mod:`uncertis.numerics`.

Guide: docs/foundations/engineering-infrastructure.md

References:
    [REF-GRIEWANK-WALTHER-2008, Chapter 3].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics import Dual
from uncertis.numerics.linalg import as_vector

__all__ = [
    "dual_matrix_derivatives",
    "dual_vector_derivatives",
]

MatrixFunction = Callable[[Sequence[float]], Sequence[Sequence[float]]]
VectorFunction = Callable[[Sequence[float]], Sequence[float]]


@_equation("EQ-FILT-KF-006")
def _seeds(theta: Sequence[float], count: int) -> list[Dual]:
    """Return the parameters as duals with one unit direction each.

    Args:
        theta: Parameter vector.
        count: Required length of ``theta``.

    Returns:
        ``p`` duals, the ``i``-th with value ``theta_i`` and tangent ``e_i``.

    Raises:
        ValueError: If ``theta`` has the wrong length or a non-finite entry.

    References:
        [EQ-FILT-KF-006]. No mathematical equation is evaluated.

    """
    values = as_vector(theta, name="theta")
    if len(values) != count:
        raise ValueError(f"theta must have length {count}")
    return [
        Dual(v, tuple(1.0 if j == i else 0.0 for j in range(count)), order=1)
        for i, v in enumerate(values)
    ]


@_equation("EQ-FILT-KF-006")
def _tangent(entry: object, count: int, name: str) -> tuple[float, ...]:
    """Return the ``p`` partial derivatives of one entry.

    Args:
        entry: A dual number or a plain real number.
        count: Number of parameters.
        name: Name used in error messages.

    Returns:
        The tangent of a first-order dual, or ``p`` zeros for a real number.

    Raises:
        ValueError: If the entry is a nested dual, has the wrong number of
            seed directions, or has a non-finite value or derivative.
        TypeError: If the entry is neither a real number nor a dual.

    References:
        [EQ-FILT-KF-006]. No mathematical equation is evaluated.

    """
    if isinstance(entry, Dual):
        if entry.order != 1:
            raise ValueError(f"{name} must not contain nested dual numbers")
        value = entry.value
        tangent = tuple(float(t) for t in entry.tangent)
        if not tangent:
            tangent = (0.0,) * count
        if len(tangent) != count:
            raise ValueError(f"{name} entry has {len(tangent)} seed directions")
        if not math.isfinite(float(value)) or not all(
            math.isfinite(t) for t in tangent
        ):
            raise ValueError(f"{name} entries and derivatives must be finite")
        return tangent
    if isinstance(entry, bool) or not isinstance(entry, int | float):
        raise TypeError(f"{name} entries must be real numbers or Dual")
    if not math.isfinite(entry):
        raise ValueError(f"{name} entries must be finite")
    return (0.0,) * count


@_equation("EQ-FILT-KF-006")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4 and pp. 35-37",
    review="equation_read",
    relation="background",
    note=(
        "Gives forward tangent propagation for vector-valued output, applied to "
        "the individual matrix entries."
    ),
)
@_scientific_method(
    "uncertis.dual_matrix_derivatives",
    operation="numerics.autodiff.forward_derivatives",
)
def dual_matrix_derivatives(
    function: MatrixFunction, n_parameters: int
) -> Callable[[Sequence[float]], tuple[tuple[tuple[float, ...], ...], ...]]:
    """Return the exact derivative function of a matrix-valued model object.

    Args:
        function: Parameter vector to matrix, written with arithmetic and
            :data:`uncertis.numerics.admath` so that duals pass through.
        n_parameters: Length ``p`` of the parameter vector.

    Returns:
        A function ``theta -> (dM/dtheta_1, ..., dM/dtheta_p)`` for the
        ``derivatives`` arguments of
        :class:`~uncertis.inverse.filtering.StateSpaceObservationModel`. One call of
        ``function`` per evaluation, whatever ``p``.

    Raises:
        ValueError: If ``n_parameters`` is not a positive integer.
        TypeError: Raised by the returned function if ``function`` uses a
            routine that cannot take a dual number.

    Equation:
        [EQ-FILT-KF-006].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    if (
        isinstance(n_parameters, bool)
        or not isinstance(n_parameters, int)
        or n_parameters < 1
    ):
        raise ValueError("n_parameters must be a positive integer")

    def derivatives(
        theta: Sequence[float],
    ) -> tuple[tuple[tuple[float, ...], ...], ...]:
        """Return the matrices ``dM / dtheta_i`` at one parameter value.

        Args:
            theta: Parameter vector.

        Returns:
            ``p`` matrices of the shape of ``function(theta)``.

        Raises:
            ValueError: If the rows are ragged or an entry is not finite.

        Equation:
            [EQ-FILT-KF-006].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        matrix = function(cast("Sequence[float]", _seeds(theta, n_parameters)))
        rows = [list(row) for row in matrix]
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("matrix function must return a non-empty rectangle")
        tangents = [
            [_tangent(entry, n_parameters, "matrix function") for entry in row]
            for row in rows
        ]
        return tuple(
            tuple(
                tuple(tangents[r][c][i] for c in range(len(rows[0])))
                for r in range(len(rows))
            )
            for i in range(n_parameters)
        )

    return derivatives


@_equation("EQ-FILT-KF-006")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4 and pp. 35-37",
    review="equation_read",
    relation="background",
    note=(
        "Gives forward propagation of a seed through a vector-valued output to "
        "compute its derivative."
    ),
)
@_scientific_method(
    "uncertis.dual_vector_derivatives",
    operation="numerics.autodiff.forward_derivatives",
)
def dual_vector_derivatives(
    function: VectorFunction, n_parameters: int
) -> Callable[[Sequence[float]], tuple[tuple[float, ...], ...]]:
    """Return the exact derivative function of a vector-valued model object.

    Args:
        function: Parameter vector to vector, written with arithmetic and
            :data:`uncertis.numerics.admath`.
        n_parameters: Length ``p`` of the parameter vector.

    Returns:
        A function ``theta -> (dv/dtheta_1, ..., dv/dtheta_p)`` for the
        ``initial_mean_derivatives`` argument of
        :class:`~uncertis.inverse.filtering.StateSpaceObservationModel`.

    Raises:
        ValueError: If ``n_parameters`` is not a positive integer.
        TypeError: Raised by the returned function if ``function`` uses a
            routine that cannot take a dual number.

    Equation:
        [EQ-FILT-KF-006].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    if (
        isinstance(n_parameters, bool)
        or not isinstance(n_parameters, int)
        or n_parameters < 1
    ):
        raise ValueError("n_parameters must be a positive integer")

    def derivatives(theta: Sequence[float]) -> tuple[tuple[float, ...], ...]:
        """Return the vectors ``dv / dtheta_i`` at one parameter value.

        Args:
            theta: Parameter vector.

        Returns:
            ``p`` vectors of the length of ``function(theta)``.

        Raises:
            ValueError: If the vector is empty or an entry is not finite.

        Equation:
            [EQ-FILT-KF-006].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        vector = list(function(cast("Sequence[float]", _seeds(theta, n_parameters))))
        if not vector:
            raise ValueError("vector function must return a non-empty vector")
        tangents = [
            _tangent(entry, n_parameters, "vector function") for entry in vector
        ]
        return tuple(
            tuple(tangents[k][i] for k in range(len(vector)))
            for i in range(n_parameters)
        )

    return derivatives
