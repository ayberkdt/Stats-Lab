"""Rotations, poses and extended poses with their exponential maps.

A group element says how a body is turned and moved; a vector of the Lie algebra is a
velocity. The exponential map follows a constant velocity for the time one. Every group
here has it in closed form, together with its inverse, the adjoint matrix, which moves a
velocity from the body to the base, and the Jacobian of the exponential map
([EQ-LIE-GROUP-001], [EQ-LIE-GROUP-002]).

All functions accept dual numbers and power series, so derivatives of whole programs
with rotations are exact.

====================  ===========================  ==================================
group                 stored numbers               vector of the algebra
====================  ===========================  ==================================
``SO2``               cosine, sine                 angle
``SE2``               cosine, sine, position       angle, velocity
``SO3``               unit quaternion (w, x, y, z) rotation vector
``SE3``               quaternion, position         rotation vector, velocity
``SE23``              quaternion, velocity,        rotation vector, change of the
                      position                     velocity, change of the position
``Translations(n)``   ``n`` numbers                ``n`` numbers
``DirectProduct``     all numbers in one row       all vectors in one row
====================  ===========================  ==================================

Main entry points:
    ``SO2``, ``SO3``, ``SE2``, ``SE3``, ``SE23``: the groups that are used most.
    ``Rotations``, ``PlanarMotions``, ``SpatialMotions``, ``Translations``,
    ``DirectProduct``: the classes behind them.
    ``GroupElement``: an element with ``@``, ``inverse``, ``log``, ``act``.

Assumptions:
    Elements act from the left: ``(a @ b).act(p) = a.act(b.act(p))``. Rotations come
    first in every vector.

Common pitfalls:
    - Some books put the translation before the rotation. Covariance matrices then have
      their blocks in another order.
    - At a rotation by 180 degrees the logarithm has two values. ``log`` raises
      :class:`CutLocusError`, which carries both.
    - ``exp(x) @ exp(y)`` is not ``exp(x + y)``.

References:
    [EQ-LIE-GROUP-001], [EQ-LIE-GROUP-002], [EQ-LIE-GROUP-003], [EQ-LIE-ANGLE-001],
    [REF-SOLA-ETAL-2018], [REF-BARFOOT-2024], [REF-CHIRIKJIAN-2012].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, non_negative_real
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics import admath
from uncertis.numerics.lie._angles import angle_factor, cosine_family, half_cotangent
from uncertis.numerics.lie.algebra import LieAlgebra
from uncertis.numerics.lie.families import named_algebra

__all__ = [
    "SE2",
    "SE3",
    "SE23",
    "SO2",
    "SO3",
    "CutLocusError",
    "DirectProduct",
    "GroupElement",
    "LieGroup",
    "PlanarMotions",
    "Rotations",
    "SpatialMotions",
    "Translations",
]

Numbers = Sequence[Any]
Matrix = tuple[tuple[Any, ...], ...]

# Below this ratio to the length the sign of the scalar part of a quaternion is noise.
_CUT = 4.0 * 2.0**-52
_UNIT_TOLERANCE = 1e-9


class CutLocusError(ValueError):
    """The logarithm has two values, because the rotation is a half turn.

    Args:
        message: What happened.
        first: One of the two vectors.
        second: The other one.

    References:
        [EQ-LIE-GROUP-003], [REF-SOLA-ETAL-2018].

    """

    @_equation("EQ-LIE-GROUP-003")
    def __init__(
        self, message: str, first: tuple[Any, ...], second: tuple[Any, ...]
    ) -> None:
        """Keep both values.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        super().__init__(message)
        self.first = first
        self.second = second


@dataclass(frozen=True)
class GroupElement:
    """An element of a Lie group.

    Args:
        group: The group.
        data: The stored numbers; see the table of the module.

    References:
        [EQ-LIE-GROUP-001], [REF-SOLA-ETAL-2018].

    """

    group: LieGroup
    data: tuple[Any, ...]

    @_equation("EQ-LIE-GROUP-001")
    def __matmul__(self, other: GroupElement) -> GroupElement:
        """Return the product: first ``other``, then this element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        if not isinstance(other, GroupElement):
            return NotImplemented
        if other.group != self.group:
            raise ValueError("the elements belong to different groups")
        return GroupElement(self.group, self.group._multiplied(self.data, other.data))

    @_equation("EQ-LIE-GROUP-001")
    def inverse(self) -> GroupElement:
        """Return the element that undoes this one.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return GroupElement(self.group, self.group._inverted(self.data))

    @_equation("EQ-LIE-GROUP-003")
    @_source("REF-SOLA-ETAL-2018", where=None, relation="background")
    def log(self) -> tuple[Any, ...]:
        """Return the shortest vector ``v`` with ``exp(v)`` equal to this element.

        Raises:
            CutLocusError: If there are two, because the rotation is a half turn.

        References:
            [EQ-LIE-GROUP-003], [REF-SOLA-ETAL-2018].

        """
        return self.group._logarithm(self.data)

    @_equation("EQ-LIE-GROUP-003")
    def logs(self, turns: int = 1) -> tuple[tuple[Any, ...], ...]:
        """Return several vectors ``v`` with ``exp(v)`` equal to this element.

        They differ by full turns about the same axis. The first one is that of
        :meth:`log`, except at a half turn, where one of both comes first.

        Args:
            turns: Largest number of full turns that are added or taken away.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        if turns < 0:
            raise ValueError("the number of turns must not be negative")
        return self.group._logarithms(self.data, turns)

    @_equation("EQ-LIE-GROUP-002")
    @_source("REF-SOLA-ETAL-2018", where=None, relation="background")
    def adjoint(self) -> Matrix:
        """Return the matrix ``Ad`` with ``a exp(v) a^(-1) = exp(Ad v)``.

        References:
            [EQ-LIE-GROUP-002], [REF-SOLA-ETAL-2018].

        """
        return self.group._adjoint(self.data)

    @_equation("EQ-LIE-GROUP-001")
    def act(self, point: Numbers) -> tuple[Any, ...]:
        """Return a point of the body in the base frame.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return self.group._acting(self.data, point)

    @_equation("EQ-LIE-GROUP-001")
    def matrix(self) -> Matrix:
        """Return the element as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return self.group._as_matrix(self.data)

    @_equation("EQ-LIE-GROUP-001")
    def between(self, other: GroupElement) -> GroupElement:
        """Return ``a^(-1) b``, the other element as seen from this one.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return self.inverse() @ other

    @_equation("EQ-LIE-GROUP-001")
    def plus(self, vector: Numbers) -> GroupElement:
        """Return ``a exp(v)``: a step with a velocity that is given in the body.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return self @ self.group.exp(vector)

    @_equation("EQ-LIE-GROUP-003")
    def minus(self, other: GroupElement) -> tuple[Any, ...]:
        """Return ``log(b^(-1) a)``, the step that leads from ``b`` to this element.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        return other.between(self).log()


class LieGroup:
    """What all groups of this module have in common.

    A new group needs the methods with a leading underscore.

    References:
        [EQ-LIE-GROUP-001], [EQ-LIE-GROUP-002], [REF-SOLA-ETAL-2018].

    """

    name: str
    dimension: int
    size: int

    @_equation("EQ-LIE-GROUP-001")
    def __repr__(self) -> str:
        """Return the name.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        return self.name

    @_equation("EQ-LIE-GROUP-001")
    def __eq__(self, other: object) -> bool:
        """Compare the names, which determine the group.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        return isinstance(other, LieGroup) and other.name == self.name

    @_equation("EQ-LIE-GROUP-001")
    def __hash__(self) -> int:
        """Return the hash of the name.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        return hash(self.name)

    @cached_property
    @_equation("EQ-LIE-ALG-001")
    def algebra(self) -> LieAlgebra:
        """Return the Lie algebra with exact brackets, in the order of the vectors.

        References:
            [EQ-LIE-ALG-001]. No equation is evaluated.

        """
        return self._algebra()

    @_equation("EQ-LIE-GROUP-001")
    def identity(self) -> GroupElement:
        """Return the element that changes nothing.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        return self.exp((0.0,) * self.dimension)

    @_equation("EQ-LIE-GROUP-001")
    @_source("REF-SOLA-ETAL-2018", where=None, relation="background")
    def exp(self, vector: Numbers) -> GroupElement:
        """Return the element that is reached with a constant velocity after time one.

        References:
            [EQ-LIE-GROUP-001], [REF-SOLA-ETAL-2018].

        """
        return GroupElement(self, self._exponential(self._vector(vector)))

    @_equation("EQ-LIE-GROUP-001")
    def element(self, data: Numbers) -> GroupElement:
        """Return an element from its stored numbers.

        The rotation is scaled to length one if it is close to it.

        Raises:
            ValueError: If the numbers do not belong to an element.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        if len(data) != self.size:
            raise ValueError(f"{self.name} stores {self.size} numbers")
        finite_entries(data, "the numbers of an element")
        return GroupElement(self, self._cleaned(tuple(data)))

    @_equation("EQ-LIE-ALG-001")
    def bracket(self, x: Numbers, y: Numbers) -> tuple[Any, ...]:
        """Return the bracket of two vectors.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        return _applied(self.small_adjoint(x), self._vector(y))

    @_equation("EQ-LIE-GROUP-002")
    @_source("REF-SOLA-ETAL-2018", where=None, relation="background")
    def small_adjoint(self, vector: Numbers) -> Matrix:
        """Return the matrix of ``y -> [x, y]``.

        References:
            [EQ-LIE-GROUP-002], [REF-SOLA-ETAL-2018].

        """
        return self._small_adjoint(self._vector(vector))

    @_equation("EQ-LIE-GROUP-002")
    @_source("REF-BARFOOT-2024", where=None, relation="background")
    def left_jacobian(self, vector: Numbers) -> Matrix:
        """Return ``J`` with ``exp(v + d) = exp(J d) exp(v)`` for small ``d``.

        References:
            [EQ-LIE-GROUP-002], [REF-BARFOOT-2024].

        """
        return self._jacobian(self._vector(vector))

    @_equation("EQ-LIE-GROUP-002")
    @_source("REF-BARFOOT-2024", where=None, relation="background")
    def right_jacobian(self, vector: Numbers) -> Matrix:
        """Return ``J`` with ``exp(v + d) = exp(v) exp(J d)`` for small ``d``.

        References:
            [EQ-LIE-GROUP-002], [REF-BARFOOT-2024].

        """
        return self._jacobian(tuple(-v for v in self._vector(vector)))

    @_equation("EQ-LIE-GROUP-002")
    @_source("REF-BARFOOT-2024", where=None, relation="background")
    def inverse_left_jacobian(self, vector: Numbers) -> Matrix:
        """Return the inverse of :meth:`left_jacobian`.

        Raises:
            ValueError: If the angle is a full turn, where the Jacobian is singular.

        References:
            [EQ-LIE-GROUP-002], [REF-BARFOOT-2024].

        """
        return self._inverse_jacobian(self._vector(vector))

    @_equation("EQ-LIE-GROUP-002")
    @_source("REF-BARFOOT-2024", where=None, relation="background")
    def inverse_right_jacobian(self, vector: Numbers) -> Matrix:
        """Return the inverse of :meth:`right_jacobian`.

        Raises:
            ValueError: If the angle is a full turn, where the Jacobian is singular.

        References:
            [EQ-LIE-GROUP-002], [REF-BARFOOT-2024].

        """
        return self._inverse_jacobian(tuple(-v for v in self._vector(vector)))

    @_equation("EQ-LIE-GROUP-002")
    @_source("REF-CHIRIKJIAN-2012", where=None, relation="background")
    def jacobian_determinant(self, vector: Numbers) -> Any:
        """Return the determinant of both Jacobians, the change of volume of ``exp``.

        References:
            [EQ-LIE-GROUP-002], [REF-CHIRIKJIAN-2012].

        """
        return self._determinant(self._vector(vector))

    @_equation("EQ-LIE-GROUP-001")
    def hat(self, vector: Numbers) -> Matrix:
        """Return a vector of the algebra as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        entries = self._vector(vector)
        matrices = self.algebra.matrices or ()
        size = len(matrices[0])
        return tuple(
            tuple(
                sum(
                    (
                        v * float(m[i][j])
                        for v, m in zip(entries, matrices, strict=True)
                        if m[i][j]
                    ),
                    0.0,
                )
                for j in range(size)
            )
            for i in range(size)
        )

    @_equation("EQ-LIE-GROUP-001")
    def _vector(self, vector: Numbers) -> tuple[Any, ...]:
        """Check the number of coordinates, and that floats are finite.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        if len(vector) != self.dimension:
            raise ValueError(f"a vector of {self.name} has {self.dimension} numbers")
        finite_entries(vector, "a vector")
        return tuple(vector)

    # The part that a group has to define.

    @_equation("EQ-LIE-ALG-001")
    def _algebra(self) -> LieAlgebra:
        """Return the Lie algebra.

        References:
            [EQ-LIE-ALG-001]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-001")
    def _multiplied(self, a: Numbers, b: Numbers) -> tuple[Any, ...]:
        """Return the product.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-001")
    def _inverted(self, a: Numbers) -> tuple[Any, ...]:
        """Return the inverse.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-001")
    def _exponential(self, v: tuple[Any, ...]) -> tuple[Any, ...]:
        """Return the exponential.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-003")
    def _logarithm(self, a: Numbers) -> tuple[Any, ...]:
        """Return the logarithm.

        References:
            [EQ-LIE-GROUP-003]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-002")
    def _adjoint(self, a: Numbers) -> Matrix:
        """Return the adjoint matrix of an element.

        References:
            [EQ-LIE-GROUP-002]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-002")
    def _small_adjoint(self, v: tuple[Any, ...]) -> Matrix:
        """Return the adjoint matrix of a vector.

        References:
            [EQ-LIE-GROUP-002]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-002")
    def _jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-002")
    def _inverse_jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the inverse of the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-001")
    def _as_matrix(self, a: Numbers) -> Matrix:
        """Return the element as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-001")
    def _acting(self, a: Numbers, point: Numbers) -> tuple[Any, ...]:
        """Return the image of a point.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-001")
    def _cleaned(self, data: tuple[Any, ...]) -> tuple[Any, ...]:
        """Check the numbers of an element.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-003")
    def _logarithms(self, a: Numbers, turns: int) -> tuple[tuple[Any, ...], ...]:
        """Return the logarithms with some full turns more or less.

        References:
            [EQ-LIE-GROUP-003]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-LIE-GROUP-002")
    def _determinant(self, v: tuple[Any, ...]) -> Any:
        """Return the determinant of the Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No equation is evaluated.

        """
        raise NotImplementedError


class SpatialMotions(LieGroup):
    """Rotations of the space together with ``vectors`` vectors that turn with them.

    ``vectors = 0`` gives the rotations, ``1`` the poses and ``2`` the extended poses of
    inertial navigation. The product is ``(R, x_i) (S, y_i) = (R S, x_i + R y_i)``.

    Args:
        vectors: Number of vectors.

    References:
        [EQ-LIE-GROUP-001], [EQ-LIE-GROUP-002], [REF-BARRAU-BONNABEL-2017].

    """

    @_equation("EQ-LIE-GROUP-001")
    def __init__(self, vectors: int) -> None:
        """Choose the number of vectors.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        if vectors < 0:
            raise ValueError("the number of vectors must not be negative")
        self.vectors = vectors
        self.name = {0: "SO(3)", 1: "SE(3)"}.get(vectors, f"SE_{vectors}(3)")
        self.dimension = 3 + 3 * vectors
        self.size = 4 + 3 * vectors

    @_equation("EQ-LIE-GROUP-001")
    @_source("REF-SHEPPERD-1978", where=None, relation="background")
    def from_matrix(
        self, rotation: Sequence[Numbers], *vectors: Numbers
    ) -> GroupElement:
        """Return the element with a rotation matrix and vectors.

        The nearest rotation is taken if the matrix is close to one.

        Raises:
            ValueError: If the matrix is not a rotation or a vector is missing.

        References:
            [EQ-LIE-GROUP-001], [REF-SHEPPERD-1978].

        """
        if len(vectors) != self.vectors or any(len(v) != 3 for v in vectors):
            raise ValueError(f"{self.name} needs {self.vectors} vectors of length 3")
        finite_entries(itertools.chain(*rotation, *vectors), "an element")
        q = _quaternion_of(rotation)
        return GroupElement(self, (*q, *(c for v in vectors for c in v)))

    @_equation("EQ-LIE-GROUP-001")
    @_source("REF-CHIRIKJIAN-2012", where=None, relation="background")
    def random(self, seed: int | RandomStream, scale: float = 1.0) -> GroupElement:
        """Return a random element: a uniform rotation and normal vectors.

        Args:
            seed: Seed or stream.
            scale: Standard deviation of the coordinates of the vectors.

        References:
            [EQ-LIE-GROUP-001], [REF-CHIRIKJIAN-2012].

        """
        non_negative_real(scale, "scale")
        gauss = resolve_stream(seed).generator().gauss
        q = tuple(gauss(0.0, 1.0) for _ in range(4))
        length = math.sqrt(sum(v * v for v in q))
        rest = tuple(gauss(0.0, scale) for _ in range(3 * self.vectors))
        return GroupElement(self, (*(v / length for v in q), *rest))

    @_equation("EQ-LIE-GROUP-001")
    def rotation(self, a: GroupElement) -> Matrix:
        """Return the rotation of an element as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return _rotation_matrix(a.data)

    @_equation("EQ-LIE-ALG-001")
    def _algebra(self) -> LieAlgebra:
        """Return the Lie algebra.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        return named_algebra("so(3)" if not self.vectors else f"se_{self.vectors}(3)")

    @_equation("EQ-LIE-GROUP-001")
    def _multiplied(self, a: Numbers, b: Numbers) -> tuple[Any, ...]:
        """Return the product of two elements.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        parts = list(_quaternion_product(a, b))
        for k in range(4, self.size, 3):
            turned = _turned(a, b[k : k + 3])
            parts += [x + y for x, y in zip(a[k : k + 3], turned, strict=True)]
        return tuple(parts)

    @_equation("EQ-LIE-GROUP-001")
    def _inverted(self, a: Numbers) -> tuple[Any, ...]:
        """Return the inverse of an element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        back = (a[0], -a[1], -a[2], -a[3])
        parts = list(back)
        for k in range(4, self.size, 3):
            parts += [-v for v in _turned(back, a[k : k + 3])]
        return tuple(parts)

    @_equation("EQ-LIE-GROUP-001")
    def _exponential(self, v: tuple[Any, ...]) -> tuple[Any, ...]:
        """Return the exponential of a vector.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        w = v[:3]
        square = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
        half = cosine_family(0.25 * square, 3)
        parts = [half[0], *(0.5 * half[1] * c for c in w)]
        if self.vectors:
            _, _, c2, c3 = cosine_family(square, 4)
            for k in range(3, self.dimension, 3):
                parts += _curved(w, v[k : k + 3], c2, c3)
        return tuple(parts)

    @_equation("EQ-LIE-GROUP-003")
    def _logarithm(self, a: Numbers) -> tuple[Any, ...]:
        """Return the logarithm of an element.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        w, q = a[0], tuple(a[1:4])
        square = q[0] * q[0] + q[1] * q[1] + q[2] * q[2]
        if abs(w) <= _CUT:
            first = self._from_half(tuple(a), abs(w), q, square)
            second = self._from_half(tuple(a), abs(w), tuple(-c for c in q), square)
            raise CutLocusError(
                "the rotation is a half turn; its logarithm has two values",
                first,
                second,
            )
        if w < 0:
            w, q = -w, tuple(-c for c in q)
        return self._from_half(tuple(a), w, q, square)

    @_equation("EQ-LIE-GROUP-003")
    @_source("REF-SOLA-ETAL-2018", where=None, relation="background")
    def _from_half(
        self, a: tuple[Any, ...], w: Any, q: tuple[Any, ...], square: Any
    ) -> tuple[Any, ...]:
        """Return the logarithm from the halves of the rotation.

        References:
            [EQ-LIE-GROUP-003], [REF-SOLA-ETAL-2018].

        """
        factor = angle_factor(square, w)
        omega = tuple(factor * c for c in q)
        parts = list(omega)
        if self.vectors:
            family = cosine_family(_square(omega), 5)
            d = half_cotangent(family)
            for k in range(4, self.size, 3):
                parts += _curved(omega, a[k : k + 3], -0.5, d)
        return tuple(parts)

    @_equation("EQ-LIE-GROUP-002")
    def _adjoint(self, a: Numbers) -> Matrix:
        """Return the adjoint matrix of an element.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        r = _rotation_matrix(a)
        blocks = [_cross_times(a[k : k + 3], r) for k in range(4, self.size, 3)]
        return _staircase(r, blocks)

    @_equation("EQ-LIE-GROUP-002")
    def _small_adjoint(self, v: tuple[Any, ...]) -> Matrix:
        """Return the adjoint matrix of a vector.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return _staircase(
            _skew(v[:3]), [_skew(v[k : k + 3]) for k in range(3, self.dimension, 3)]
        )

    @_equation("EQ-LIE-GROUP-002")
    def _jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        w = v[:3]
        family = cosine_family(_square(w), 6)
        skew = _skew(w)
        twice = _outer_minus(w, w)
        main = _combined((1.0, None), (family[2], skew), (family[3], twice))
        return _staircase(
            main,
            [
                _jacobian_slope(w, v[k : k + 3], skew, twice, family)
                for k in range(3, self.dimension, 3)
            ],
        )

    @_equation("EQ-LIE-GROUP-002")
    def _inverse_jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the inverse of the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        w = v[:3]
        family = cosine_family(_square(w), 6)
        if abs(family[2]) < 1e-14:
            raise ValueError("the Jacobian is singular at a full turn")
        skew = _skew(w)
        twice = _outer_minus(w, w)
        main = _combined((1.0, None), (-0.5, skew), (half_cotangent(family), twice))
        blocks = []
        for k in range(3, self.dimension, 3):
            slope = _jacobian_slope(w, v[k : k + 3], skew, twice, family)
            product = _product(_product(main, slope), main)
            blocks.append(tuple(tuple(-c for c in row) for row in product))
        return _staircase(main, blocks)

    @_equation("EQ-LIE-GROUP-001")
    def _as_matrix(self, a: Numbers) -> Matrix:
        """Return an element as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        r = _rotation_matrix(a)
        size = 3 + self.vectors
        rows = [(*r[i], *(a[k + i] for k in range(4, self.size, 3))) for i in range(3)]
        rows += [tuple(float(i == j) for j in range(size)) for i in range(3, size)]
        return tuple(rows)

    @_equation("EQ-LIE-GROUP-001")
    def _acting(self, a: Numbers, point: Numbers) -> tuple[Any, ...]:
        """Return the image of a point.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        if len(point) != 3:
            raise ValueError("a point of the space has 3 coordinates")
        turned = _turned(a, point)
        if not self.vectors:
            return turned
        return tuple(x + y for x, y in zip(turned, a[-3:], strict=True))

    @_equation("EQ-LIE-GROUP-001")
    def _cleaned(self, data: tuple[Any, ...]) -> tuple[Any, ...]:
        """Check the stored numbers of an element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        square = sum(v * v for v in data[:4])
        if not abs(square - 1.0) < _UNIT_TOLERANCE:
            raise ValueError("the first four numbers must be a unit quaternion")
        scale = 1.0 / admath.sqrt(square)
        return (*(scale * v for v in data[:4]), *data[4:])

    def _logarithms(self, a: Numbers, turns: int) -> tuple[tuple[Any, ...], ...]:
        """Return the logarithms with some full turns more or less.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        w, q = a[0], tuple(a[1:4])
        if w < 0:
            w, q = -w, tuple(-c for c in q)
        square = q[0] * q[0] + q[1] * q[1] + q[2] * q[2]
        first = self._from_half(tuple(a), w, q, square)
        found = [first]
        length = admath.sqrt(square)
        axis = (1.0, 0.0, 0.0) if length <= 0.0 else tuple(c / length for c in q)
        angle = 2.0 * admath.atan2(length, w)
        for k in range(1, turns + 1):
            for full in (-2.0 * math.pi * k, 2.0 * math.pi * k):
                omega = tuple((angle + full) * c for c in axis)
                parts = list(omega)
                if self.vectors:
                    family = cosine_family(_square(omega), 5)
                    if abs(family[2]) < 1e-14:
                        continue
                    d = half_cotangent(family)
                    for i in range(4, self.size, 3):
                        parts += _curved(omega, a[i : i + 3], -0.5, d)
                found.append(tuple(parts))
        return tuple(found)

    def _determinant(self, v: tuple[Any, ...]) -> Any:
        """Return the determinant of the Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return (2.0 * cosine_family(_square(v[:3]), 3)[2]) ** (1 + self.vectors)


class Rotations(SpatialMotions):
    """The rotations of the space, stored as unit quaternions.

    Both signs of a quaternion are the same rotation.

    References:
        [EQ-LIE-GROUP-001], [REF-SOLA-ETAL-2018].

    """

    @_equation("EQ-LIE-GROUP-001")
    def __init__(self) -> None:
        """Take no further vectors.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        super().__init__(0)

    @_equation("EQ-LIE-GROUP-003")
    @_source("REF-SOLA-ETAL-2018", where=None, relation="background")
    def angle(self, a: GroupElement, b: GroupElement) -> Any:
        """Return the angle between two rotations, from zero to a half turn.

        References:
            [EQ-LIE-GROUP-003], [REF-SOLA-ETAL-2018].

        """
        q = a.between(b).data
        square = q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
        return 2.0 * admath.atan2(admath.sqrt(square), abs(q[0]))


class PlanarMotions(LieGroup):
    """Rotations of the plane together with ``vectors`` vectors that turn with them.

    Args:
        vectors: Number of vectors: ``0`` for rotations, ``1`` for poses.

    References:
        [EQ-LIE-GROUP-001], [EQ-LIE-GROUP-002], [REF-SOLA-ETAL-2018].

    """

    @_equation("EQ-LIE-GROUP-001")
    def __init__(self, vectors: int) -> None:
        """Choose the number of vectors.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        if vectors < 0:
            raise ValueError("the number of vectors must not be negative")
        self.vectors = vectors
        self.name = {0: "SO(2)", 1: "SE(2)"}.get(vectors, f"SE_{vectors}(2)")
        self.dimension = 1 + 2 * vectors
        self.size = 2 + 2 * vectors

    @_equation("EQ-LIE-ALG-001")
    def _algebra(self) -> LieAlgebra:
        """Return the Lie algebra.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        return named_algebra("so(2)" if not self.vectors else f"se_{self.vectors}(2)")

    @_equation("EQ-LIE-GROUP-001")
    def _multiplied(self, a: Numbers, b: Numbers) -> tuple[Any, ...]:
        """Return the product of two elements.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        c, s = a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]
        scale = 0.5 * (3.0 - (c * c + s * s))
        parts = [scale * c, scale * s]
        for k in range(2, self.size, 2):
            x, y = b[k], b[k + 1]
            parts += [a[k] + a[0] * x - a[1] * y, a[k + 1] + a[1] * x + a[0] * y]
        return tuple(parts)

    @_equation("EQ-LIE-GROUP-001")
    def _inverted(self, a: Numbers) -> tuple[Any, ...]:
        """Return the inverse of an element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        parts = [a[0], -a[1]]
        for k in range(2, self.size, 2):
            x, y = a[k], a[k + 1]
            parts += [-(a[0] * x + a[1] * y), a[1] * x - a[0] * y]
        return tuple(parts)

    @_equation("EQ-LIE-GROUP-001")
    def _exponential(self, v: tuple[Any, ...]) -> tuple[Any, ...]:
        """Return the exponential of a vector.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        angle = v[0]
        parts = [admath.cos(angle), admath.sin(angle)]
        if self.vectors:
            _, c1, c2 = cosine_family(angle * angle, 3)
            for k in range(1, self.dimension, 2):
                parts += _turned_flat(c1, angle * c2, v[k : k + 2])
        return tuple(parts)

    @_equation("EQ-LIE-GROUP-003")
    def _logarithm(self, a: Numbers) -> tuple[Any, ...]:
        """Return the logarithm of an element.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        if a[0] < 0 and abs(a[1]) <= _CUT:
            first, second = (self._from_angle(a, t) for t in (math.pi, -math.pi))
            raise CutLocusError(
                "the rotation is a half turn; its logarithm has two values",
                first,
                second,
            )
        return self._from_angle(a, admath.atan2(a[1], a[0]))

    @_equation("EQ-LIE-GROUP-003")
    @_source("REF-SOLA-ETAL-2018", where=None, relation="background")
    def _from_angle(self, a: Numbers, angle: Any) -> tuple[Any, ...]:
        """Return the logarithm for a known angle.

        References:
            [EQ-LIE-GROUP-003], [REF-SOLA-ETAL-2018].

        """
        parts = [angle]
        square = angle * angle
        alpha = 1.0 - square * half_cotangent(cosine_family(square, 5))
        for k in range(2, self.size, 2):
            parts += _turned_flat(alpha, -0.5 * angle, a[k : k + 2])
        return tuple(parts)

    @_equation("EQ-LIE-GROUP-002")
    def _adjoint(self, a: Numbers) -> Matrix:
        """Return the adjoint matrix of an element.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        rows: list[list[Any]] = [[1.0, *(0.0 for _ in range(self.dimension - 1))]]
        for k in range(2, self.size, 2):
            first = [0.0] * self.dimension
            second = [0.0] * self.dimension
            first[0], second[0] = a[k + 1], -a[k]
            first[k - 1], first[k] = a[0], -a[1]
            second[k - 1], second[k] = a[1], a[0]
            rows += [first, second]
        return tuple(tuple(row) for row in rows)

    @_equation("EQ-LIE-GROUP-002")
    def _small_adjoint(self, v: tuple[Any, ...]) -> Matrix:
        """Return the adjoint matrix of a vector.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        rows: list[list[Any]] = [[0.0] * self.dimension]
        for k in range(1, self.dimension, 2):
            first: list[Any] = [0.0] * self.dimension
            second: list[Any] = [0.0] * self.dimension
            first[0], second[0] = v[k + 1], -v[k]
            first[k + 1], second[k] = -v[0], v[0]
            rows += [first, second]
        return tuple(tuple(row) for row in rows)

    @_equation("EQ-LIE-GROUP-002")
    @_source("REF-SOLA-ETAL-2018", where=None, relation="background")
    def _blocks(self, v: tuple[Any, ...], *, inverse: bool) -> Matrix:
        """Return the left Jacobian or its inverse.

        References:
            [EQ-LIE-GROUP-002], [REF-SOLA-ETAL-2018].

        """
        angle = v[0]
        square = angle * angle
        family = cosine_family(square, 5)
        c, s = family[1], angle * family[2]
        if inverse:
            if abs(family[2]) < 1e-14:
                raise ValueError("the Jacobian is singular at a full turn")
            c, s = 1.0 - square * half_cotangent(family), -0.5 * angle
        rows: list[list[Any]] = [[1.0, *(0.0 for _ in range(self.dimension - 1))]]
        for k in range(1, self.dimension, 2):
            x, y = v[k], v[k + 1]
            column = [
                family[2] * y + angle * family[3] * x,
                -family[2] * x + angle * family[3] * y,
            ]
            if inverse:
                column = [-e for e in _turned_flat(c, s, column)]
            first: list[Any] = [0.0] * self.dimension
            second: list[Any] = [0.0] * self.dimension
            first[0], second[0] = column
            first[k], first[k + 1] = c, -s
            second[k], second[k + 1] = s, c
            rows += [first, second]
        return tuple(tuple(row) for row in rows)

    @_equation("EQ-LIE-GROUP-002")
    def _jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return self._blocks(v, inverse=False)

    @_equation("EQ-LIE-GROUP-002")
    def _inverse_jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the inverse of the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return self._blocks(v, inverse=True)

    @_equation("EQ-LIE-GROUP-001")
    def _as_matrix(self, a: Numbers) -> Matrix:
        """Return an element as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        size = 2 + self.vectors
        rows = [
            (a[0], -a[1], *(a[k] for k in range(2, self.size, 2))),
            (a[1], a[0], *(a[k + 1] for k in range(2, self.size, 2))),
        ]
        rows += [tuple(float(i == j) for j in range(size)) for i in range(2, size)]
        return tuple(rows)

    @_equation("EQ-LIE-GROUP-001")
    def _acting(self, a: Numbers, point: Numbers) -> tuple[Any, ...]:
        """Return the image of a point.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        if len(point) != 2:
            raise ValueError("a point of the plane has 2 coordinates")
        turned = _turned_flat(a[0], a[1], point)
        if not self.vectors:
            return tuple(turned)
        return tuple(x + y for x, y in zip(turned, a[-2:], strict=True))

    @_equation("EQ-LIE-GROUP-001")
    def _cleaned(self, data: tuple[Any, ...]) -> tuple[Any, ...]:
        """Check the stored numbers of an element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        square = data[0] * data[0] + data[1] * data[1]
        if not abs(square - 1.0) < _UNIT_TOLERANCE:
            raise ValueError("the first two numbers must be a cosine and a sine")
        scale = 1.0 / admath.sqrt(square)
        return (scale * data[0], scale * data[1], *data[2:])

    def _logarithms(self, a: Numbers, turns: int) -> tuple[tuple[Any, ...], ...]:
        """Return the logarithms with some full turns more or less.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        angle = admath.atan2(a[1], a[0])
        found = [self._from_angle(a, angle)]
        for k in range(1, turns + 1):
            for full in (-2.0 * math.pi * k, 2.0 * math.pi * k):
                turned = angle + full
                if self.vectors and abs(cosine_family(turned * turned, 3)[2]) < 1e-14:
                    continue
                found.append(self._from_angle(a, turned))
        return tuple(found)

    def _determinant(self, v: tuple[Any, ...]) -> Any:
        """Return the determinant of the Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return (2.0 * cosine_family(v[0] * v[0], 3)[2]) ** self.vectors


class Translations(LieGroup):
    """Vectors with addition, for example the bias of a sensor.

    Args:
        count: Number of coordinates.

    References:
        [EQ-LIE-GROUP-001]. No equation is evaluated.

    """

    @_equation("EQ-LIE-GROUP-001")
    def __init__(self, count: int) -> None:
        """Choose the number of coordinates.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        if count < 1:
            raise ValueError("at least one coordinate is needed")
        self.name = f"R({count})"
        self.dimension = self.size = count

    @_equation("EQ-LIE-ALG-001")
    def _algebra(self) -> LieAlgebra:
        """Return the Lie algebra.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        return named_algebra(f"r({self.dimension})")

    @_equation("EQ-LIE-GROUP-001")
    def _multiplied(self, a: Numbers, b: Numbers) -> tuple[Any, ...]:
        """Return the product of two elements.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return tuple(x + y for x, y in zip(a, b, strict=True))

    @_equation("EQ-LIE-GROUP-001")
    def _inverted(self, a: Numbers) -> tuple[Any, ...]:
        """Return the inverse of an element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return tuple(-x for x in a)

    @_equation("EQ-LIE-GROUP-001")
    def _exponential(self, v: tuple[Any, ...]) -> tuple[Any, ...]:
        """Return the exponential of a vector.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return v

    @_equation("EQ-LIE-GROUP-003")
    def _logarithm(self, a: Numbers) -> tuple[Any, ...]:
        """Return the logarithm of an element.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        return tuple(a)

    @_equation("EQ-LIE-GROUP-002")
    def _adjoint(self, a: Numbers) -> Matrix:
        """Return the adjoint matrix of an element.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return _unit_matrix(self.dimension)

    @_equation("EQ-LIE-GROUP-002")
    def _small_adjoint(self, v: tuple[Any, ...]) -> Matrix:
        """Return the adjoint matrix of a vector.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return tuple((0.0,) * self.dimension for _ in v)

    @_equation("EQ-LIE-GROUP-002")
    def _jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return _unit_matrix(self.dimension)

    @_equation("EQ-LIE-GROUP-002")
    def _inverse_jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the inverse of the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return _unit_matrix(self.dimension)

    @_equation("EQ-LIE-GROUP-001")
    def _as_matrix(self, a: Numbers) -> Matrix:
        """Return an element as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        n = self.dimension
        rows = [(*row, x) for row, x in zip(_unit_matrix(n), a, strict=True)]
        return (*rows, (*(0.0 for _ in range(n)), 1.0))

    @_equation("EQ-LIE-GROUP-001")
    def _acting(self, a: Numbers, point: Numbers) -> tuple[Any, ...]:
        """Return the image of a point.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return tuple(x + y for x, y in zip(a, point, strict=True))

    @_equation("EQ-LIE-GROUP-001")
    def _cleaned(self, data: tuple[Any, ...]) -> tuple[Any, ...]:
        """Check the stored numbers of an element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        return data

    @_equation("EQ-LIE-GROUP-001")
    def hat(self, vector: Numbers) -> Matrix:
        """Return a vector of the algebra as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        entries = self._vector(vector)
        zeros = (0.0,) * self.dimension
        return (*((*zeros, x) for x in entries), (*zeros, 0.0))

    def _logarithms(self, a: Numbers, turns: int) -> tuple[tuple[Any, ...], ...]:
        """Return the logarithms with some full turns more or less.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        return (tuple(a),)

    def _determinant(self, v: tuple[Any, ...]) -> Any:
        """Return the determinant of the Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        return 1.0


class DirectProduct(LieGroup):
    """Several groups side by side, for example a pose and the biases of the sensors.

    Args:
        parts: The groups.

    References:
        [EQ-LIE-GROUP-001], [REF-SOLA-ETAL-2018].

    """

    @_equation("EQ-LIE-GROUP-001")
    def __init__(self, *parts: LieGroup) -> None:
        """Take the groups.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        if not parts:
            raise ValueError("at least one group is needed")
        self.parts = parts
        self.name = " x ".join(p.name for p in parts)
        self.dimension = sum(p.dimension for p in parts)
        self.size = sum(p.size for p in parts)

    @_equation("EQ-LIE-GROUP-001")
    def combine(self, *elements: GroupElement) -> GroupElement:
        """Return the element with the given parts.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        if tuple(e.group for e in elements) != self.parts:
            raise ValueError("the elements do not belong to the parts of the product")
        return GroupElement(self, tuple(v for e in elements for v in e.data))

    @_equation("EQ-LIE-GROUP-001")
    def split(self, a: GroupElement) -> tuple[GroupElement, ...]:
        """Return the parts of an element.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        if a.group != self:
            raise ValueError("the element belongs to another group")
        return tuple(
            GroupElement(p, tuple(d))
            for p, d in zip(self.parts, self._stored(a.data), strict=True)
        )

    @_equation("EQ-LIE-GROUP-001")
    def _stored(self, data: Numbers) -> list[Numbers]:
        """Cut the stored numbers into the parts.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        cuts, place = [], 0
        for p in self.parts:
            cuts.append(data[place : place + p.size])
            place += p.size
        return cuts

    @_equation("EQ-LIE-GROUP-001")
    def _pieces(self, v: Numbers) -> list[tuple[Any, ...]]:
        """Cut a vector into the parts.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        cuts, place = [], 0
        for p in self.parts:
            cuts.append(tuple(v[place : place + p.dimension]))
            place += p.dimension
        return cuts

    @_equation("EQ-LIE-ALG-001")
    def _algebra(self) -> LieAlgebra:
        """Return the Lie algebra.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        total = self.parts[0].algebra
        for p in self.parts[1:]:
            total = total.direct_sum(p.algebra)
        return total

    @_equation("EQ-LIE-GROUP-001")
    def hat(self, vector: Numbers) -> Matrix:
        """Return a vector of the algebra as a matrix with blocks.

        References:
            [EQ-LIE-GROUP-001]. No equation is evaluated.

        """
        pieces = self._pieces(self._vector(vector))
        return _diagonal([p.hat(v) for p, v in zip(self.parts, pieces, strict=True)])

    @_equation("EQ-LIE-GROUP-001")
    def _multiplied(self, a: Numbers, b: Numbers) -> tuple[Any, ...]:
        """Return the product of two elements.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._stored(a), self._stored(b), strict=True)
        return tuple(v for p, x, y in pairs for v in p._multiplied(x, y))

    @_equation("EQ-LIE-GROUP-001")
    def _inverted(self, a: Numbers) -> tuple[Any, ...]:
        """Return the inverse of an element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._stored(a), strict=True)
        return tuple(v for p, x in pairs for v in p._inverted(x))

    @_equation("EQ-LIE-GROUP-001")
    def _exponential(self, v: tuple[Any, ...]) -> tuple[Any, ...]:
        """Return the exponential of a vector.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._pieces(v), strict=True)
        return tuple(c for p, x in pairs for c in p._exponential(x))

    @_equation("EQ-LIE-GROUP-003")
    def _logarithm(self, a: Numbers) -> tuple[Any, ...]:
        """Return the logarithm of an element.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        first: list[Any] = []
        second: list[Any] = []
        cut = ""
        for p, x in zip(self.parts, self._stored(a), strict=True):
            try:
                value = p._logarithm(x)
                first += value
                second += value
            except CutLocusError as error:
                cut = str(error)
                first += error.first
                second += error.second
        if cut:
            raise CutLocusError(cut, tuple(first), tuple(second))
        return tuple(first)

    @_equation("EQ-LIE-GROUP-002")
    def _adjoint(self, a: Numbers) -> Matrix:
        """Return the adjoint matrix of an element.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._stored(a), strict=True)
        return _diagonal([p._adjoint(x) for p, x in pairs])

    @_equation("EQ-LIE-GROUP-002")
    def _small_adjoint(self, v: tuple[Any, ...]) -> Matrix:
        """Return the adjoint matrix of a vector.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._pieces(v), strict=True)
        return _diagonal([p._small_adjoint(x) for p, x in pairs])

    @_equation("EQ-LIE-GROUP-002")
    def _jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._pieces(v), strict=True)
        return _diagonal([p._jacobian(x) for p, x in pairs])

    @_equation("EQ-LIE-GROUP-002")
    def _inverse_jacobian(self, v: tuple[Any, ...]) -> Matrix:
        """Return the inverse of the left Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._pieces(v), strict=True)
        return _diagonal([p._inverse_jacobian(x) for p, x in pairs])

    @_equation("EQ-LIE-GROUP-001")
    def _as_matrix(self, a: Numbers) -> Matrix:
        """Return an element as a matrix.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._stored(a), strict=True)
        return _diagonal([p._as_matrix(x) for p, x in pairs])

    @_equation("EQ-LIE-GROUP-001")
    def _acting(self, a: Numbers, point: Numbers) -> tuple[Any, ...]:
        """Return the image of a point.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        raise ValueError("a product of groups acts on no single point; use split")

    @_equation("EQ-LIE-GROUP-001")
    def _cleaned(self, data: tuple[Any, ...]) -> tuple[Any, ...]:
        """Check the stored numbers of an element.

        References:
            [EQ-LIE-GROUP-001]. No other equation is evaluated.

        """
        pairs = zip(self.parts, self._stored(data), strict=True)
        return tuple(v for p, x in pairs for v in p._cleaned(tuple(x)))

    def _logarithms(self, a: Numbers, turns: int) -> tuple[tuple[Any, ...], ...]:
        """Return the logarithms with some full turns more or less.

        References:
            [EQ-LIE-GROUP-003]. No other equation is evaluated.

        """
        choices = [
            p._logarithms(x, turns)
            for p, x in zip(self.parts, self._stored(a), strict=True)
        ]
        return tuple(
            tuple(v for piece in pieces for v in piece)
            for pieces in itertools.product(*choices)
        )

    def _determinant(self, v: tuple[Any, ...]) -> Any:
        """Return the determinant of the Jacobian.

        References:
            [EQ-LIE-GROUP-002]. No other equation is evaluated.

        """
        total: Any = 1.0
        for p, x in zip(self.parts, self._pieces(v), strict=True):
            total = total * p._determinant(x)
        return total


SO2 = PlanarMotions(0)
SE2 = PlanarMotions(1)
SO3 = Rotations()
SE3 = SpatialMotions(1)
SE23 = SpatialMotions(2)


# --------------------------------------------------------------------------
# Quaternions, vectors of length three and small matrices.


@_equation("EQ-LIE-GROUP-001")
def _square(v: Numbers) -> Any:
    """Return the squared length of a vector.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]


@_equation("EQ-LIE-GROUP-001")
def _cross(a: Numbers, b: Numbers) -> tuple[Any, Any, Any]:
    """Return the cross product.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@_equation("EQ-LIE-GROUP-001")
@_source("REF-SOLA-ETAL-2018", where=None, relation="background")
def _quaternion_product(a: Numbers, b: Numbers) -> tuple[Any, ...]:
    """Return the product of two unit quaternions, scaled back to length one.

    One step of Newton's method for the reciprocal of the length is enough, because the
    factors have the length one up to rounding.

    References:
        [EQ-LIE-GROUP-001], [REF-SOLA-ETAL-2018].

    """
    w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
    x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2]
    y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1]
    z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
    scale = 0.5 * (3.0 - (w * w + x * x + y * y + z * z))
    return scale * w, scale * x, scale * y, scale * z


@_equation("EQ-LIE-GROUP-001")
def _turned(a: Numbers, v: Numbers) -> tuple[Any, Any, Any]:
    """Return a vector that is turned by a quaternion.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    q = a[1:4]
    inner = _cross(q, v)
    outer = _cross(q, inner)
    return (
        v[0] + 2.0 * (a[0] * inner[0] + outer[0]),
        v[1] + 2.0 * (a[0] * inner[1] + outer[1]),
        v[2] + 2.0 * (a[0] * inner[2] + outer[2]),
    )


@_equation("EQ-LIE-GROUP-001")
def _curved(w: Numbers, v: Numbers, b: Any, c: Any) -> tuple[Any, ...]:
    """Return ``v + b w x v + c w x (w x v)``.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    inner = _cross(w, v)
    outer = _cross(w, inner)
    return tuple(x + b * y + c * z for x, y, z in zip(v, inner, outer, strict=True))


@_equation("EQ-LIE-GROUP-001")
def _turned_flat(c: Any, s: Any, v: Numbers) -> list[Any]:
    """Return a vector of the plane that is turned and scaled.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    return [c * v[0] - s * v[1], s * v[0] + c * v[1]]


@_equation("EQ-LIE-GROUP-001")
def _rotation_matrix(a: Numbers) -> Matrix:
    """Return the matrix of a unit quaternion.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    w, x, y, z = a[:4]
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )


@_source("REF-SHEPPERD-1978", where=None, relation="background")
def _quaternion_of(r: Sequence[Numbers]) -> tuple[Any, ...]:
    """Return the quaternion of a rotation matrix from its largest component.

    References:
        [REF-SHEPPERD-1978]. No numbered equation is evaluated.

    """
    if len(r) != 3 or any(len(row) != 3 for row in r):
        raise ValueError("a rotation matrix has three rows and three columns")
    for i in range(3):
        for j in range(3):
            product = sum(r[i][k] * r[j][k] for k in range(3))
            if not abs(product - (i == j)) < 1e-6:
                raise ValueError("the matrix is not a rotation")
    trace = r[0][0] + r[1][1] + r[2][2]
    squares = [
        1.0 + trace,
        1.0 + 2.0 * r[0][0] - trace,
        1.0 + 2.0 * r[1][1] - trace,
        1.0 + 2.0 * r[2][2] - trace,
    ]
    k = max(range(4), key=lambda i: float(squares[i]))
    root = 0.5 / admath.sqrt(squares[k])
    twist = (r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1])
    if k == 0:
        q = [squares[0], *twist]
    else:
        i = k - 1
        q = [twist[i], *(r[i][j] + r[j][i] for j in range(3))]
        q[k] = squares[k]
    if _determinant(r) < 0:
        raise ValueError("the matrix is a reflection")
    q = [root * v for v in q]
    scale = 1.0 / admath.sqrt(sum(v * v for v in q))
    return tuple(scale * v for v in q)


@_equation("EQ-LIE-GROUP-001")
def _determinant(r: Sequence[Numbers]) -> Any:
    """Return the determinant of a matrix with three rows.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    return sum(a * b for a, b in zip(r[0], _cross(r[1], r[2]), strict=True))


@_equation("EQ-LIE-GROUP-001")
def _skew(v: Numbers) -> Matrix:
    """Return the matrix of a cross product.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    return ((0.0, -v[2], v[1]), (v[2], 0.0, -v[0]), (-v[1], v[0], 0.0))


@_equation("EQ-LIE-GROUP-002")
def _outer_minus(a: Numbers, b: Numbers) -> Matrix:
    """Return ``skew(a) skew(b) = b a' - (a . b) I``.

    References:
        [EQ-LIE-GROUP-002]. No other equation is evaluated.

    """
    inner = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    return tuple(
        tuple(b[i] * a[j] - (inner if i == j else 0.0) for j in range(3))
        for i in range(3)
    )


@_equation("EQ-LIE-GROUP-002")
def _cross_times(v: Numbers, r: Matrix) -> Matrix:
    """Return ``skew(v) r``.

    References:
        [EQ-LIE-GROUP-002]. No other equation is evaluated.

    """
    columns = [_cross(v, column) for column in zip(*r, strict=True)]
    return tuple(zip(*columns, strict=True))


@_equation("EQ-LIE-GROUP-002")
def _combined(*terms: tuple[Any, Matrix | None]) -> Matrix:
    """Return a linear combination of matrices of size three; ``None`` is the unit.

    References:
        [EQ-LIE-GROUP-002]. No other equation is evaluated.

    """
    return tuple(
        tuple(
            sum(f * (float(i == j) if m is None else m[i][j]) for f, m in terms)
            for j in range(3)
        )
        for i in range(3)
    )


@_equation("EQ-LIE-GROUP-002")
@_source("REF-BARFOOT-2024", where=None, relation="background")
def _jacobian_slope(
    w: Numbers, v: Numbers, skew: Matrix, twice: Matrix, family: list[Any]
) -> Matrix:
    """Return the change of the Jacobian of a rotation ``w`` in the direction ``v``.

    This is the block below the diagonal in the Jacobian of a motion.

    References:
        [EQ-LIE-GROUP-002], [REF-BARFOOT-2024].

    """
    inner = w[0] * v[0] + w[1] * v[1] + w[2] * v[2]
    mixed = _outer_minus(w, v)
    other = _outer_minus(v, w)
    first = inner * (2.0 * family[4] - family[3])
    second = inner * (3.0 * family[5] - family[4])
    return _combined(
        (family[2], _skew(v)),
        (family[3], mixed),
        (family[3], other),
        (first, skew),
        (second, twice),
    )


@_equation("EQ-LIE-GROUP-002")
def _product(a: Matrix, b: Matrix) -> Matrix:
    """Return the product of two matrices.

    References:
        [EQ-LIE-GROUP-002]. No other equation is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return tuple(
        tuple(sum(x * y for x, y in zip(row, c, strict=True)) for c in columns)
        for row in a
    )


@_equation("EQ-LIE-GROUP-002")
def _applied(a: Matrix, v: Numbers) -> tuple[Any, ...]:
    """Return the product of a matrix and a vector.

    References:
        [EQ-LIE-GROUP-002]. No other equation is evaluated.

    """
    return tuple(sum(x * y for x, y in zip(row, v, strict=True)) for row in a)


@_equation("EQ-LIE-GROUP-002")
def _unit_matrix(n: int) -> Matrix:
    """Return the unit matrix.

    References:
        [EQ-LIE-GROUP-002]. No other equation is evaluated.

    """
    return tuple(tuple(float(i == j) for j in range(n)) for i in range(n))


@_equation("EQ-LIE-GROUP-002")
def _staircase(main: Matrix, lower: Sequence[Matrix]) -> Matrix:
    """Return a matrix with one block on the diagonal and others in the first column.

    References:
        [EQ-LIE-GROUP-002]. No other equation is evaluated.

    """
    count = len(lower) + 1
    size = len(main)
    rows = [(*row, *(0.0 for _ in range(size * (count - 1)))) for row in main]
    for k, block in enumerate(lower, start=1):
        before = (0.0,) * (size * (k - 1))
        after = (0.0,) * (size * (count - 1 - k))
        rows += [
            (*left, *before, *row, *after)
            for left, row in zip(block, main, strict=True)
        ]
    return tuple(rows)


@_equation("EQ-LIE-GROUP-002")
def _diagonal(blocks: Sequence[Matrix]) -> Matrix:
    """Return a matrix with blocks on the diagonal.

    References:
        [EQ-LIE-GROUP-002]. No other equation is evaluated.

    """
    total = sum(len(b) for b in blocks)
    rows, place = [], 0
    for block in blocks:
        before = (0.0,) * place
        after = (0.0,) * (total - place - len(block))
        rows += [(*before, *row, *after) for row in block]
        place += len(block)
    return tuple(rows)
