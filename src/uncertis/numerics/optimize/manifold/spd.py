"""Symmetric positive-definite matrices with the affine-invariant metric.

:class:`SymmetricPositiveDefinite` is the set ``SPD(n)`` of symmetric matrices
with positive eigenvalues, with the metric ``<U, V>_P = tr(P^-1 U P^-1 V)`` on the
tangent space ``Sym(n)`` at ``P`` [EQ-OPT-RIEM-009]. It implements the
:class:`~uncertis.numerics.optimize.manifold.embedded. Manifold` and
:class:`~uncertis.numerics.optimize.manifold.embedded.HessianManifold` protocols with
flat row-major matrices as points and tangent vectors, and adds the pieces that differ
from the embedded manifolds of
:mod:`uncertis.numerics.optimize.manifold.embedded`:

* ``riemannian_gradient(P, G) = P sym(G) P`` for an ambient (Euclidean)
  gradient ``G``; ``project_tangent`` is only ``sym``, the Frobenius
  projection onto ``Sym(n)``, which is *not* the gradient map of this metric;
* ``retract`` is the exponential map
  ``P^(1/2) exp(P^(-1/2) U P^(-1/2)) P^(1/2)`` (default), which is a
  second-order retraction, or the second-order retraction
  ``P + U + U P^-1 U / 2`` (``retraction="quadratic"``);
* ``riemannian_hvp(P, V, G, E) = P sym(E) P + sym(V sym(G) P)`` with ``E`` the
  ambient Hessian action ``D^2 f(P)[V]``;
* ``logarithm`` and ``distance``, the inverse of the exponential map and the
  geodesic distance ``||log(P^(-1/2) Q P^(-1/2))||_F``;
* ``to_orthonormal_frame`` and ``from_orthonormal_frame``, an isometry from
  the tangent space (metric ``<.,.>_P``) to ``Sym(n)`` with the Frobenius
  metric, which the Riemannian trust region uses to run a Euclidean CG on a
  metric that is not the ambient one.

Every point is checked by a symmetric eigenvalue decomposition
(:func:`uncertis.numerics.linalg.symmetric_eigen`); a point with a non-positive or
numerically zero eigenvalue is refused and no eigenvalue is ever clipped.

Assumptions:
    Matrices are small (pure-Python Jacobi eigenvalue decompositions, ``O(n^3)``
    per point). Points must be symmetric to the tolerance of the manifold and
    positive definite; the Riemannian geometry is that of the affine-invariant
    metric only.

Common pitfalls:
    - ``project_tangent`` is ``sym``, the Frobenius projection onto the tangent
      space, not the gradient map; ``riemannian_gradient`` is ``P sym(G) P``.
      The first-order optimizers and ``check_gradient`` of :mod:`uncertis.
      optimization.riemannian` use ``riemannian_gradient`` when a manifold has
      it (and ``project_tangent`` otherwise). A product manifold with an SPD
      factor maps the gradient block by block, so those methods and the
      trust region run on it. The conjugate-gradient method needs a transport,
      which this class does not provide (nor, therefore, a product with it).
    - Positivity is refused for every tolerance, including ``math.inf``:
      ``check_point`` raises for a matrix with ``lambda_min <= 16 n eps
      lambda_max`` however loose the tolerance is. The tolerance applies to the
      symmetry residual only.
    - ``retract`` and ``logarithm`` use the symmetric part of their tangent
      argument; ``check_tangent`` is what refuses an asymmetric vector.
    - A retraction whose result is numerically singular (smallest eigenvalue
      at most ``16 n eps`` times the largest, e.g. after underflow of
      ``exp``) raises instead of returning the matrix.
    - The exponential map overflows for an eigenvalue of ``P^(-1/2) U
      P^(-1/2)`` above about 709: the retraction then raises instead of
      returning an infinite matrix.
    - Dropping the term ``sym(V sym(G) P)`` of the Hessian action leaves the
      Euclidean-Hessian part only; the Taylor test along the geodesic then has
      slope 2 instead of 3.

Experimental (added in 0.29).

References:
    [EQ-OPT-RIEM-009].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._dense import symmetric_part as _symmetric_part
from uncertis.numerics.linalg import Matrix, Vector, matmul, symmetric_eigen
from uncertis.numerics.optimize.manifold.embedded import (
    _checked,
    _flatten,
    _frobenius,
    _positive_int,
    _raise_if_over,
    _to_matrix,
    _tolerance,
    _transpose,
)

_DEFAULT_TOLERANCE = 1e-9
_EPS = 2.0**-52
_RETRACTIONS = ("exponential", "quadratic")
_EXP_LIMIT = 709.0


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _congruence(left: Matrix, middle: Matrix) -> Matrix:
    """Return ``L' M L`` for square matrices ``L`` and ``M``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return matmul(matmul(_transpose(left), middle), left)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _expand(left: Matrix, middle: Matrix) -> Matrix:
    """Return ``L M L'`` for square matrices ``L`` and ``M``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return matmul(matmul(left, middle), _transpose(left))


@_source("REF-GOLUB-VANLOAN-2013", where="Section 8.5", relation="background")
def _spectral_function(vectors: Matrix, diagonal: Sequence[float]) -> Matrix:
    """Return ``S diag(diagonal) S'`` for the eigenvector columns ``S``.

    Args:
        vectors: Matrix whose columns are orthonormal eigenvectors.
        diagonal: The transformed eigenvalues.

    Returns:
        The symmetric matrix ``sum_k diagonal_k s_k s_k'``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 8.5]. No named equation is needed.

    """
    size = len(diagonal)
    return tuple(
        tuple(
            math.fsum(vectors[i][k] * diagonal[k] * vectors[j][k] for k in range(size))
            for j in range(size)
        )
        for i in range(size)
    )


class SymmetricPositiveDefinite:
    """``SPD(n)`` with the affine-invariant metric ``tr(P^-1 U P^-1 V)``.

    Points and tangent vectors are flat row-major ``n x n`` matrices; a tangent
    vector is a symmetric matrix. The class satisfies the ``Manifold`` and
    ``HessianManifold`` protocols and offers ``riemannian_gradient``,
    ``logarithm``, ``distance`` and the orthonormal frame maps.

    Args:
        size: Matrix order ``n >= 1``.
        tolerance: Default tolerance of the symmetry checks.
        retraction: ``"exponential"`` (the exponential map, default) or
            ``"quadratic"`` (``P + U + U P^-1 U / 2``, a second-order
            retraction that is positive definite for every symmetric ``U`` in
            exact arithmetic; in floating point a result whose condition number
            exceeds ``1 / (16 n eps)`` is refused like any other point).

    Attributes:
        name: ``"spd_affine_invariant"``.
        ambient_size: ``n^2``.
        dimension: ``n (n + 1) / 2``.

    References:
        [EQ-OPT-RIEM-009].

    """

    @_equation("EQ-OPT-RIEM-009")
    def __init__(
        self,
        size: int,
        *,
        tolerance: float = _DEFAULT_TOLERANCE,
        retraction: str = "exponential",
    ) -> None:
        """Create the manifold.

        Args:
            size: Matrix order ``n >= 1``.
            tolerance: Default tolerance of the symmetry checks.
            retraction: ``"exponential"`` or ``"quadratic"``.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size < 1``, the tolerance is negative or the
                retraction name is unknown.

        References:
            [EQ-OPT-RIEM-009]. No mathematical equation is evaluated.

        """
        n = _positive_int(size, "size", 1)
        if retraction not in _RETRACTIONS:
            raise ValueError(f"retraction must be one of {_RETRACTIONS}")
        self._order = n
        self._tolerance = _tolerance(tolerance, _DEFAULT_TOLERANCE)
        self._retraction = retraction
        self._cache_key: Vector | None = None
        self._cache_value: tuple[Vector, Matrix, float] | None = None

    @property
    @_equation("EQ-OPT-RIEM-009")
    def name(self) -> str:
        """Return ``"spd_affine_invariant"``.

        References:
            [EQ-OPT-RIEM-009]. No mathematical equation is evaluated.

        """
        return "spd_affine_invariant"

    @property
    @_equation("EQ-OPT-RIEM-009")
    def order(self) -> int:
        """Return the matrix order ``n``.

        References:
            [EQ-OPT-RIEM-009]. No mathematical equation is evaluated.

        """
        return self._order

    @property
    @_equation("EQ-OPT-RIEM-009")
    def ambient_size(self) -> int:
        """Return ``n^2``, the length of a flat matrix.

        References:
            [EQ-OPT-RIEM-009]. No mathematical equation is evaluated.

        """
        return self._order * self._order

    @property
    @_equation("EQ-OPT-RIEM-009")
    def dimension(self) -> int:
        """Return ``n (n + 1) / 2``.

        References:
            [EQ-OPT-RIEM-009]. No mathematical equation is evaluated.

        """
        return self._order * (self._order + 1) // 2

    @property
    @_equation("EQ-OPT-RIEM-009")
    def retraction_name(self) -> str:
        """Return ``"exponential"`` or ``"quadratic"``.

        References:
            [EQ-OPT-RIEM-009]. No mathematical equation is evaluated.

        """
        return self._retraction

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _matrix(self, flat: Sequence[float], name: str) -> Matrix:
        """Validate a flat vector and reshape it into an ``n x n`` matrix.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
            evaluated.

        """
        values = _checked(flat, self.ambient_size, name)
        return _to_matrix(values, self._order, self._order)

    @_equation("EQ-OPT-RIEM-009")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 8.5", relation="background")
    def _spectrum(self, x: Sequence[float]) -> tuple[Vector, Matrix, float]:
        """Return eigenvalues, eigenvector columns and the asymmetry of ``x``.

        The decomposition is of the symmetric part of ``x`` and is cached for
        the last point (the key is the point itself, so a cached entry can never
        belong to another point). Raises if the smallest eigenvalue is not
        above ``16 n eps`` times the largest.

        References:
            [EQ-OPT-RIEM-009], [REF-GOLUB-VANLOAN-2013, Section 8.5].

        """
        key = _checked(x, self.ambient_size, "x")
        if self._cache_key == key and self._cache_value is not None:
            return self._cache_value
        matrix = _to_matrix(key, self._order, self._order)
        asymmetry = _frobenius(
            tuple(
                tuple(a - b for a, b in zip(r, c, strict=True))
                for r, c in zip(matrix, _transpose(matrix), strict=True)
            )
        ) / (1.0 + _frobenius(matrix))
        values, vectors = symmetric_eigen(_symmetric_part(matrix))
        largest = max(abs(values[0]), abs(values[-1]))
        if not values[0] > 16.0 * self._order * _EPS * largest:
            raise ValueError(
                "point is not positive definite: smallest eigenvalue "
                f"{values[0]:.3e}, largest {values[-1]:.3e}"
            )
        entry = (tuple(values), vectors, asymmetry)
        self._cache_key = key
        self._cache_value = entry
        return entry

    @_equation("EQ-OPT-RIEM-009")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Return the symmetry residual of ``x``; refuse a non-SPD matrix.

        The residual is ``||P - P'||_F / (1 + ||P||_F)``. Positive definiteness
        is checked by the eigenvalues of the symmetric part and refused for
        every tolerance (see the class pitfalls).

        Args:
            x: Candidate flat matrix.
            tolerance: Symmetry tolerance; ``math.inf`` never raises for
                asymmetry.

        Returns:
            The symmetry residual.

        Raises:
            ValueError: If the length is wrong, ``x`` is not finite, it is not
                positive definite or the asymmetry exceeds the tolerance.

        References:
            [EQ-OPT-RIEM-009].

        """
        limit = _tolerance(tolerance, self._tolerance)
        asymmetry = self._spectrum(x)[2]
        return _raise_if_over("point is not symmetric", asymmetry, limit)

    @_equation("EQ-OPT-RIEM-009")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Return ``||V - V'||_F / (1 + ||V||_F)``; raise if too large.

        Args:
            x: Base point (checked too).
            v: Candidate tangent vector (a flat symmetric matrix).
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            The relative asymmetry of ``v``.

        Raises:
            ValueError: If a point or vector is invalid or the residual is too
                large.

        References:
            [EQ-OPT-RIEM-009].

        """
        limit = _tolerance(tolerance, self._tolerance)
        self.check_point(x, tolerance=limit)
        matrix = self._matrix(v, "v")
        skew = _frobenius(
            tuple(
                tuple(a - b for a, b in zip(r, c, strict=True))
                for r, c in zip(matrix, _transpose(matrix), strict=True)
            )
        )
        residual = skew / (1.0 + _frobenius(matrix))
        return _raise_if_over("vector is not symmetric", residual, limit)

    @_equation("EQ-OPT-RIEM-009")
    def inner(
        self, x: Sequence[float], u: Sequence[float], v: Sequence[float]
    ) -> float:
        """Return ``tr(P^-1 U P^-1 V)``.

        Computed in the eigenbasis of ``P = Q diag(l) Q'`` as
        ``sum_ij (Q'UQ)_ij (Q'VQ)_ji / (l_i l_j)``.

        Args:
            x: Point ``P``.
            u: Tangent vector ``U``.
            v: Tangent vector ``V``.

        Returns:
            The affine-invariant inner product.

        References:
            [EQ-OPT-RIEM-009].

        """
        values, vectors, _ = self._spectrum(x)
        ut = _congruence(vectors, self._matrix(u, "u"))
        vt = _congruence(vectors, self._matrix(v, "v"))
        size = self._order
        return math.fsum(
            ut[i][j] * vt[j][i] / (values[i] * values[j])
            for i in range(size)
            for j in range(size)
        )

    @_equation("EQ-OPT-RIEM-009")
    def norm(self, x: Sequence[float], v: Sequence[float]) -> float:
        """Return ``sqrt(tr(P^-1 V P^-1 V))``.

        Args:
            x: Point ``P``.
            v: Tangent vector ``V``.

        Returns:
            The norm of ``v`` in the affine-invariant metric.

        References:
            [EQ-OPT-RIEM-009].

        """
        return math.sqrt(max(self.inner(x, v, v), 0.0))

    @_equation("EQ-OPT-RIEM-009")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Return ``sym(Z) = (Z + Z') / 2``, the Frobenius projection onto ``Sym(n)``.

        This is the tangent projection of the ambient space, not the gradient
        map of the metric: the Riemannian gradient is ``P sym(G) P``
        (:meth:`riemannian_gradient`).

        Args:
            x: Point (validated as a flat matrix of the right length).
            z: Ambient matrix.

        Returns:
            The symmetric part of ``z``.

        References:
            [EQ-OPT-RIEM-009].

        """
        _checked(x, self.ambient_size, "x")
        return _flatten(_symmetric_part(self._matrix(z, "z")))

    @_equation("EQ-OPT-RIEM-009")
    def riemannian_gradient(
        self, x: Sequence[float], euclidean_gradient: Sequence[float]
    ) -> Vector:
        """Return ``P sym(G) P`` for an ambient gradient ``G``.

        Args:
            x: Point ``P``.
            euclidean_gradient: Ambient gradient ``G`` of ``f`` at ``P`` (the
                matrix of partial derivatives, flat).

        Returns:
            The Riemannian gradient, the tangent vector ``g`` with
            ``<g, V>_P = tr(G'V)`` for every symmetric ``V``.

        References:
            [EQ-OPT-RIEM-009].

        """
        self._spectrum(x)
        p = self._matrix(x, "x")
        g = _symmetric_part(self._matrix(euclidean_gradient, "euclidean_gradient"))
        return _flatten(_symmetric_part(matmul(matmul(p, g), p)))

    @_equation("EQ-OPT-RIEM-009")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Return ``P sym(E) P + sym(V sym(G) P)`` with ``E = D^2 f(P)[V]``.

        The second term is the Levi-Civita correction of the affine-invariant
        metric (the Christoffel term ``-sym(V P^-1 W)`` applied to the
        gradient field ``P sym(G) P``).

        Args:
            x: Point ``P``.
            v: Tangent vector ``V``.
            euclidean_gradient: Ambient gradient ``G``.
            euclidean_hessian_vector: Ambient Hessian action ``E``.

        Returns:
            The Riemannian Hessian action, a symmetric matrix.

        References:
            [EQ-OPT-RIEM-009].

        """
        self._spectrum(x)
        p = self._matrix(x, "x")
        vm = self._matrix(v, "v")
        g = _symmetric_part(self._matrix(euclidean_gradient, "euclidean_gradient"))
        e = _symmetric_part(
            self._matrix(euclidean_hessian_vector, "euclidean_hessian_vector")
        )
        first = matmul(matmul(p, e), p)
        second = matmul(matmul(vm, g), p)
        total = tuple(
            tuple(a + b for a, b in zip(r1, r2, strict=True))
            for r1, r2 in zip(first, second, strict=True)
        )
        return _flatten(_symmetric_part(total))

    @_equation("EQ-OPT-RIEM-009")
    def to_orthonormal_frame(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return ``P^(-1/2) V P^(-1/2)`` in the eigenbasis of ``P``.

        The map ``V -> Q' P^(-1/2) V P^(-1/2) Q`` is linear and isometric from
        ``(T_P, <.,.>_P)`` to ``(Sym(n), Frobenius)``: the Euclidean dot
        product of two frames equals the metric.

        Args:
            x: Point ``P``.
            v: Tangent vector ``V``.

        Returns:
            The flat frame matrix.

        References:
            [EQ-OPT-RIEM-009].

        """
        values, vectors, _ = self._spectrum(x)
        vt = _congruence(vectors, self._matrix(v, "v"))
        size = self._order
        return tuple(
            vt[i][j] / math.sqrt(values[i] * values[j])
            for i in range(size)
            for j in range(size)
        )

    @_equation("EQ-OPT-RIEM-009")
    def from_orthonormal_frame(self, x: Sequence[float], w: Sequence[float]) -> Vector:
        """Return the tangent vector whose frame is ``w`` (the inverse map).

        Args:
            x: Point ``P``.
            w: Flat frame matrix.

        Returns:
            ``P^(1/2) W P^(1/2)`` (rotated back to the ambient basis).

        References:
            [EQ-OPT-RIEM-009].

        """
        values, vectors, _ = self._spectrum(x)
        wm = self._matrix(w, "w")
        size = self._order
        scaled = tuple(
            tuple(wm[i][j] * math.sqrt(values[i] * values[j]) for j in range(size))
            for i in range(size)
        )
        return _flatten(_expand(vectors, scaled))

    @_equation("EQ-OPT-RIEM-009")
    def tangent_basis(self, x: Sequence[float]) -> list[Vector]:
        """Return a basis of ``T_P`` that is orthonormal in the metric.

        The Frobenius-orthonormal basis of ``Sym(n)`` (``E_ii`` and
        ``(E_ij + E_ji) / sqrt(2)``, ``i < j``) mapped through
        :meth:`from_orthonormal_frame`; it needs no Gram-Schmidt step and no
        threshold, so it is valid at every scale of ``P``.

        Args:
            x: Point ``P``.

        Returns:
            ``n (n + 1) / 2`` flat tangent vectors with
            ``<b_a, b_b>_P = delta_ab``.

        Raises:
            ValueError: If ``x`` is not SPD.

        References:
            [EQ-OPT-RIEM-009].

        """
        size = self._order
        basis: list[Vector] = []
        for i in range(size):
            for j in range(i, size):
                w = [[0.0] * size for _ in range(size)]
                if i == j:
                    w[i][i] = 1.0
                else:
                    w[i][j] = w[j][i] = math.sqrt(0.5)
                basis.append(
                    self.from_orthonormal_frame(x, _flatten(tuple(tuple(r) for r in w)))
                )
        return basis

    @_equation("EQ-OPT-RIEM-009")
    def _from_function_of_frame(
        self, x: Sequence[float], v: Sequence[float], name: str
    ) -> Vector:
        """Return ``P^(1/2) f(P^(-1/2) V P^(-1/2)) P^(1/2)`` for the named ``f``.

        ``name`` is ``"exp"`` or ``"quadratic"`` (``1 + t + t^2 / 2``).

        References:
            [EQ-OPT-RIEM-009].

        """
        values, vectors, _ = self._spectrum(x)
        frame = _to_matrix(
            self.to_orthonormal_frame(
                x, _flatten(_symmetric_part(self._matrix(v, "v")))
            ),
            self._order,
            self._order,
        )
        frame = _symmetric_part(frame)
        if name == "exp":
            mu, basis = symmetric_eigen(frame)
            if mu[-1] > _EXP_LIMIT:
                raise ValueError("retraction failed: the exponential overflows")
            function = _spectral_function(basis, [math.exp(m) for m in mu])
        else:
            squared = matmul(frame, frame)
            size = self._order
            function = tuple(
                tuple(
                    (1.0 if i == j else 0.0) + frame[i][j] + 0.5 * squared[i][j]
                    for j in range(size)
                )
                for i in range(size)
            )
        size = self._order
        scaled = tuple(
            tuple(
                function[i][j] * math.sqrt(values[i] * values[j]) for j in range(size)
            )
            for i in range(size)
        )
        result = _flatten(_symmetric_part(_expand(vectors, scaled)))
        if not all(math.isfinite(c) for c in result):
            raise ValueError("retraction failed: the result is not finite")
        try:
            self._spectrum(result)
        except ValueError as error:
            raise ValueError(
                "retraction failed: the result is not numerically positive "
                f"definite ({error})"
            ) from error
        return result

    @_equation("EQ-OPT-RIEM-009")
    def exponential(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return ``P^(1/2) exp(P^(-1/2) V P^(-1/2)) P^(1/2)``.

        The exponential map of the affine-invariant metric: the geodesic
        ``t -> Exp_P(t V)`` is ``P^(1/2) exp(t W) P^(1/2)`` with
        ``W = P^(-1/2) V P^(-1/2)``. For scalar ``P = p`` it is
        ``p exp(v / p)``.

        Args:
            x: Point ``P``.
            v: Symmetric tangent vector ``V``.

        Returns:
            The point ``Exp_P(V)`` (symmetrized against rounding).

        Raises:
            ValueError: If ``x`` is not SPD, or the result is not finite or is
                numerically singular (smallest eigenvalue at most
                ``16 n eps`` times the largest, e.g. after underflow).

        References:
            [EQ-OPT-RIEM-009].

        """
        return self._from_function_of_frame(x, v, "exp")

    @_equation("EQ-OPT-RIEM-009")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the retraction selected at construction.

        ``"exponential"`` is :meth:`exponential`; ``"quadratic"`` is
        ``P + V + V P^-1 V / 2``. Both are second-order retractions (the
        curve ``t -> R_P(t V)`` has the geodesic's first and second
        derivatives at ``t = 0``).

        Args:
            x: Point ``P``.
            v: Symmetric tangent vector ``V``.

        Returns:
            The retracted point.

        Raises:
            ValueError: If ``x`` is not SPD, or the result is not finite or is
                numerically singular (as for :meth:`exponential`).

        References:
            [EQ-OPT-RIEM-009].

        """
        name = "exp" if self._retraction == "exponential" else "quadratic"
        return self._from_function_of_frame(x, v, name)

    @_equation("EQ-OPT-RIEM-009")
    def logarithm(self, x: Sequence[float], y: Sequence[float]) -> Vector:
        """Return ``P^(1/2) log(P^(-1/2) Q P^(-1/2)) P^(1/2)``, the inverse map.

        Args:
            x: Point ``P``.
            y: Point ``Q``.

        Returns:
            The tangent vector ``V`` at ``P`` with ``Exp_P(V) = Q``.

        Raises:
            ValueError: If ``x`` or ``y`` is not SPD.

        References:
            [EQ-OPT-RIEM-009].

        """
        values, vectors, _ = self._spectrum(x)
        self._spectrum(y)
        size = self._order
        yt = _congruence(vectors, self._matrix(y, "y"))
        frame = _symmetric_part(
            tuple(
                tuple(yt[i][j] / math.sqrt(values[i] * values[j]) for j in range(size))
                for i in range(size)
            )
        )
        nu, basis = symmetric_eigen(frame)
        if not nu[0] > 0.0:
            raise ValueError("y is not positive definite relative to x")
        function = _spectral_function(basis, [math.log(m) for m in nu])
        scaled = tuple(
            tuple(
                function[i][j] * math.sqrt(values[i] * values[j]) for j in range(size)
            )
            for i in range(size)
        )
        return _flatten(_symmetric_part(_expand(vectors, scaled)))

    @_equation("EQ-OPT-RIEM-009")
    def distance(self, x: Sequence[float], y: Sequence[float]) -> float:
        """Return ``||log(P^(-1/2) Q P^(-1/2))||_F``, the geodesic distance.

        Args:
            x: Point ``P``.
            y: Point ``Q``.

        Returns:
            The distance, equal to ``norm(x, logarithm(x, y))``.

        References:
            [EQ-OPT-RIEM-009].

        """
        return self.norm(x, self.logarithm(x, y))
