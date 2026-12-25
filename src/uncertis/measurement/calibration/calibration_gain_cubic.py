"""A cubic term per channel in the matrix-gain calibration.

The multichannel calibration of
:mod:`uncertis.measurement.calibration.calibration_matrix_gain` and its quadratic
extension in :mod:`uncertis.measurement.calibration.calibration_gain_quadratic` are
carried one order further. The model is

``y = G x + Q(x) + C(x) + b + e``,  ``e ~ N(0, Sigma_e)``,

with ``Q_j(x) = sum_t c_jt x_k(t) x_l(t)`` over a stated list of index pairs
and ``C_j(x) = sum_s d_js x_a(s) x_b(s) x_c(s)`` over a stated list of index
triples ``(a, b, c)``, ``a <= b <= c``. Both lists are the same for every
channel and the coefficients ``c`` and ``d`` are unknown and differ by
channel. The model is linear in ``(G, c, d, b)``.

- :func:`full_cubic_terms` and :func:`cube_terms` list every cubic monomial
  and the pure cubes ``x_k^3`` of ``q`` quantities.
- :func:`cubic_gain_fit` is the least-squares fit on the augmented design
  ``(x, monomials, 1)`` with covariance ``Sigma_e kron (X'X)^-1``
  [EQ-MEAS-CAL-100]. It refuses a design whose columns are not independent
  beyond a stated rank threshold, and with no cubic terms it equals
  :func:`~uncertis.measurement.calibration.calibration_gain_quadratic.quadratic_gain_fit`.
- :func:`cubic_gain_inverse_prediction` recovers ``x`` from a new reading by
  Newton iteration on the weighted least-squares condition, with the
  first-order covariance by the implicit-function theorem [EQ-MEAS-CAL-101].
  A cubic of one channel can be non-monotone, so the inverse problem can have
  several roots in the calibrated range: the function scans a grid over the
  range, starts Newton from the best grid basins, and reports the roots that
  fit equally well, the estimate it returns and the rule it used
  [EQ-MEAS-CAL-102].

What is derived, what is classical, what was read. Every formula is derived
here; no published source was read for this module. Ordinary least squares on
an augmented design, Newton's method on a stationarity condition and the
implicit-function theorem are classical and were not read. The rank threshold
of the design is a rule chosen here, not a result.

What the tests check. Without a cubic term the fit equals
``quadratic_gain_fit`` to 1e-12 and the inverse equals
``quadratic_gain_inverse_prediction`` to 1e-10; noise-free cubic data are
recovered to rounding; the normal equations are solved a second time by a
Gaussian elimination written in the test; the coefficient covariance is
compared with a seeded simulation within Monte Carlo standard errors; the
Jacobians of the inverse prediction equal central differences of a solution
found by a Newton iteration on hand-written features that does not use this
module; the inverse covariance equals a seeded simulation within Monte Carlo
standard errors; a one-channel non-monotone cubic with two roots and one with
three roots in the calibrated range give the roots found by a closed form;
two channels with readings near 100 and different noise scales return the
true root whatever the offset, mirror minima of equal objective are equal
while a gap of 1e-5 in the objective is not, roots 0.005 of the range apart
are kept apart, a root 0.01 of the range beyond the end is outside, and the
results do not change with the units of ``x`` (1e-8, 1 and 1e4); ``unique`` is
false for a reading with no root in the range, for a truncated list of grid
basins, for an unconverged run, for a minimum with a non-zero residual when
``p = q`` and for a grid of four points per quantity; and the refusals (a
design with too few standards for its terms, a non-finite value, index triples
out of range) raise. The tests do not prove that the scan finds every root: it
finds the roots whose basins the grid separates, and a pair of roots closer
than one grid cell can be missed.

References:
    [EQ-MEAS-CAL-100], [EQ-MEAS-CAL-101], [EQ-MEAS-CAL-102],
    [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._dense import zeros as _zeros
from uncertis.measurement.calibration.calibration_gain_quadratic import (
    QuadraticGainFit,
    _check_terms,
    _freeze,
    _reference_frame,
)
from uncertis.measurement.calibration.calibration_matrix_gain import (
    MatrixGainInverse,
    _rows,
    _vector,
)
from uncertis.measurement.calibration.calibration_matrix_gain import (
    _covariance as _symmetric,
)
from uncertis.numerics.linalg import inverse_spd, matmul, matvec, transpose

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]
Terms = tuple[tuple[int, ...], ...]

_MAX_INVERSE_ITERATIONS = 100
_FLOOR = 1e-7
_MAX_GRID = 20000
_ROOT_MERGE = 1e-6
_RANGE_MARGIN = 1e-9
_ROUNDING_TERMS = 16.0
_EQUAL_FACTOR = 4.0
_MIN_UNIQUE_POINTS = 5
_MERGE_PER_TOLERANCE = 1e3


@_equation("EQ-MEAS-CAL-100")
@_scientific_method(
    "uncertis.full_cubic_terms", operation="measurement.calibration.cubic_term_list"
)
def full_cubic_terms(q: int) -> tuple[tuple[int, int, int], ...]:
    """Return every product ``x_a x_b x_c`` with ``a <= b <= c``.

    Args:
        q: Number of quantities.

    Returns:
        The index triples in lexicographic order; there are
        ``q (q + 1) (q + 2) / 6`` of them.

    Raises:
        ValueError: If ``q`` is not a positive integer.

    References:
        [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

    """
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise ValueError("q must be a positive integer")
    return tuple((a, b, c) for a in range(q) for b in range(a, q) for c in range(b, q))


@_equation("EQ-MEAS-CAL-100")
def cube_terms(q: int) -> tuple[tuple[int, int, int], ...]:
    """Return the cubes ``x_k^3`` of ``q`` quantities (no mixed products).

    Args:
        q: Number of quantities.

    Returns:
        The index triples ``(k, k, k)``.

    Raises:
        ValueError: If ``q`` is not a positive integer.

    References:
        [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

    """
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise ValueError("q must be a positive integer")
    return tuple((k, k, k) for k in range(q))


@_equation("EQ-MEAS-CAL-100")
def _check_triples(
    terms: Sequence[Sequence[int]], q: int
) -> tuple[tuple[int, int, int], ...]:
    """Validate the index triples of the cubic terms.

    Args:
        terms: Index triples ``(a, b, c)`` with ``a <= b <= c``.
        q: Number of quantities.

    Returns:
        The triples as tuples.

    Raises:
        ValueError: If a triple is malformed, out of range or repeated.

    References:
        [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

    """
    out: list[tuple[int, int, int]] = []
    for triple in terms:
        if isinstance(triple, str) or not isinstance(triple, Sequence):
            raise ValueError("every cubic term is a triple of indices")
        if len(triple) != 3:
            raise ValueError("every cubic term is a triple of indices")
        a, b, c = triple
        for value in (a, b, c):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("term indices must be integers")
        if not 0 <= a <= b <= c < q:
            raise ValueError("cubic term indices must satisfy 0 <= a <= b <= c < q")
        out.append((a, b, c))
    if len(set(out)) != len(out):
        raise ValueError("cubic terms must not repeat")
    return tuple(out)


@_equation("EQ-MEAS-CAL-100")
def _features(x: Vector, monomials: Terms) -> Vector:
    """Return ``(x, monomials of x, 1)``.

    Args:
        x: Reference vector.
        monomials: Index tuples of the quadratic and cubic terms.

    Returns:
        The feature vector of length ``q + len(monomials) + 1``.

    References:
        [EQ-MEAS-CAL-100].

    """
    return (*x, *(math.prod(x[i] for i in term) for term in monomials), 1.0)


@_equation("EQ-MEAS-CAL-100")
def _shifted(x: Vector, origin: Vector) -> Vector:
    """Return ``x - origin``.

    References:
        [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

    """
    return tuple(a - b for a, b in zip(x, origin, strict=True))


@dataclass(frozen=True, slots=True)
class _CentredBasis:
    """Columns that span the model and are well scaled about the centre ``m``.

    With ``u = x - m`` the columns are ``u``, the products ``u_k u_l`` of the
    stated pairs, one column ``w_s`` per cubic term and the constant. Expanding
    ``x_a x_b x_c`` gives ``u_a u_b u_c + m_a u_b u_c + m_b u_a u_c +
    m_c u_a u_b`` plus terms of degree one and zero. ``w_s`` keeps the cubic
    product and the products of pairs that are NOT stated; everything else lies
    in the span of the other columns. The columns therefore span exactly the
    model ``(x, pairs, triples, 1)``, at any offset of the references.

    Attributes:
        centre: ``m``.
        pairs: The stated pairs.
        triples: The cubic terms.
        extra: The pairs that only the cubic terms bring in.
        shares: For every cubic term, the coefficient of each pair in its
            expansion.

    References:
        [EQ-MEAS-CAL-100].

    """

    centre: Vector
    pairs: tuple[tuple[int, int], ...]
    triples: tuple[tuple[int, int, int], ...]
    extra: tuple[tuple[int, int], ...]
    shares: tuple[dict[tuple[int, int], float], ...]

    @classmethod
    @_equation("EQ-MEAS-CAL-100")
    def about(
        cls,
        centre: Vector,
        pairs: tuple[tuple[int, int], ...],
        triples: tuple[tuple[int, int, int], ...],
    ) -> _CentredBasis:
        """Return the basis for the stated terms about ``centre``.

        References:
            [EQ-MEAS-CAL-100].

        """
        shares: list[dict[tuple[int, int], float]] = []
        extra: list[tuple[int, int]] = []
        for a, b, c in triples:
            share: dict[tuple[int, int], float] = {}
            for left, pair in ((a, (b, c)), (b, (a, c)), (c, (a, b))):
                share[pair] = share.get(pair, 0.0) + centre[left]
            shares.append(share)
            extra.extend(p for p in share if p not in pairs and p not in extra)
        return cls(centre, pairs, triples, tuple(extra), tuple(shares))

    @_equation("EQ-MEAS-CAL-100")
    def row(self, u: Vector) -> Vector:
        """Return the columns at one centred reference vector.

        References:
            [EQ-MEAS-CAL-100].

        """
        return (
            *u,
            *(u[k] * u[m] for k, m in self.pairs),
            *(
                math.fsum(
                    [u[a] * u[b] * u[c]]
                    + [share[p] * u[p[0]] * u[p[1]] for p in self.extra if p in share]
                )
                for (a, b, c), share in zip(self.triples, self.shares, strict=True)
            ),
            1.0,
        )

    @_equation("EQ-MEAS-CAL-100")
    def to_centred_model(self) -> Matrix:
        """Return ``C`` with ``theta_u = C beta`` for the monomials of ``u``.

        The rows are ordered as ``(u, pairs, extra, triples, 1)``.

        References:
            [EQ-MEAS-CAL-100].

        """
        q, m, r = len(self.centre), len(self.pairs), len(self.triples)
        width = q + m + r + 1
        rows = [[1.0 if t == k else 0.0 for t in range(width)] for k in range(q + m)]
        for pair in self.extra:
            line = [0.0] * width
            for s, share in enumerate(self.shares):
                line[q + m + s] = share.get(pair, 0.0)
            rows.append(line)
        rows.extend(
            [1.0 if t == k else 0.0 for t in range(width)] for k in range(q + m, width)
        )
        return _freeze(rows)

    @_equation("EQ-MEAS-CAL-100")
    def to_model_about_zero(self) -> Matrix:
        """Return ``Z`` with ``theta = Z beta`` for the monomials of ``x``.

        The expansion is formed in exact rational arithmetic and rounded once
        per entry: at a large offset its terms cancel.

        References:
            [EQ-MEAS-CAL-100].

        """
        q, m, r = len(self.centre), len(self.pairs), len(self.triples)
        width = q + m + r + 1
        at = [Fraction(v) for v in self.centre]
        index = {pair: q + t for t, pair in enumerate(self.pairs)}
        columns = [[Fraction(0)] * width for _ in range(width)]
        for k in range(q):
            columns[k][k], columns[k][-1] = Fraction(1), -at[k]
        for (k, n), t in index.items():
            column = columns[t]
            column[t] = Fraction(1)
            column[k] -= at[n]
            column[n] -= at[k]
            column[-1] += at[k] * at[n]
        for s, (a, b, c) in enumerate(self.triples):
            # w_s = x_a x_b x_c - (the stated pairs, linear and constant part of
            # its expansion about the centre), all written in x.
            column = columns[q + m + s]
            column[q + m + s] = Fraction(1)
            for left, (k, n) in ((a, (b, c)), (b, (a, c)), (c, (a, b))):
                if (k, n) in index:
                    for t, v in enumerate(columns[index[(k, n)]]):
                        column[t] -= at[left] * v
                rest = at[k] * at[n]
                column[left] -= rest
                column[-1] += rest * at[left]
            column[-1] -= at[a] * at[b] * at[c]
        columns[-1][-1] = Fraction(1)
        return transpose(tuple(tuple(float(v) for v in col) for col in columns))


@_equation("EQ-MEAS-CAL-101")
def _monomial_derivatives(
    x: Vector, term: tuple[int, ...]
) -> tuple[float, Vector, Matrix]:
    """Return a monomial, its gradient and its Hessian.

    For ``m(x) = prod_i x_(t_i)`` the derivative with respect to ``x_u`` is
    the sum, over the positions ``i`` with ``t_i = u``, of the product of the
    other factors, and the second derivative with respect to ``x_u`` and
    ``x_v`` is the sum, over the ordered pairs of distinct positions
    ``(i, j)`` with ``t_i = u`` and ``t_j = v``, of the product of the
    remaining factors [EQ-MEAS-CAL-101].

    Args:
        x: Reference vector.
        term: Index tuple of the monomial.

    Returns:
        The value, the gradient (length ``q``) and the Hessian (``q`` by ``q``).

    References:
        [EQ-MEAS-CAL-101].

    """
    q = len(x)
    d = len(term)
    grad = [0.0] * q
    hess = _zeros(q, q)
    for i in range(d):
        grad[term[i]] += math.prod(x[term[c]] for c in range(d) if c != i)
        for j in range(d):
            if j != i:
                hess[term[i]][term[j]] += math.prod(
                    x[term[c]] for c in range(d) if c not in (i, j)
                )
    return math.prod(x[i] for i in term), tuple(grad), _freeze(hess)


@_equation("EQ-MEAS-CAL-101")
def _feature_gradient(x: Vector, monomials: Terms) -> Matrix:
    """Return the derivative of the features with respect to ``x``.

    Args:
        x: Reference vector.
        monomials: Index tuples of the quadratic and cubic terms.

    Returns:
        The ``(q + len(monomials) + 1)`` by ``q`` matrix whose row ``t`` is
        ``d phi_t / d x``.

    References:
        [EQ-MEAS-CAL-101].

    """
    q = len(x)
    rows: list[Vector] = [
        tuple(1.0 if a == k else 0.0 for a in range(q)) for k in range(q)
    ]
    for term in monomials:
        rows.append(_monomial_derivatives(x, term)[1])
    rows.append((0.0,) * q)
    return tuple(rows)


@dataclass(frozen=True)
class CubicGainFit:
    """Least-squares gain, quadratic, cubic coefficients and offset.

    The model is ``y_j = sum_k G_jk x_k + sum_t c_jt x_k(t) x_l(t) +
    sum_s d_js x_a(s) x_b(s) x_c(s) + b_j``. The stacked coefficient vector
    orders the channels one after the other, each as its ``q`` gains, its
    ``m`` quadratic coefficients, its ``r`` cubic coefficients and its offset,
    so the entry of channel ``j`` and feature ``t`` is at
    ``j (q + m + r + 1) + t``.

    Attributes:
        gain: The ``p`` by ``q`` gain matrix ``G``.
        quadratic: The ``p`` by ``m`` quadratic coefficients ``c``.
        cubic: The ``p`` by ``r`` cubic coefficients ``d``.
        offset: The offsets ``b``.
        quadratic_terms: The index pairs of the quadratic terms.
        cubic_terms: The index triples of the cubic terms.
        covariance: Covariance of the stacked coefficients,
            ``Sigma_e kron (X'X)^-1``.
        error_covariance: ``Sigma_e``, stated or estimated from the residuals.
        error_known: Whether ``Sigma_e`` was stated.
        design_inverse: ``(X'X)^-1`` for the augmented design.
        n: Number of reference standards.
        dof: ``n - q - m - r - 1``.
        x_range: The smallest and largest reference value of each quantity,
            the calibrated range.
        min_pivot: The smallest pivot of the rank check (see
            :func:`cubic_gain_fit`).
        centre: The mid-range of every reference quantity, about which
            :func:`cubic_gain_fit` formed its design; empty for a fit built by
            hand.
        centred: The same model in ``u = x - centre``. Its quadratic terms
            also hold the products that a cubic term brings in when it is
            expanded about the centre. Prediction and inverse prediction use
            it, because the coefficients about zero carry the size of the
            references and cancel; ``None`` when absent.
        centred_source: The gain, quadratic, cubic, offset and covariance that
            were returned with ``centred``. A fit in which one of them was
            replaced is evaluated about zero.

    References:
        [EQ-MEAS-CAL-100].

    """

    gain: Matrix
    quadratic: Matrix
    cubic: Matrix
    offset: Vector
    quadratic_terms: tuple[tuple[int, int], ...]
    cubic_terms: tuple[tuple[int, int, int], ...]
    covariance: Matrix
    error_covariance: Matrix
    error_known: bool
    design_inverse: Matrix
    n: int
    dof: int
    x_range: tuple[tuple[float, float], ...]
    min_pivot: float
    centre: Vector = ()
    centred: CubicGainFit | None = None
    centred_source: tuple[Matrix, Matrix, Matrix, Vector, Matrix] | None = None

    @_equation("EQ-MEAS-CAL-100")
    def frame(self) -> tuple[CubicGainFit, Vector]:
        """Return the model to evaluate and the origin of its variable.

        Returns:
            The centred model and the centre while the fit holds the values
            that were computed with it, otherwise the fit and a zero vector.

        References:
            [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

        """
        held = (self.gain, self.quadratic, self.cubic, self.offset, self.covariance)
        if self.centred is not None and held == self.centred_source:
            return self.centred, self.centre
        return self, (0.0,) * self.n_inputs

    @property
    @_equation("EQ-MEAS-CAL-100")
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    @_equation("EQ-MEAS-CAL-100")
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    @property
    @_equation("EQ-MEAS-CAL-100")
    def n_quadratic(self) -> int:
        """Return the number of quadratic terms ``m``.

        References:
            [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

        """
        return len(self.quadratic_terms)

    @property
    @_equation("EQ-MEAS-CAL-100")
    def n_cubic(self) -> int:
        """Return the number of cubic terms ``r``.

        References:
            [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

        """
        return len(self.cubic_terms)

    @property
    @_equation("EQ-MEAS-CAL-100")
    def monomials(self) -> Terms:
        """Return the quadratic index pairs followed by the cubic triples.

        References:
            [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

        """
        return (*self.quadratic_terms, *self.cubic_terms)

    @property
    @_equation("EQ-MEAS-CAL-100")
    def coefficients(self) -> Matrix:
        """Return the coefficients of every channel as ``(G_j, c_j, d_j, b_j)``.

        References:
            [EQ-MEAS-CAL-100]. No mathematical equation is evaluated.

        """
        return tuple(
            (*self.gain[j], *self.quadratic[j], *self.cubic[j], self.offset[j])
            for j in range(self.n_channels)
        )

    @_equation("EQ-MEAS-CAL-100")
    def predict(self, x: Sequence[float]) -> Vector:
        """Return the indications ``G x + Q(x) + C(x) + b`` for a vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` fitted indications.

        Raises:
            ValueError: If ``x`` has the wrong length or is not finite.

        References:
            [EQ-MEAS-CAL-100].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        model, origin = self.frame()
        phi = _features(_shifted(xs, origin), model.monomials)
        return tuple(
            math.fsum(c * f for c, f in zip(row, phi, strict=True))
            for row in model.coefficients
        )

    @_equation("EQ-MEAS-CAL-101")
    def jacobian(self, x: Sequence[float]) -> Matrix:
        """Return ``d f / d x = G + dQ/dx + dC/dx`` at a reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` by ``q`` matrix.

        Raises:
            ValueError: If ``x`` has the wrong length or is not finite.

        References:
            [EQ-MEAS-CAL-101].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        model, origin = self.frame()
        grad = _feature_gradient(_shifted(xs, origin), model.monomials)
        return tuple(
            tuple(
                math.fsum(row[t] * grad[t][a] for t in range(len(row)))
                for a in range(len(xs))
            )
            for row in model.coefficients
        )

    @_equation("EQ-MEAS-CAL-100")
    def as_quadratic_fit(self) -> QuadraticGainFit:
        """Return the fit as a :class:`QuadraticGainFit` when it has no cubic term.

        Returns:
            The quadratic fit with the same coefficients and covariance.

        Raises:
            ValueError: If the model has cubic terms.

        References:
            [EQ-MEAS-CAL-100].

        """
        if self.cubic_terms:
            raise ValueError("a model with cubic terms is not a quadratic fit")
        model, origin = self.frame()
        centred = None if model is self else model.as_quadratic_fit()
        return QuadraticGainFit(
            gain=self.gain,
            quadratic=self.quadratic,
            offset=self.offset,
            terms=self.quadratic_terms,
            covariance=self.covariance,
            error_covariance=self.error_covariance,
            error_known=self.error_known,
            design_inverse=self.design_inverse,
            n=self.n,
            dof=self.dof,
            centre=() if centred is None else origin,
            centred=centred,
            centred_source=None
            if centred is None
            else (self.gain, self.quadratic, self.offset, self.covariance),
        )


@_equation("EQ-MEAS-CAL-100")
def _rank_check(gram: Matrix, tolerance: float) -> float:
    """Return the smallest pivot of a unit-diagonal Gram matrix.

    The Cholesky pivot of column ``t`` of a Gram matrix with unit diagonal is
    the squared sine of the angle between that column and the span of the
    earlier columns, ``1 - R_t^2``. A pivot at or below ``tolerance`` means
    the column is numerically in that span.

    Args:
        gram: Gram matrix of the unit-norm design columns.
        tolerance: Pivot at or below which the design is refused.

    Returns:
        The smallest pivot.

    Raises:
        ValueError: If a pivot is at or below ``tolerance`` or not finite.

    References:
        [EQ-MEAS-CAL-100].

    """
    w = len(gram)
    lower = _zeros(w, w)
    smallest = math.inf
    for t in range(w):
        for s in range(t + 1):
            acc = gram[t][s] - math.fsum(lower[t][k] * lower[s][k] for k in range(s))
            if s == t:
                if not acc > tolerance:
                    raise ValueError(
                        "the reference vectors do not span the design: "
                        f"column {t} has pivot {acc:.3g}, not above the rank "
                        f"threshold {tolerance:.3g}"
                    )
                smallest = min(smallest, acc)
                lower[t][t] = math.sqrt(acc)
            else:
                lower[t][s] = acc / lower[s][s]
    return smallest


@_equation("EQ-MEAS-CAL-100")
@_scientific_method(
    "uncertis.cubic_gain_fit",
    operation="measurement.calibration.polynomial_gain_estimation",
)
def cubic_gain_fit(
    x: Sequence[object],
    y: Sequence[object],
    cubic_terms: Sequence[Sequence[int]],
    *,
    quadratic_terms: Sequence[Sequence[int]] = (),
    error_covariance: Sequence[Sequence[float]] | None = None,
    rank_tolerance: float = 1e-12,
) -> CubicGainFit:
    """Fit ``y = G x + Q(x) + C(x) + b`` to reference standards by least squares.

    With the augmented design rows ``phi(x_i) = (x_i, monomials, 1)``
    collected in ``X`` the coefficients of every channel are
    ``(X'X)^-1 X' y_j``. They are computed about the centre of the references
    in columns that span the same model, so the answer and the rank check do
    not depend on where the references lie. ``cov(vec B) = Sigma_e kron
    (X'X)^-1``; without a stated ``Sigma_e`` it is estimated by
    ``R'R / (n - q - m - r - 1)`` [EQ-MEAS-CAL-100]. The columns are scaled to
    unit Euclidean norm before the normal equations are formed, which does not
    change the result. The Cholesky pivot ``1 - R_t^2`` of the scaled Gram
    matrix is the squared sine of the angle between column ``t`` and the span
    of the earlier columns; the design is refused when a pivot is not above
    ``rank_tolerance`` (default 1e-12, a rule chosen here: at that pivot the
    Gram matrix has a condition number of at least 1e12). With empty
    ``cubic_terms`` the fit is
    :func:`~uncertis.measurement.calibration.calibration_gain_quadratic.quadratic_gain_fit`.

    Args:
        x: ``n`` exact reference vectors of ``q`` values (scalars allowed
            for ``q = 1``).
        y: ``n`` reading vectors of ``p`` values (scalars allowed).
        cubic_terms: Index triples ``(a, b, c)``, ``0 <= a <= b <= c < q``,
            of the cubic terms present in every channel (empty for none);
            see :func:`full_cubic_terms` and :func:`cube_terms`.
        quadratic_terms: Index pairs ``(k, l)``, ``0 <= k <= l < q``, of the
            quadratic terms present in every channel.
        error_covariance: Stated ``p`` by ``p`` covariance of the errors;
            estimated from the residuals when omitted.
        rank_tolerance: Pivot threshold of the rank check, in ``(0, 1)``.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid or not finite, the index lists
            are invalid, there are too few standards for the terms, or the
            design is singular by the rank threshold.

    References:
        [EQ-MEAS-CAL-100].

    """
    xs, ys = _rows(x, "x"), _rows(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same number of standards")
    tol = require_finite_real(rank_tolerance, name="rank_tolerance")
    if not 0.0 < tol < 1.0:
        raise ValueError("rank_tolerance must be in (0, 1)")
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    qt = _check_terms(quadratic_terms, q)
    ct = _check_triples(cubic_terms, q)
    mono: Terms = (*qt, *ct)
    width = q + len(mono) + 1
    need = width if error_covariance is not None else width + 1
    if n < need:
        raise ValueError(
            f"at least {need} reference standards are required for {width} "
            "coefficients per channel"
        )
    centre = _reference_frame(xs)[0]
    us = tuple(_shifted(row, centre) for row in xs)
    basis = _CentredBasis.about(centre, qt, ct)
    design = tuple(basis.row(u) for u in us)
    norms = tuple(
        math.sqrt(math.fsum(row[t] * row[t] for row in design)) for t in range(width)
    )
    if any(s == 0.0 for s in norms):
        raise ValueError("the reference vectors do not span the design")
    scaled = tuple(tuple(row[t] / norms[t] for t in range(width)) for row in design)
    st = transpose(scaled)
    gram = matmul(st, scaled)
    pivot = _rank_check(gram, tol)
    try:
        c_scaled = inverse_spd(gram)
    except ValueError as exc:
        raise ValueError("the reference vectors do not span the design") from exc
    beta_inverse = tuple(
        tuple(c_scaled[a][b] / (norms[a] * norms[b]) for b in range(width))
        for a in range(width)
    )
    ycols = transpose(ys)
    beta = tuple(
        tuple(
            v / s for v, s in zip(matvec(c_scaled, matvec(st, col)), norms, strict=True)
        )
        for col in ycols
    )
    fitted = tuple(matvec(design, c) for c in beta)
    resid = tuple(tuple(ycols[j][i] - fitted[j][i] for i in range(n)) for j in range(p))
    dof = n - width
    if error_covariance is None:
        sigma = tuple(
            tuple(
                math.fsum(resid[j][i] * resid[m][i] for i in range(n)) / dof
                for m in range(p)
            )
            for j in range(p)
        )
    else:
        sigma = _symmetric(error_covariance, p, "error_covariance")
    error_known = error_covariance is not None

    def written(
        transform: Matrix,
        pairs: tuple[tuple[int, int], ...],
        points: Matrix,
        origin: Vector = (),
        centred: CubicGainFit | None = None,
    ) -> CubicGainFit:
        """Return the fit with the coefficients ``transform beta``.

        References:
            [EQ-MEAS-CAL-100].

        """
        size, mq = len(transform), len(pairs)
        coef = tuple(matvec(transform, c) for c in beta)
        inverse = matmul(matmul(transform, beta_inverse), transpose(transform))
        if not all(math.isfinite(v) for row in (*coef, *inverse) for v in row):
            raise ValueError(
                "the coefficients are not representable in the units of the references"
            )
        parts = (
            tuple(tuple(c[:q]) for c in coef),
            tuple(tuple(c[q : q + mq]) for c in coef),
            tuple(tuple(c[q + mq : size - 1]) for c in coef),
            tuple(c[size - 1] for c in coef),
            tuple(
                tuple(
                    sigma[j][m] * inverse[k][s] for m in range(p) for s in range(size)
                )
                for j in range(p)
                for k in range(size)
            ),
        )
        return CubicGainFit(
            gain=parts[0],
            quadratic=parts[1],
            cubic=parts[2],
            offset=parts[3],
            quadratic_terms=pairs,
            cubic_terms=ct,
            covariance=parts[4],
            error_covariance=sigma,
            error_known=error_known,
            design_inverse=inverse,
            n=n,
            dof=dof,
            x_range=tuple(
                (min(row[a] for row in points), max(row[a] for row in points))
                for a in range(q)
            ),
            min_pivot=pivot,
            centre=origin,
            centred=centred,
            centred_source=None if centred is None else parts,
        )

    centred_fit = written(basis.to_centred_model(), (*qt, *basis.extra), us)
    return written(basis.to_model_about_zero(), qt, xs, centre, centred_fit)


@dataclass(frozen=True)
class CubicGainInverse(MatrixGainInverse):
    """Inverse prediction of ``x`` with a cubic term, by Newton iteration.

    It has the fields and methods of
    :class:`~uncertis.measurement.calibration.calibration_matrix_gain.MatrixGainInverse`;
    ``parameter_jacobian`` has ``p (q + m + r + 1)`` columns in the order of
    :class:`CubicGainFit`. The covariance is first order at the returned
    root and says nothing about the other roots.

    Attributes:
        iterations: Newton iterations of the run that gave the estimate.
        step_size: Largest change of ``x`` in the last iteration, in units of
            the calibrated range of each quantity.
        converged: Whether that run converged.
        objective: The weighted squared residual ``r' W r`` at the estimate.
        in_range: Whether the estimate lies in the calibrated range.
        scanned: Whether the grid scan was run.
        alternatives: Other points in the calibrated range whose objective
            equals that of the estimate to within the error bound of
            :func:`cubic_gain_inverse_prediction` (nearest the start first).
        worse_minima: Other local minima in the range with a larger
            objective (smallest objective first).
        scan_starts: Number of Newton runs started from grid basins.
        grid_points: Grid points per quantity (zero when not scanned).
        reproduces_reading: Whether the run converged and its residual is
            within the error bound of its computation (rounding of the
            residual plus the remaining error of the Newton step), that is
            whether the estimate is a root of ``f(x) = y0`` and not only a
            local minimum of the weighted residual.
        grid_basins: Number of local minima of the objective on the grid
            (zero when not scanned); Newton was started from the first
            ``scan_starts`` of them.
        unconverged_runs: Number of Newton runs (the first one and those from
            the grid basins) that did not converge or failed.

    References:
        [EQ-MEAS-CAL-101], [EQ-MEAS-CAL-102].

    """

    iterations: int
    step_size: float
    converged: bool
    objective: float
    in_range: bool
    scanned: bool
    alternatives: tuple[Vector, ...]
    worse_minima: tuple[Vector, ...]
    scan_starts: int
    grid_points: int
    reproduces_reading: bool
    grid_basins: int
    unconverged_runs: int

    @property
    @_equation("EQ-MEAS-CAL-102")
    def unique(self) -> bool:
        """Return whether the search found exactly one point and was complete.

        It is true only when the scan ran, the estimate lies in the calibrated
        range and its Newton run converged, no other equally good point was
        found, Newton was started from every basin of the grid, every run
        converged, the grid has at least five points per quantity, and the
        estimate reproduces the reading (``p = q``) or is the least-squares
        point (``p > q``). Otherwise it is false and ``note`` says why.

        References:
            [EQ-MEAS-CAL-102]. No other equation is evaluated.

        """
        return (
            self.scanned
            and self.in_range
            and self.converged
            and not self.alternatives
            and self.grid_basins <= self.scan_starts
            and self.unconverged_runs == 0
            and self.grid_points >= _MIN_UNIQUE_POINTS
            and (self.reproduces_reading or len(self.residual) > len(self.x))
        )

    @property
    @_equation("EQ-MEAS-CAL-102")
    def note(self) -> str:
        """Return sentences stating which branch produced the estimate.

        The first sentence says what the estimate is; the others state every
        condition that keeps ``unique`` false, and the last one the limit of
        any scan.

        References:
            [EQ-MEAS-CAL-102]. No mathematical equation is evaluated.

        """
        if not self.scanned:
            return (
                "no scan was run; the estimate is the Newton solution from the "
                "start and other roots were not looked for"
            )
        p, q = len(self.residual), len(self.x)
        word = "roots" if self.reproduces_reading else "local minima"
        parts: list[str] = []
        if not self.in_range:
            parts.append(
                "no root or local minimum of the residual in the calibrated "
                "range was found by the scan; the estimate is the Newton "
                "solution from the start, outside the range"
            )
        elif self.alternatives:
            parts.append(
                f"{len(self.alternatives) + 1} {word} with equal fit were found "
                "in the calibrated range; the estimate is the one nearest the "
                "start and the covariance is first order at that point only"
            )
        elif not self.converged:
            parts.append("the estimate is the last iterate of a Newton run")
        elif self.reproduces_reading:
            parts.append("one root in the calibrated range was found by the scan")
        elif p == q:
            parts.append(
                "the estimate is a local minimum of the residual with a "
                "non-zero residual: no exact root was found in the calibrated "
                "range"
            )
        else:
            parts.append(
                "the estimate is the local minimum of the weighted residual "
                "found by the scan"
            )
        if not self.converged:
            parts.append("its Newton run did not converge")
        if self.grid_basins > self.scan_starts:
            parts.append(
                f"the grid has {self.grid_basins} basins and Newton was started "
                f"from {self.scan_starts}"
            )
        if self.unconverged_runs:
            parts.append(f"{self.unconverged_runs} Newton runs did not converge")
        if self.grid_points < _MIN_UNIQUE_POINTS:
            parts.append(
                f"the grid has {self.grid_points} points per quantity, fewer "
                f"than {_MIN_UNIQUE_POINTS}"
            )
        parts.append("points closer together than one grid cell can be missed")
        return "; ".join(parts)


@_equation("EQ-MEAS-CAL-101")
def _model_terms(
    fit: CubicGainFit, x: Vector
) -> tuple[Vector, Matrix, tuple[Matrix, ...]]:
    """Return the mean, its Jacobian and the Hessians of every channel.

    Args:
        fit: The calibration fit.
        x: Reference vector.

    Returns:
        ``f(x)``, ``d f / d x`` and, for every channel, ``d^2 f_j / d x d x'``.

    References:
        [EQ-MEAS-CAL-101].

    """
    q = len(x)
    mono = fit.monomials
    derivs = [_monomial_derivatives(x, term) for term in mono]
    mean: list[float] = []
    jac: list[Vector] = []
    hess: list[Matrix] = []
    for row in fit.coefficients:
        mean.append(
            math.fsum(
                [row[k] * x[k] for k in range(q)]
                + [row[q + t] * derivs[t][0] for t in range(len(mono))]
                + [row[q + len(mono)]]
            )
        )
        jac.append(
            tuple(
                math.fsum(
                    [row[a]] + [row[q + t] * derivs[t][1][a] for t in range(len(mono))]
                )
                for a in range(q)
            )
        )
        hess.append(
            _freeze(
                [
                    [
                        math.fsum(
                            row[q + t] * derivs[t][2][a][b] for t in range(len(mono))
                        )
                        for b in range(q)
                    ]
                    for a in range(q)
                ]
            )
        )
    return tuple(mean), tuple(jac), tuple(hess)


@_equation("EQ-MEAS-CAL-101")
def _objective(fit: CubicGainFit, y0: Vector, w: Matrix, x: Vector) -> float:
    """Return the weighted squared residual ``r' W r`` at a point.

    Args:
        fit: The calibration fit.
        y0: The new reading.
        w: Weight matrix.
        x: Reference vector.

    Returns:
        ``(y0 - f(x))' W (y0 - f(x))``.

    References:
        [EQ-MEAS-CAL-101].

    """
    r = tuple(a - b for a, b in zip(y0, fit.predict(x), strict=True))
    wr = matvec(w, r)
    return math.fsum(a * b for a, b in zip(r, wr, strict=True))


@_equation("EQ-MEAS-CAL-101")
def _stationarity(
    fit: CubicGainFit, y0: Vector, w: Matrix, x: Vector
) -> tuple[Vector, Vector, Matrix, Matrix, Matrix, Vector]:
    """Return the residual, its weighting, the Jacobian and ``A`` at a point.

    Args:
        fit: The calibration fit.
        y0: The new reading.
        w: Weight matrix.
        x: Reference vector.

    Returns:
        The residual ``r``, ``W r``, the Jacobian ``J``, ``J' W``, the matrix
        ``A = J' W J - sum_a (W r)_a H_a`` and the score ``J' W r``.

    References:
        [EQ-MEAS-CAL-101].

    """
    p, q = fit.n_channels, len(x)
    mean, jac, hess = _model_terms(fit, x)
    r = tuple(a - b for a, b in zip(y0, mean, strict=True))
    wr = matvec(w, r)
    jw = matmul(transpose(jac), w)
    gauss = matmul(jw, jac)
    full = _freeze(
        [
            [
                gauss[a][b] - math.fsum(wr[c] * hess[c][a][b] for c in range(p))
                for b in range(q)
            ]
            for a in range(q)
        ]
    )
    return r, wr, jac, jw, full, matvec(jw, r)


@dataclass(frozen=True)
class _Run:
    """One Newton run.

    Attributes:
        x: The point reached.
        iterations: Iterations performed.
        step_size: Largest scaled step of the last iteration.
        converged: Whether the stopping rule was met.
        objective: ``r' W r`` at ``x``.
        minimum: Whether ``A`` is positive definite at ``x``.
        settled: Whether the run stopped through the stall rule and not
            through the tolerance.

    References:
        [EQ-MEAS-CAL-101].

    """

    x: Vector
    iterations: int
    step_size: float
    converged: bool
    objective: float
    minimum: bool
    settled: bool


@_equation("EQ-MEAS-CAL-101")
def _newton(
    fit: CubicGainFit,
    y0: Vector,
    w: Matrix,
    start: Vector,
    tol: float,
    widths: Vector,
) -> _Run:
    """Run Newton's method on the stationarity condition from a start.

    The step is ``A^-1 J' W r`` (the Gauss-Newton matrix ``J' W J`` when
    ``A`` is not positive definite), halved until the objective does not
    increase. The step is measured per quantity in units of the calibrated
    width of that quantity, so the stopping rule does not depend on the units
    of ``x``. The run is counted as converged when that step is below ``tol``
    or has stopped shrinking below ``1e-7`` for three iterations (the
    rounding floor of an ill-conditioned problem) [EQ-MEAS-CAL-101].

    Args:
        fit: The calibration fit.
        y0: The new reading.
        w: Weight matrix.
        start: Starting vector.
        tol: Step, in units of the calibrated widths, at which the iteration
            stops.
        widths: Calibrated width of every quantity.

    Returns:
        The run.

    Raises:
        ValueError: If neither ``A`` nor ``J' W J`` is positive definite.

    References:
        [EQ-MEAS-CAL-101].

    """
    x = start
    iterations = 0
    step_size = math.inf
    stalled = 0
    settled = False
    done = False
    for _ in range(_MAX_INVERSE_ITERATIONS):
        _, _, jac, jw, full, score = _stationarity(fit, y0, w, x)
        try:
            step = matvec(inverse_spd(full), score)
        except ValueError:
            try:
                step = matvec(inverse_spd(matmul(jw, jac)), score)
            except ValueError as exc:
                raise ValueError("the Jacobian must have full column rank") from exc
        previous, step_size = (
            step_size,
            max(abs(v) / wd for v, wd in zip(step, widths, strict=True)),
        )
        iterations += 1
        if step_size < tol:
            x = tuple(a + s for a, s in zip(x, step, strict=True))
            done = True
            break
        stalled = stalled + 1 if _FLOOR > step_size > 0.5 * previous else 0
        if stalled >= 3:
            x = tuple(a + s for a, s in zip(x, step, strict=True))
            settled = True
            break
        base = _objective(fit, y0, w, x)
        factor = 1.0
        moved = False
        for _ in range(40):
            trial = tuple(a + factor * s for a, s in zip(x, step, strict=True))
            if _objective(fit, y0, w, trial) <= base * (1.0 + 1e-14):
                x = trial
                moved = True
                break
            factor *= 0.5
        if not moved:
            break
    full = _stationarity(fit, y0, w, x)[4]
    try:
        inverse_spd(full)
        minimum = True
    except ValueError:
        minimum = False
    return _Run(
        x=x,
        iterations=iterations,
        step_size=step_size,
        converged=done or settled,
        objective=_objective(fit, y0, w, x),
        minimum=minimum,
        settled=settled,
    )


@_equation("EQ-MEAS-CAL-102")
def _grid_axes(fit: CubicGainFit, grid_points: int) -> tuple[tuple[float, ...], ...]:
    """Return the grid values of every quantity over the calibrated range.

    The number of points per quantity is ``grid_points`` reduced so that the
    whole grid has at most 20000 points, but at least three.

    Args:
        fit: The calibration fit.
        grid_points: Requested points per quantity.

    Returns:
        One tuple of equally spaced values per quantity, or an empty tuple
        when even three points per quantity exceed the cap.

    References:
        [EQ-MEAS-CAL-102].

    """
    q = fit.n_inputs
    if 3**q > _MAX_GRID:
        return ()
    per = grid_points
    while per > 3 and per**q > _MAX_GRID:
        per -= 1
    return tuple(
        tuple(lo + (hi - lo) * i / (per - 1) for i in range(per))
        for lo, hi in fit.x_range
    )


@_equation("EQ-MEAS-CAL-102")
def _scan_starts(
    fit: CubicGainFit,
    y0: Vector,
    w: Matrix,
    axes: tuple[tuple[float, ...], ...],
    n_starts: int,
) -> tuple[int, list[Vector]]:
    """Return the grid points that are local minima of the objective.

    A grid point is a local minimum when its objective is not above that of
    any of its ``2 q`` axis neighbours; the ``n_starts`` with the smallest
    objective are returned, smallest first [EQ-MEAS-CAL-102].

    Args:
        fit: The calibration fit.
        y0: The new reading.
        w: Weight matrix.
        axes: Grid values of every quantity.
        n_starts: Number of basins to return at most.

    Returns:
        The number of local minima of the grid and the chosen grid points.

    References:
        [EQ-MEAS-CAL-102].

    """
    q = len(axes)
    per = len(axes[0])
    total = per**q
    strides = [per ** (q - 1 - d) for d in range(q)]
    points: list[Vector] = []
    values: list[float] = []
    for flat in range(total):
        digits = [(flat // strides[d]) % per for d in range(q)]
        point = tuple(axes[d][digits[d]] for d in range(q))
        points.append(point)
        values.append(_objective(fit, y0, w, point))
    found: list[tuple[float, int]] = []
    for flat in range(total):
        digits = [(flat // strides[d]) % per for d in range(q)]
        smaller = False
        for d in range(q):
            for step in (-1, 1):
                if 0 <= digits[d] + step < per:
                    other = flat + step * strides[d]
                    if values[other] < values[flat]:
                        smaller = True
        if not smaller:
            found.append((values[flat], flat))
    found.sort()
    return len(found), [points[flat] for _, flat in found[:n_starts]]


@_equation("EQ-MEAS-CAL-101")
@_equation("EQ-MEAS-CAL-102")
@_source(
    "REF-JCGM-100-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Annex H.3 treats a linear calibration curve. Solving for multiple "
        "roots of a cubic gain model was not located."
    ),
)
@_scientific_method(
    "uncertis.cubic_gain_inverse_prediction",
    operation="measurement.calibration.polynomial_gain_inverse",
)
def cubic_gain_inverse_prediction(
    fit: CubicGainFit,
    y_new: Sequence[float],
    new_covariance: Sequence[Sequence[float]],
    *,
    weights: Sequence[Sequence[float]] | None = None,
    start: Sequence[float] | None = None,
    tolerance: float = 1e-11,
    scan: bool = True,
    grid_points: int = 41,
    n_starts: int = 6,
) -> CubicGainInverse:
    """Invert a cubic calibration for a new reading and report the roots.

    ``x`` minimises ``(y0 - f(x))' W (y0 - f(x))`` with
    ``f(x) = G x + Q(x) + C(x) + b``. With ``J = d f / d x``, ``r = y0 - f``
    and ``A = J'WJ - sum_a (W r)_a H_a`` (``H_a`` the Hessian of channel
    ``a``), Newton's method on ``J' W r = 0`` is run as in
    :func:`~uncertis.measurement.calibration.calibration_gain_quadratic.quadratic_gain_inverse_prediction`
    [EQ-MEAS-CAL-101]. By the implicit-function theorem
    ``dx/d theta_(j, t) = A^-1 ((d phi_t / d x) (W r)_j - J'W_{.j} phi_t)``,
    ``dx/dy0 = A^-1 J'W`` and
    ``cov(x) = Jt cov(theta) Jt' + M Sigma_0 M'``. The default weight is the
    identity for ``p = q`` and ``Sigma_0^-1`` otherwise.

    A cubic in one channel can be non-monotone, so several ``x`` can fit the
    reading equally well. The Newton step is measured per quantity in units of
    the calibrated width, so the stopping rule does not depend on the units of
    ``x``. With ``scan`` true the function (a) evaluates the objective on a
    grid over the calibrated range of the fit (``fit.x_range``) with
    ``grid_points`` per quantity (reduced so that the grid has at most 20000
    points; no scan is run when three points per quantity already exceed
    that, that is for ``q > 9``), (b) starts Newton from the ``n_starts`` grid
    points that are local minima of the objective with the smallest values
    and from the linear start, (c) keeps the converged runs at which ``A`` is
    positive definite, merges those closer than the larger of 1e-6 and 1e3
    times ``tolerance`` of the range, and keeps the ones inside the
    calibrated range (with a margin of 1e-9 of the range). A run reproduces
    the reading when it converged and its objective is at most four times
    its error bound ``2 |W r|' dr + dr' |W| dr``, with
    ``dr_j = 16 eps (|y0_j| + sum_t |theta_jt phi_t|) + sum_a |J_ja| e width_a``,
    where ``e`` is the last scaled step for a run that stopped through the
    stall rule and the square of the last scaled step for a run that stopped
    through ``tolerance`` (the remaining error of a Newton step, assuming
    quadratic convergence). The bound is therefore at the rounding level for
    the default ``tolerance`` and grows as ``tolerance`` squared when it is
    loosened; the Gauss-Newton fallback converges only linearly, and a run
    that uses it near a singular ``A`` can have a larger error than the bound
    says. Among the in-range runs two runs have equal fit when their
    objectives differ by at most four times the sum of their error bounds;
    runs that reproduce the reading are preferred to those that do not.
    The returned estimate is the equal-fit point nearest, in units of
    the range, to the start (the linear inverse of the model about the centre
    of the references, or ``start``); the others are in ``alternatives`` and
    the other local minima in ``worse_minima`` [EQ-MEAS-CAL-102]. When no run
    lies in the range the estimate is the Newton solution from the start and
    ``in_range`` is false. ``unique`` is true only when the scan ran, the
    estimate is in range and converged, no alternative was found, Newton was
    started from every grid basin (``grid_basins <= scan_starts``), every run
    converged, the grid has at least five points per quantity (so not for ``q``
    of 7 to 9), and the estimate reproduces the reading for ``p = q``; the
    ``note`` states each condition that fails. For ``p = q`` a minimum of the
    residual with a non-zero residual is reported as such and not as a root.
    The search is
    only as complete as the grid: points closer together than one grid cell
    can be missed, and ``unique`` means "the scan found no other equal point",
    not that none exists.

    Args:
        fit: The calibration fit.
        y_new: The new reading, ``p`` values.
        new_covariance: ``p`` by ``p`` covariance of the new reading,
            independent of the calibration.
        weights: Optional symmetric positive-definite ``p`` by ``p`` weight
            matrix.
        start: Optional starting vector of ``q`` values.
        tolerance: Step, in units of the calibrated width of each quantity, at
            which the iteration stops.
        scan: Whether to scan for other roots.
        grid_points: Requested grid points per quantity (at least 3).
        n_starts: Number of grid basins to start Newton from (at least 1).

    Returns:
        The estimate, its covariance, the Jacobians, the iteration record
        and the roots found.

    Raises:
        ValueError: If the shapes disagree, a value is not finite, the
            Jacobian has less than full column rank at the estimate, or the
            weights are not positive definite.

    References:
        [EQ-MEAS-CAL-101], [EQ-MEAS-CAL-102], [REF-JCGM-100-2008].

    """
    p, q = fit.n_channels, fit.n_inputs
    y0 = _vector(y_new, "y_new")
    if len(y0) != p:
        raise ValueError("y_new must have one value per channel")
    tol = require_finite_real(tolerance, name="tolerance")
    if tol <= 0.0:
        raise ValueError("tolerance must be positive")
    for name, value, least in (
        ("grid_points", grid_points, 3),
        ("n_starts", n_starts, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < least:
            raise ValueError(f"{name} must be at least {least}")
    sigma0 = _symmetric(new_covariance, p, "new_covariance")
    if weights is not None:
        w = _symmetric(weights, p, "weights")
        try:
            inverse_spd(w)
        except ValueError as exc:
            raise ValueError("weights must be positive definite") from exc
    elif p == q:
        w = tuple(tuple(1.0 if i == j else 0.0 for j in range(p)) for i in range(p))
    else:
        try:
            w = inverse_spd(sigma0)
        except ValueError as exc:
            raise ValueError(
                "new_covariance must be positive definite when p > q and no "
                "weights are given"
            ) from exc
    model, origin = fit.frame()
    if start is None:
        gw0 = matmul(transpose(model.gain), w)
        try:
            a0 = inverse_spd(matmul(gw0, model.gain))
        except ValueError as exc:
            raise ValueError("the gain matrix must have full column rank") from exc
        s0 = tuple(a - b for a, b in zip(y0, model.offset, strict=True))
        x_start = matvec(a0, matvec(gw0, s0))
    else:
        given = _vector(start, "start")
        if len(given) != q:
            raise ValueError("start must have one value per input")
        x_start = _shifted(given, origin)
    widths = tuple(
        hi - lo if hi > lo else max(abs(hi), 1.0) for lo, hi in model.x_range
    )

    def inside(point: Vector) -> bool:
        """Return whether a point lies in the calibrated range.

        Args:
            point: Reference vector.

        Returns:
            ``True`` when every component is within the range and the margin.

        References:
            [EQ-MEAS-CAL-102].

        """
        return all(
            lo - _RANGE_MARGIN * wd <= v <= hi + _RANGE_MARGIN * wd
            for v, (lo, hi), wd in zip(point, model.x_range, widths, strict=True)
        )

    def distance(a: Vector, b: Vector) -> float:
        """Return the largest component difference in units of the range.

        Args:
            a: First vector.
            b: Second vector.

        Returns:
            ``max_i |a_i - b_i| / width_i``.

        References:
            [EQ-MEAS-CAL-102].

        """
        return max(abs(u - v) / wd for u, v, wd in zip(a, b, widths, strict=True))

    def slack(run: _Run) -> float:
        """Return the uncertainty of the objective at a run.

        The error of each residual component is
        ``16 eps (|y0_j| + sum_t |theta_jt phi_t|)`` plus the error of the
        point, ``sum_a |J_ja| e_a width_a``, with ``e`` the last scaled step
        for a run that stopped through the stall rule (the step is then the
        noise floor) and ``e`` the square of the last scaled step for a run
        that stopped through the tolerance (the remaining error of a Newton
        step, taken as quadratic); the objective then has the error
        ``2 |W r|' dr + dr' |W| dr`` [EQ-MEAS-CAL-102].

        Args:
            run: A Newton run.

        Returns:
            The error bound of ``r' W r`` at the run.

        References:
            [EQ-MEAS-CAL-102].

        """
        mean, jac, _ = _model_terms(model, run.x)
        phi_run = _features(run.x, model.monomials)
        wr_run = matvec(w, tuple(a - b for a, b in zip(y0, mean, strict=True)))
        step = (
            run.step_size**2
            if run.converged and not run.settled
            else min(run.step_size, 1.0)
        )
        dr = tuple(
            _ROUNDING_TERMS
            * sys.float_info.epsilon
            * (
                abs(y0[j])
                + math.fsum(abs(c * f) for c, f in zip(row, phi_run, strict=True))
            )
            + math.fsum(abs(jac[j][a]) * step * widths[a] for a in range(q))
            for j, row in enumerate(model.coefficients)
        )
        return 2.0 * math.fsum(abs(wr_run[j]) * dr[j] for j in range(p)) + math.fsum(
            abs(w[j][k]) * dr[j] * dr[k] for j in range(p) for k in range(p)
        )

    def exact(run: _Run) -> bool:
        """Return whether a converged run has a residual within its error bound.

        Args:
            run: A Newton run.

        Returns:
            ``True`` when the run converged and ``r' W r`` is at most four
            times its error bound.

        References:
            [EQ-MEAS-CAL-102].

        """
        return run.converged and run.objective <= _EQUAL_FACTOR * slack(run)

    primary = _newton(model, y0, w, x_start, tol, widths)
    chosen = primary
    alternatives: tuple[Vector, ...] = ()
    worse: tuple[Vector, ...] = ()
    scan_starts = 0
    basins = 0
    unconverged = 0 if primary.converged else 1
    per = 0
    scanned = False
    axes = _grid_axes(model, grid_points) if scan else ()
    if axes:
        scanned = True
        per = len(axes[0])
        runs = [primary]
        basins, starts = _scan_starts(model, y0, w, axes, n_starts)
        for point in starts:
            scan_starts += 1
            try:
                run = _newton(model, y0, w, point, tol, widths)
            except ValueError:
                unconverged += 1
                continue
            unconverged += 0 if run.converged else 1
            runs.append(run)
        good = sorted(
            (r for r in runs if r.converged and r.minimum), key=lambda r: r.objective
        )
        merge = max(_ROOT_MERGE, _MERGE_PER_TOLERANCE * tol)
        distinct: list[_Run] = []
        for run in good:
            if all(distance(run.x, other.x) > merge for other in distinct):
                distinct.append(run)
        inside_runs = [r for r in distinct if inside(r.x)]
        if inside_runs:
            best = inside_runs[0]
            best_slack = slack(best)
            equal = [
                r
                for r in inside_runs
                if r.objective - best.objective
                <= _EQUAL_FACTOR * (slack(r) + best_slack)
            ]
            reproducing = [r for r in equal if exact(r)]
            cand = reproducing or equal
            cand.sort(key=lambda r: distance(r.x, x_start))
            chosen = cand[0]
            alternatives = tuple(r.x for r in cand[1:])
            worse = tuple(r.x for r in inside_runs if r not in cand)
    u = chosen.x
    _, wr, _, jw, a_mat, _ = _stationarity(model, y0, w, u)
    try:
        a_inv = inverse_spd(a_mat)
    except ValueError as exc:
        raise ValueError(
            "the matrix J'WJ - sum (W r) H is not positive definite at the "
            "estimate: the Jacobian is singular there or the point is not a "
            "local minimum of the weighted residual"
        ) from exc

    def parameter_jacobian(point: Vector, monomials: Terms) -> Matrix:
        """Return ``dx / d theta`` for the coefficients of the given monomials.

        References:
            [EQ-MEAS-CAL-101].

        """
        phi = _features(point, monomials)
        dphi = _feature_gradient(point, monomials)
        return transpose(
            tuple(
                matvec(
                    a_inv,
                    tuple(dphi[t][a] * wr[j] - jw[a][j] * phi[t] for a in range(q)),
                )
                for j in range(p)
                for t in range(len(phi))
            )
        )

    x = tuple(a + b for a, b in zip(u, origin, strict=True))
    pjac = parameter_jacobian(u, model.monomials)
    reading = matmul(a_inv, jw)
    cov_theta = matmul(matmul(pjac, model.covariance), transpose(pjac))
    cov_y = matmul(matmul(reading, sigma0), transpose(reading))
    cov = tuple(
        tuple(
            0.5 * (cov_theta[i][k] + cov_theta[k][i] + cov_y[i][k] + cov_y[k][i])
            for k in range(q)
        )
        for i in range(q)
    )
    residual = tuple(a - b for a, b in zip(y0, model.predict(u), strict=True))
    return CubicGainInverse(
        x=x,
        covariance=cov,
        parameter_jacobian=pjac
        if model is fit
        else parameter_jacobian(x, fit.monomials),
        reading_jacobian=reading,
        residual=residual,
        weights=w,
        error_known=fit.error_known,
        dof=fit.dof,
        iterations=chosen.iterations,
        step_size=chosen.step_size,
        converged=chosen.converged,
        objective=chosen.objective,
        in_range=inside(u),
        scanned=scanned,
        alternatives=tuple(
            tuple(a + b for a, b in zip(point, origin, strict=True))
            for point in alternatives
        ),
        worse_minima=tuple(
            tuple(a + b for a, b in zip(point, origin, strict=True)) for point in worse
        ),
        scan_starts=scan_starts,
        grid_points=per,
        reproduces_reading=exact(chosen),
        grid_basins=basins,
        unconverged_runs=unconverged,
    )
