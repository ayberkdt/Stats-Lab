"""Large systems whose matrix is a sum of fixed parts with shares.

The matrix of a plate of two materials is ``k_1 A_1 + k_2 A_2`` with fixed ``A_1`` and
``A_2``. Everything that a bound needs is then a sum over products of parts, and the
products can be computed once. A new set of parameters costs the same for hundred and
for a million unknowns ([EQ-REDUCE-PARAM-003]).

References:
    [EQ-REDUCE-PARAM-003], [REF-HAASDONK-OHLBERGER-2011].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.reduction.projection import (
    Extent,
    Projection,
    Residual,
    energy_products,
    error_bounds,
    leak,
    orthonormal_basis,
    reduced,
)
from uncertis.dynamics.reduction.systems import LinearSystem
from uncertis.numerics.linalg import CSRMatrix, sparse_add, sparse_identity
from uncertis.numerics.matrix_equations import ShiftedSystem, StableForm, decay_rate
from uncertis.numerics.matrix_equations._definite import smallest_ratio
from uncertis.numerics.matrix_equations.coercivity import even_part
from uncertis.numerics.matrix_equations.columns import UNIT, Columns, gram, size
from uncertis.numerics.matrix_equations.shifted import Rows, Sparse, as_sparse

__all__ = ["FamilyTables", "SystemFamily"]

Parameters = float | Sequence[float]
Block = Sequence[Sequence[float]]


@dataclass(frozen=True)
class SystemFamily:
    """Linear systems whose matrix is a sum ``A(p) = sum_q t_q(p) A_q``.

    The systems are ``M x' = A(p) x + B u`` with ``y = C x + D u``. Calling it with
    parameters gives the ``LinearSystem``, so it can be used wherever a
    function that builds a system is expected.

    Args:
        parts: The matrices ``A_q``, sparse or as rows.
        shares: Returns the numbers ``t_q`` for a set of parameters.
        inputs: The matrix ``B``.
        outputs: The matrix ``C``.
        feedthrough: The matrix ``D``.
        mass: The matrix ``M``.

    References:
        [EQ-REDUCE-PARAM-003], [REF-HAASDONK-OHLBERGER-2011].

    """

    parts: tuple[Rows | Sparse, ...]
    shares: Callable[[Parameters], Sequence[float]]
    inputs: Rows
    outputs: Rows
    feedthrough: Rows | None = None
    mass: Rows | Sparse | None = None

    @_equation("EQ-REDUCE-PARAM-003")
    def __post_init__(self) -> None:
        """Store the parts as sparse matrices.

        Raises:
            ValueError: If there are no parts or their shapes differ.

        References:
            [EQ-REDUCE-PARAM-003]. No other equation is evaluated.

        """
        found = tuple(as_sparse(part, "every part") for part in self.parts)
        if not found or len({part.shape for part in found}) != 1:
            raise ValueError("one or more parts of the same shape are needed")
        object.__setattr__(self, "parts", found)

    @_equation("EQ-REDUCE-PARAM-003")
    def weights(self, parameters: Parameters) -> tuple[float, ...]:
        """Return the shares of all parts, checked.

        Raises:
            ValueError: If their number is wrong or one is not finite.

        References:
            [EQ-REDUCE-PARAM-003]. No other equation is evaluated.

        """
        found = tuple(float(v) for v in self.shares(parameters))
        if len(found) != len(self.parts) or not all(map(math.isfinite, found)):
            raise ValueError("shares must give one finite number for every part")
        return found

    @_equation("EQ-REDUCE-PARAM-003")
    def __call__(self, parameters: Parameters) -> LinearSystem:
        """Return the system for a set of parameters.

        References:
            [EQ-REDUCE-PARAM-003]. The sum over all parts.

        """
        return LinearSystem(
            _sum(self.parts, self.weights(parameters)),
            self.inputs,
            self.outputs,
            self.feedthrough,
            self.mass,
        )


@_equation("EQ-REDUCE-PARAM-003")
def _sum(parts: Sequence[Rows | Sparse], shares: Sequence[float]) -> CSRMatrix:
    """Return the weighted sum of sparse matrices.

    References:
        [EQ-REDUCE-PARAM-003]. No other equation is evaluated.

    """
    first, *rest = (as_sparse(part, "every part") for part in parts)
    found = first.scale(shares[0])
    for part, share in zip(rest, shares[1:], strict=True):
        found = sparse_add(found, part, beta=share)
    return found


@dataclass(frozen=True)
class _Reference:
    """Products of all residuals in the energy norm of one system of the family.

    References:
        [EQ-REDUCE-PARAM-003].

    """

    shares: tuple[float, ...]
    rate: float
    first: tuple[Block, Block]
    second: tuple[Block, Block] | None


class FamilyTables:
    """All numbers that the bound of a projection needs, for every set of parameters.

    References:
        [EQ-REDUCE-PARAM-003], [REF-HAASDONK-OHLBERGER-2011].

    """

    @_equation("EQ-REDUCE-PARAM-003")
    @_equation("EQ-REDUCE-PROJ-001")
    @_source("REF-HAASDONK-OHLBERGER-2011", where=None, relation="background")
    def __init__(
        self, family: SystemFamily, space: Block, references: Sequence[Parameters]
    ) -> None:
        """Project all parts and compute the products of their residuals.

        Args:
            family: The systems.
            space: Columns that span the space.
            references: Parameters whose energy norms are used. The bound for other
                parameters is larger by the ratio of the energies.

        Raises:
            ValueError: If a part can add energy, or the energy of a reference can grow.

        References:
            [EQ-REDUCE-PARAM-003], [EQ-REDUCE-PROJ-001], [REF-HAASDONK-OHLBERGER-2011].
            No other equation is evaluated.

        """
        self.family = family
        parts = [ShiftedSystem(part, family.mass) for part in family.parts]
        plain = parts[0]
        inputs = [list(c) for c in zip(*family.inputs, strict=True)]
        outputs = [list(c) for c in family.outputs]
        light = [*plain.lightened(inputs), *plain.lightened(outputs)]
        basis, heavy = orthonormal_basis(plain, [*light, *map(list, space)])
        self._basis = tuple(map(tuple, basis))
        self._inputs, self._outputs = gram(basis, inputs), gram(outputs, basis)
        self._states: list[Columns] = []
        slopes: Columns = []
        turned: Columns = []
        self._leaks: list[float] = []
        for part in parts:
            moved = part.image(basis)
            state = gram(basis, moved)
            slope = reduced(moved, heavy, state)
            self._states.append(state)
            self._leaks.append(leak(basis, slope))
            slopes += slope
            back = [list(row) for row in zip(*state, strict=True)]
            turned += reduced(part.image(basis, True), heavy, back)
        self._even = [even_part(part.state) for part in parts]
        self._slack = [_deficit(even) for even in self._even]
        self._reaches = [part.reach for part in parts]
        start_in = reduced(inputs, heavy, self._inputs)
        start_out = reduced(outputs, heavy, zip(*self._outputs, strict=True))
        self._sizes = {
            "lightest": plain.lightest(),
            "weight": plain.weight,
            "basis": size(basis),
            "outputs": size(outputs),
            "start_in": size(start_in),
            "start_out": size(start_out),
            "leak_start": leak(basis, start_in),
        }
        self._terms = max(part.terms for part in parts) + len(parts)
        symmetric = all(part.state.symmetry_report().symmetric for part in parts)
        self._references = []
        for parameters in references:
            shares = self._weights(parameters)
            whole = ShiftedSystem(_sum(self._even, shares).scale(-1.0), family.mass)
            rate = decay_rate(whole)
            floor = 1.0 / math.sqrt(plain.lightest() * rate)
            first = energy_products(whole, slopes, floor)
            second = None if symmetric else energy_products(whole, turned, floor)
            self._references.append(_Reference(shares, rate, first, second))

    @_equation("EQ-REDUCE-PARAM-003")
    def _weights(self, parameters: Parameters) -> tuple[float, ...]:
        """Return the shares if they are not negative for parts with energy.

        References:
            [EQ-REDUCE-PARAM-003]. No other equation is evaluated.

        """
        shares = self.family.weights(parameters)
        for share, even in zip(shares, self._even, strict=True):
            if share < 0.0 and any(even.data):
                raise ValueError(
                    "a part with energy has a negative share; divide the matrix into "
                    "other parts"
                )
        return shares

    @_equation("EQ-REDUCE-PARAM-003")
    def _share(self, shares: Sequence[float], reference: _Reference) -> float:
        """Return ``t`` for which the energy is at least ``t`` times the one there.

        References:
            [EQ-REDUCE-PARAM-003]. The smallest ratio of the shares, less what rounding
            may hide in parts that are not strictly definite.

        """
        ratios = [
            share / own
            for share, own, even in zip(
                shares, reference.shares, self._even, strict=True
            )
            if own > 0.0 and any(even.data)
        ]
        least = min(ratios, default=0.0) * (1.0 - 1e-12)
        hidden = math.fsum(
            abs(share - least * own) * slack
            for share, own, slack in zip(
                shares, reference.shares, self._slack, strict=True
            )
        )
        return least - hidden / (self._sizes["lightest"] * reference.rate)

    @_equation("EQ-REDUCE-PARAM-003")
    @_equation("EQ-REDUCE-PROJ-001")
    @_source("REF-HAASDONK-OHLBERGER-2011", where=None, relation="background")
    def project(self, parameters: Parameters) -> Projection:
        """Return the projected system for a set of parameters, with its bound.

        The time does not depend on the number of states of the large system.

        Raises:
            ValueError: If the energy of the system can grow, or the small system is not
                stable.

        References:
            [EQ-REDUCE-PARAM-003], [EQ-REDUCE-PROJ-001], [REF-HAASDONK-OHLBERGER-2011].
            Sums over products of two parts.

        """
        shares = self._weights(parameters)
        share, best = max(
            (
                (self._share(shares, r) / _largest(shares, r.shares), r)
                for r in self._references
            ),
            key=lambda pair: pair[0],
        )
        share = self._share(shares, best)
        if share <= 0.0:
            raise ValueError("no bound, because the energy of the system can grow")
        state = [
            [
                math.fsum(map(_times, shares, entries))
                for entries in zip(*row, strict=True)
            ]
            for row in zip(*self._states, strict=True)
        ]
        form = StableForm(state)
        first = Residual(*_weighed(best.first, shares, share))
        second = first
        if best.second is not None:
            second = Residual(*_weighed(best.second, shares, share))
        sizes = [abs(v) for v in shares]
        extent = Extent(
            rate=share * best.rate,
            reach=math.fsum(map(_times, sizes, self._reaches)),
            terms=self._terms,
            states=len(self._basis[0]),
            leak_slope=math.fsum(map(_times, sizes, self._leaks)),
            **self._sizes,
        )
        small = (state, self._inputs, self._outputs)
        gain, deviation = error_bounds(form, small, first, second, extent)
        model = LinearSystem(
            state, self._inputs, self._outputs, self.family.feedthrough
        )
        return Projection(model, self._basis, gain, deviation, form)


@_equation("EQ-REDUCE-PARAM-003")
def _times(a: float, b: float) -> float:
    """Return a product.

    References:
        [EQ-REDUCE-PARAM-003]. No other equation is evaluated.

    """
    return a * b


@_equation("EQ-REDUCE-PARAM-003")
def _largest(shares: Sequence[float], reference: Sequence[float]) -> float:
    """Return the largest ratio of two sets of shares.

    References:
        [EQ-REDUCE-PARAM-003]. No other equation is evaluated.

    """
    return max(
        (a / b if b > 0.0 else math.inf if a > 0.0 else 0.0)
        for a, b in zip(shares, reference, strict=True)
    )


@_equation("EQ-REDUCE-PARAM-003")
def _weighed(
    products: tuple[Block, Block], shares: Sequence[float], share: float
) -> tuple[Block, Block]:
    """Return the products of the residual of a sum, and bounds of their errors.

    References:
        [EQ-REDUCE-PARAM-003]. ``sum_qr t_q t_r W_qr / t``.

    """
    weights, lost = products
    count = len(shares)
    n = len(weights) // count
    pairs = [
        (q * n, r * n, shares[q] * shares[r] / share)
        for q in range(count)
        for r in range(count)
    ]
    unit = 4.0 * (count * count + 4) * UNIT
    found, errors = [], []
    for i in range(n):
        row, error = [0.0] * n, [0.0] * n
        for q, r, factor in pairs:
            if not factor:
                continue
            size_ = abs(factor)
            entries, gaps = weights[q + i][r : r + n], lost[q + i][r : r + n]
            row = [v + factor * w for v, w in zip(row, entries, strict=True)]
            error = [
                e + size_ * (g + unit * abs(w))
                for e, g, w in zip(error, gaps, entries, strict=True)
            ]
        found.append(row)
        errors.append(error)
    return found, errors


@_equation("EQ-REDUCE-PARAM-003")
def _deficit(even: CSRMatrix) -> float:
    """Return ``d >= 0`` such that ``E + d`` is proved to be positive semidefinite.

    References:
        [EQ-REDUCE-PARAM-003]. Discs of Gershgorin, or a factorization.

    """
    worst = 0.0
    for i in range(even.shape[0]):
        own = other = 0.0
        for k in range(even.indptr[i], even.indptr[i + 1]):
            if even.indices[k] == i:
                own = even.data[k]
            else:
                other += abs(even.data[k])
        worst = max(worst, other * (1.0 + 1e-12) - own)
    small = 1e-10 * max(even.row_norms(1))
    if worst > small:
        try:
            smallest_ratio(sparse_add(even, sparse_identity(even.shape[0]), beta=small))
        except ValueError:
            raise ValueError("a part of the matrix can add energy") from None
        return small
    return worst
