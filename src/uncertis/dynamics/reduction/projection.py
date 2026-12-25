"""Projection of a large system on a small space, with the error at all frequencies.

References:
    [REF-FENG-ANTOULAS-BENNER-2017].

"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.dynamics.reduction.systems import LinearSystem
from uncertis.numerics.linalg import cholesky
from uncertis.numerics.matrix_equations import ShiftedSystem, StableForm, decay_rate
from uncertis.numerics.matrix_equations.coercivity import even_part
from uncertis.numerics.matrix_equations.columns import (
    UNIT,
    Columns,
    combined,
    gram,
    inner,
    size,
)

Block = Sequence[Sequence[float]]


@dataclass(frozen=True)
class Projection:
    """A small system in an orthonormal basis, and its distance from the large one.

    Args:
        model: The system for the coordinates in the basis.
        basis: The columns ``V`` with ``V' M V = 1``.
        gain_error: Bound of ``|G(i w) - G_V(i w)|`` for all frequencies ``w``, or
            nothing if the energy of the large system can grow.
        noise_error: Bound of the standard deviation of the difference of each output if
            the same white noise drives both systems, or nothing.

    References:
        [EQ-REDUCE-PROJ-001], [EQ-REDUCE-PROJ-002]. No other equation is evaluated.

    """

    model: LinearSystem
    basis: tuple[tuple[float, ...], ...]
    gain_error: float | None
    noise_error: float | None
    form: StableForm = field(repr=False, compare=False)


@_equation("EQ-REDUCE-PROJ-001")
@_equation("EQ-REDUCE-PROJ-002")
@_source("REF-FENG-ANTOULAS-BENNER-2017", where=None, relation="background")
@_source("REF-HAASDONK-OHLBERGER-2011", where=None, relation="background")
def project(
    system: LinearSystem, space: Block, *, solver: ShiftedSystem | None = None
) -> Projection:
    """Return the motion of a system inside a space of a few functions.

    The columns of ``M^(-1) B`` and ``M^(-1) C'`` are added to the space. The error of
    the transfer function is then the product of two residuals, one for the inputs and
    one for the outputs, in the energy norm of the system.

    Args:
        system: The system.
        space: Columns that span the space, such as the factors of both Gramians.
        solver: Matrices of the same system with factorizations to be used again.

    Raises:
        ValueError: If the columns do not fit or the system in the space is not stable.

    References:
        [EQ-REDUCE-PROJ-001], [EQ-REDUCE-PROJ-002], [REF-FENG-ANTOULAS-BENNER-2017],
        [REF-HAASDONK-OHLBERGER-2011]. No other equation is evaluated.

    """
    shifted = solver or ShiftedSystem(system.state, system.mass)
    n = system.size
    if any(len(c) != n for c in space):
        raise ValueError("the columns of the space must have one entry per state")
    finite_entries(space, "the space")
    inputs = [list(c) for c in zip(*system.inputs, strict=True)]
    outputs = [list(c) for c in system.outputs]
    light_in, light_out = shifted.lightened(inputs), shifted.lightened(outputs)
    basis, heavy = orthonormal_basis(
        shifted, [*light_in, *light_out, *map(list, space)]
    )
    moved = shifted.image(basis)
    a = gram(basis, moved)
    b = gram(basis, inputs)
    c = gram(outputs, basis)
    model = LinearSystem(a, b, c, system.feedthrough)
    found = tuple(tuple(v) for v in basis)
    try:
        rate = decay_rate(shifted)
    except ValueError:
        return Projection(model, found, None, None, StableForm(a))
    turned = [list(row) for row in zip(*a, strict=True)]
    symmetric = shifted.state.symmetry_report().symmetric
    even = (
        shifted
        if symmetric
        else ShiftedSystem(even_part(shifted.state).scale(-1.0), shifted.mass)
    )
    # ``R0 + R1 x`` is the residual for the state ``x`` of the small system.
    start_in = reduced(inputs, heavy, b)
    slope_in = reduced(moved, heavy, a)
    start_out = reduced(outputs, heavy, zip(*c, strict=True))
    slope_out = (
        slope_in if symmetric else reduced(shifted.image(basis, True), heavy, turned)
    )
    extent = Extent(
        rate=rate,
        lightest=shifted.lightest(),
        reach=shifted.reach,
        weight=shifted.weight,
        terms=shifted.terms,
        states=n,
        basis=size(basis),
        outputs=size(outputs),
        start_in=size(start_in),
        start_out=size(start_out),
        leak_start=leak(basis, start_in),
        leak_slope=leak(basis, slope_in),
    )
    form = StableForm(a)
    first = Residual(*energy_products(even, slope_in, extent.floor))
    second = first
    if not symmetric:
        second = Residual(*energy_products(even, slope_out, extent.floor))
    gain, deviation = error_bounds(form, (a, b, c), first, second, extent)
    return Projection(model, found, gain, deviation, form)


@dataclass(frozen=True)
class Extent:
    """Sizes of a large system and of its residuals that enter the bound.

    Attributes:
        rate: A number ``a`` with ``x' A x <= -a x' M x``.
        lightest: Lower bound of the smallest eigenvalue of ``M``.
        reach: Bound of the norm of ``A``.
        weight: Bound of the norm of ``M``.
        terms: Largest number of terms in a row, plus a few operations.
        states: Number of states.
        basis: Norm of the basis ``V``.
        outputs: Norm of ``C``.
        start_in: Norm of ``B - M V V' B``, which is zero without rounding.
        start_out: Norm of ``C' - M V V' C'``.
        leak_start: Bound of ``|V' (B - M V V' B)|``.
        leak_slope: Bound of ``|V' (A V - M V V' A V)|``.

    References:
        [EQ-REDUCE-PROJ-001].

    """

    rate: float
    lightest: float
    reach: float
    weight: float
    terms: int
    states: int
    basis: float
    outputs: float
    start_in: float
    start_out: float
    leak_start: float
    leak_slope: float

    @property
    @_equation("EQ-REDUCE-PROJ-001")
    def floor(self) -> float:
        """Return a bound of ``|r|`` in the energy norm for ``|r| = 1``.

        References:
            [EQ-REDUCE-PROJ-001]. No other equation is evaluated.

        """
        return 1.0 / math.sqrt(self.lightest * self.rate)


@_equation("EQ-REDUCE-PROJ-001")
@_equation("EQ-REDUCE-PROJ-002")
@_source("REF-FENG-ANTOULAS-BENNER-2017", where=None, relation="background")
def error_bounds(
    form: StableForm,
    small: tuple[Block, Block, Block],
    first: Residual,
    second: Residual,
    extent: Extent,
) -> tuple[float, float]:
    """Return the bounds of the gain and of the deviation under white noise.

    Args:
        form: The triangular form of the small state matrix.
        small: The matrices ``V' A V``, ``V' B`` and ``C V``.
        first: The residual of the states.
        second: The residual of the adjoint states.
        extent: Sizes of the large system.

    References:
        [EQ-REDUCE-PROJ-001], [EQ-REDUCE-PROJ-002], [REF-FENG-ANTOULAS-BENNER-2017].
        No other equation is evaluated.

    """
    a, b, c = small
    e, rate, floor = extent, extent.rate, extent.floor
    into = [list(row) for row in zip(*b, strict=True)]
    reached, seen = form.reached(b), form.seen(c)
    gain_in, spread = first.gains(form.seen([*zip(*first.rows, strict=True)]), reached)
    gain_out = second.gains(form.reached(second.rows), seen)[0]
    width = size(reached)
    # Bounds of what rounding leaves over; the states are below ``|b|/a`` and ``|c|/a``.
    unit = 8.0 * (e.terms + len(a)) * UNIT
    blur = unit * (e.reach + e.weight * size(a)) * e.basis * floor
    state_in, state_out = size(into) / rate, size(c) / rate
    gain_in += e.start_in * floor + blur * state_in
    gain_out += e.start_out * floor + blur * state_out
    inside = e.leak_start + e.leak_slope * state_in
    blurred = 2.0 * e.states * UNIT * e.outputs * e.basis
    gain = gain_in * gain_out + state_out * inside + blurred * state_in
    # White noise: one residual enters with its largest gain, the other in the mean.
    constant = e.start_in / math.sqrt(e.lightest)
    deviation = gain_out * (spread + blur * width)
    deviation += e.outputs * floor * constant
    deviation += state_out * e.leak_slope * width + blurred * width
    deviation += size(c) / math.sqrt(rate) * e.leak_start
    return gain * (1.0 + 1e-9), deviation * (1.0 + 1e-9)


@_equation("EQ-REDUCE-PROJ-001")
def orthonormal_basis(
    system: ShiftedSystem, columns: Columns
) -> tuple[Columns, Columns]:
    """Return ``V`` with ``V' M V = 1`` for the span of some columns, and ``M V``.

    References:
        [EQ-REDUCE-PROJ-001]. No other equation is evaluated.

    """
    basis: Columns = []
    heavy: Columns = []
    for column in columns:
        v = list(column)
        w = system.weighted([v])[0]
        start = math.sqrt(max(inner(v, w), 0.0))
        if start == 0.0:
            continue
        length = start
        for _ in range(3):
            for q, p in zip(basis, heavy, strict=True):
                share = inner(p, v)
                v = [x - share * y for x, y in zip(v, q, strict=True)]
            w = system.weighted([v])[0]
            fresh = math.sqrt(max(inner(v, w), 0.0))
            if fresh > 0.5 * length:
                length = fresh
                break
            length = fresh
        if length > 1e-11 * start:
            basis.append([x / length for x in v])
            heavy.append([x / length for x in w])
    return basis, heavy


@_equation("EQ-REDUCE-PROJ-001")
def reduced(
    columns: Columns, heavy: Columns, rows: Iterable[Iterable[float]]
) -> Columns:
    """Return ``W - M V S`` for the rows of ``S``.

    References:
        [EQ-REDUCE-PROJ-001]. No other equation is evaluated.

    """
    return combined(columns, heavy, [[-v for v in row] for row in rows])


@_equation("EQ-REDUCE-PROJ-001")
def leak(basis: Columns, columns: Columns) -> float:
    """Return a bound of ``|V' R|``, which is zero without rounding.

    References:
        [EQ-REDUCE-PROJ-001]. No other equation is evaluated.

    """
    found = [[math.fsum(map(mul, v, r)) for r in columns] for v in basis]
    return size(found) + 4.0 * UNIT * size(basis) * size(columns)


@_equation("EQ-REDUCE-PROJ-001")
def energy_products(
    even: ShiftedSystem, columns: Columns, floor: float
) -> tuple[list[list[float]], list[list[float]]]:
    """Return ``R' H^(-1) R`` and bounds of its errors, where ``-H`` is the matrix.

    References:
        [EQ-REDUCE-PROJ-001]. No other equation is evaluated.

    """
    solved = even.solve(0j, columns)[0]
    n = len(columns)
    small = [[-math.fsum(map(mul, r, x)) for x in solved] for r in columns]
    weights = [[0.5 * (small[i][j] + small[j][i]) for j in range(n)] for i in range(n)]
    # The gaps of the linear solutions and rounding change every entry a little.
    gaps = [
        math.hypot(*(p - q for p, q in zip(r, a, strict=True)))
        + 8.0 * even.terms * UNIT * even.reach * math.hypot(*x)
        for r, a, x in zip(columns, even.image(solved), solved, strict=True)
    ]
    sizes = [
        (math.hypot(*r), math.hypot(*x)) for r, x in zip(columns, solved, strict=True)
    ]
    height = [math.sqrt(max(weights[i][i], 0.0)) for i in range(n)]
    lost = [
        [
            height[i] * gaps[j] * floor
            + height[j] * gaps[i] * floor
            + 2.0 * UNIT * (sizes[i][0] * sizes[j][1] + sizes[j][0] * sizes[i][1])
            + 8.0 * (n + 2) * UNIT * height[i] * height[j]
            for j in range(n)
        ]
        for i in range(n)
    ]
    return weights, lost


class Residual:
    """The part ``R`` of a residual that depends on the state, in the energy norm.

    References:
        [EQ-REDUCE-PROJ-001]. No other equation is evaluated.

    """

    @_equation("EQ-REDUCE-PROJ-001")
    def __init__(self, weights: Block, lost: Block) -> None:
        """Compute a root ``F`` of ``R' H^(-1) R <= F F'``.

        Args:
            weights: The matrix ``R' H^(-1) R`` with errors.
            lost: Bounds of the errors of its entries.

        References:
            [EQ-REDUCE-PROJ-001]. No other equation is evaluated.

        """
        rows = [list(row) for row in weights]
        n = len(rows)
        # A diagonal matrix that is larger than every matrix with these entries.
        own = [math.sqrt(max(lost[i][i], 1e-300)) for i in range(n)]
        for i in range(n):
            gap = math.fsum(lost[i][j] * own[i] / own[j] for j in range(n))
            # A space that holds the whole system has no residual at all.
            rows[i][i] = max(rows[i][i] + gap, 1e-280)
        self.rows = cholesky(tuple(map(tuple, rows)))

    @_equation("EQ-REDUCE-PROJ-001")
    def gains(self, observed: Block, controlled: Block) -> tuple[float, float]:
        """Return bounds for the small system with this residual as its output.

        The first one is twice the sum of the singular values of Hankel, a bound of
        ``|F' (i w - A)^(-1) B|``, the second one the root mean square of ``F' x`` for
        white noise. The arguments are roots of both Gramians.

        References:
            [EQ-REDUCE-PROJ-001]. No other equation is evaluated.

        """
        left, right = [*zip(*observed, strict=True)], [*zip(*controlled, strict=True)]
        pairing = gram(left, right)
        # The sum of the singular values is below each of these numbers.
        total = min(
            math.sqrt(len(pairing)) * size(pairing),
            math.fsum(math.hypot(*row) for row in pairing),
            math.fsum(math.hypot(*c) for c in zip(*pairing, strict=True)),
        )
        spread = size(gram([*zip(*self.rows, strict=True)], right))
        return 2.0 * total * (1.0 + 1e-9), spread * (1.0 + 1e-9)
