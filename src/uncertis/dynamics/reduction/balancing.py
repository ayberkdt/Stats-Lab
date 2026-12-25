"""Models with few states that keep what matters between inputs and outputs.

References:
    [REF-MOORE-1981], [REF-GLOVER-1984], [REF-ENNS-1984], [REF-LIU-ANDERSON-1989],
    [REF-ANTOULAS-2005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.reduction.projection import Projection, project
from uncertis.dynamics.reduction.systems import LinearSystem
from uncertis.numerics.linalg import (
    CSCMatrix,
    CSRMatrix,
    singular_value_decomposition,
)
from uncertis.numerics.matrix_equations import (
    ShiftedSystem,
    StableForm,
    low_rank_lyapunov,
)
from uncertis.numerics.matrix_equations.columns import (
    UNIT,
    combined,
    gram,
    inner,
    small_solution,
)

Block = Sequence[Sequence[float]]


@dataclass(frozen=True)
class ReducedModel:
    """A system with few states in place of a large one.

    Args:
        model: The small system.
        singular_values: The singular values of Hankel, by size. Each one tells how much
            of the past inputs passes through one state to future outputs.
        error: Bound of ``|G(i w) - G_r(i w)|`` for all frequencies ``w``. For an input
            ``u`` the difference of the outputs has at most ``error`` times its norm.
        proved: Whether ``error`` is a bound. For a sparse system whose energy can grow
            it is an estimate.
        noise_error: For each output a bound of the standard deviation of the difference
            if the same white noise drives both systems. The difference is also at most
            this number times the norm of the input at every time. Nothing if there is
            a direct part ``D`` in the difference or no bound.
        lift: Columns that give the full state, ``x = T x_r``.
        restriction: Columns that give the small state, ``x_r = S' M x``.

    References:
        [EQ-REDUCE-BT-001], [REF-ANTOULAS-2005]. No other equation is evaluated.

    """

    model: LinearSystem
    singular_values: tuple[float, ...]
    error: float
    proved: bool
    noise_error: tuple[float, ...] | None
    lift: tuple[tuple[float, ...], ...]
    restriction: tuple[tuple[float, ...], ...]

    @property
    @_equation("EQ-REDUCE-BT-001")
    def order(self) -> int:
        """Return the number of states.

        References:
            [EQ-REDUCE-BT-001]. No other equation is evaluated.

        """
        return self.model.size


@_equation("EQ-REDUCE-BT-001")
@_equation("EQ-REDUCE-BT-002")
@_equation("EQ-REDUCE-PROJ-001")
@_source("REF-MOORE-1981", where=None, relation="background")
@_source("REF-GLOVER-1984", where=None, relation="background")
@_source("REF-ENNS-1984", where=None, relation="background")
@_source("REF-LIU-ANDERSON-1989", where=None, relation="background")
@_source("REF-GUGERCIN-ANTOULAS-2004", where=None, relation="background")
def balanced_truncation(
    system: LinearSystem,
    *,
    order: int | None = None,
    tolerance: float | None = None,
    steady: bool = False,
) -> ReducedModel:
    """Return a model with few states and a bound of its error at all frequencies.

    In balanced coordinates every state is as easy to reach as it is to see. The states
    with small singular values of Hankel are left out.

    Args:
        system: A stable system. Sparse matrices are reduced in two steps, first to a
            space that holds both Gramians.
        order: Number of states to keep.
        tolerance: Alternatively the largest error of the transfer function.
        steady: Keep the response to constant inputs exactly, as if the states that are
            left out followed at once. The bound is the same.

    Raises:
        ValueError: If the system is not stable, if none or both of ``order`` and
            ``tolerance`` are given, or if the tolerance cannot be reached.

    References:
        [EQ-REDUCE-BT-001], [EQ-REDUCE-BT-002], [EQ-REDUCE-PROJ-001], [REF-MOORE-1981],
        [REF-GLOVER-1984], [REF-ENNS-1984], [REF-LIU-ANDERSON-1989],
        [REF-GUGERCIN-ANTOULAS-2004]. No other equation is evaluated.

    """
    if (order is None) == (tolerance is None):
        raise ValueError("give either order or tolerance")
    if not system.is_sparse:
        assert not isinstance(system.state, CSRMatrix | CSCMatrix)
        assert not isinstance(system.mass, CSRMatrix | CSCMatrix)
        form = StableForm(system.state, system.mass)
        return _truncated(system, form, order, tolerance, steady, 0.0)
    solver = ShiftedSystem(system.state, system.mass)
    turned = [list(row) for row in zip(*system.outputs, strict=True)]
    # The error of the space is the product of two residuals, far below this one.
    goal = 1e-8
    reached = low_rank_lyapunov(solver, system.inputs, tolerance=goal)
    seen = low_rank_lyapunov(solver, turned, turned=True, tolerance=goal)
    found = project(system, [*reached.factor, *seen.factor], solver=solver)
    return truncated_projection(found, order=order, tolerance=tolerance, steady=steady)


@_equation("EQ-REDUCE-BT-001")
@_equation("EQ-REDUCE-PROJ-001")
@_source("REF-GUGERCIN-ANTOULAS-2004", where=None, relation="background")
def truncated_projection(
    found: Projection,
    *,
    order: int | None = None,
    tolerance: float | None = None,
    steady: bool = False,
    columns: bool = True,
) -> ReducedModel:
    """Return the balanced truncation of a projected system with the sum of both errors.

    Args:
        found: The projection. If it has no bound, the result has none either.
        order: Number of states to keep.
        tolerance: Alternatively the largest error of the transfer function.
        steady: Keep the response to constant inputs exactly.
        columns: Whether to compute ``lift`` and ``restriction`` for the full state.
            Without them the time does not depend on its size.

    References:
        [EQ-REDUCE-BT-001], [EQ-REDUCE-PROJ-001], [REF-GUGERCIN-ANTOULAS-2004]. No other
        equation is evaluated.

    """
    extra = found.gain_error or 0.0
    small = _truncated(found.model, found.form, order, tolerance, steady, extra)
    noise = small.noise_error
    if noise is not None and found.noise_error is not None:
        noise = tuple(v + found.noise_error for v in noise)
    else:
        noise = None
    lift: tuple[tuple[float, ...], ...] = ()
    tests: tuple[tuple[float, ...], ...] = ()
    if columns:
        basis = [list(c) for c in found.basis]
        lift, tests = (
            tuple(map(tuple, combined(None, basis, [*zip(*block, strict=True)])))
            for block in (small.lift, small.restriction)
        )
    return replace(
        small,
        error=small.error + extra,
        proved=found.gain_error is not None,
        noise_error=noise,
        lift=lift,
        restriction=tests,
    )


@_equation("EQ-REDUCE-BT-001")
@_source("REF-MOORE-1981", where=None, relation="background")
def _truncated(
    small: LinearSystem,
    form: StableForm,
    order: int | None,
    tolerance: float | None,
    steady: bool,
    extra: float,
) -> ReducedModel:
    """Return the balanced truncation of a system with plain matrices.

    ``extra`` is an error that is added later and counts for the tolerance.

    References:
        [EQ-REDUCE-BT-001], [REF-MOORE-1981]. No other equation is evaluated.

    """
    assert not isinstance(small.state, CSRMatrix | CSCMatrix)
    assert not isinstance(small.mass, CSRMatrix | CSCMatrix)
    n = small.size
    first = [list(c) for c in zip(*form.reached(small.inputs), strict=True)]
    second = [list(c) for c in zip(*form.seen(small.outputs), strict=True)]
    weighted = (
        first
        if small.mass is None
        else [[inner(row, c) for row in small.mass] for c in first]
    )
    pairing = gram(second, weighted)
    space, rest = _leading(pairing)
    parts = singular_value_decomposition(
        tuple(tuple(inner(q, c) for q in space) for c in zip(*pairing, strict=True))
    )
    values = parts.singular_values
    slack = 64.0 * n * UNIT * values[0] + 2.0 * rest
    useful = sum(v > slack for v in values)
    if useful == 0:
        raise ValueError("the outputs do not depend on the inputs")
    tails = [2.0 * math.fsum(values[k:]) for k in range(len(values) + 1)]
    if order is None:
        positive_real(tolerance, "tolerance")
        assert tolerance is not None
        keep = next(
            (k for k in range(1, useful + 1) if tails[k] + extra + slack <= tolerance),
            None,
        )
        if keep is None:
            raise ValueError(
                f"the tolerance cannot be reached; the smallest bound is "
                f"{tails[useful] + extra + slack:.1e}"
            )
    else:
        keep = integer_at_least(order, "order", minimum=1)
        if keep > useful:
            raise ValueError(
                f"only {useful} states matter for the outputs of this system"
            )
    count = useful if steady else keep
    roots = [math.sqrt(v) for v in values[:count]]
    # The matrix is ``(Q V) S U'`` for its projection ``Q U S V'`` on the leading space.
    right = [[parts.u[i][k] / roots[k] for k in range(count)] for i in range(n)]
    left = [
        [
            math.fsum(q[i] * parts.v[m][k] for m, q in enumerate(space)) / roots[k]
            for k in range(count)
        ]
        for i in range(n)
    ]
    lift, tests = combined(None, first, right), combined(None, second, left)
    a = gram(tests, [[inner(row, c) for row in small.state] for c in lift])
    b = gram(tests, [list(c) for c in zip(*small.inputs, strict=True)])
    model = LinearSystem(a, b, gram(small.outputs, lift), small.feedthrough)
    if steady and count > keep:
        model, share = _settled(model, keep)
        lift = combined(lift[:keep], lift[keep:], share)
        tests = tests[:keep]
    return ReducedModel(
        model,
        tuple(values),
        tails[keep] + slack,
        True,
        _noise_error(small, form, model),
        tuple(tuple(v) for v in lift),
        tuple(tuple(v) for v in tests),
    )


@_equation("EQ-REDUCE-BT-002")
def _settled(system: LinearSystem, keep: int) -> tuple[LinearSystem, Block]:
    """Return the system whose last states follow the others at once.

    ``0 = A21 x + A22 z + B2 u`` gives ``z``. The second result is ``-A22^(-1) A21``.

    References:
        [EQ-REDUCE-BT-002]. No other equation is evaluated.

    """
    a, b, c = system.state, system.inputs, system.outputs
    assert not isinstance(a, CSRMatrix | CSCMatrix)
    last = [row[keep:] for row in a[keep:]]
    width = len(b[0])
    columns = [[row[j] for row in a[keep:]] for j in range(keep)]
    columns += [[row[j] for row in b[keep:]] for j in range(width)]
    # The columns of ``-A22^(-1) [A21, B2]``.
    followed = [[-v for v in small_solution(last, column)] for column in columns]
    direct = system.feedthrough or [[0.0] * width for _ in c]
    upper = [
        [p + inner(x[keep:], z) for p, z in zip([*x[:keep], *y], followed, strict=True)]
        for x, y in zip(a[:keep], b[:keep], strict=True)
    ]
    lower = [
        [p + inner(x[keep:], z) for p, z in zip([*x[:keep], *y], followed, strict=True)]
        for x, y in zip(c, direct, strict=True)
    ]
    model = LinearSystem(
        [row[:keep] for row in upper],
        [row[keep:] for row in upper],
        [row[:keep] for row in lower],
        [row[keep:] for row in lower],
    )
    return model, [list(row) for row in zip(*followed[:keep], strict=True)]


@_equation("EQ-REDUCE-BT-001")
def _leading(rows: Block) -> tuple[list[list[float]], float]:
    """Return orthonormal columns ``Q`` for a matrix whose singular values fall fast.

    The second result bounds the sum of the singular values of the part outside.

    References:
        [EQ-REDUCE-BT-001]. No other equation is evaluated.

    """
    left = [list(c) for c in zip(*rows, strict=True)]
    found: list[list[float]] = []
    top = max(math.hypot(*c) for c in left)
    while len(found) < len(rows):
        length, k = max((math.hypot(*c), k) for k, c in enumerate(left))
        if length <= 1e-16 * top:
            break
        q = [v / length for v in left[k]]
        for other in found:
            share = inner(other, q)
            q = [x - share * y for x, y in zip(q, other, strict=True)]
        length = math.hypot(*q)
        q = [v / length for v in q]
        found.append(q)
        for m, c in enumerate(left):
            share = inner(q, c)
            left[m] = [x - share * y for x, y in zip(c, q, strict=True)]
    return found, math.sqrt(len(left)) * math.hypot(*(math.hypot(*c) for c in left))


@_equation("EQ-REDUCE-PROJ-002")
def _noise_error(
    full: LinearSystem, form: StableForm, small: LinearSystem
) -> tuple[float, ...] | None:
    """Return the standard deviation of the difference of the outputs for one noise.

    References:
        [EQ-REDUCE-PROJ-002]. No other equation is evaluated.

    """
    assert not isinstance(small.state, CSRMatrix | CSCMatrix)
    zero = [[0.0] * len(full.inputs[0]) for _ in full.outputs]
    direct = full.feedthrough or zero, small.feedthrough or zero
    if any(
        x != y for p, q in zip(*direct, strict=True) for x, y in zip(p, q, strict=True)
    ):
        return None
    n = full.size + small.size
    root = form.joined(StableForm(small.state)).reached([*full.inputs, *small.inputs])
    columns = [*zip(*root, strict=True)]
    found = []
    for p, q in zip(full.outputs, small.outputs, strict=True):
        row = [*p, *(-v for v in q)]
        noise = (
            64.0
            * n
            * UNIT
            * math.hypot(
                *(
                    math.hypot(*(v * x for v, x in zip(row, c, strict=True)))
                    for c in columns
                )
            )
        )
        found.append(math.hypot(*(inner(row, c) for c in columns)) + noise)
    return tuple(found)
