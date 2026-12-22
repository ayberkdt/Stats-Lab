"""Sparse Jacobians and Hessians from few derivative sweeps.

For a Jacobian ``J`` with a known pattern, columns that share no row are
given one common direction: with the seed matrix ``S`` (``S[j][c] = 1`` when
column ``j`` has color ``c``) one forward evaluation with ``p`` tangents
returns ``B = J S``, and every structural entry is read off directly,
``J[i][j] = B[i][color(j)]`` [EQ-AD-COMPRESS-001]. The same holds for rows
and reverse sweeps, ``C = W' J``. A pattern with a few long rows is split:
those rows are recovered by reverse sweeps and the remaining entries by
forward tangents [EQ-AD-COMPRESS-002].

For a Hessian the forward-over-reverse product ``B = H S`` is used. With a
star coloring each entry is read from ``B`` directly [EQ-AD-COMPRESS-003];
with an acyclic coloring, which needs fewer colors in general, the entries
are found by substitution along trees [EQ-AD-COMPRESS-004].

What is and is not guaranteed:

* The derivative values are those of automatic differentiation. Direct
  recovery copies them, so it adds no rounding error. Substitution subtracts
  recovered entries from compressed sums; its error can grow with the length
  of the chains it follows.
* The result is correct when the pattern contains every entry that can be
  nonzero. A detected pattern is conservative for the branches taken at the
  evaluation point. A supplied pattern is checked against a detection by
  default, and a missing entry is refused rather than dropped.
* The returned matrix stores every structural entry, including those whose
  value is ``0.0`` at this point.

Experimental (unreleased; ADR-0560).

References:
    [EQ-AD-COMPRESS-001], [EQ-AD-COMPRESS-002], [EQ-AD-COMPRESS-003],
    [EQ-AD-COMPRESS-004], [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff.forward import (
    Dual,
    _differentiation,
    _directional_seeds,
    _first_order,
    _point,
)
from uncertis.numerics.autodiff.reverse import _second_order, _vector_outputs
from uncertis.numerics.autodiff.sparse.coloring import (
    Coloring,
    acyclic_coloring,
    column_coloring,
    row_coloring,
    star_coloring,
)
from uncertis.numerics.autodiff.sparse.detection import (
    DetectedSparsity,
    hessian_sparsity,
    jacobian_sparsity,
)
from uncertis.numerics.autodiff.sparse.pattern import SparsityPattern
from uncertis.numerics.linalg.sparse import CSRMatrix

__all__ = [
    "CHECKS",
    "HESSIAN_METHODS",
    "JACOBIAN_METHODS",
    "CompressionPlan",
    "SparseHessian",
    "SparseJacobian",
    "plan_jacobian",
    "recover_hessian_direct",
    "recover_hessian_substitution",
    "recover_jacobian",
    "seed_matrix",
    "sparse_hessian",
    "sparse_jacobian",
]

JACOBIAN_METHODS = ("auto", "forward", "reverse", "split")
"""Compression methods of :func:`sparse_jacobian`."""

HESSIAN_METHODS = ("direct", "substitution")
"""Recovery methods of :func:`sparse_hessian`."""

CHECKS = ("detect", "probe", "none")
"""How a supplied pattern is checked."""

_PROBE_TOLERANCE = 1e-9


@_equation("EQ-AD-COMPRESS-001")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 3.1, construction following Definition 3.2",
    review="equation_read",
    relation="background",
    note=(
        "Gives each seed vector as the binary membership indicator of one "
        "structural color group."
    ),
)
@_scientific_method(
    "uncertis.seed_matrix", operation="numerics.autodiff.seed_construction"
)
def seed_matrix(
    colors: Sequence[int], count: int | None = None
) -> tuple[tuple[float, ...], ...]:
    """Return the seed matrix ``S`` with ``S[j][c] = 1`` when ``colors[j] = c``.

    A negative color gives a zero row: that column (or row) takes no part in
    the sweep.

    Args:
        colors: Color of each column (or row).
        count: Number of colors; the largest color plus one by default.

    Raises:
        ValueError: If a color is not below ``count``.

    Equation:
        [EQ-AD-COMPRESS-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    width = max(colors, default=-1) + 1 if count is None else count
    rows = []
    for position, color in enumerate(colors):
        if color >= width:
            raise ValueError(f"color {color} at {position} is not below {width}")
        rows.append(tuple(1.0 if c == color else 0.0 for c in range(width)))
    return tuple(rows)


@dataclass(frozen=True)
class CompressionPlan:
    """How a Jacobian with a given pattern is compressed and recovered.

    Attributes:
        pattern: The pattern the plan was made for.
        method: ``"forward"``, ``"reverse"`` or ``"split"``.
        column_colors: Color of each column in the forward evaluation, or
            ``-1`` for a column without a forward direction.
        row_colors: Color of each row in the reverse sweeps, or ``-1`` for
            a row that is not swept.
        reverse_rows: In a split by rows, the rows recovered by reverse
            sweeps; empty otherwise.
        forward_columns: In a split by columns, the columns recovered by
            forward tangents; empty otherwise.
        forward_directions: Number of forward tangents.
        reverse_sweeps: Number of reverse sweeps.
        candidates: The methods considered with their numbers of sweeps.
        reason: Why this method was chosen.

    References:
        [EQ-AD-COMPRESS-001], [EQ-AD-COMPRESS-002].

    """

    pattern: SparsityPattern
    method: str
    column_colors: tuple[int, ...]
    row_colors: tuple[int, ...]
    reverse_rows: tuple[int, ...]
    forward_columns: tuple[int, ...]
    forward_directions: int
    reverse_sweeps: int
    candidates: tuple[tuple[str, int], ...]
    reason: str

    @property
    @_equation("EQ-AD-COMPRESS-001")
    def sweeps(self) -> int:
        """Forward tangents plus reverse sweeps.

        An iterative method that needs fewer Jacobian products than this is
        cheaper with matrix-free products than with the assembled matrix.

        References:
            [EQ-AD-COMPRESS-001].

        """
        return self.forward_directions + self.reverse_sweeps

    @_equation("EQ-AD-COMPRESS-002")
    def by_reverse(self, row: int, column: int) -> bool:
        """Tell whether entry ``(row, column)`` is recovered from a reverse sweep.

        References:
            [EQ-AD-COMPRESS-002].

        """
        if self.method == "forward":
            return False
        if self.method == "reverse":
            return True
        if self.reverse_rows:
            return row in self._selected
        return column not in self._selected

    @property
    @_equation("EQ-AD-COMPRESS-002")
    def _selected(self) -> frozenset[int]:
        """The rows or columns that define a split.

        References:
            [EQ-AD-COMPRESS-002].

        """
        return frozenset(self.reverse_rows or self.forward_columns)


@_equation("EQ-AD-COMPRESS-002")
def _without_rows(pattern: SparsityPattern, rows: frozenset[int]) -> SparsityPattern:
    """Return the pattern with the given rows emptied.

    References:
        [EQ-AD-COMPRESS-002].

    """
    return SparsityPattern(
        pattern.shape,
        [() if i in rows else row for i, row in enumerate(pattern.rows)],
    )


@_equation("EQ-AD-COMPRESS-002")
def _only_rows(pattern: SparsityPattern, rows: frozenset[int]) -> SparsityPattern:
    """Return the pattern with every other row emptied.

    References:
        [EQ-AD-COMPRESS-002].

    """
    return SparsityPattern(
        pattern.shape,
        [row if i in rows else () for i, row in enumerate(pattern.rows)],
    )


@_equation("EQ-AD-COMPRESS-002")
def _restricted_colors(
    coloring: Coloring, active: Sequence[bool]
) -> tuple[tuple[int, ...], int]:
    """Renumber the colors of the active vertices from zero; others get ``-1``.

    References:
        [EQ-AD-COMPRESS-002].

    """
    renumber: dict[int, int] = {}
    colors = []
    for vertex, color in enumerate(coloring.colors):
        if active[vertex]:
            colors.append(renumber.setdefault(color, len(renumber)))
        else:
            colors.append(-1)
    return tuple(colors), len(renumber)


@_equation("EQ-AD-COMPRESS-002")
@_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
def _split_by_rows(
    pattern: SparsityPattern, selected: frozenset[int], order: str
) -> tuple[tuple[int, ...], int, tuple[int, ...], int]:
    """Color a split in which the selected rows are swept in reverse.

    Returns column colors with their count and row colors with their count.

    Equation:
        [EQ-AD-COMPRESS-002].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    forward_part = _without_rows(pattern, selected)
    reverse_part = _only_rows(pattern, selected)
    column_colors, columns = _restricted_colors(
        column_coloring(forward_part, order=order),
        [bool(column) for column in forward_part.columns],
    )
    row_colors, rows = _restricted_colors(
        row_coloring(reverse_part, order=order),
        [bool(row) for row in reverse_part.rows],
    )
    return column_colors, columns, row_colors, rows


@_equation("EQ-AD-COMPRESS-001")
@_equation("EQ-AD-COMPRESS-002")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Sections 3.1-3.3, Problems 3.1 and 3.3",
    review="locator_checked",
    relation="background",
    note=(
        "Connects seed construction to structural orthogonality and row or "
        "column partitioning. Automatic orientation selection is local."
    ),
)
@_scientific_method(
    "uncertis.plan_jacobian", operation="numerics.autodiff.compression_plan"
)
def plan_jacobian(
    pattern: SparsityPattern,
    *,
    method: str = "auto",
    order: str = "largest_first",
    max_split: int = 8,
) -> CompressionPlan:
    """Choose seeds for a Jacobian with the given pattern.

    ``forward`` colors the columns, ``reverse`` the rows. ``split`` takes
    the ``k`` longest rows out and recovers them by reverse sweeps while the
    other entries come from forward tangents, or does the same with the
    longest columns and the roles exchanged; ``k = 1 .. max_split`` are
    tried for both. ``auto`` returns the method with the fewest sweeps
    (forward tangents plus reverse sweeps, each counted once) and prefers
    ``forward``, then ``reverse``, on a tie. The count is the only
    criterion: the cost of one sweep relative to another is not measured.

    The split is a restricted form of bidirectional compression. It does
    not search over the star bicolorings of the bipartite graph, which can
    need fewer sweeps on some patterns.

    Args:
        pattern: Pattern of the ``m x n`` Jacobian.
        method: One of :data:`JACOBIAN_METHODS`.
        order: Vertex order of the greedy colorings.
        max_split: Largest number of rows or columns moved to the other
            mode when a split is tried.

    Returns:
        The plan, with the alternatives considered and the reason.

    Raises:
        ValueError: For an unknown method or a negative ``max_split``.

    Equation:
        [EQ-AD-COMPRESS-001], [EQ-AD-COMPRESS-002].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    if method not in JACOBIAN_METHODS:
        raise ValueError(f"method must be one of {JACOBIAN_METHODS}, got {method!r}")
    if isinstance(max_split, bool) or not isinstance(max_split, int) or max_split < 0:
        raise ValueError("max_split must be a non-negative integer")
    m, n = pattern.shape
    plans: dict[str, CompressionPlan] = {}
    candidates: list[tuple[str, int]] = []

    def record(name: str, plan: CompressionPlan) -> None:
        """Keep a candidate plan and its number of sweeps.

        References:
            [EQ-AD-COMPRESS-001].

        """
        plans[name] = plan
        candidates.append((name, plan.sweeps))

    def build(
        name: str,
        column_colors: tuple[int, ...],
        columns: int,
        row_colors: tuple[int, ...],
        rows: int,
        reverse_rows: tuple[int, ...] = (),
        forward_columns: tuple[int, ...] = (),
    ) -> CompressionPlan:
        """Assemble a plan without its candidate list.

        References:
            [EQ-AD-COMPRESS-001].

        """
        return CompressionPlan(
            pattern=pattern,
            method=name,
            column_colors=column_colors,
            row_colors=row_colors,
            reverse_rows=reverse_rows,
            forward_columns=forward_columns,
            forward_directions=columns,
            reverse_sweeps=rows,
            candidates=(),
            reason="",
        )

    if method in ("auto", "forward"):
        coloring = column_coloring(pattern, order=order)
        colors, count = _restricted_colors(
            coloring, [bool(column) for column in pattern.columns]
        )
        record("forward", build("forward", colors, count, (-1,) * m, 0))
    if method in ("auto", "reverse"):
        coloring = row_coloring(pattern, order=order)
        colors, count = _restricted_colors(
            coloring, [bool(row) for row in pattern.rows]
        )
        record("reverse", build("reverse", (-1,) * n, 0, colors, count))
    if method in ("auto", "split"):
        best: CompressionPlan | None = None
        by_length = sorted(range(m), key=lambda i: (-len(pattern.rows[i]), i))
        for k in range(1, min(max_split, m) + 1):
            chosen = frozenset(by_length[:k])
            cc, nc, rc, nr = _split_by_rows(pattern, chosen, order)
            plan = build("split", cc, nc, rc, nr, reverse_rows=tuple(sorted(chosen)))
            if best is None or plan.sweeps < best.sweeps:
                best = plan
        transposed = pattern.transpose()
        by_length = sorted(range(n), key=lambda j: (-len(pattern.columns[j]), j))
        for k in range(1, min(max_split, n) + 1):
            chosen = frozenset(by_length[:k])
            rc, nr, cc, nc = _split_by_rows(transposed, chosen, order)
            plan = build("split", cc, nc, rc, nr, forward_columns=tuple(sorted(chosen)))
            if best is None or plan.sweeps < best.sweeps:
                best = plan
        if best is not None:
            record("split", best)
    if not plans:
        raise ValueError("a split needs at least one row or column and max_split >= 1")
    preference = {"forward": 0, "reverse": 1, "split": 2}
    name = min(plans, key=lambda key: (plans[key].sweeps, preference[key]))
    chosen_plan = plans[name]
    others = ", ".join(f"{key} {count}" for key, count in candidates if key != name)
    if method == "auto":
        reason = f"{name} needs the fewest sweeps ({chosen_plan.sweeps})"
        if others:
            reason += f"; {others}"
    else:
        reason = f"{name} was requested ({chosen_plan.sweeps} sweeps)"
    dense = min(m, n)
    if chosen_plan.sweeps >= dense and dense:
        reason += f"; no gain over a dense Jacobian ({dense} sweeps)"
    return CompressionPlan(
        pattern=chosen_plan.pattern,
        method=chosen_plan.method,
        column_colors=chosen_plan.column_colors,
        row_colors=chosen_plan.row_colors,
        reverse_rows=chosen_plan.reverse_rows,
        forward_columns=chosen_plan.forward_columns,
        forward_directions=chosen_plan.forward_directions,
        reverse_sweeps=chosen_plan.reverse_sweeps,
        candidates=tuple(candidates),
        reason=reason,
    )


@_equation("EQ-AD-COMPRESS-001")
@_equation("EQ-AD-COMPRESS-002")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 3.1, display following Definition 3.2",
    review="equation_read",
    relation="background",
    note=(
        "Gives direct recovery of each structural entry from the relevant "
        "component of its seeded matrix-vector product."
    ),
)
@_scientific_method(
    "uncertis.recover_jacobian", operation="numerics.autodiff.jacobian_recovery"
)
def recover_jacobian(
    plan: CompressionPlan,
    forward_product: Sequence[Sequence[float]],
    reverse_product: Sequence[Sequence[float]],
) -> CSRMatrix:
    """Read the Jacobian entries off the compressed products.

    Args:
        plan: The plan whose seeds produced the products.
        forward_product: ``J S``, one row per output and one column per
            forward direction (unused when the plan has none).
        reverse_product: ``W' J``, one row per reverse sweep and one column
            per input (unused when the plan has none).

    Returns:
        The matrix with every structural entry stored, zeros included.

    Equation:
        [EQ-AD-COMPRESS-001], [EQ-AD-COMPRESS-002].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    pattern = plan.pattern
    pointers, indices = pattern.csr_arrays()
    data: list[float] = []
    for i, row in enumerate(pattern.rows):
        for j in row:
            if plan.by_reverse(i, j):
                data.append(float(reverse_product[plan.row_colors[i]][j]))
            else:
                data.append(float(forward_product[i][plan.column_colors[j]]))
    return CSRMatrix(pattern.shape, pointers, indices, data)


@dataclass(frozen=True)
class SparseJacobian:
    """A sparse Jacobian with the record of how it was obtained.

    Attributes:
        value: The function value ``f(x)``.
        matrix: The Jacobian in compressed row storage; every structural
            entry is stored.
        plan: Seeds, method and the alternatives considered.
        forward_directions: Forward tangents used.
        reverse_sweeps: Reverse sweeps used.
        function_evaluations: Evaluations of the function for derivatives
            (one forward evaluation, one recording, or both).
        detection_evaluations: Evaluations spent on detecting or checking
            the pattern.
        pattern_source: ``"detected"``, ``"supplied, checked by detection"``,
            ``"supplied, checked by a product"`` or ``"supplied, unchecked"``.
        value_dependent: ``True`` when the detection saw a comparison or a
            value read, so the pattern may differ at another point; ``None``
            when no detection was run.

    References:
        [EQ-AD-COMPRESS-001], [EQ-AD-COMPRESS-002].

    """

    value: tuple[float, ...]
    matrix: CSRMatrix
    plan: CompressionPlan
    forward_directions: int
    reverse_sweeps: int
    function_evaluations: int
    detection_evaluations: int
    pattern_source: str
    value_dependent: bool | None


@_equation("EQ-AD-SPARSITY-002")
def _resolve_pattern(
    detect: Callable[[], DetectedSparsity],
    pattern: SparsityPattern | None,
    check: str,
    shape_name: str,
) -> tuple[SparsityPattern, DetectedSparsity | None, str]:
    """Return the pattern to use, the detection if one ran, and the source.

    Raises:
        ValueError: If a supplied pattern lacks an entry the detection found
            or has another shape.

    References:
        [EQ-AD-SPARSITY-002].

    """
    if check not in CHECKS:
        raise ValueError(f"check must be one of {CHECKS}, got {check!r}")
    if pattern is None:
        detected = detect()
        return detected.pattern, detected, "detected"
    if not isinstance(pattern, SparsityPattern):
        raise TypeError("pattern must be a SparsityPattern")
    if check != "detect":
        source = (
            "supplied, unchecked"
            if check == "none"
            else "supplied, checked by a product"
        )
        return pattern, None, source
    detected = detect()
    if detected.pattern.shape != pattern.shape:
        raise ValueError(
            f"the supplied pattern has shape {pattern.shape}; the {shape_name} "
            f"has shape {detected.pattern.shape}"
        )
    missing = detected.pattern.missing_from(pattern)
    if missing:
        shown = ", ".join(str(entry) for entry in missing[:5])
        raise ValueError(
            f"the supplied pattern lacks {len(missing)} entries the function can "
            f"make nonzero, for example {shown}"
        )
    return pattern, detected, "supplied, checked by detection"


@_equation("EQ-AD-COMPRESS-001")
def _probe_direction(size: int) -> tuple[float, ...]:
    """Return a fixed direction with pairwise different, nonzero entries.

    References:
        [EQ-AD-COMPRESS-001].

    """
    golden = 0.6180339887498949
    return tuple(1.0 + ((j + 1) * golden) % 1.0 for j in range(size))


@_equation("EQ-AD-COMPRESS-001")
@_equation("EQ-AD-COMPRESS-002")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Sections 3.1-3.3, Definition 3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Gives compression and reconstruction by structural orthogonality. The "
        "source does not specify the library's callable and sparse matrix "
        "contracts."
    ),
)
@_scientific_method(
    "uncertis.sparse_jacobian",
    operation="numerics.autodiff.sparse_jacobian_computation",
)
def sparse_jacobian(
    function: Callable[[tuple[object, ...]], Sequence[object]],
    x: Sequence[float],
    *,
    pattern: SparsityPattern | None = None,
    method: str = "auto",
    order: str = "largest_first",
    check: str = "detect",
) -> SparseJacobian:
    """Return the Jacobian of a vector function as a sparse matrix.

    Without a pattern, the pattern is detected by one evaluation on
    dependency tracers. The columns or rows are then colored, the function
    is evaluated once with one tangent per column color (forward) or
    recorded once and swept once per row color (reverse), and the entries
    are read off the compressed products. A tridiagonal Jacobian needs three
    forward tangents whatever its size.

    Args:
        function: Function of a tuple of operands returning a sequence,
            written with arithmetic operators and
            :class:`~uncertis.numerics.admath`.
        x: Finite evaluation point.
        pattern: A pattern known to contain every entry that can be
            nonzero. It is checked as ``check`` says.
        method: One of :data:`JACOBIAN_METHODS`.
        order: Vertex order of the greedy colorings.
        check: For a supplied pattern: ``"detect"`` runs the detection and
            refuses a pattern that lacks a detected entry; ``"probe"``
            compares one extra directional derivative with the recovered
            matrix, which finds a missing entry only if its derivative is
            nonzero at ``x``; ``"none"`` trusts the pattern.

    Returns:
        The Jacobian with its plan and counts.

    Raises:
        ValueError: For an unknown option, a pattern that fails its check,
            or a function whose number of outputs differs from the pattern.
        TypeError: If the function does not return a sequence.
        AutodiffUnsupportedError: If the function uses an operation the
            derivative operands do not support.

    Equation:
        [EQ-AD-COMPRESS-001], [EQ-AD-COMPRESS-002].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    point = _point(x)
    size = len(point)
    used, detected, source = _resolve_pattern(
        lambda: jacobian_sparsity(function, point), pattern, check, "Jacobian"
    )
    if used.shape[1] != size:
        raise ValueError(f"the pattern has {used.shape[1]} columns for {size} inputs")
    plan = plan_jacobian(used, method=method, order=order)
    rows = used.shape[0]
    evaluations = 0
    values: tuple[float, ...] | None = None
    forward_product: list[tuple[float, ...]] = []
    reverse_product: list[tuple[float, ...]] = []
    if plan.forward_directions:
        seeds = seed_matrix(plan.column_colors, plan.forward_directions)
        inputs = _directional_seeds(point, seeds)
        with _differentiation(inputs[0].order):
            outputs = _sequence(function(inputs), rows)
        evaluations += 1
        pairs = [
            _first_order(item, plan.forward_directions, inputs[0].order)
            for item in outputs
        ]
        values = tuple(value for value, _ in pairs)
        forward_product = [tangent for _, tangent in pairs]
    if plan.reverse_sweeps:
        tape, recorded = _vector_outputs(function, point)
        evaluations += 1
        if len(recorded) != rows:
            raise ValueError(
                f"the function returned {len(recorded)} outputs; the pattern "
                f"has {rows} rows"
            )
        values = tuple(float(cast(float, value)) for value, _ in recorded)
        for color in range(plan.reverse_sweeps):
            seeds_by_index = {
                index: 1.0
                for (_, index), row_color in zip(recorded, plan.row_colors, strict=True)
                if row_color == color and index is not None
            }
            if seeds_by_index:
                adjoints = tape.sweep(cast("dict[int, float | Dual]", seeds_by_index))
                reverse_product.append(
                    tuple(
                        float(cast(float, adjoints[j])) if j < len(adjoints) else 0.0
                        for j in range(size)
                    )
                )
            else:
                reverse_product.append((0.0,) * size)
    if values is None:
        outputs = _sequence(function(point), rows)
        evaluations += 1
        values = tuple(float(cast(float, item)) for item in outputs)
    matrix = recover_jacobian(plan, forward_product, reverse_product)
    detection_evaluations = 0 if detected is None else 1
    if check == "probe" and pattern is not None:
        _probe(function, point, matrix)
        detection_evaluations += 1
    return SparseJacobian(
        value=values,
        matrix=matrix,
        plan=plan,
        forward_directions=plan.forward_directions,
        reverse_sweeps=plan.reverse_sweeps,
        function_evaluations=evaluations,
        detection_evaluations=detection_evaluations,
        pattern_source=source,
        value_dependent=None if detected is None else detected.value_dependent,
    )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _sequence(result: object, expected: int) -> tuple[object, ...]:
    """Return the outputs of a vector function and check their number.

    Raises:
        TypeError: If the function does not return a sequence.
        ValueError: If the number of outputs differs from ``expected``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(result, str | bytes) or not isinstance(result, Sequence):
        raise TypeError("function must return a sequence")
    if len(result) != expected:
        raise ValueError(
            f"the function returned {len(result)} outputs; the pattern has "
            f"{expected} rows"
        )
    return tuple(result)


@_equation("EQ-AD-COMPRESS-001")
@_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
def _probe(
    function: Callable[[tuple[object, ...]], Sequence[object]],
    point: tuple[float, ...],
    matrix: CSRMatrix,
) -> None:
    """Compare one directional derivative with the recovered matrix.

    Raises:
        ValueError: If they differ by more than rounding.

    Equation:
        [EQ-AD-COMPRESS-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    direction = _probe_direction(len(point))
    inputs = _directional_seeds(point, [(v,) for v in direction])
    with _differentiation(inputs[0].order):
        outputs = _sequence(function(inputs), matrix.shape[0])
    pointers, indices, data = matrix.indptr, matrix.indices, matrix.data
    for i, item in enumerate(outputs):
        exact = _first_order(item, 1, inputs[0].order)[1][0]
        terms = [
            data[k] * direction[indices[k]] for k in range(pointers[i], pointers[i + 1])
        ]
        scale = abs(exact) + sum(abs(term) for term in terms)
        if abs(exact - sum(terms)) > _PROBE_TOLERANCE * max(scale, 1.0):
            raise ValueError(
                f"the supplied pattern is inconsistent with the function: row {i} "
                "of the recovered matrix does not reproduce a directional derivative"
            )


# ---------------------------------------------------------------------------
# Hessians
# ---------------------------------------------------------------------------


@_equation("EQ-AD-COMPRESS-003")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Sections 4.1-4.2, Definitions 4.2 and 4.5",
    review="equation_read",
    relation="background",
    note=(
        "Gives recovery of a symmetric entry from a compressed row or its "
        "symmetric counterpart when the star condition holds."
    ),
)
@_scientific_method(
    "uncertis.recover_hessian_direct", operation="numerics.autodiff.sparse_recovery"
)
def recover_hessian_direct(
    pattern: SparsityPattern,
    colors: Sequence[int],
    compressed: Sequence[Sequence[float]],
) -> CSRMatrix:
    """Read a symmetric matrix off ``B = H S`` for a star coloring.

    For an off-diagonal entry ``(i, j)`` one of two statements holds in a
    star coloring: ``j`` is the only neighbour of ``i`` with its color, and
    then ``H[i][j] = B[i][color(j)]``; or ``i`` is the only neighbour of
    ``j`` with its color, and then ``H[i][j] = B[j][color(i)]``. A diagonal
    entry is ``B[i][color(i)]``. Both triangles receive the same value.

    Raises:
        ValueError: If the pattern is not symmetric, or if neither statement
            holds for some entry (the coloring is not a star coloring).

    Equation:
        [EQ-AD-COMPRESS-003].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    graph = pattern.adjacency_graph()
    counts: list[dict[int, int]] = [{} for _ in graph]
    for vertex, neighbours in enumerate(graph):
        for other in neighbours:
            counts[vertex][colors[other]] = counts[vertex].get(colors[other], 0) + 1
    values: dict[tuple[int, int], float] = {}
    for i, row in enumerate(pattern.rows):
        for j in row:
            if j < i:
                continue
            if i == j:
                values[(i, i)] = float(compressed[i][colors[i]])
            elif colors[i] == colors[j]:
                raise ValueError(f"vertices {i} and {j} are adjacent with one color")
            elif counts[i][colors[j]] == 1:
                values[(i, j)] = float(compressed[i][colors[j]])
            elif counts[j][colors[i]] == 1:
                values[(i, j)] = float(compressed[j][colors[i]])
            else:
                raise ValueError(
                    f"entry ({i}, {j}) cannot be read directly: the coloring is "
                    "not a star coloring"
                )
    return _symmetric_matrix(pattern, values)


@_equation("EQ-AD-COMPRESS-004")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Sections 6.1.1-6.1.2, Definitions 6.1 and 6.3",
    review="equation_read",
    relation="background",
    note=(
        "Gives a substitutable partition and recovery by eliminating leaves in "
        "induced two-color forests."
    ),
)
@_scientific_method(
    "uncertis.recover_hessian_substitution",
    operation="numerics.autodiff.hessian_recovery",
)
def recover_hessian_substitution(
    pattern: SparsityPattern,
    colors: Sequence[int],
    compressed: Sequence[Sequence[float]],
) -> CSRMatrix:
    """Recover a symmetric matrix from ``B = H S`` for an acyclic coloring.

    For vertex ``i`` and a color ``c`` other than its own, ``B[i][c]`` is
    the sum of ``H[i][k]`` over the neighbours ``k`` of color ``c``. In an
    acyclic coloring the edges between two colors form trees. A vertex with
    a single unresolved neighbour of a color gives that entry at once; the
    entry is then subtracted from the sum held by the neighbour, which may
    in turn be left with a single unknown. The subtraction is where rounding
    error enters; it accumulates along a chain of such steps.

    Raises:
        ValueError: If the pattern is not symmetric, or if the substitution
            stalls (the coloring is not acyclic).

    Equation:
        [EQ-AD-COMPRESS-004].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    graph = pattern.adjacency_graph()
    size = len(graph)
    unknown: list[dict[int, set[int]]] = [{} for _ in range(size)]
    residual: list[dict[int, float]] = [{} for _ in range(size)]
    for vertex, neighbours in enumerate(graph):
        for other in neighbours:
            if colors[other] == colors[vertex]:
                raise ValueError(
                    f"vertices {vertex} and {other} are adjacent with one color"
                )
            unknown[vertex].setdefault(colors[other], set()).add(other)
        for color in unknown[vertex]:
            residual[vertex][color] = float(compressed[vertex][color])
    values: dict[tuple[int, int], float] = {}
    ready = [
        (vertex, color)
        for vertex in range(size)
        for color, members in unknown[vertex].items()
        if len(members) == 1
    ]
    while ready:
        vertex, color = ready.pop()
        members = unknown[vertex][color]
        if len(members) != 1:
            continue
        other = next(iter(members))
        value = residual[vertex][color]
        values[(min(vertex, other), max(vertex, other))] = value
        members.clear()
        back = colors[vertex]
        unknown[other][back].discard(vertex)
        residual[other][back] -= value
        if len(unknown[other][back]) == 1:
            ready.append((other, back))
    if any(members for groups in unknown for members in groups.values()):
        raise ValueError("the substitution stalled: the coloring is not acyclic")
    for i, row in enumerate(pattern.rows):
        if i in row:
            values[(i, i)] = float(compressed[i][colors[i]])
    return _symmetric_matrix(pattern, values)


@_equation("EQ-AD-COMPRESS-003")
def _symmetric_matrix(
    pattern: SparsityPattern, upper: dict[tuple[int, int], float]
) -> CSRMatrix:
    """Store both triangles of a symmetric matrix from its upper triangle.

    References:
        [EQ-AD-COMPRESS-003].

    """
    pointers, indices = pattern.csr_arrays()
    data = [
        upper[(min(i, j), max(i, j))] for i, row in enumerate(pattern.rows) for j in row
    ]
    return CSRMatrix(pattern.shape, pointers, indices, data)


@dataclass(frozen=True)
class SparseHessian:
    """A sparse Hessian with the record of how it was obtained.

    Attributes:
        value: The function value.
        gradient: The gradient, a by-product of the reverse sweep.
        matrix: The Hessian in compressed row storage with both triangles.
        coloring: The star or acyclic coloring of the adjacency graph.
        method: ``"direct"`` or ``"substitution"``.
        directions: Number of forward tangents carried by the one reverse
            sweep (the number of colors).
        function_evaluations: Recordings of the function (one).
        detection_evaluations: Evaluations spent on the pattern.
        pattern_source: As in :class:`SparseJacobian`.
        value_dependent: As in :class:`SparseJacobian`.

    References:
        [EQ-AD-COMPRESS-003], [EQ-AD-COMPRESS-004].

    """

    value: float
    gradient: tuple[float, ...]
    matrix: CSRMatrix
    coloring: Coloring
    method: str
    directions: int
    function_evaluations: int
    detection_evaluations: int
    pattern_source: str
    value_dependent: bool | None


@_equation("EQ-AD-COMPRESS-003")
@_equation("EQ-AD-COMPRESS-004")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Sections 4.1-4.2 and 6.1.1-6.1.2",
    review="locator_checked",
    relation="background",
    note=(
        "Gives direct and substitution alternatives for estimating a symmetric "
        "Hessian. The autodiff and sparse output interfaces are local."
    ),
)
@_scientific_method(
    "uncertis.sparse_hessian", operation="numerics.autodiff.hessian_by_compression"
)
def sparse_hessian(
    function: Callable[[tuple[object, ...]], object],
    x: Sequence[float],
    *,
    pattern: SparsityPattern | None = None,
    method: str = "direct",
    order: str = "largest_first",
    check: str = "detect",
) -> SparseHessian:
    """Return the Hessian of a scalar function as a sparse symmetric matrix.

    The adjacency graph of the pattern is colored, the function is recorded
    once on dual numbers whose tangents are the rows of the seed matrix, and
    one reverse sweep returns the gradient together with ``B = H S``. The
    entries are read off ``B`` (``direct``, star coloring) or found by
    substitution (``substitution``, acyclic coloring, fewer colors in
    general and one source of rounding error more). The Hessian of a chained
    function with a tridiagonal pattern needs three directions by the
    direct method and two by substitution, whatever its size.

    Args:
        function: Scalar function of a tuple of operands, written with
            arithmetic operators and :class:`~uncertis.numerics.admath`.
        x: Finite evaluation point.
        pattern: A symmetric pattern known to contain every entry that can
            be nonzero.
        method: One of :data:`HESSIAN_METHODS`.
        order: Vertex order of the greedy coloring.
        check: ``"detect"`` checks a supplied pattern against a detection;
            ``"none"`` trusts it. ``"probe"`` is not available for Hessians.

    Returns:
        The Hessian with the gradient, the coloring and the counts.

    Raises:
        ValueError: For an unknown option, a pattern that is not symmetric
            or fails its check.
        AutodiffUnsupportedError: If the function uses an operation the
            derivative operands do not support.

    Equation:
        [EQ-AD-COMPRESS-003], [EQ-AD-COMPRESS-004].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    if method not in HESSIAN_METHODS:
        raise ValueError(f"method must be one of {HESSIAN_METHODS}, got {method!r}")
    if check == "probe":
        raise ValueError("check='probe' is not available for Hessians")
    point = _point(x)
    size = len(point)
    used, detected, source = _resolve_pattern(
        lambda: hessian_sparsity(function, point), pattern, check, "Hessian"
    )
    if used.shape != (size, size):
        raise ValueError(f"the pattern has shape {used.shape} for {size} inputs")
    if not used.is_symmetric():
        raise ValueError("the Hessian pattern must be symmetric")
    graph = used.adjacency_graph()
    if method == "direct":
        coloring = star_coloring(graph, order=order)
    else:
        coloring = acyclic_coloring(graph, order=order)
    width = max(coloring.count, 1)
    seeds = seed_matrix(coloring.colors, width)
    inputs = _directional_seeds(point, seeds)
    with _differentiation(inputs[0].order):
        value, adjoints = _second_order(
            cast("Callable[[tuple[object, ...]], float]", function), inputs, size
        )
    gradient: list[float] = []
    compressed: list[tuple[float, ...]] = []
    for adjoint in adjoints:
        if isinstance(adjoint, Dual):
            gradient.append(float(cast(float, adjoint.value)))
            compressed.append(cast(tuple[float, ...], adjoint.tangent))
        else:
            gradient.append(float(adjoint))
            compressed.append((0.0,) * width)
    if method == "direct":
        matrix = recover_hessian_direct(used, coloring.colors, compressed)
    else:
        matrix = recover_hessian_substitution(used, coloring.colors, compressed)
    primal = value.value if isinstance(value, Dual) else value
    return SparseHessian(
        value=float(cast(float, primal)),
        gradient=tuple(gradient),
        matrix=matrix,
        coloring=coloring,
        method=method,
        directions=coloring.count,
        function_evaluations=1,
        detection_evaluations=0 if detected is None else 1,
        pattern_source=source,
        value_dependent=None if detected is None else detected.value_dependent,
    )
