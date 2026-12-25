"""Probability-box operations for monotone functions and dependence bounds.

:mod:`uncertis.uq.pbox.intervals` bounds the sum and the product of two
inputs (independent, or under any dependence through the Frechet bounds).
This module adds the operations a measurement function needs next.

* **Independent inputs, any monotone function** [EQ-MEAS-GUM-050]. The cells
  of two p-boxes are paired and each pair is mapped through the function at
  the two corners that give its smallest and largest value. The quotient of a
  nonnegative by a positive quantity, the minimum and the maximum are
  provided by name.
* **Any dependence, any monotone function** [EQ-MEAS-GUM-051]. The Frechet
  inequalities applied to the events ``{X <= t, Y <= u}`` and
  ``{X > t, Y > u}`` give a lower and an upper bound of the distribution
  function of ``g(X, Y)`` as a maximum and a minimum over the pairs of cell
  ends, so only evaluations of ``g`` are needed (no inverse).
* **Minimum and maximum** [EQ-MEAS-GUM-052]. The closed forms for independent
  inputs, any dependence and positive quadrant dependence, evaluated at the
  p-box distribution-function bounds.
* **Quadrant dependence** [EQ-MEAS-GUM-053]. When the pair is known to be
  positively (or negatively) quadrant dependent the joint distribution
  function is at least (at most) the product of the marginals, which tightens
  the bounds of a product, and of any function that is increasing in both
  arguments, below the dependence-free ones. A known sign of a rank
  correlation is weaker than quadrant dependence and is not enough by itself;
  the declared property is quadrant dependence.

Every function handed in is the caller's claim to be monotone in each
argument over the whole support; the code evaluates it on the grid of cell
ends only and rejects a grid that contradicts the stated directions, which is
a test and not a proof. The upper bound under dependence also uses the
continuity of the function. Cell ends must be finite.

References:
    [EQ-MEAS-GUM-050], [EQ-MEAS-GUM-051], [EQ-MEAS-GUM-052],
    [EQ-MEAS-GUM-053], [EQ-MEAS-GUM-043], [EQ-MEAS-GUM-044],
    [EQ-MEAS-GUM-045].

"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import finite_real
from uncertis.uq.pbox.intervals import CdfBounds, PBox, pbox_condense, pbox_negate

__all__ = [
    "dependency_bounds",
    "minmax_cdf_bounds",
    "pbox_maximum",
    "pbox_minimum",
    "pbox_monotone",
    "pbox_quotient",
    "product_dependency_bounds",
    "quotient_dependency_bounds",
]

_MAX_CELLS = 1_000_000
_SLACK = 1e-12

Func2 = Callable[[float, float], float]


@_equation("EQ-MEAS-GUM-050")
def _directions(directions: Sequence[int]) -> tuple[int, int]:
    """Validate the pair of monotonicity directions.

    Args:
        directions: Two entries, each ``+1`` (nondecreasing) or ``-1``
            (nonincreasing).

    Returns:
        The pair as a tuple.

    Raises:
        ValueError: If the pair is malformed.

    References:
        [EQ-MEAS-GUM-050]. No mathematical equation is evaluated.

    """
    pair = tuple(directions)
    if len(pair) != 2 or any(d not in (1, -1) for d in pair):
        raise ValueError("directions must be two entries, each +1 or -1")
    return int(pair[0]), int(pair[1])


@_equation("EQ-MEAS-GUM-050")
def _finite(box: PBox, name: str) -> None:
    """Require finite cell ends.

    Args:
        box: The p-box.
        name: Name used in the message.

    Raises:
        ValueError: If an end is infinite.

    References:
        [EQ-MEAS-GUM-050]. No mathematical equation is evaluated.

    """
    if not all(math.isfinite(v) for v in box.lower + box.upper):
        raise ValueError(f"{name} needs finite cell ends")


@_equation("EQ-MEAS-GUM-050")
def _pairs(x: PBox, y: PBox, cells: int | None) -> None:
    """Check the size of a pairing and the requested cell count.

    Args:
        x: First p-box.
        y: Second p-box.
        cells: Requested number of cells of the result or ``None``.

    Raises:
        ValueError: If the pairing is too large or ``cells`` is invalid.

    References:
        [EQ-MEAS-GUM-050]. No mathematical equation is evaluated.

    """
    n = x.n * y.n
    if n > _MAX_CELLS:
        raise ValueError(f"{n} cell pairs exceed {_MAX_CELLS}; condense first")
    if cells is not None and (
        isinstance(cells, bool) or not isinstance(cells, int) or not 1 <= cells <= n
    ):
        raise ValueError("cells must be an integer between 1 and the number of pairs")


# ---------------------------------------------------- independent inputs


@_equation("EQ-MEAS-GUM-044")
@_equation("EQ-MEAS-GUM-050")
@_scientific_method(
    "uncertis.pbox_monotone", operation="uq.pbox.independent_map_bounds"
)
def pbox_monotone(
    x: PBox,
    y: PBox,
    func: Func2,
    *,
    directions: Sequence[int] = (1, 1),
    cells: int | None = None,
) -> PBox:
    """Bound ``g(X, Y)`` for independent inputs and a monotone ``g``.

    Every pair of cells has probability ``1 / (n_x n_y)`` and is mapped to
    ``[g(lo corner), g(hi corner)]``: the corner takes the left end of an
    argument for which ``g`` is nondecreasing and the right end for one for
    which it is nonincreasing, and the other corner the opposite ends.

    Args:
        x: P-box of ``X``, finite ends.
        y: P-box of ``Y``, finite ends.
        func: The function ``g``, monotone in each argument over the
            support (the caller's claim).
        directions: ``(+1 or -1, +1 or -1)``, the direction of ``g`` in each
            argument.
        cells: Condense the result to this many cells (all pairs if
            ``None``).

    Returns:
        The p-box of ``g(X, Y)``.

    Raises:
        ValueError: If an end is infinite, the pairing is too large, a value
            is NaN or a cell image is reversed (``g`` is not monotone in the
            stated directions).

    Equation:
        [EQ-MEAS-GUM-050].

    References:
        [EQ-MEAS-GUM-050]; derived here (quantile coupling as in
        [EQ-MEAS-GUM-044]).

    """
    dx, dy = _directions(directions)
    _finite(x, "x")
    _finite(y, "y")
    _pairs(x, y, cells)
    lo: list[float] = []
    hi: list[float] = []
    for a, b in zip(x.lower, x.upper, strict=True):
        xa, xb = (a, b) if dx > 0 else (b, a)
        for c, d in zip(y.lower, y.upper, strict=True):
            ya, yb = (c, d) if dy > 0 else (d, c)
            low = float(func(xa, ya))
            high = float(func(xb, yb))
            if math.isnan(low) or math.isnan(high):
                raise ValueError("the function returned NaN at a cell corner")
            if low > high:
                raise ValueError("a cell image is reversed: g is not monotone")
            lo.append(low)
            hi.append(high)
    lo.sort()
    hi.sort()
    out = PBox(tuple(lo), tuple(hi))
    return out if cells is None else pbox_condense(out, cells)


@_equation("EQ-MEAS-GUM-050")
@_scientific_method("uncertis.pbox_quotient", operation="uq.pbox.quotient_bounds")
def pbox_quotient(x: PBox, y: PBox, *, cells: int | None = None) -> PBox:
    """Bound ``X / Y`` for independent ``X >= 0`` and ``Y > 0``.

    Args:
        x: P-box of ``X``, finite ends, left ends nonnegative.
        y: P-box of ``Y``, finite ends, left ends positive.
        cells: Condense the result to this many cells.

    Returns:
        The p-box of the quotient (nondecreasing in ``x``, nonincreasing in
        ``y``).

    Raises:
        ValueError: If ``x`` can be negative or ``y`` can be zero or
            negative, or for the reasons of :func:`pbox_monotone`.

    Equation:
        [EQ-MEAS-GUM-050].

    References:
        [EQ-MEAS-GUM-050]; derived here.

    """
    _positive_operands(x, y)
    return pbox_monotone(x, y, lambda a, b: a / b, directions=(1, -1), cells=cells)


@_equation("EQ-MEAS-GUM-050")
@_scientific_method(
    "uncertis.pbox_minimum", operation="uq.pbox.extremum_of_independent_pair"
)
def pbox_minimum(x: PBox, y: PBox, *, cells: int | None = None) -> PBox:
    """Bound ``min(X, Y)`` for independent inputs.

    Args:
        x: P-box of ``X``.
        y: P-box of ``Y``.
        cells: Condense the result to this many cells.

    Returns:
        The p-box of the minimum; infinite ends are allowed.

    Raises:
        ValueError: If the pairing is too large or ``cells`` is invalid.

    Equation:
        [EQ-MEAS-GUM-050].

    References:
        [EQ-MEAS-GUM-050]; derived here (the minimum is nondecreasing in
        both arguments).

    """
    _pairs(x, y, cells)
    lo = sorted(min(a, c) for a in x.lower for c in y.lower)
    hi = sorted(min(b, d) for b in x.upper for d in y.upper)
    out = PBox(tuple(lo), tuple(hi))
    return out if cells is None else pbox_condense(out, cells)


@_equation("EQ-MEAS-GUM-050")
@_scientific_method(
    "uncertis.pbox_maximum", operation="uq.pbox.extremum_of_independent_pair"
)
def pbox_maximum(x: PBox, y: PBox, *, cells: int | None = None) -> PBox:
    """Bound ``max(X, Y)`` for independent inputs.

    Args:
        x: P-box of ``X``.
        y: P-box of ``Y``.
        cells: Condense the result to this many cells.

    Returns:
        The p-box of the maximum; infinite ends are allowed.

    Raises:
        ValueError: If the pairing is too large or ``cells`` is invalid.

    Equation:
        [EQ-MEAS-GUM-050].

    References:
        [EQ-MEAS-GUM-050]; derived here (the maximum is nondecreasing in
        both arguments).

    """
    _pairs(x, y, cells)
    lo = sorted(max(a, c) for a in x.lower for c in y.lower)
    hi = sorted(max(b, d) for b in x.upper for d in y.upper)
    out = PBox(tuple(lo), tuple(hi))
    return out if cells is None else pbox_condense(out, cells)


@_equation("EQ-MEAS-GUM-050")
def _positive_operands(x: PBox, y: PBox) -> None:
    """Require ``X >= 0`` and ``Y > 0`` for a quotient.

    Args:
        x: Numerator p-box.
        y: Denominator p-box.

    Raises:
        ValueError: If a left end of ``x`` is negative or one of ``y`` is not
            positive.

    References:
        [EQ-MEAS-GUM-050]. No mathematical equation is evaluated.

    """
    if x.lower[0] < 0.0:
        raise ValueError("the numerator must be nonnegative")
    if y.lower[0] <= 0.0:
        raise ValueError("the denominator must be positive")


# ------------------------------------------------------ dependence bounds


@_equation("EQ-MEAS-GUM-051")
def _check_grid(
    table: list[list[float]], rows: Sequence[float], cols: Sequence[float]
) -> None:
    """Reject a grid of function values that is not nondecreasing.

    Args:
        table: ``table[i][j] = g(rows[i], cols[j])`` for sorted ends.
        rows: Sorted first-argument ends (used for the message only).
        cols: Sorted second-argument ends.

    Raises:
        ValueError: If a value falls along a row or a column by more than
            ``1e-12`` relative, so ``g`` is not nondecreasing in the
            transformed arguments.

    References:
        [EQ-MEAS-GUM-051]. No mathematical equation is evaluated.

    """
    for i, row in enumerate(table):
        for j, v in enumerate(row):
            for u in (row[j - 1] if j else None, table[i - 1][j] if i else None):
                if u is not None and v < u - _SLACK * max(1.0, abs(u)):
                    raise ValueError(
                        "g is not monotone in the stated directions at "
                        f"({rows[i]}, {cols[j]})"
                    )


@_equation("EQ-MEAS-GUM-051")
@_equation("EQ-MEAS-GUM-053")
def _dependency_tables(
    x: PBox, y: PBox, h: Func2, aligned: bool
) -> tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]:
    """Return the sorted threshold tables of the lower and upper bounds.

    Args:
        x: P-box of the first (transformed) argument.
        y: P-box of the second (transformed) argument.
        h: The function, nondecreasing in both arguments.
        aligned: Whether quadrant dependence of the pair holds in the
            transformed arguments (product weights instead of Frechet).

    Returns:
        ``((v_lo, best_lo), (v_up, best_up))``: for the lower bound the sorted
        values of ``h`` at the pairs of right ends and the running maximum of
        the weights; for the upper bound the sorted values at the pairs of
        left ends and the running minimum of the weights from the right.

    Raises:
        ValueError: If ``h`` is not monotone on the grid of ends.

    References:
        [EQ-MEAS-GUM-051], [EQ-MEAS-GUM-053]. The values are evaluated.

    """
    nx, ny = x.n, y.n
    ux, uy = x.upper, y.upper
    cx = [bisect_right(ux, v) / nx for v in ux]
    cy = [bisect_right(uy, v) / ny for v in uy]
    grid = [[float(h(a, b)) for b in uy] for a in ux]
    _check_grid(grid, ux, uy)
    lows: list[tuple[float, float]] = []
    for i in range(nx):
        for j in range(ny):
            w = cx[i] * cy[j] if aligned else max(0.0, cx[i] + cy[j] - 1.0)
            lows.append((grid[i][j], w))
    lows.sort()
    v_lo = [p[0] for p in lows]
    best_lo: list[float] = []
    run = 0.0
    for _, w in lows:
        run = max(run, w)
        best_lo.append(run)

    lx, ly = x.lower, y.lower
    ax = [bisect_left(lx, v) / nx for v in lx]
    ay = [bisect_left(ly, v) / ny for v in ly]
    grid_up = [[float(h(a, b)) for b in ly] for a in lx]
    _check_grid(grid_up, lx, ly)
    ups: list[tuple[float, float]] = []
    for i in range(nx):
        for j in range(ny):
            w = (
                1.0 - (1.0 - ax[i]) * (1.0 - ay[j])
                if aligned
                else min(1.0, ax[i] + ay[j])
            )
            ups.append((grid_up[i][j], w))
    ups.sort()
    v_up = [p[0] for p in ups]
    best_up = [1.0] * len(ups)
    run = 1.0
    for k in range(len(ups) - 1, -1, -1):
        run = min(run, ups[k][1])
        best_up[k] = run
    return (v_lo, best_lo), (v_up, best_up)


@_equation("EQ-MEAS-GUM-045")
@_equation("EQ-MEAS-GUM-051")
@_equation("EQ-MEAS-GUM-053")
@_scientific_method("uncertis.dependency_bounds", operation="uq.pbox.dependence_bounds")
def dependency_bounds(
    x: PBox,
    y: PBox,
    points: Sequence[float],
    func: Func2,
    *,
    directions: Sequence[int] = (1, 1),
    dependence: str = "any",
) -> CdfBounds:
    """Bound the distribution function of ``g(X, Y)`` without independence.

    For ``g`` nondecreasing and continuous in both arguments (after the
    sign change of an argument for which it is nonincreasing),
    ``P(g <= s) >= max P(X <= t, Y <= u)`` over ``g(t, u) <= s`` and
    ``P(g <= s) <= 1 - max P(X >= t, Y >= u)`` over ``g(t, u) > s``. With
    no assumption on the dependence the joint probabilities are bounded by
    the Frechet inequalities; with positive quadrant dependence of the
    transformed pair they are at least the products of the marginals.

    Args:
        x: P-box of ``X``, finite ends.
        y: P-box of ``Y``, finite ends.
        points: Thresholds ``s``.
        func: The function ``g`` (monotone and continuous, the caller's
            claim; the grid of cell ends is checked).
        directions: Direction of ``g`` in each argument.
        dependence: ``"any"``, ``"pqd"`` (the pair ``(X, Y)`` is positively
            quadrant dependent) or ``"nqd"`` (negatively). Quadrant
            dependence of the opposite sign to the one that helps the
            function (see [EQ-MEAS-GUM-053]) falls back to ``"any"``.

    Returns:
        The bounds at each threshold.

    Raises:
        ValueError: If an end is infinite, the pairing is too large,
            ``dependence`` or ``directions`` is invalid, or ``g`` is not
            monotone on the grid of ends.

    Equation:
        [EQ-MEAS-GUM-051], [EQ-MEAS-GUM-053].

    References:
        [EQ-MEAS-GUM-051]; [EQ-MEAS-GUM-053]; derived here from the Frechet
        inequalities of [EQ-MEAS-GUM-045].

    """
    if dependence not in ("any", "pqd", "nqd"):
        raise ValueError("dependence must be 'any', 'pqd' or 'nqd'")
    dx, dy = _directions(directions)
    _finite(x, "x")
    _finite(y, "y")
    _pairs(x, y, None)
    xx = x if dx > 0 else pbox_negate(x)
    yy = y if dy > 0 else pbox_negate(y)

    def h(a: float, b: float) -> float:
        """Evaluate ``g`` in the transformed (nondecreasing) arguments.

        Args:
            a: First transformed argument.
            b: Second transformed argument.

        Returns:
            ``g(dx a, dy b)``.

        References:
            [EQ-MEAS-GUM-051]. The function is evaluated.

        """
        return finite_real(func(a if dx > 0 else -a, b if dy > 0 else -b), "func")

    same = dx * dy > 0
    aligned = (dependence == "pqd" and same) or (dependence == "nqd" and not same)
    (v_lo, best_lo), (v_up, best_up) = _dependency_tables(xx, yy, h, aligned)
    pts = tuple(float(s) for s in points)
    lower: list[float] = []
    upper: list[float] = []
    for s in pts:
        k = bisect_right(v_lo, s)
        lower.append(best_lo[k - 1] if k else 0.0)
        m = bisect_right(v_up, s)
        upper.append(best_up[m] if m < len(v_up) else 1.0)
    return CdfBounds(pts, tuple(lower), tuple(upper))


@_equation("EQ-MEAS-GUM-051")
@_equation("EQ-MEAS-GUM-053")
@_scientific_method(
    "uncertis.quotient_dependency_bounds", operation="uq.pbox.quotient_cdf_bounds"
)
def quotient_dependency_bounds(
    x: PBox,
    y: PBox,
    points: Sequence[float],
    *,
    dependence: str = "any",
) -> CdfBounds:
    """Bound the distribution function of ``X / Y`` without independence.

    Args:
        x: P-box of ``X >= 0``, finite ends.
        y: P-box of ``Y > 0``, finite ends.
        points: Thresholds.
        dependence: ``"any"``, ``"nqd"`` (negative quadrant dependence of
            ``(X, Y)``, which is the sign that tightens a quotient) or
            ``"pqd"`` (no gain, same as ``"any"``).

    Returns:
        The bounds of ``P(X / Y <= s)``.

    Raises:
        ValueError: As for :func:`dependency_bounds`, and if ``x`` can be
            negative or ``y`` nonpositive.

    Equation:
        [EQ-MEAS-GUM-051], [EQ-MEAS-GUM-053].

    References:
        [EQ-MEAS-GUM-051]; [EQ-MEAS-GUM-053]; derived here.

    """
    _positive_operands(x, y)
    return dependency_bounds(
        x,
        y,
        points,
        lambda a, b: a / b,
        directions=(1, -1),
        dependence=dependence,
    )


@_equation("EQ-MEAS-GUM-051")
@_equation("EQ-MEAS-GUM-053")
@_scientific_method(
    "uncertis.product_dependency_bounds", operation="uq.pbox.product_cdf_bounds"
)
def product_dependency_bounds(
    x: PBox,
    y: PBox,
    points: Sequence[float],
    *,
    dependence: str = "any",
) -> CdfBounds:
    """Bound the distribution function of ``X Y`` for nonnegative inputs.

    Args:
        x: P-box of ``X >= 0``, finite ends.
        y: P-box of ``Y >= 0``, finite ends.
        points: Thresholds.
        dependence: ``"any"`` (the bounds of
            :func:`uncertis.uq.frechet_cdf_bounds`, up to the evaluation of
            the pairs), ``"pqd"`` (positive quadrant dependence, tighter)
            or ``"nqd"`` (no gain, same as ``"any"``).

    Returns:
        The bounds of ``P(X Y <= s)``.

    Raises:
        ValueError: As for :func:`dependency_bounds`, and if an operand can
            be negative.

    Equation:
        [EQ-MEAS-GUM-051], [EQ-MEAS-GUM-053].

    References:
        [EQ-MEAS-GUM-051]; [EQ-MEAS-GUM-053]; derived here.

    """
    if x.lower[0] < 0.0 or y.lower[0] < 0.0:
        raise ValueError("the product bounds need nonnegative operands")
    return dependency_bounds(
        x, y, points, lambda a, b: a * b, directions=(1, 1), dependence=dependence
    )


# ----------------------------------------------------- minimum, maximum


@_equation("EQ-MEAS-GUM-052")
@_scientific_method(
    "uncertis.minmax_cdf_bounds", operation="uq.pbox.extremum_cdf_bounds"
)
def minmax_cdf_bounds(
    x: PBox,
    y: PBox,
    points: Sequence[float],
    *,
    operation: str,
    dependence: str = "independent",
) -> CdfBounds:
    """Bound the distribution function of ``min(X, Y)`` or ``max(X, Y)``.

    With ``F`` and ``G`` the distribution functions of ``X`` and ``Y``
    (replaced by the p-box lower bound where the result is increasing in
    them and by the upper bound otherwise):

    * ``min``, independent: ``1 - (1 - F)(1 - G)``; any dependence:
      ``max(F, G) <= . <= min(1, F + G)``; ``"pqd"``: from ``max(F, G)`` to
      ``1 - (1 - F)(1 - G)``.
    * ``max``, independent: ``F G``; any dependence:
      ``max(0, F + G - 1) <= . <= min(F, G)``; ``"pqd"``: from ``F G`` to
      ``min(F, G)``.

    Args:
        x: P-box of ``X`` (infinite ends allowed).
        y: P-box of ``Y``.
        points: Thresholds ``s``.
        operation: ``"min"`` or ``"max"``.
        dependence: ``"independent"``, ``"any"`` or ``"pqd"``.

    Returns:
        The bounds at each threshold.

    Raises:
        ValueError: If ``operation`` or ``dependence`` is unknown.

    Equation:
        [EQ-MEAS-GUM-052].

    References:
        [EQ-MEAS-GUM-052]; derived here from ``{min > s} = {X > s, Y > s}``
        and ``{max <= s} = {X <= s, Y <= s}``.

    """
    if operation not in ("min", "max"):
        raise ValueError("operation must be 'min' or 'max'")
    if dependence not in ("independent", "any", "pqd"):
        raise ValueError("dependence must be 'independent', 'any' or 'pqd'")
    pts = tuple(float(s) for s in points)
    lower: list[float] = []
    upper: list[float] = []
    for s in pts:
        f_lo, f_up = x.cdf_bounds(s)
        g_lo, g_up = y.cdf_bounds(s)
        if operation == "min":
            if dependence == "independent":
                lo = 1.0 - (1.0 - f_lo) * (1.0 - g_lo)
                up = 1.0 - (1.0 - f_up) * (1.0 - g_up)
            elif dependence == "any":
                lo, up = max(f_lo, g_lo), min(1.0, f_up + g_up)
            else:
                lo = max(f_lo, g_lo)
                up = 1.0 - (1.0 - f_up) * (1.0 - g_up)
        elif dependence == "independent":
            lo, up = f_lo * g_lo, f_up * g_up
        elif dependence == "any":
            lo, up = max(0.0, f_lo + g_lo - 1.0), min(f_up, g_up)
        else:
            lo, up = f_lo * g_lo, min(f_up, g_up)
        lower.append(lo)
        upper.append(up)
    return CdfBounds(pts, tuple(lower), tuple(upper))
