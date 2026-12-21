"""Probability boxes with infinite cell ends: quotients, extrema, monotone maps.

:mod:`uncertis.uq.pbox.operations` maps the cells of two p-boxes through a
monotone function, but only when every cell end is finite, and its
dependence-free bounds are tables of distribution-function values. A p-box
built from a normal, a lognormal or an exponential law has an unbounded first
or last cell, so the operations a measurement function needs most (a ratio, a
smaller of two readings, a monotone transform) were refused exactly for the
laws that arise. This module extends them to cells ``[a, b]`` whose ends may
be ``-inf`` or ``+inf``.

* **Cell-end arithmetic with infinite ends** [EQ-MEAS-GUM-080]. An infinite
  end is the limit of the function there. The function is evaluated at
  ``+-inf`` as given; a NaN (``0 * inf``, ``inf - inf``, ``inf / inf``) is
  refused with the argument that produced it, and the monotone check on the
  grid of cell ends (a test, not a proof) includes the infinite ends. A cell
  concentrated at one infinite value is not a real number and is refused.
* **Quotient** [EQ-MEAS-GUM-081]. Interval division of every pair of cells
  when the divisor stays away from zero (all ends positive or all ends
  negative); a divisor whose support contains or touches zero is refused with
  the reason, because the ratio has no finite image of a cell that reaches
  zero.
* **Minimum and maximum** [EQ-MEAS-GUM-082], independent or under any
  dependence or positive quadrant dependence, as a p-box and not only as a
  table of bounds.
* **Dependence-free combination of any monotone map**
  [EQ-MEAS-GUM-083]. The Williamson-Downs style construction (the Frechet
  inequalities applied at the pairs of cell ends of ``{X <= t, Y <= u}`` and
  ``{X >= t, Y >= u}``, classical and not read here; the derivation is in the
  record) with infinite ends, returned as distribution-function bounds or
  discretised outward into a p-box of ``n`` cells.

With every end finite the results equal those of
:mod:`uncertis.uq.pbox.operations` (to 1e-12 in the tests); the new code
shares no computation with it. Every function handed in is the caller's claim
to be monotone in each argument and, at an infinite end, to take its limit
as its value; a violation found on the grid of cell ends is rejected.

References:
    [EQ-MEAS-GUM-080], [EQ-MEAS-GUM-081], [EQ-MEAS-GUM-082],
    [EQ-MEAS-GUM-083], [EQ-MEAS-GUM-043], [EQ-MEAS-GUM-044],
    [EQ-MEAS-GUM-045], [EQ-MEAS-GUM-050], [EQ-MEAS-GUM-051].

"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.uq.pbox.intervals import CdfBounds, PBox, pbox_condense, pbox_negate

__all__ = [
    "dependency_free_cdf_bounds",
    "dependency_free_pbox",
    "pbox_extremum",
    "pbox_monotone_infinite",
    "pbox_monotone_unary",
    "pbox_quotient_infinite",
    "quotient_dependency_free_bounds",
]

_MAX_PAIRS = 250_000
_SLACK = 1e-12
_LEVEL_TOL = 1e-12

Func1 = Callable[[float], float]
Func2 = Callable[[float, float], float]


@_equation("EQ-MEAS-GUM-080")
def _direction(value: int, name: str = "direction") -> int:
    """Validate one direction of monotonicity.

    Args:
        value: ``+1`` (nondecreasing) or ``-1`` (nonincreasing).
        name: Name used in the message.

    Returns:
        The direction as an integer.

    Raises:
        ValueError: If the value is neither ``+1`` nor ``-1``.

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or value not in (1, -1):
        raise ValueError(f"{name} must be +1 or -1")
    return int(value)


@_equation("EQ-MEAS-GUM-080")
def _directions(values: Sequence[int]) -> tuple[int, int]:
    """Validate the pair of directions of a function of two arguments.

    Args:
        values: Two entries, each ``+1`` or ``-1``.

    Returns:
        The pair as a tuple.

    Raises:
        ValueError: If the pair is malformed.

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    pair = tuple(values)
    if len(pair) != 2:
        raise ValueError("directions must be two entries, each +1 or -1")
    return _direction(pair[0]), _direction(pair[1])


@_equation("EQ-MEAS-GUM-080")
def _real_cells(box: PBox, name: str) -> None:
    """Refuse a cell concentrated at an infinite value.

    Args:
        box: The p-box.
        name: Name used in the message.

    Raises:
        ValueError: If a cell is ``[+inf, +inf]`` or ``[-inf, -inf]``.

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    for a, b in zip(box.lower, box.upper, strict=True):
        if a == b and math.isinf(a):
            raise ValueError(
                f"{name} has a cell concentrated at {a}, which is not a real value"
            )


@_equation("EQ-MEAS-GUM-080")
def _pairing(x: PBox, y: PBox, cells: int | None) -> None:
    """Check the size of a pairing and the requested number of cells.

    Args:
        x: First p-box.
        y: Second p-box.
        cells: Requested number of result cells or ``None``.

    Raises:
        ValueError: If there are too many pairs or ``cells`` is invalid.

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    n = x.n * y.n
    if n > _MAX_PAIRS:
        raise ValueError(f"{n} cell pairs exceed {_MAX_PAIRS}; condense first")
    if cells is not None and (
        isinstance(cells, bool) or not isinstance(cells, int) or not 1 <= cells <= n
    ):
        raise ValueError("cells must be an integer between 1 and the number of pairs")


@_equation("EQ-MEAS-GUM-080")
def _falls(value: float, previous: float) -> bool:
    """Return whether ``value`` is below ``previous`` by more than rounding.

    Args:
        value: The later value.
        previous: The earlier value.

    Returns:
        ``True`` for a genuine decrease (any decrease when an infinity is
        involved, a relative ``1e-12`` otherwise).

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    if value >= previous:
        return False
    if math.isinf(value) or math.isinf(previous):
        return True
    return previous - value > _SLACK * max(1.0, abs(previous))


@_equation("EQ-MEAS-GUM-080")
def _eval2(func: Func2, a: float, b: float) -> float:
    """Evaluate a function of two arguments, leaving NaN to the caller.

    Args:
        func: The function.
        a: First argument, possibly infinite.
        b: Second argument, possibly infinite.

    Returns:
        ``func(a, b)`` as a float, NaN where the limit is undefined.

    Raises:
        ValueError: If the call raises an arithmetic error.

    References:
        [EQ-MEAS-GUM-080]. The function is evaluated.

    """
    try:
        return float(func(a, b))
    except (ArithmeticError, ValueError) as error:
        raise ValueError(f"the function failed at ({a}, {b}): {error}") from error


@_equation("EQ-MEAS-GUM-080")
def _used(value: float, a: float, b: float) -> float:
    """Return a table value that is needed, refusing NaN.

    Args:
        value: The tabulated value.
        a: First argument it belongs to.
        b: Second argument it belongs to.

    Returns:
        ``value``.

    Raises:
        ValueError: If the value is NaN (an undefined limit).

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    if math.isnan(value):
        raise ValueError(
            f"the function is undefined (NaN) at ({a}, {b}); "
            "an infinite end needs a limit that exists"
        )
    return value


@_equation("EQ-MEAS-GUM-080")
def _eval1(func: Func1, a: float) -> float:
    """Evaluate a function of one argument and refuse NaN.

    Args:
        func: The function.
        a: The argument, possibly infinite.

    Returns:
        ``func(a)`` as a float.

    Raises:
        ValueError: If the value is NaN or the call fails.

    References:
        [EQ-MEAS-GUM-080]. The function is evaluated.

    """
    try:
        value = float(func(a))
    except (ArithmeticError, ValueError) as error:
        raise ValueError(f"the function failed at {a}: {error}") from error
    if math.isnan(value):
        raise ValueError(f"the function is undefined (NaN) at {a}")
    return value


@_equation("EQ-MEAS-GUM-080")
def _ends(box: PBox) -> list[float]:
    """Return the sorted distinct cell ends of a p-box.

    Args:
        box: The p-box.

    Returns:
        The ends, infinite ones included.

    References:
        [EQ-MEAS-GUM-080]. No mathematical equation is evaluated.

    """
    return sorted(set(box.lower) | set(box.upper))


@_equation("EQ-MEAS-GUM-080")
def _grid(
    func: Func2, xs: Sequence[float], ys: Sequence[float], dx: int, dy: int
) -> list[list[float]]:
    """Evaluate ``func`` on the grid of ends and check the directions.

    Args:
        func: The function.
        xs: Sorted first-argument ends.
        ys: Sorted second-argument ends.
        dx: Claimed direction in the first argument.
        dy: Claimed direction in the second argument.

    Returns:
        ``table[i][j] = func(xs[i], ys[j])``.

    Raises:
        ValueError: If a value contradicts a stated direction (NaN entries
            are kept and refused only where they are used).

    References:
        [EQ-MEAS-GUM-080]. The function is evaluated.

    """
    table = [[_eval2(func, a, b) for b in ys] for a in xs]
    for i, row in enumerate(table):
        last: float | None = None
        for j, v in enumerate(row):
            if math.isnan(v):
                continue
            if last is not None and _falls(v * dy, last * dy):
                raise ValueError(
                    f"g is not monotone in its second argument at ({xs[i]}, {ys[j]})"
                )
            last = v
    for j, b in enumerate(ys):
        last = None
        for i, a in enumerate(xs):
            v = table[i][j]
            if math.isnan(v):
                continue
            if last is not None and _falls(v * dx, last * dx):
                raise ValueError(
                    f"g is not monotone in its first argument at ({a}, {b})"
                )
            last = v
    return table


# ------------------------------------------------- independent, one input


@_equation("EQ-MEAS-GUM-080")
@_scientific_method("uncertis.pbox_monotone_unary", operation="uq.pbox.monotone_image")
def pbox_monotone_unary(
    x: PBox, func: Func1, *, direction: int = 1, cells: int | None = None
) -> PBox:
    """Map a p-box through a monotone function of one argument.

    Cell ``[a, b]`` becomes ``[g(a), g(b)]`` for a nondecreasing ``g`` and
    ``[g(b), g(a)]`` for a nonincreasing one; an infinite end is mapped to
    the value of ``g`` there (its limit).

    Args:
        x: P-box of ``X``; ends may be infinite.
        func: The function ``g``, monotone over the support (the caller's
            claim, checked on the cell ends).
        direction: ``+1`` for nondecreasing, ``-1`` for nonincreasing.
        cells: Condense the result to this many cells.

    Returns:
        The p-box of ``g(X)``.

    Raises:
        ValueError: If ``direction`` is invalid, a cell is concentrated at an
            infinite value, ``g`` is NaN at an end, or ``g`` contradicts the
            direction on the grid of ends.

    Equation:
        [EQ-MEAS-GUM-080].

    References:
        [EQ-MEAS-GUM-080]; derived here (the image of a cell under a
        monotone function is the interval between the values at its ends).

    """
    d = _direction(direction)
    _real_cells(x, "x")
    if cells is not None and (
        isinstance(cells, bool) or not isinstance(cells, int) or not 1 <= cells <= x.n
    ):
        raise ValueError("cells must be an integer between 1 and the number of cells")
    ends = _ends(x)
    values = {e: _eval1(func, e) for e in ends}
    previous: float | None = None
    for e in ends:
        v = values[e] * d
        if previous is not None and _falls(v, previous):
            raise ValueError(f"g is not monotone in the stated direction at {e}")
        previous = v
    lo: list[float] = []
    hi: list[float] = []
    for a, b in zip(x.lower, x.upper, strict=True):
        ga, gb = values[a], values[b]
        lo.append(min(ga, gb))
        hi.append(max(ga, gb))
    lo.sort()
    hi.sort()
    out = PBox(tuple(lo), tuple(hi))
    return out if cells is None else pbox_condense(out, cells)


# --------------------------------------------- independent, two inputs


@_equation("EQ-MEAS-GUM-044")
@_equation("EQ-MEAS-GUM-050")
@_equation("EQ-MEAS-GUM-080")
@_scientific_method(
    "uncertis.pbox_monotone_infinite", operation="uq.pbox.independent_map_bounds"
)
def pbox_monotone_infinite(
    x: PBox,
    y: PBox,
    func: Func2,
    *,
    directions: Sequence[int] = (1, 1),
    cells: int | None = None,
) -> PBox:
    """Bound ``g(X, Y)`` for independent inputs, cell ends possibly infinite.

    Every pair of cells has probability ``1 / (n_x n_y)`` and is mapped to
    ``[g(corner_lo), g(corner_hi)]``, the corners being those of
    :func:`uncertis.uq.pbox_monotone`; at an infinite end ``g`` takes its
    limit. The left ends and the right ends of the images are sorted
    separately.

    Args:
        x: P-box of ``X``; ends may be infinite.
        y: P-box of ``Y``; ends may be infinite.
        func: The function ``g``, monotone in each argument (checked on the
            grid of ends).
        directions: ``(+1 or -1, +1 or -1)``.
        cells: Condense the result to this many cells.

    Returns:
        The p-box of ``g(X, Y)``.

    Raises:
        ValueError: If a cell is concentrated at an infinite value, the
            pairing is too large (over 250000 pairs), ``g`` is NaN at a
            corner or contradicts a direction on the grid of ends.

    Equation:
        [EQ-MEAS-GUM-080].

    References:
        [EQ-MEAS-GUM-080]; derived here (quantile coupling of
        [EQ-MEAS-GUM-044] and the corner values of a monotone function, as
        in [EQ-MEAS-GUM-050]).

    """
    dx, dy = _directions(directions)
    _real_cells(x, "x")
    _real_cells(y, "y")
    _pairing(x, y, cells)
    xs, ys = _ends(x), _ends(y)
    table = _grid(func, xs, ys, dx, dy)
    ix = {v: k for k, v in enumerate(xs)}
    iy = {v: k for k, v in enumerate(ys)}
    lo: list[float] = []
    hi: list[float] = []
    for a, b in zip(x.lower, x.upper, strict=True):
        ka, kb = (ix[a], ix[b]) if dx > 0 else (ix[b], ix[a])
        for c, d in zip(y.lower, y.upper, strict=True):
            la, lb = (iy[c], iy[d]) if dy > 0 else (iy[d], iy[c])
            low = _used(table[ka][la], xs[ka], ys[la])
            high = _used(table[kb][lb], xs[kb], ys[lb])
            if low > high:
                raise ValueError("a cell image is reversed: g is not monotone")
            lo.append(low)
            hi.append(high)
    lo.sort()
    hi.sort()
    out = PBox(tuple(lo), tuple(hi))
    return out if cells is None else pbox_condense(out, cells)


@_equation("EQ-MEAS-GUM-081")
def _divisor_sign(y: PBox) -> int:
    """Return the sign of a divisor that stays away from zero.

    Args:
        y: P-box of the divisor.

    Returns:
        ``+1`` if every end is positive, ``-1`` if every end is negative.

    Raises:
        ValueError: If the support contains or touches zero.

    References:
        [EQ-MEAS-GUM-081]. No mathematical equation is evaluated.

    """
    if y.lower[0] > 0.0:
        return 1
    if y.upper[-1] < 0.0:
        return -1
    raise ValueError(
        f"the divisor's support [{y.lower[0]}, {y.upper[-1]}] contains or "
        "touches zero, so the quotient of a cell that reaches zero is "
        "unbounded and the law of the ratio is not determined by the box"
    )


@_equation("EQ-MEAS-GUM-081")
def _positive_cell_quotient(
    a: float, b: float, c: float, d: float
) -> tuple[float, float]:
    """Return the range of ``x / y`` over ``[a, b] x [c, d]`` with ``c > 0``.

    Args:
        a: Left end of the numerator cell (finite or ``-inf``).
        b: Right end of the numerator cell (finite or ``+inf``).
        c: Left end of the divisor cell, positive and finite.
        d: Right end of the divisor cell, at least ``c``, possibly ``+inf``.

    Returns:
        ``(a / d if a >= 0 else a / c, b / c if b >= 0 else b / d)``.

    References:
        [EQ-MEAS-GUM-081]. The quotient is evaluated.

    """
    low = a / d if a >= 0.0 else a / c
    high = b / c if b >= 0.0 else b / d
    return low, high


@_equation("EQ-MEAS-GUM-044")
@_equation("EQ-MEAS-GUM-081")
@_scientific_method(
    "uncertis.pbox_quotient_infinite", operation="uq.pbox.independent_quotient_bounds"
)
def pbox_quotient_infinite(x: PBox, y: PBox, *, cells: int | None = None) -> PBox:
    """Bound ``X / Y`` for independent inputs with a divisor away from zero.

    The numerator may have any sign and unbounded cells; the divisor must be
    positive (every cell end greater than zero) or negative (every end below
    zero). Every pair of cells is divided as intervals: for a positive
    divisor cell ``[c, d]`` the image of ``[a, b]`` is
    ``[a / d, b / c]`` when ``a, b >= 0`` and in general
    ``[a / d if a >= 0 else a / c, b / c if b >= 0 else b / d]``; a negative
    divisor is handled through ``x / y = (-x) / (-y)``. A divisor cell
    extending to ``+inf`` gives ``a / inf = 0``.

    Args:
        x: P-box of ``X``; ends may be infinite.
        y: P-box of ``Y``, bounded away from zero.
        cells: Condense the result to this many cells.

    Returns:
        The p-box of the quotient.

    Raises:
        ValueError: If the divisor's support contains or touches zero (the
            message says so), a cell is concentrated at an infinite value or
            the pairing is too large.

    Equation:
        [EQ-MEAS-GUM-081].

    References:
        [EQ-MEAS-GUM-081]; derived here (interval division of each pair of
        cells in the random-set independence of [EQ-MEAS-GUM-044]).

    """
    _real_cells(x, "x")
    _real_cells(y, "y")
    sign = _divisor_sign(y)
    _pairing(x, y, cells)
    lo: list[float] = []
    hi: list[float] = []
    for a, b in zip(x.lower, x.upper, strict=True):
        for c, d in zip(y.lower, y.upper, strict=True):
            if sign > 0:
                low, high = _positive_cell_quotient(a, b, c, d)
            else:
                low, high = _positive_cell_quotient(-b, -a, -d, -c)
            lo.append(low)
            hi.append(high)
    lo.sort()
    hi.sort()
    out = PBox(tuple(lo), tuple(hi))
    return out if cells is None else pbox_condense(out, cells)


# -------------------------------------------------- distribution-function steps


@_equation("EQ-MEAS-GUM-043")
@_equation("EQ-MEAS-GUM-082")
@_equation("EQ-MEAS-GUM-083")
def _pbox_from_steps(
    points: Sequence[float],
    f_lower: Sequence[float],
    f_upper: Sequence[float],
    cells: int,
) -> PBox:
    """Discretise right-continuous step bounds into a p-box of ``cells`` cells.

    With ``F_lo <= F <= F_up`` step functions that jump only at the sorted
    ``points`` (values given at the points), the right end of cell ``i`` is
    ``inf {s : F_lo(s) >= (i + 1) / n}`` and its left end is
    ``inf {s : F_up(s) > i / n}``, which give the counts
    ``floor(n F_lo(s))`` and ``ceil(n F_up(s))`` of the p-box. A comparison
    uses a tolerance of ``1e-12`` and a level that is never reached gives
    ``+inf``.

    Args:
        points: Sorted breakpoints, infinite ones included.
        f_lower: ``F_lo`` at the breakpoints, nondecreasing.
        f_upper: ``F_up`` at the breakpoints, nondecreasing.
        cells: Number of cells ``n``.

    Returns:
        The :class:`PBox`.

    Equation:
        [EQ-MEAS-GUM-082], [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-082], [EQ-MEAS-GUM-043]; derived here.

    """
    n = cells
    lower: list[float] = []
    upper: list[float] = []
    for i in range(n):
        k = bisect_right(f_upper, i / n + _LEVEL_TOL)
        lower.append(points[k] if k < len(points) else math.inf)
        m = bisect_left(f_lower, (i + 1) / n - _LEVEL_TOL)
        upper.append(points[m] if m < len(points) else math.inf)
    return PBox(tuple(lower), tuple(upper))


@_equation("EQ-MEAS-GUM-082")
def _breakpoints(*groups: Sequence[float]) -> list[float]:
    """Return the sorted distinct values of several sequences.

    Args:
        *groups: Sequences of floats.

    Returns:
        The sorted union.

    References:
        [EQ-MEAS-GUM-082]. No mathematical equation is evaluated.

    """
    merged: set[float] = set()
    for g in groups:
        merged.update(g)
    return sorted(merged)


# ---------------------------------------------------------- minimum, maximum


@_equation("EQ-MEAS-GUM-082")
def _extremum_bounds(
    x: PBox, y: PBox, s: float, operation: str, dependence: str
) -> tuple[float, float]:
    """Return the distribution-function bounds of ``min`` or ``max`` at ``s``.

    Args:
        x: P-box of ``X``.
        y: P-box of ``Y``.
        s: Threshold.
        operation: ``"min"`` or ``"max"``.
        dependence: ``"any"`` or ``"pqd"`` (the independent case is a cell
            pairing and does not use this function).

    Returns:
        ``(lower, upper)`` of ``P(op(X, Y) <= s)``.

    Equation:
        [EQ-MEAS-GUM-082].

    References:
        [EQ-MEAS-GUM-082]; derived here from ``{min > s} = {X > s, Y > s}``
        and ``{max <= s} = {X <= s, Y <= s}`` and the Frechet inequalities.

    """
    f_lo, f_up = x.cdf_bounds(s)
    g_lo, g_up = y.cdf_bounds(s)
    if operation == "min":
        if dependence == "any":
            return max(f_lo, g_lo), min(1.0, f_up + g_up)
        return max(f_lo, g_lo), 1.0 - (1.0 - f_up) * (1.0 - g_up)
    if dependence == "any":
        return max(0.0, f_lo + g_lo - 1.0), min(f_up, g_up)
    return f_lo * g_lo, min(f_up, g_up)


@_equation("EQ-MEAS-GUM-052")
@_equation("EQ-MEAS-GUM-082")
@_scientific_method(
    "uncertis.pbox_extremum", operation="uq.pbox.extremum_of_independent_pair"
)
def pbox_extremum(
    x: PBox,
    y: PBox,
    *,
    operation: str,
    dependence: str = "independent",
    cells: int | None = None,
) -> PBox:
    """Return the p-box of ``min(X, Y)`` or ``max(X, Y)``, ends possibly infinite.

    * ``"independent"``: the cell pairs ``[min(a, c), min(b, d)]`` (or the
      maximum); the result has ``n_x n_y`` cells before condensing.
    * ``"any"`` (no dependence information) and ``"pqd"`` (positive quadrant
      dependence): the distribution-function bounds
      ``min``: ``max(F, G) <= . <= min(1, F + G)`` (any),
      ``max(F, G) <= . <= 1 - (1 - F)(1 - G)`` (pqd); ``max``:
      ``max(0, F + G - 1) <= . <= min(F, G)`` (any), ``F G <= . <= min(F, G)``
      (pqd), taken at the p-box bounds and discretised outward into
      ``cells`` cells (default ``max(n_x, n_y)``).

    Args:
        x: P-box of ``X``; ends may be infinite.
        y: P-box of ``Y``; ends may be infinite.
        operation: ``"min"`` or ``"max"``.
        dependence: ``"independent"``, ``"any"`` or ``"pqd"``.
        cells: Number of result cells (or the condensed size for the
            independent case).

    Returns:
        The p-box of the minimum or maximum.

    Raises:
        ValueError: If ``operation`` or ``dependence`` is unknown, ``cells``
            is invalid or the pairing is too large.

    Equation:
        [EQ-MEAS-GUM-082].

    References:
        [EQ-MEAS-GUM-082]; [EQ-MEAS-GUM-052]; derived here.

    """
    if operation not in ("min", "max"):
        raise ValueError("operation must be 'min' or 'max'")
    if dependence not in ("independent", "any", "pqd"):
        raise ValueError("dependence must be 'independent', 'any' or 'pqd'")
    pick = min if operation == "min" else max
    if dependence == "independent":
        _pairing(x, y, cells)
        lo = sorted(pick(a, c) for a in x.lower for c in y.lower)
        hi = sorted(pick(b, d) for b in x.upper for d in y.upper)
        out = PBox(tuple(lo), tuple(hi))
        return out if cells is None else pbox_condense(out, cells)
    n = max(x.n, y.n) if cells is None else cells
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("cells must be a positive integer")
    pts = _breakpoints(x.lower, x.upper, y.lower, y.upper)
    pairs = [_extremum_bounds(x, y, s, operation, dependence) for s in pts]
    return _pbox_from_steps(pts, [p[0] for p in pairs], [p[1] for p in pairs], n)


# ------------------------------------------------------- dependence-free


@_equation("EQ-MEAS-GUM-053")
@_equation("EQ-MEAS-GUM-083")
def _weights_lower(cx: float, cy: float, aligned: bool) -> float:
    """Return the lower bound of a joint probability from two marginals.

    Args:
        cx: Lower bound of ``P(X <= t)``.
        cy: Lower bound of ``P(Y <= u)``.
        aligned: Whether the pair is positively quadrant dependent.

    Returns:
        ``cx cy`` if aligned, the Frechet bound ``max(0, cx + cy - 1)``
        otherwise.

    Equation:
        [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-083], [EQ-MEAS-GUM-053].

    """
    return cx * cy if aligned else max(0.0, cx + cy - 1.0)


@_equation("EQ-MEAS-GUM-053")
@_equation("EQ-MEAS-GUM-083")
def _weights_upper(ax: float, ay: float, aligned: bool) -> float:
    """Return the upper bound of ``P(Z <= s)`` contributed by one pair.

    Args:
        ax: Upper bound of ``P(X < t)``.
        ay: Upper bound of ``P(Y < u)``.
        aligned: Whether the pair is positively quadrant dependent.

    Returns:
        ``1 - (1 - ax)(1 - ay)`` if aligned, ``min(1, ax + ay)`` otherwise.

    Equation:
        [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-083], [EQ-MEAS-GUM-053].

    """
    return 1.0 - (1.0 - ax) * (1.0 - ay) if aligned else min(1.0, ax + ay)


@_equation("EQ-MEAS-GUM-045")
@_equation("EQ-MEAS-GUM-053")
@_equation("EQ-MEAS-GUM-083")
def _step_tables(
    x: PBox, y: PBox, func: Func2, dx: int, dy: int, dependence: str
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Build the sorted tables behind the dependence-free bounds.

    Args:
        x: P-box of ``X``.
        y: P-box of ``Y``.
        func: The function.
        dx: Direction in the first argument.
        dy: Direction in the second argument.
        dependence: ``"any"``, ``"pqd"`` or ``"nqd"``.

    Returns:
        ``(v_lo, best_lo, v_up, best_up)``: the sorted values of ``g`` at the
        pairs of right ends with the running maximum of the lower-bound
        weights, and the sorted values at the pairs of left ends with the
        running minimum from the right of the upper-bound weights.

    Raises:
        ValueError: If a value is NaN or ``g`` contradicts a direction.

    Equation:
        [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-083], [EQ-MEAS-GUM-053]; the Frechet inequalities of
        [EQ-MEAS-GUM-045].

    """
    xt = x if dx > 0 else pbox_negate(x)
    yt = y if dy > 0 else pbox_negate(y)

    def h(a: float, b: float) -> float:
        """Evaluate ``g`` in the transformed (nondecreasing) arguments.

        Args:
            a: First transformed argument.
            b: Second transformed argument.

        Returns:
            ``g(dx a, dy b)``.

        References:
            [EQ-MEAS-GUM-083]. The function is evaluated.

        """
        return func(a if dx > 0 else -a, b if dy > 0 else -b)

    aligned = (dependence == "pqd" and dx * dy > 0) or (
        dependence == "nqd" and dx * dy < 0
    )
    xs, ys = _ends(xt), _ends(yt)
    table = _grid(h, xs, ys, 1, 1)
    ix = {v: k for k, v in enumerate(xs)}
    iy = {v: k for k, v in enumerate(ys)}
    nx, ny = xt.n, yt.n
    cx = [bisect_right(xt.upper, t) / nx for t in xt.upper]
    cy = [bisect_right(yt.upper, u) / ny for u in yt.upper]
    lows = sorted(
        (
            _used(table[ix[t]][iy[u]], t, u),
            _weights_lower(cx[i], cy[j], aligned),
        )
        for i, t in enumerate(xt.upper)
        for j, u in enumerate(yt.upper)
    )
    best_lo: list[float] = []
    run = 0.0
    for _, w in lows:
        run = max(run, w)
        best_lo.append(run)
    ax = [bisect_left(xt.lower, t) / nx for t in xt.lower]
    ay = [bisect_left(yt.lower, u) / ny for u in yt.lower]
    ups = sorted(
        (
            _used(table[ix[t]][iy[u]], t, u),
            _weights_upper(ax[i], ay[j], aligned),
        )
        for i, t in enumerate(xt.lower)
        for j, u in enumerate(yt.lower)
    )
    best_up = [1.0] * len(ups)
    run = 1.0
    for k in range(len(ups) - 1, -1, -1):
        run = min(run, ups[k][1])
        best_up[k] = run
    return [p[0] for p in lows], best_lo, [p[0] for p in ups], best_up


@_equation("EQ-MEAS-GUM-083")
def _evaluate_steps(
    tables: tuple[list[float], list[float], list[float], list[float]],
    points: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Evaluate the dependence-free step bounds at points.

    Args:
        tables: The output of :func:`_step_tables`.
        points: Thresholds.

    Returns:
        The lower and the upper bounds at the points.

    Equation:
        [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-083].

    """
    v_lo, best_lo, v_up, best_up = tables
    lower: list[float] = []
    upper: list[float] = []
    for s in points:
        k = bisect_right(v_lo, s)
        lower.append(best_lo[k - 1] if k else 0.0)
        m = bisect_right(v_up, s)
        upper.append(best_up[m] if m < len(v_up) else 1.0)
    return lower, upper


@_equation("EQ-MEAS-GUM-083")
def _check_dependence(dependence: str) -> None:
    """Validate the dependence label.

    Args:
        dependence: ``"any"``, ``"pqd"`` or ``"nqd"``.

    Raises:
        ValueError: If the label is unknown.

    References:
        [EQ-MEAS-GUM-083]. No mathematical equation is evaluated.

    """
    if dependence not in ("any", "pqd", "nqd"):
        raise ValueError("dependence must be 'any', 'pqd' or 'nqd'")


@_equation("EQ-MEAS-GUM-045")
@_equation("EQ-MEAS-GUM-083")
@_scientific_method(
    "uncertis.dependency_free_cdf_bounds",
    operation="uq.pbox.cdf_bounds_under_dependence",
)
def dependency_free_cdf_bounds(
    x: PBox,
    y: PBox,
    points: Sequence[float],
    func: Func2,
    *,
    directions: Sequence[int] = (1, 1),
    dependence: str = "any",
) -> CdfBounds:
    """Bound the distribution function of ``g(X, Y)``, ends possibly infinite.

    For ``g`` nondecreasing in both arguments (after the sign change of an
    argument for which it is nonincreasing),
    ``P(g <= s) >= max P(X <= t, Y <= u)`` over the pairs of right ends with
    ``g(t, u) <= s`` and ``P(g <= s) <= 1 - max P(X >= t, Y >= u)`` over the
    pairs of left ends with ``g(t, u) > s``; the joint probabilities are
    bounded below by the Frechet inequalities (``"any"``) or by the product
    of the marginals when the transformed pair is positively quadrant
    dependent. Infinite ends are pairs like any other, ``g`` taking its
    limit there.

    Args:
        x: P-box of ``X``; ends may be infinite.
        y: P-box of ``Y``; ends may be infinite.
        points: Thresholds.
        func: The function ``g`` (the caller's claim of monotonicity, checked
            on the grid of ends).
        directions: Direction of ``g`` in each argument.
        dependence: ``"any"``, ``"pqd"`` or ``"nqd"`` as in
            :func:`uncertis.uq.dependency_bounds`.

    Returns:
        The bounds at the thresholds.

    Raises:
        ValueError: If an argument is invalid, a cell is concentrated at an
            infinite value, ``g`` is NaN at a pair of ends or contradicts a
            direction, or the pairing is too large.

    Equation:
        [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-083]; the Williamson-Downs style combination is
        classical and was not read; the derivation here uses the Frechet
        inequalities of [EQ-MEAS-GUM-045].

    """
    _check_dependence(dependence)
    dx, dy = _directions(directions)
    _real_cells(x, "x")
    _real_cells(y, "y")
    _pairing(x, y, None)
    pts = tuple(float(s) for s in points)
    lower, upper = _evaluate_steps(_step_tables(x, y, func, dx, dy, dependence), pts)
    return CdfBounds(pts, tuple(lower), tuple(upper))


@_equation("EQ-MEAS-GUM-043")
@_equation("EQ-MEAS-GUM-083")
@_scientific_method(
    "uncertis.dependency_free_pbox", operation="uq.pbox.cdf_bounds_under_dependence"
)
def dependency_free_pbox(
    x: PBox,
    y: PBox,
    func: Func2,
    *,
    directions: Sequence[int] = (1, 1),
    dependence: str = "any",
    cells: int | None = None,
) -> PBox:
    """Return the dependence-free bounds of ``g(X, Y)`` as a p-box.

    The step bounds of :func:`dependency_free_cdf_bounds` jump only at the
    values of ``g`` at the pairs of ends, so they are discretised outward
    into ``cells`` cells without loss beyond the discretisation: the p-box
    bounds differ from them by less than ``1 / cells``.

    Args:
        x: P-box of ``X``; ends may be infinite.
        y: P-box of ``Y``; ends may be infinite.
        func: The function ``g``.
        directions: Direction of ``g`` in each argument.
        dependence: ``"any"``, ``"pqd"`` or ``"nqd"``.
        cells: Number of cells (default ``max(n_x, n_y)``).

    Returns:
        The :class:`PBox`.

    Raises:
        ValueError: As for :func:`dependency_free_cdf_bounds`, or if
            ``cells`` is not a positive integer.

    Equation:
        [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-083]; [EQ-MEAS-GUM-043]; derived here.

    """
    _check_dependence(dependence)
    dx, dy = _directions(directions)
    _real_cells(x, "x")
    _real_cells(y, "y")
    _pairing(x, y, None)
    n = max(x.n, y.n) if cells is None else cells
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("cells must be a positive integer")
    tables = _step_tables(x, y, func, dx, dy, dependence)
    pts = _breakpoints(tables[0], tables[2])
    lower, upper = _evaluate_steps(tables, pts)
    return _pbox_from_steps(pts, lower, upper, n)


@_equation("EQ-MEAS-GUM-083")
def _quotient_directions(x: PBox, y: PBox) -> tuple[int, int]:
    """Return the directions of ``x / y`` for operands of fixed sign.

    Args:
        x: Numerator p-box, entirely nonnegative or entirely nonpositive.
        y: Divisor p-box, entirely positive or entirely negative.

    Returns:
        ``(sign of y, -1 if x >= 0 else +1)``: ``x / y`` is nondecreasing in
        ``x`` when ``y > 0`` and nonincreasing in ``y`` when ``x >= 0``.

    Raises:
        ValueError: If the numerator changes sign or the divisor's support
            contains or touches zero.

    Equation:
        [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-083]; derived here from the signs of the partial
        derivatives ``1 / y`` and ``-x / y^2``.

    """
    sy = _divisor_sign(y)
    if x.lower[0] >= 0.0:
        return sy, -1
    if x.upper[-1] <= 0.0:
        return sy, 1
    raise ValueError(
        "a dependence-free quotient needs a numerator of one sign (the ratio "
        "is not monotone in the divisor when the numerator changes sign); "
        "signed_quotient_cdf_bounds bounds such a quotient"
    )


@_equation("EQ-MEAS-GUM-083")
@_scientific_method(
    "uncertis.quotient_dependency_free_bounds",
    operation="uq.pbox.dependence_free_bounds",
)
def quotient_dependency_free_bounds(
    x: PBox,
    y: PBox,
    points: Sequence[float],
    *,
    dependence: str = "any",
) -> CdfBounds:
    """Bound the distribution function of ``X / Y`` without independence.

    The numerator has one sign and the divisor stays away from zero (the ends
    of either may be infinite); the directions follow from the signs and the
    bounds are those of :func:`dependency_free_cdf_bounds`. A numerator that
    changes sign is handled by
    :func:`uncertis.uq.pbox.signed_quotient.signed_quotient_cdf_bounds`.

    Args:
        x: P-box of ``X``, all ends nonnegative or all nonpositive.
        y: P-box of ``Y``, all ends positive or all negative.
        points: Thresholds.
        dependence: ``"any"``, ``"pqd"`` or ``"nqd"`` (the sign of quadrant
            dependence of ``(X, Y)``; the one that does not tighten the
            ratio falls back to ``"any"``).

    Returns:
        The bounds at the thresholds.

    Raises:
        ValueError: If the numerator changes sign, the divisor reaches zero,
            or for the reasons of :func:`dependency_free_cdf_bounds`.

    Equation:
        [EQ-MEAS-GUM-083].

    References:
        [EQ-MEAS-GUM-083]; derived here.

    """
    directions = _quotient_directions(x, y)
    return dependency_free_cdf_bounds(
        x,
        y,
        points,
        lambda a, b: a / b,
        directions=directions,
        dependence=dependence,
    )
