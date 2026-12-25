"""Functions of many variables as trains with a proved error.

A Taylor model encloses a function by a polynomial and a bound of the rest. With ten
variables the polynomial has far too many coefficients. Here the coefficients form a
train. A :class:`TrainModel` stands for a function ``f`` on a box and states

``|f(x) - sum_a C[a] T_a1(s_1) ... T_ad(s_d)| <= error``  for every ``x`` of the box,

with Chebyshev polynomials ``T_j`` in the scaled variables ``s_k`` from -1 to 1. Sums,
products and functions of models are models again. What a truncation drops, what a
series leaves out and every rounding error is added to the error
([EQ-TEN-ENC-001], [EQ-TEN-ENC-002], [EQ-TEN-ENC-003]).

The step that makes this possible is a bound of the largest value of a function from a
Euclidean norm of its coefficients, with weights for the degrees. Without weights its
constant grows exponentially with the number of variables. With the best weights the
bound of a product of functions of one variable is the sum of the absolute values of all
coefficients, and that of a sum at most 1.65 times this number ([EQ-TEN-ENC-001]).

Main entry points:
    ``train_model``: the model of a function on a box.
    ``TrainModel``: arithmetic, ``bound``, ``enclosure``, mean values with ``integral``,
        ``product_integral`` and ``value_moments``.
    ``train_model_variables``: the variables of a box as models.
    ``train_model_from_coefficients``: a train that is known already.

Assumptions:
    A function that is written with operators and :class:`~uncertis.numerics.admath`
    and that is smooth on the box. Floating-point numbers are rounded to the nearest,
    and matrix products are sums of products in any order. Factorizations need not be
    correct: they are checked.

Common pitfalls:
    - A product of two trains multiplies their ranks before it is compressed. With
      ranks above twenty a product takes seconds. Select the NumPy backend for more
      than three or four variables.
    - The error is a bound for the worst point. The typical error is much smaller.
    - A number that Python computes before it meets a model has a rounding error that
      the model cannot see: ``(0.1 * 0.7) * x`` is the model of the rounded product.
      Write ``Interval(0.1) * 0.7 * x``, or ``x * 0.1 * 0.7``, if this matters.
    - The order of the variables changes the ranks. Put variables that interact next
      to each other.

References:
    [EQ-TEN-ENC-001], [EQ-TEN-ENC-002], [EQ-TEN-ENC-003], [EQ-TEN-ENC-004],
    [EQ-TEN-ENC-005], [EQ-TEN-ENC-006], [EQ-TEN-ENC-007],
    [REF-RAJYAGURU-ETAL-2017], [REF-HIGHAM-2002].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from itertools import product
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError, _TapeOperand
from uncertis.numerics.autodiff.graph import UNARY_FUNCTIONS
from uncertis.numerics.tensor._bounded import (
    LARGEST,
    LARGEST_TRAIN,
    SAFE,
    UNIT,
    Checked,
    Form,
    Frame,
    ModelError,
    Outline,
    Plan,
    Raw,
    as_raw,
    averaged,
    compressed,
    constant_train,
    gamma,
    joined,
    known_frame,
    leading,
    limit_of,
    multiplied,
    one_form,
    outline,
    paired,
)
from uncertis.numerics.tensor._kernels import active_kernels
from uncertis.numerics.tensor._shares import better_shares, by_degree, face
from uncertis.numerics.tensor.cross import interpolate_tensor
from uncertis.numerics.tensor.train import TensorTrain
from uncertis.numerics.verified.affine import scalar_program
from uncertis.numerics.verified.chebyshev import (
    VerifiedSeries,
    interpolated,
    series_of,
)
from uncertis.numerics.verified.interval import (
    Interval,
    _coerce,
    _make,
    enclose_constant,
)

__all__ = [
    "ModelError",
    "TrainModel",
    "ValueMoments",
    "train_model",
    "train_model_from_coefficients",
    "train_model_variables",
]

Pair = tuple[float, float]
Vector = list[float]

# Longer series are avoided when a function can be checked by its inverse.
_SHORT: Final = 24
# A function that hardly varies is scaled as if its values had at least this half range,
# relative to their size. Otherwise the rounding errors would grow with the scale.
_FLAT: Final = 2.0**-22
# Error in the mean square at which a polynomial of the values is of no use any more.
_TOO_ROUGH: Final = 0.01
# The same as LARGEST_TRAIN for the recurrence of these polynomials with its many steps.
_LARGEST_STEP: Final = {"python": 2_000_000, "numpy": LARGEST_TRAIN["numpy"]}
_INVERTED: Final[dict[str, Callable[[float], float]]] = {
    "reciprocal": lambda value: 1.0 / value,
    "sqrt": lambda value: 1.0 / math.sqrt(value),
    "log": math.log,
}


@dataclass(frozen=True, slots=True)
class ValueMoments:
    """Mean values of Chebyshev polynomials of the values of a function.

    The function is ``centre + radius y`` with ``y`` from -1 to 1, up to a difference
    with two parts: one is ``distance`` at most everywhere, the other one is ``scatter``
    at most in the mean square.

    Attributes:
        centre: The middle of the values.
        radius: Half of the length of an interval that contains them.
        distance: Bound of the largest value of the first part of the difference.
        means: Enclosures of the mean values of ``T_0(y), T_1(y), ...``.
        scatter: Bound of the second part in the mean square.

    References:
        [EQ-TEN-ENC-007].

    """

    centre: float
    radius: float
    distance: float
    means: tuple[Interval, ...]
    scatter: float = 0.0


@_equation("EQ-TEN-ENC-007")
def _polynomials(
    plan: Plan,
    own: Form,
    frames: Sequence[Frame],
    count: int,
    tolerance: float,
    max_rank: int,
) -> tuple[list[Form], list[float]]:
    """Return Chebyshev polynomials of a train.

    Args:
        plan: The settings.
        own: The train, with values between -1 and 1.
        frames: Orthogonal polynomials for every variable.
        count: The largest degree.
        tolerance: What every step may drop in the mean square.
        max_rank: Largest rank of a polynomial.

    Returns:
        The polynomials with the degrees 0, 1, ... in the coordinates of the frames, and
        bounds of their errors in the mean square. There are fewer than ``count + 1`` if
        the next one would be too large or too rough.

    References:
        [EQ-TEN-ENC-007].

    """
    forms = [one_form(plan), own]
    # The same functions in the other coordinates, and what the change of them costs.
    turned = [averaged(plan, as_raw(plan, form), frames, 0.0) for form in forms]
    framed = [form for *_, form, _ in turned]
    apart = [drop + gap for _, drop, _, gap in turned]
    errors, drops = [0.0, 0.0], [0.0, 0.0]
    twice, wider = as_raw(plan, own, 2.0), replace(plan, max_rank=max_rank)
    for k in range(2, count + 1):
        first, second = forms[-2], forms[-1]
        joints = [
            a * b + c
            for a, b, c in zip(own.ranks, second.ranks, first.ranks, strict=True)
        ]
        sizes = [
            a * (n + m - 1) * b
            for a, n, m, b in zip(
                joints, own.shape, second.shape, joints[1:], strict=False
            )
        ]
        if max(sizes) > LARGEST or sum(sizes) > _LARGEST_STEP[plan.kernels.name]:
            break
        parts = [multiplied(plan, twice, as_raw(plan, second))]
        parts.append(as_raw(plan, first, -1.0))
        form, drop, other, gap = averaged(wider, joined(plan, parts), frames, tolerance)
        drops.append(drop)
        # The polynomial U_j multiplies a drop j steps later; it is j + 1 at most.
        error = math.fsum((k - i + 1.0) * v for i, v in enumerate(drops)) * SAFE
        if drop > tolerance and error > _TOO_ROUGH:
            # The limit of the ranks, not the tolerance, decides about the error.
            break
        errors.append(error)
        forms.append(form)
        framed.append(other)
        apart.append(gap)
    return framed, [(a + b) * SAFE for a, b in zip(errors, apart, strict=True)]


@_equation("EQ-TEN-ENC-006")
@_equation("EQ-TEN-ENC-007")
def _averages(
    plan: Plan,
    framed: Sequence[Form],
    errors: Sequence[float],
    frames: Sequence[Frame],
    whole: Interval,
) -> tuple[Interval, ...]:
    """Return mean values of Chebyshev polynomials up to twice the largest degree.

    Args:
        plan: The settings.
        framed: The polynomials ``T_0, ..., T_n`` in the coordinates of the frames.
        errors: Bounds of their errors in the mean square.
        frames: Orthogonal polynomials for every variable.
        whole: The mean value of one.

    References:
        [EQ-TEN-ENC-006], [EQ-TEN-ENC-007]. ``2 T_i T_j = T_(i+j) + T_|i-j|``, and the
        inequality of Cauchy and Schwarz for the errors.

    """
    kernels = plan.kernels

    def product(i: int, j: int) -> Interval:
        """Return the mean value of a product of two of the trains.

        References:
            [EQ-TEN-ENC-006].

        """
        a, b = framed[i], framed[j]
        grams = [
            (
                leading(kernels, kernels.first_rows(frame.gram, n), m),
                frame.doubt,
                frame.loss**2,
            )
            for frame, n, m in zip(frames, a.shape, b.shape, strict=True)
        ]
        value, slip = paired(plan, a, b, grams)
        return _make(value, value) + _make(-slip, slip)

    lengths = [math.sqrt(max(0.0, product(k, k).hi)) * SAFE for k in range(len(framed))]

    def exact(i: int, j: int) -> Interval:
        """Return the mean value of a product of two of the exact polynomials.

        References:
            [EQ-TEN-ENC-007].

        """
        slack = errors[i] * (lengths[j] + errors[j]) + errors[j] * lengths[i]
        return product(i, j) + _make(-slack * SAFE, slack * SAFE)

    first = exact(1, 0)
    means = [whole, first]
    for k in range(1, len(framed)):
        if k > 1:
            means.append(2.0 * exact(k - 1, k) - first)
        means.append(2.0 * exact(k, k) - whole)
    return tuple(means)


@_equation("EQ-TEN-ENC-007")
def _framed(
    plan: Plan,
    moments: Sequence[Sequence[Interval]],
    shape: Sequence[int],
    count: int,
) -> tuple[list[Sequence[Interval]], list[Frame]]:
    """Return the mean values and the frames for the products of a recurrence.

    Args:
        plan: The settings.
        moments: Mean values of Chebyshev polynomials for every variable.
        shape: Number of degrees of the first train.
        count: Number of steps.

    References:
        [EQ-TEN-ENC-007]. A product with the first train has at most
        ``max_degree + n`` degrees before it is compressed.

    """
    sizes = [min(count * (n - 1) + 1, max(plan.max_degree, n - 1) + n) for n in shape]
    rows: list[Sequence[Interval]] = [*_fitting(moments, [2 * n - 1 for n in sizes])]
    frames = [
        known_frame(plan.kernels, row, size)
        for row, size in zip(rows, sizes, strict=True)
    ]
    return rows, frames


@lru_cache(maxsize=512)
@_equation("EQ-VER-CHEB-001")
def _known_series(
    name: str,
    exponent: float | None,
    centre: float,
    radius: float,
    tolerance: float,
    limit: int,
) -> VerifiedSeries:
    """Return the series of a function by its name.

    References:
        [EQ-VER-CHEB-001].

    """
    program = scalar_program(name, exponent)
    return series_of(program, centre, radius, tolerance, limit)


@_equation("EQ-TEN-ENC-005")
@_equation("EQ-TEN-CROSS-001")
def _guessed(
    plan: Plan,
    form: Form,
    function: Callable[[float], float],
    accuracy: float,
    refinement: int,
) -> Form | None:
    """Return a train near a function of a polynomial, without any bound.

    References:
        [EQ-TEN-ENC-005], [EQ-TEN-CROSS-001]. Cross interpolation on a grid of Chebyshev
        points.

    """
    kernels = plan.kernels
    sizes = [
        min(refinement * (n + 5), plan.max_degree + 1) if n > 1 else 1
        for n in form.shape
    ]
    tables = []
    for k, core in enumerate(form.cores):
        n, size = form.shape[k], sizes[k]
        waves = [
            math.cos(math.pi * j * (2 * i + 1) / (2 * size))
            for i in range(size)
            for j in range(n)
        ]
        faces = by_degree(kernels, core, form.ranks[k], n, form.ranks[k + 1])
        tables.append(kernels.product(kernels.matrix(waves, size), faces))

    @_equation("EQ-TEN-ENC-005")
    def batch(indices: Sequence[tuple[int, ...]]) -> list[float]:
        """Return the function at grid points.

        References:
            [EQ-TEN-ENC-005]. No equation is evaluated.

        """
        state = kernels.matrix([1.0] * len(indices), len(indices))
        for k, table in enumerate(tables):
            faces = kernels.taken(table, [index[k] for index in indices])
            state = kernels.rowwise(faces, state)
        return [function(v) for v in kernels.numbers(state)]

    try:
        found = interpolate_tensor(
            lambda index: batch([index])[0],
            sizes,
            tolerance=accuracy,
            max_rank=plan.max_rank,
            batch=batch,
        )
    except (ArithmeticError, ValueError):
        return None
    cores, shares = [], []
    ranks = [1, *found.train.ranks, 1]
    for k, core in enumerate(found.train.cores):
        size = sizes[k]
        back = [
            (2.0 if j else 1.0)
            / size
            * math.cos(math.pi * j * (2 * i + 1) / (2 * size))
            for j in range(size)
            for i in range(size)
        ]
        values = kernels.matrix([v for a in core for row in a for v in row], size)
        faces = kernels.product(kernels.matrix(back, size), values)
        rows = (kernels.taken(faces, [j]) for j in range(size))
        lengths = [float(kernels.norm(row)) for row in rows]
        top = max(lengths) or 1.0
        shares.append([max(v / top, 2.0**-90) for v in lengths])
        turned = kernels.exchanged(faces, 1, size, ranks[k], ranks[k + 1])
        cores.append(kernels.folded(turned, ranks[k]))
    slips = [[0.0] * size for size in sizes]
    sharp = replace(plan, tolerance=0.1 * accuracy)
    return compressed(sharp, Raw(cores, sizes, ranks, shares, slips))[0]


class TrainModel(_TapeOperand):
    """A function on a box as a train of Chebyshev coefficients and a proved error.

    Models come from ``train_model_variables`` or ``train_model`` and from calculations
    with them.

    Attributes:
        error: The parts of the bound of the largest difference to the function.

    References:
        [EQ-TEN-ENC-001], [EQ-TEN-ENC-002], [EQ-TEN-ENC-003].

    """

    __slots__ = ("_form", "_known", "_outline", "_plan", "_results", "error")

    @_equation("EQ-TEN-ENC-001")
    def __init__(
        self, plan: Plan, form: Form, error: ModelError, known: Interval
    ) -> None:
        """Store the parts.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        self._plan, self._form, self.error = plan, form, error
        # Values that the function can take, from the operation that made it.
        self._known = known
        self._outline: Outline | None = None
        # Functions of this model, which formulas often use more than once.
        self._results: dict[tuple[str, float | None], TrainModel] = {}

    # What is known of the function.

    @property
    @_equation("EQ-TEN-ENC-001")
    def box(self) -> tuple[Pair, ...]:
        """Return the box.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        return self._plan.box

    @property
    @_equation("EQ-TEN-ENC-001")
    def ranks(self) -> tuple[int, ...]:
        """Return the ranks of the train.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        return tuple(self._form.ranks[1:-1])

    @property
    @_equation("EQ-TEN-ENC-001")
    def degrees(self) -> tuple[int, ...]:
        """Return the degree in every variable.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        return tuple(n - 1 for n in self._form.shape)

    @property
    @_equation("EQ-TEN-ENC-001")
    def coefficients(self) -> TensorTrain:
        """Return the Chebyshev coefficients as a train.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        kernels, form = self._plan.kernels, self._form
        cores = []
        for k, core in enumerate(form.cores):
            before, after = form.ranks[k], form.ranks[k + 1]
            faces = (
                face(kernels, core, before, after, j) for j in range(form.shape[k])
            )
            cores.append([_rows(kernels.numbers(face), after) for face in faces])
        return TensorTrain(cores)

    @_equation("EQ-TEN-ENC-001")
    def polynomial_part(self) -> TrainModel:
        """Return the polynomial of this model as a function with no error.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        slack = self.error.total
        known = self._known + _make(-slack, slack)
        return TrainModel(self._plan, self._form, ModelError(), known)

    @property
    @_equation("EQ-TEN-ENC-001")
    def value(self) -> float:  # type: ignore[override]
        """Raise, because a model is not a number.

        Raises:
            AutodiffUnsupportedError: Always.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        raise AutodiffUnsupportedError("a model of a function has no single value")

    @_equation("EQ-TEN-ENC-004")
    def bound(self) -> Interval:
        """Return an enclosure of all values of the function on the box.

        Equation:
            [EQ-TEN-ENC-004].

        References:
            [EQ-TEN-ENC-004]. The enclosures from the coefficients, from the last
            operation and, for functions like ``x - x y``, from the corners of the box
            are intersected.

        """
        if self._outline is None:
            self._outline = outline(self._plan, self._form)
            slack = self.error.total
            found = self._outline.bound() + _make(-slack, slack)
            corners = self._at_corners()
            if corners is not None:
                found = found.intersection(corners) or found
            both = found.intersection(self._known)
            self._known = found if both is None else both
        return self._known

    @_equation("EQ-TEN-ENC-004")
    def _at_corners(self) -> Interval | None:
        """Return the range of a function that is linear in each of a few variables.

        Such a function takes its extremes at corners of the box. Without this
        ``x - t`` with ``t = x y`` would seem to change its sign.

        References:
            [EQ-TEN-ENC-004].

        """
        shape = self._form.shape
        moving = [k for k, n in enumerate(shape) if n == 2]
        if max(shape) > 2 or not 1 <= len(moving) <= 4:
            return None
        one = _make(1.0, 1.0)
        low, high = math.inf, -math.inf
        for signs in product((-1.0, 1.0), repeat=len(moving)):
            ends = dict(zip(moving, signs, strict=True))
            vectors = [
                [one, _make(ends[k], ends[k])] if k in ends else [one]
                for k in range(len(shape))
            ]
            value, slip = self._contracted(vectors)
            slack = (slip + self.error.total) * (1.0 + 1e-12)
            corner = _make(value, value) + _make(-slack, slack)
            low, high = min(low, corner.lo), max(high, corner.hi)
        return _make(low, high)

    @_equation("EQ-TEN-ENC-001")
    def enclosure(self, point: Sequence[float]) -> Interval:
        """Return an enclosure of the value at a point of the box.

        Args:
            point: One number per variable.

        Raises:
            ValueError: If the point is outside of the box.

        Equation:
            [EQ-TEN-ENC-001].

        References:
            [EQ-TEN-ENC-001].

        """
        if len(point) != len(self.box) or any(
            not a <= x <= b for x, (a, b) in zip(point, self.box, strict=False)
        ):
            raise ValueError("the point must lie in the box of the model")
        vectors = []
        for x, (a, b), n in zip(point, self.box, self._form.shape, strict=True):
            s = (_make(x, x) - a) / (_make(b, b) - a) * 2.0 - 1.0
            s = s.intersection(_make(-1.0, 1.0)) or _make(-1.0, 1.0)
            row = [_make(1.0, 1.0), s]
            while len(row) < n:
                row.append(2.0 * s * row[-1] - row[-2])
            vectors.append(row[:n])
        value, slip = self._contracted(vectors)
        slack = (slip + self.error.total) * (1.0 + 1e-12)
        return _make(value, value) + _make(-slack, slack)

    @_equation("EQ-TEN-ENC-001")
    @_source("REF-HIGHAM-2002", where=None, relation="background")
    def _contracted(self, vectors: Sequence[Sequence[Interval]]) -> tuple[float, float]:
        """Return the scalar product of the coefficients with a product of vectors.

        Args:
            vectors: One vector per variable, with entries that are at most one.

        Returns:
            The value and a bound of its error.

        References:
            [EQ-TEN-ENC-001], [REF-HIGHAM-2002].

        """
        kernels, form = self._plan.kernels, self._form
        checked = Checked(kernels)
        state, slip = kernels.matrix([1.0], 1), 0.0
        for k, (core, vector) in enumerate(zip(form.cores, vectors, strict=True)):
            n = form.shape[k]
            middle = kernels.matrix([v.midpoint for v in vector], 1)
            doubt = math.hypot(*(v.radius for v in vector)) * SAFE
            moved, first = checked.product(state, core)
            moved = kernels.folded(moved, n)
            state, second = checked.product(middle, moved)
            size = checked.size(middle)
            limit = limit_of(form, k, checked)
            limit *= max(1.0, *(v.magnitude for v in vector))
            slip = (
                slip * limit
                + size * first
                + second
                + doubt * (checked.size(moved) + first)
            ) * SAFE
        return kernels.numbers(state)[0], slip

    @_equation("EQ-TEN-ENC-001")
    @_source("REF-HIGHAM-2002", where=None, relation="background")
    def values(self, points: Sequence[Sequence[float]]) -> tuple[list[float], float]:
        """Return the polynomial at many points and a bound of the rounding errors.

        The error of the model is not contained in the bound.

        Args:
            points: Scaled variables from -1 to 1, one row per point.

        Raises:
            ValueError: If a number is outside of this interval.

        Equation:
            [EQ-TEN-ENC-001].

        References:
            [EQ-TEN-ENC-001], [REF-HIGHAM-2002]. The recurrence for the polynomials has
            an error of the order of the square of the degree.

        """
        kernels, form = self._plan.kernels, self._form
        if any(not -1.0 <= s <= 1.0 for point in points for s in point):
            raise ValueError("scaled variables lie between -1 and 1")
        state = kernels.matrix([1.0] * len(points), len(points))
        for k, core in enumerate(form.cores):
            n, a, b = form.shape[k], form.ranks[k], form.ranks[k + 1]
            waves = []
            for point in points:
                row = [1.0, point[k]]
                while len(row) < n:
                    row.append(2.0 * point[k] * row[-1] - row[-2])
                waves += row[:n]
            faces = kernels.product(
                kernels.matrix(waves, len(points)), by_degree(kernels, core, a, n, b)
            )
            state = kernels.rowwise(faces, state)
        longest, widest = max(form.shape), max(form.ranks)
        steps = len(form.shape) * (4 * longest * longest + widest + 12)
        size = math.sqrt(max(longest, widest)) * form.largest
        return kernels.numbers(state), gamma(steps) * size

    @_equation("EQ-TEN-ENC-006")
    def integral(self, moments: Sequence[Sequence[Interval]]) -> Interval:
        """Return an enclosure of the mean value of the function.

        Args:
            moments: For every variable the mean values of the Chebyshev polynomials
                ``T_0, T_1, ...`` of the scaled variable, one more than the degree of
                the model at least. The variables are independent.

        Raises:
            ValueError: If there are too few moments.

        Equation:
            [EQ-TEN-ENC-006].

        References:
            [EQ-TEN-ENC-006]. The mean value of the polynomial is a contraction.

        """
        value, slip = self._contracted(_fitting(moments, self._form.shape))
        slack = (slip + self.error.total) * (1.0 + 1e-12)
        return _make(value, value) + _make(-slack, slack)

    @_equation("EQ-TEN-ENC-006")
    def product_integral(
        self,
        other: TrainModel,
        moments: Sequence[Sequence[Interval]],
        *,
        alone: Sequence[int] = (),
    ) -> Interval:
        """Return an enclosure of the mean value of a product of two functions.

        Args:
            other: A model on the same box.
            moments: As in ``integral``, up to twice the degree of the models.
            alone: Variables over which each function is averaged before the product.

        Raises:
            ValueError: If there are too few moments or the boxes differ.

        Equation:
            [EQ-TEN-ENC-006].

        References:
            [EQ-TEN-ENC-006]. ``E T_i T_j = (E T_(i+j) + E T_|i-j|) / 2``.

        """
        for axis in alone:
            integer_at_least(axis, "alone", 0)
        if other._plan.box != self._plan.box:
            raise ValueError("the models belong to different boxes")
        sizes = [
            n + m - 1 for n, m in zip(self._form.shape, other._form.shape, strict=True)
        ]
        rows = _fitting(moments, sizes)
        value, slip = self._paired(other, rows, frozenset(alone))
        first, second = self.error.total, other.error.total
        if other is self:
            size = math.sqrt(max(0.0, value) + slip) * (1.0 + 1e-15)
            slack = 2.0 * first * size + first * first
        else:
            slack = first * other._largest() + second * self._largest() + first * second
        slack = (slack + slip) * (1.0 + 1e-12)
        return _make(value, value) + _make(-slack, slack)

    @_equation("EQ-TEN-ENC-007")
    def value_moments(
        self,
        moments: Sequence[Sequence[Interval]],
        count: int,
        *,
        tolerance: float = 1e-7,
        scatter: float = 0.0,
        max_rank: int = 64,
    ) -> ValueMoments:
        """Return mean values of Chebyshev polynomials of the values of the function.

        They describe the law of the values. With them the probability of a set of
        values has upper and lower bounds.

        Args:
            moments: As in ``integral``, with a mean value for every degree up to four
                times the largest degree that the settings allow.
            count: Number of trains; mean values up to the degree ``2 count`` follow.
            tolerance: What one step of the recurrence may drop, at most 0.01.
            scatter: Error in the mean square that may be made at first, as a share of
                the radius of the values. A train that is good everywhere can have many
                more ranks than one that is good on average.
            max_rank: Largest rank of the polynomials of the values. If one of them
                needs more, the recurrence ends before it, and there are fewer mean
                values than asked for. Those that are returned are enclosed as well as
                before.

        Raises:
            ValueError: If ``count`` or ``max_rank`` is not positive, or if
                ``tolerance`` or ``scatter`` is out of range.

        Equation:
            [EQ-TEN-ENC-007].

        References:
            [EQ-TEN-ENC-007]. ``T_(k+1)(y) = 2 y T_k(y) - T_(k-1)(y)``.

        """
        integer_at_least(max_rank, "max_rank")
        if count < 1 or max_rank < 1:
            raise ValueError("count and max_rank must be positive")
        if not 0.0 < tolerance <= 0.01 or not 0.0 <= scatter <= 0.01:
            raise ValueError("tolerance or scatter is out of range")
        plan = self._plan
        away = self.error.total
        wide = self.bound() + _make(-away, away)
        centre = wide.midpoint
        radius = max(wide.hi - centre, centre - wide.lo) or 1.0
        lost = 0.0
        own = self._form
        rows, frames = _framed(plan, moments, own.shape, count)
        if scatter > 0.0:
            # Fewer ranks first. The new train leaves the old bounds a little: by what
            # its difference to the old one can be at any point.
            short, drop, *_ = averaged(
                plan, as_raw(plan, own, 1.0 / radius), frames, scatter
            )
            everything = _make(-math.inf, math.inf)
            # Nothing is dropped here. The new bound of the largest value needs shares
            # of the degrees, which the mean square does not have.
            guess = better_shares(
                plan.kernels, short.cores, short.ranks, short.shares, passes=3
            )
            raw = replace(as_raw(plan, short, radius), shares=guess)
            form, slip = compressed(replace(plan, tolerance=1e-15), raw)
            other = TrainModel(plan, form, slip, everything)
            exact = TrainModel(plan, own, ModelError(), everything)
            wide, direct = wide - (exact - other).bound(), other.bound()
            # Both intervals contain all values of the new train.
            wide = _make(max(wide.lo, direct.lo), min(wide.hi, direct.hi))
            away = away + slip.total
            lost = drop * radius * (1.0 + 1e-12)
            centre = wide.midpoint
            radius = max(wide.hi - centre, centre - wide.lo) or 1.0
        else:
            other = self
        radius *= 1.0 + 4.0 * tolerance + 2.0**-20
        radius = max(radius, _FLAT * (other._form.largest + abs(centre)))
        own, slip = other._shifted(centre, radius, tolerance)
        # A product with y has at most this many degrees before it is compressed.
        rows, frames = _framed(plan, moments, own.shape, count)
        framed, errors = _polynomials(plan, own, frames, count, tolerance, max_rank)
        whole = _make(1.0, 1.0)
        for row in rows:
            whole = whole * row[0]
        means = _averages(plan, framed, errors, frames, whole)
        distance = (away + slip.times(radius).total) * (1.0 + 1e-12)
        return ValueMoments(centre, radius, distance, means, lost)

    @_equation("EQ-TEN-ENC-006")
    @_source("REF-HIGHAM-2002", where=None, relation="background")
    def _paired(
        self,
        other: TrainModel,
        moments: Sequence[Sequence[Interval]],
        alone: frozenset[int],
    ) -> tuple[float, float]:
        """Return the mean value of a product of two polynomials and its error.

        References:
            [EQ-TEN-ENC-006], [REF-HIGHAM-2002].

        """
        kernels, grams = self._plan.kernels, []
        for k, row in enumerate(moments):
            n, m = self._form.shape[k], other._form.shape[k]
            table = [
                row[i] * row[j] if k in alone else 0.5 * (row[i + j] + row[abs(i - j)])
                for i in range(n)
                for j in range(m)
            ]
            gram = kernels.matrix([v.midpoint for v in table], n)
            doubt = math.hypot(*(v.radius for v in table)) * SAFE
            grams.append((gram, doubt, max(1.0, *(v.magnitude for v in row))))
        return paired(self._plan, self._form, other._form, grams)

    # Arithmetic.

    @_equation("EQ-TEN-ENC-002")
    def _raw(self, factor: float = 1.0) -> Raw:
        """Return the train times a number as it is before a compression.

        References:
            [EQ-TEN-ENC-002]. The last core is multiplied.

        """
        return as_raw(self._plan, self._form, factor)

    @_equation("EQ-TEN-ENC-002")
    def _made(self, raw: Raw, inherited: ModelError, known: Interval) -> TrainModel:
        """Return the model of a compressed train.

        References:
            [EQ-TEN-ENC-002]. The errors are added.

        """
        form, error = compressed(self._plan, raw)
        found = TrainModel(self._plan, form, error + inherited, known)
        return self._or_constant(found)

    @_equation("EQ-TEN-ENC-004")
    def _or_constant(self, found: TrainModel) -> TrainModel:
        """Return a model, or a constant if this is nearer to all known values.

        So no model is worse than the interval that the last operation gives.

        References:
            [EQ-TEN-ENC-004]. The middle of an interval has the distance of half of its
            length at most.

        """
        known = found._known
        if not known.radius < found.error.total:
            return found
        middle = self._number(_make(known.midpoint, known.midpoint))
        error = middle.error + ModelError(truncation=known.radius)
        return TrainModel(self._plan, middle._form, error, known)

    @_equation("EQ-TEN-ENC-001")
    def _number(self, value: Interval) -> TrainModel:
        """Return the model of a constant.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        form, error = compressed(self._plan, constant_train(self._plan, value.midpoint))
        return TrainModel(
            self._plan, form, error + ModelError(rounding=value.radius), value
        )

    @_equation("EQ-TEN-ENC-001")
    def _operand(self, other: object) -> TrainModel | None:
        """Return another operand as a model, or ``None`` if it is not a number.

        Raises:
            ValueError: If the models have different boxes.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        if isinstance(other, TrainModel):
            if other._plan is not self._plan:
                raise ValueError("the models belong to different boxes")
            return other
        number = _coerce(other)
        return None if number is None else self._number(number)

    @_equation("EQ-TEN-ENC-002")
    def __add__(self, other: object) -> TrainModel:
        """Return the sum.

        References:
            [EQ-TEN-ENC-002].

        """
        found: TrainModel = self._sum(other, 1.0)
        return found

    __radd__ = __add__

    @_equation("EQ-TEN-ENC-002")
    def __sub__(self, other: object) -> TrainModel:
        """Return the difference.

        References:
            [EQ-TEN-ENC-002].

        """
        found: TrainModel = self._sum(other, -1.0)
        return found

    @_equation("EQ-TEN-ENC-002")
    def __rsub__(self, other: object) -> TrainModel:
        """Return ``other - self``.

        References:
            [EQ-TEN-ENC-002].

        """
        return (-self) + other

    @_equation("EQ-TEN-ENC-002")
    def _sum(self, other: object, sign: float) -> Any:
        """Return ``self + sign * other`` for a sign of one or minus one.

        References:
            [EQ-TEN-ENC-002].

        """
        operand = self._operand(other)
        if operand is None:
            return NotImplemented
        return self._made(
            joined(self._plan, [self._raw(), operand._raw(sign)]),
            self.error + operand.error,
            self._known + sign * operand._known,
        )

    @_equation("EQ-TEN-ENC-002")
    def __neg__(self) -> TrainModel:
        """Return the negative.

        References:
            [EQ-TEN-ENC-002]. A sign changes no digit.

        """
        return self._scaled(_make(-1.0, -1.0))

    @_equation("EQ-TEN-ENC-002")
    def __pos__(self) -> TrainModel:
        """Return the model itself.

        References:
            [EQ-TEN-ENC-002]. No equation is evaluated.

        """
        return self

    @_equation("EQ-TEN-ENC-002")
    def _scaled(self, factor: Interval) -> TrainModel:
        """Return the product with a constant.

        References:
            [EQ-TEN-ENC-002]. Every number has one rounding error.

        """
        middle, form = factor.midpoint, self._form
        up = abs(middle) * (1.0 + 1e-15)
        fresh = Form(
            [*form.cores[:-1], self._plan.kernels.scaled(form.cores[-1], middle)],
            form.shape,
            form.ranks,
            form.shares,
            form.heights,
            form.stretch,
            form.largest * up,
        )
        if not math.isfinite(fresh.largest):
            raise OverflowError("the numbers of a model left the range of the floats")
        slip = (UNIT * up + factor.radius) * form.largest * (1.0 + 1e-12)
        error = self.error.times(factor.magnitude) + ModelError(rounding=slip)
        return TrainModel(self._plan, fresh, error, self._known * factor)

    @_equation("EQ-TEN-ENC-002")
    def __mul__(self, other: object) -> TrainModel:
        """Return the product.

        References:
            [EQ-TEN-ENC-002].

        """
        if not isinstance(other, TrainModel):
            number = _coerce(other)
            return NotImplemented if number is None else self._scaled(number)
        operand = self._operand(other)
        if operand is None:  # pragma: no cover - a model is an operand
            return NotImplemented
        own, its = self._largest(), operand._largest()
        inherited = (
            self.error.times(its)
            + operand.error.times(own)
            + operand.error.times(self.error.total)
        )
        known = (
            self._known.square() if operand is self else self._known * operand._known
        )
        return self._made(
            multiplied(self._plan, self._raw(), operand._raw()), inherited, known
        )

    __rmul__ = __mul__

    @_equation("EQ-TEN-ENC-001")
    def _largest(self) -> float:
        """Return a bound of the absolute value of the polynomial.

        References:
            [EQ-TEN-ENC-001]. From the coefficients or from the values that are known.

        """
        other = (self._known.magnitude + self.error.total) * (1.0 + 1e-15)
        return min(self._form.largest, other)

    @_equation("EQ-TEN-ENC-002")
    def square(self) -> TrainModel:
        """Return the square.

        References:
            [EQ-TEN-ENC-002].

        """
        return self * self

    @_equation("EQ-TEN-ENC-003")
    def __truediv__(self, other: object) -> TrainModel:
        """Return the quotient.

        Raises:
            ZeroDivisionError: If the divisor may be zero.

        References:
            [EQ-TEN-ENC-003]. The product with the reciprocal.

        """
        if isinstance(other, TrainModel):
            return self * other._apply("reciprocal")
        number = _coerce(other)
        return NotImplemented if number is None else self._scaled(1.0 / number)

    @_equation("EQ-TEN-ENC-003")
    def __rtruediv__(self, other: object) -> TrainModel:
        """Return ``other / self``.

        Raises:
            ZeroDivisionError: If the divisor may be zero.

        References:
            [EQ-TEN-ENC-003]. The product with the reciprocal.

        """
        number = _coerce(other)
        if number is None:
            return NotImplemented
        return self._apply("reciprocal")._scaled(number)

    @_equation("EQ-TEN-ENC-002")
    @_equation("EQ-TEN-ENC-003")
    def __pow__(self, exponent: object) -> TrainModel:
        """Return the power for a constant real exponent.

        References:
            [EQ-TEN-ENC-002], [EQ-TEN-ENC-003]. Products for whole exponents, the
            series of the power for others.

        """
        if isinstance(exponent, bool) or not isinstance(exponent, int | float):
            return NotImplemented
        if exponent != int(exponent) or abs(exponent) > 64:
            return self._apply("power", float(exponent))
        n = int(exponent)
        if n < 0:
            return self._apply("reciprocal") ** -n
        if n == 0:
            return self._number(_make(1.0, 1.0))
        if n == 1:
            return self
        half = self ** (n // 2)
        return half * half * self if n % 2 else half * half

    @_equation("EQ-TEN-ENC-004")
    def __abs__(self) -> TrainModel:
        """Return the absolute value where the sign is known.

        Raises:
            ValueError: If the values may change their sign.

        References:
            [EQ-TEN-ENC-004]. The sign is taken from the bound.

        """
        whole = self.bound()
        if whole.lo >= 0.0:
            return self
        if whole.hi <= 0.0:
            return -self
        raise ValueError("abs of a model whose values change their sign")

    @_equation("EQ-TEN-ENC-003")
    @_equation("EQ-TEN-ENC-005")
    def _apply(self, name: str, exponent: float | None = None) -> TrainModel:
        """Return the model of a function of this model.

        A short series is summed. For a quotient, a root or a logarithm that needs a
        long one, the train is found by interpolation and then checked with the inverse
        function.

        References:
            [EQ-TEN-ENC-003], [EQ-TEN-ENC-005].

        """
        key = (name, exponent)
        if key not in self._results:
            self._results[key] = self._function(name, exponent)
        return self._results[key]

    @_equation("EQ-TEN-ENC-003")
    @_equation("EQ-TEN-ENC-005")
    def _function(self, name: str, exponent: float | None) -> TrainModel:
        """Return the model of a function of this model.

        References:
            [EQ-TEN-ENC-003], [EQ-TEN-ENC-005].

        """
        plan = self._plan
        whole = self.bound()
        program = scalar_program(name, exponent)
        slack = self.error.total
        # The polynomial can leave the values of the function by the error.
        wide = whole + _make(-slack, slack)
        value = program.evaluate([whole], constant=enclose_constant)[0]
        known = enclose_constant(value)
        if wide.lo == wide.hi:
            return self._number(known)
        centre = wide.midpoint
        radius = max(wide.hi - centre, centre - wide.lo) * (1.0 + 2.0**-20)
        radius = max(radius, _FLAT * (self._form.largest + abs(centre)))
        if wide.lo > 0.0 or (wide.hi < 0.0 and name == "reciprocal"):
            terms = interpolated(
                program, centre, radius, plan.tolerance, plan.max_degree
            )
            if len(terms) > _SHORT:
                found = self._checked(name, exponent, wide, known)
                if found is not None:
                    return self._or_constant(found)
        return self._or_constant(self._summed(name, exponent, centre, radius, known))

    @_equation("EQ-TEN-ENC-003")
    @_source("REF-CLENSHAW-1955", where=None, relation="background")
    def _summed(
        self,
        name: str,
        exponent: float | None,
        centre: float,
        radius: float,
        known: Interval,
    ) -> TrainModel:
        """Return a function of this model as a sum of Chebyshev polynomials.

        References:
            [EQ-TEN-ENC-003], [REF-CLENSHAW-1955]. The errors of the steps of the
            recurrence are added and not amplified.

        """
        plan = self._plan
        series = _known_series(
            name, exponent, centre, radius, plan.tolerance, plan.max_degree
        )
        own, slip = self._shifted(centre, radius)
        error = (self.error + slip.times(radius)).times(series.slope) + ModelError(
            series=series.error
        )
        argument, twice = as_raw(plan, own), as_raw(plan, own, 2.0)
        numbers = series.coefficients
        absolute = plan.tolerance * series.largest / len(numbers)
        last, slip = compressed(plan, constant_train(plan, numbers[-1]))
        error = error + slip
        before: Form | None = None
        for k in range(len(numbers) - 2, -1, -1):
            parts = [
                constant_train(plan, numbers[k]),
                multiplied(plan, twice if k else argument, as_raw(plan, last)),
            ]
            if before is not None:
                parts.append(as_raw(plan, before, -1.0))
            fresh, slip = compressed(plan, joined(plan, parts), absolute)
            error = error + slip
            last, before = fresh, last
        return TrainModel(plan, last, error, known)

    @_equation("EQ-TEN-ENC-003")
    def _shifted(
        self, centre: float, radius: float, tolerance: float = 0.0
    ) -> tuple[Form, ModelError]:
        """Return a train for ``(f - centre) / radius`` with values from -1 to 1.

        Args:
            centre: The middle of the values.
            radius: Half of their length, with room for four times the tolerance and
                for rounding errors.
            tolerance: What the train may leave out.

        Returns:
            The train and a bound of its distance to the scaled polynomial of this
            model.

        Raises:
            ArithmeticError: If this distance is so large that the values may leave the
                interval.

        References:
            [EQ-TEN-ENC-003].

        """
        plan, factor = self._plan, 1.0 / radius
        shifted = joined(
            plan, [self._raw(factor), constant_train(plan, -centre * factor)]
        )
        # A constant can need one rank more, also where the limit has been reached.
        fine, most = min(plan.tolerance, 2.0**-26), plan.max_rank + 1
        sharp = replace(plan, tolerance=fine, max_rank=most)
        own, slip = compressed(sharp, shifted, tolerance)
        extra = 4.0 * UNIT * (self._form.largest + abs(centre)) * factor * (1.0 + 1e-9)
        slip = slip + ModelError(rounding=extra)
        if not slip.total <= 2.0**-21 + 3.0 * tolerance:
            raise ArithmeticError("the argument of a function is not known well enough")
        return own, slip

    @_equation("EQ-TEN-ENC-005")
    def _checked(
        self, name: str, exponent: float | None, wide: Interval, known: Interval
    ) -> TrainModel | None:
        """Return a function of this model by interpolation and a check, or ``None``.

        The equation of the inverse function is solved with the method of Newton from
        a rough guess. Its residual bounds the error, however the train was found.

        References:
            [EQ-TEN-ENC-005].

        """
        plan = self._plan
        if name == "power" and exponent is not None:
            fine = self._apply("log")._scaled(_make(exponent, exponent))
            found = fine._apply("exp")
            return TrainModel(plan, found._form, found.error, known)
        if name not in _INVERTED:
            return None
        low = wide.mignitude
        ratio = low / wide.magnitude
        sharp = replace(plan, tolerance=max(plan.tolerance * ratio, 1e-13))
        best: tuple[float, Form] | None = None
        for refinement in range(3):
            guess = _guessed(
                plan, self._form, _INVERTED[name], 0.01 * ratio, 2**refinement
            )
            if guess is None:
                return None
            best = self._improved(sharp, name, guess)
            if best[0] < 0.1:
                break
        if best is None or not best[0] < 0.1:
            return None
        residual, form = best
        up = 1.0 + 1e-12
        if name == "reciprocal":
            # |g - 1 / f| = |g f - 1| / |f|, and the derivative is 1 / f^2.
            error, slope = residual / low * up, up / low / low
        elif name == "log":
            # |g - log f| = |log(f exp(-g))|, and the derivative is 1 / f.
            error, slope = residual / (1.0 - residual) * up, up / low
        else:
            # For w near 1 / sqrt f: |f w - sqrt f| <= sqrt f |f w^2 - 1|. As w has no
            # zero, one value shows its sign.
            middle = [0.5 * a + 0.5 * b for a, b in self.box]
            limits = _make(-form.largest, form.largest)
            root = TrainModel(plan, form, ModelError(), limits)
            if not root.enclosure(middle).lo > 0.0:  # pragma: no cover
                return None
            raw = multiplied(plan, as_raw(plan, form), self._raw())
            form, slip = compressed(plan, raw)
            error = (residual * math.sqrt(wide.magnitude) + slip.total) * up
            slope = 0.5 * up / math.sqrt(low)
        total = self.error.times(slope) + ModelError(series=error)
        return TrainModel(plan, form, total, known)

    @_equation("EQ-TEN-ENC-005")
    def _improved(self, plan: Plan, name: str, guess: Form) -> tuple[float, Form]:
        """Return a train with a small residual and the bound of this residual.

        References:
            [EQ-TEN-ENC-005]. Every step squares the residual until the truncations
            dominate.

        """
        goal = 0.1 * self._plan.tolerance
        best = math.inf, guess
        for _ in range(8):
            rest, residual = self._residual(plan, name, guess, goal)
            slow = not residual < 0.3 * best[0]
            if residual < best[0]:
                best = residual, guess
            if slow or residual <= 2.0 * goal or residual > 0.5:
                break
            own = as_raw(plan, guess)
            if name == "log":
                step = as_raw(plan, rest)
            else:
                half = -1.0 if name == "reciprocal" else -0.5
                step = multiplied(plan, own, as_raw(plan, rest, half))
            guess = compressed(plan, joined(plan, [own, step]))[0]
        return best

    @_equation("EQ-TEN-ENC-005")
    def _residual(
        self, plan: Plan, name: str, guess: Form, goal: float
    ) -> tuple[Form, float]:
        """Return the residual of the equation of the inverse and a bound of it.

        For a reciprocal ``g`` this is ``g f - 1``, for ``w`` near the reciprocal of the
        root ``w^2 f - 1`` and for a logarithm ``g`` it is ``f exp(-g) - 1``.

        References:
            [EQ-TEN-ENC-005].

        """
        own, extra = as_raw(plan, guess), 0.0
        if name != "reciprocal":
            if name == "log":
                wide = _make(-guess.largest, guess.largest)
                model = TrainModel(plan, guess, ModelError(), wide)
                model = (-model)._apply("exp")
                form, slip = model._form, model.error
            else:
                form, slip = compressed(plan, multiplied(plan, own, own))
            own, extra = as_raw(plan, form), slip.total * self._largest()
        product = multiplied(plan, own, self._raw())
        rest, slip = compressed(
            plan, joined(plan, [product, constant_train(plan, -1.0)]), goal
        )
        found = rest.largest + slip.total
        for _ in range(3):
            # The weights of the product do not suit what is left of it. Every pass
            # takes those that its predecessor has measured.
            other, more = compressed(plan, as_raw(plan, rest), 0.1 * goal)
            slip = slip + more
            if not other.largest + slip.total < 0.9 * found:
                break
            rest, found = other, other.largest + slip.total
        return rest, (found + extra) * (1.0 + 1e-12)

    @_equation("EQ-TEN-ENC-003")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Any:
        """Evaluate ``admath.<name>(*arguments)`` on models.

        Raises:
            AutodiffUnsupportedError: For a function without an enclosure.

        References:
            [EQ-TEN-ENC-003]. The series of the function is evaluated.

        """
        models = []
        for argument in arguments:
            model = self._operand(argument)
            if model is None:
                raise AutodiffUnsupportedError(f"admath.{name}: unsupported operand")
            models.append(model)
        if name in UNARY_FUNCTIONS:
            return models[0]._apply(name)
        if name == "fabs":
            return abs(models[0])
        if name in ("fsum", "hypot"):
            if name == "hypot":
                models = [model * model for model in models]
            error, known = ModelError(), _make(0.0, 0.0)
            for model in models:
                error, known = error + model.error, known + model._known
            raw = joined(self._plan, [model._raw() for model in models])
            total = self._made(raw, error, known)
            return total if name == "fsum" else total._apply("sqrt")
        if name == "atan2" and models[1].bound().lo > 0.0:
            return (models[0] / models[1])._apply("atan")
        raise AutodiffUnsupportedError(f"admath.{name} has no model here")

    @_equation("EQ-TEN-ENC-004")
    def __lt__(self, other: object) -> bool:
        """Return whether all values are smaller; raise when undecided.

        References:
            [EQ-TEN-ENC-004]. The bound of the difference is evaluated.

        """
        return (self - other).bound() < 0.0

    @_equation("EQ-TEN-ENC-004")
    def __gt__(self, other: object) -> bool:
        """Return whether all values are larger; raise when undecided.

        References:
            [EQ-TEN-ENC-004]. The bound of the difference is evaluated.

        """
        return (self - other).bound() > 0.0

    @_equation("EQ-TEN-ENC-001")
    def __repr__(self) -> str:
        """Return the ranks, the degrees and the error.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        return (
            f"TrainModel(ranks={self.ranks}, degrees={self.degrees}, "
            f"error={self.error.total:.3g})"
        )


@_equation("EQ-TEN-ENC-006")
def _fitting(
    moments: Sequence[Sequence[Interval]], sizes: Sequence[int]
) -> list[list[Interval]]:
    """Return as many moments as are needed.

    Raises:
        ValueError: If there are too few.

    References:
        [EQ-TEN-ENC-006]. No equation is evaluated.

    """
    rows = [list(row[:n]) for row, n in zip(moments, sizes, strict=True)]
    if any(len(row) < n for row, n in zip(rows, sizes, strict=True)):
        raise ValueError("a moment for every Chebyshev polynomial is needed")
    return rows


@_equation("EQ-TEN-ENC-001")
def _rows(numbers: Vector, width: int) -> list[Vector]:
    """Return a list of numbers as rows.

    References:
        [EQ-TEN-ENC-001]. No equation is evaluated.

    """
    return [numbers[r : r + width] for r in range(0, len(numbers), width)]


@_equation("EQ-TEN-ENC-001")
def train_model_variables(
    box: Sequence[Pair],
    *,
    tolerance: float = 1e-10,
    max_rank: int = 64,
    max_degree: int = 40,
) -> tuple[TrainModel, ...]:
    """Return the variables of a box as models.

    Args:
        box: Two finite numbers per variable, the smaller one first.
        tolerance: What one operation may drop, relative to the size of its result.
        max_rank: Largest rank. What it cuts off is part of the error.
        max_degree: Largest degree per variable.

    Raises:
        ValueError: If an interval is empty or a setting is out of range.

    Equation:
        [EQ-TEN-ENC-001].

    References:
        [EQ-TEN-ENC-001].

    """
    ranges = tuple((float(a), float(b)) for a, b in box)
    if not ranges or any(
        not (math.isfinite(a) and math.isfinite(b) and a < b) for a, b in ranges
    ):
        raise ValueError("the box needs one finite interval per variable")
    if not 0.0 < tolerance < 0.1 or max_rank < 1 or max_degree < 1:
        raise ValueError("tolerance, max_rank or max_degree is out of range")
    plan = Plan(active_kernels(), ranges, tolerance, max_rank, max_degree)
    kernels, d = plan.kernels, len(ranges)
    found = []
    for k, (a, b) in enumerate(ranges):
        low, high = Fraction(a), Fraction(b)
        middle, half = float((low + high) / 2), float((high - low) / 2)
        slip = abs((low + high) / 2 - Fraction(middle)) + abs(
            (high - low) / 2 - Fraction(half)
        )
        raw = constant_train(plan, 1.0)
        raw.cores[k] = kernels.matrix([middle, half], 1)
        raw.shape = [2 if i == k else 1 for i in range(d)]
        size = max(abs(middle), abs(half))
        raw.shares = [
            [max(abs(middle) / size, 0.01), max(half / size, 0.01)] if i == k else [1.0]
            for i in range(d)
        ]
        raw.slips = [[0.0] * n for n in raw.shape]
        form, error = compressed(plan, raw)
        error = error + ModelError(rounding=float(slip) * (1.0 + 1e-15))
        found.append(TrainModel(plan, form, error, _make(a, b)))
    return tuple(found)


@_equation("EQ-TEN-ENC-002")
@_equation("EQ-TEN-ENC-003")
@_source("REF-RAJYAGURU-ETAL-2017", where=None, relation="background")
def train_model(
    function: Callable[[Any], Any],
    box: Sequence[Pair],
    *,
    tolerance: float = 1e-10,
    max_rank: int = 64,
    max_degree: int = 40,
) -> TrainModel:
    """Return the model of a function on a box.

    Args:
        function: A function of a list of numbers, written with operators and
            ``admath``.
        box: Two finite numbers per variable, the smaller one first.
        tolerance: What one operation may drop, relative to the size of its result.
        max_rank: Largest rank. What it cuts off is part of the error.
        max_degree: Largest degree per variable.

    Returns:
        The model. Its error holds whether or not it is small.

    Raises:
        ArithmeticError: If a function of a model cannot be bounded, for example a
            quotient whose divisor may be zero.
        ValueError: If a setting is out of range or a function is not defined on the
            values of its argument.

    Equation:
        [EQ-TEN-ENC-002], [EQ-TEN-ENC-003].

    References:
        [EQ-TEN-ENC-002], [EQ-TEN-ENC-003], [REF-RAJYAGURU-ETAL-2017].

    """
    integer_at_least(max_degree, "max_degree")
    integer_at_least(max_rank, "max_rank")
    variables = train_model_variables(
        box, tolerance=tolerance, max_rank=max_rank, max_degree=max_degree
    )
    found = variables[0]._operand(function(list(variables)))
    if found is None:
        raise ValueError("the function must return one number")
    return found


@_equation("EQ-TEN-ENC-001")
@_source("REF-NIST-DLMF-ORTHOGONAL", where=None, relation="background")
def train_model_from_coefficients(
    coefficients: TensorTrain,
    box: Sequence[Pair],
    *,
    polynomials: str = "chebyshev",
    error: float = 0.0,
    tolerance: float = 1e-10,
    max_rank: int | None = None,
    max_degree: int = 40,
) -> TrainModel:
    """Return the model of a function that is given by a train of coefficients.

    Args:
        coefficients: Entry ``a`` belongs to the product of the polynomials with the
            degrees ``a`` in the scaled variables.
        box: Two finite numbers per variable, the smaller one first.
        polynomials: ``"chebyshev"``, or ``"legendre"`` for Legendre polynomials whose
            mean square is one.
        error: Bound of the largest error that the train has already.
        tolerance: What one operation may drop, relative to the size of its result.
        max_rank: Largest rank, by default 64 or the largest rank of the train if it is
            higher. A smaller limit cuts the train, and the error says how much.
        max_degree: Largest degree per variable. It is raised to that of the train.

    Raises:
        ValueError: If the shapes do not fit or an argument is out of range.

    Equation:
        [EQ-TEN-ENC-001].

    References:
        [EQ-TEN-ENC-001], [REF-NIST-DLMF-ORTHOGONAL]. Legendre polynomials as sums of
        cosines.

    """
    if polynomials not in ("chebyshev", "legendre"):
        raise ValueError("polynomials must be 'chebyshev' or 'legendre'")
    if not 0.0 <= error < math.inf:
        raise ValueError("error must be a finite number that is not negative")
    if len(coefficients.shape) != len(box):
        raise ValueError("the box needs one interval per variable")
    if max_rank is None:
        max_rank = max(64, *coefficients.ranks, 1)
    first = train_model_variables(
        box,
        tolerance=tolerance,
        max_rank=max_rank,
        max_degree=max(max_degree, max(coefficients.shape) - 1),
    )[0]
    plan = first._plan
    kernels, checked = plan.kernels, Checked(plan.kernels)
    ranks = [1, *coefficients.ranks, 1]
    cores, shares, slips = [], [], []
    for k, core in enumerate(coefficients.cores):
        n, a, b = len(core), ranks[k], ranks[k + 1]
        faces = kernels.matrix([v for part in core for row in part for v in row], n)
        sizes = [checked.size(kernels.taken(faces, [j])) for j in range(n)]
        slips.append([0.0] * n)
        if polynomials == "legendre":
            table = _legendre_table(n)
            faces = kernels.product(kernels.matrix(table, n), faces)
            slips[-1] = [
                gamma(n + 6)
                * SAFE
                * math.fsum(
                    abs(v) * size
                    for v, size in zip(table[t * n : t * n + n], sizes, strict=True)
                )
                for t in range(n)
            ]
            sizes = [checked.size(kernels.taken(faces, [j])) for j in range(n)]
        top = max(sizes)
        shares.append([max(v / top, 2.0**-60) for v in sizes])
        cores.append(kernels.folded(kernels.exchanged(faces, 1, n, a, b), a))
    form, lost = compressed(
        plan, Raw(cores, list(coefficients.shape), ranks, shares, slips)
    )
    total = lost + ModelError(series=error)
    limit = (form.largest + total.total) * (1.0 + 1e-12)
    return TrainModel(plan, form, total, _make(-limit, limit))


@lru_cache(maxsize=64)
@_equation("EQ-TEN-ENC-001")
@_source("REF-NIST-DLMF-ORTHOGONAL", where=None, relation="background")
def _legendre_table(size: int) -> tuple[float, ...]:
    """Return Chebyshev coefficients of normalized Legendre polynomials by rows.

    References:
        [EQ-TEN-ENC-001], [REF-NIST-DLMF-ORTHOGONAL]. ``P_n(cos x)`` is the sum of
        ``c_m c_(n-m) cos((n - 2 m) x)`` with ``c_m = binomial(2 m, m) / 4^m``.

    """
    part = [Fraction(math.comb(2 * m, m), 4**m) for m in range(size)]
    table = [[Fraction(0)] * size for _ in range(size)]
    for n in range(size):
        for m in range(n + 1):
            table[abs(n - 2 * m)][n] += part[m] * part[n - m]
    return tuple(
        float(v) * math.sqrt(2.0 * n + 1.0) for row in table for n, v in enumerate(row)
    )
