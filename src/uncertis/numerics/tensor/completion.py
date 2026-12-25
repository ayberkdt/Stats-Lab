"""A train from scattered entries of a table: missing data, weights and outliers.

Often only some entries of a table are known, at places that nobody chose, with errors
of different size, and a few of them wrong. If the table has small ranks, the entries
determine it. The cores are fitted one after the other by weighted least squares
([EQ-TEN-FIT-001]); the ranks grow from one while entries that were kept back are
predicted better.

The entries that were kept back are the only honest measure of success. The error on
the entries that were used falls with every new rank, whether the table is found or not.
Even they do not see everything: a train can have a part that is zero at all known
entries and large somewhere else. Therefore the fit is disturbed and repeated at the
end. If the second fit ends at another table, the entries do not determine it, and
``converged`` is false.

Main entry points:
    ``complete_train``: the fit with its diagnosis.

Assumptions:
    The known entries are spread over the whole table. A value of an index that never
    occurs leaves its matrix undetermined.

Common pitfalls:
    - The number of entries must exceed the number of unknowns, by a factor of about
      three to five. ``undetermined`` lists the values of indices with too few entries.
    - Entries at the same place count once.
    - Success is a statement about most entries, not about all of them; see
      ``wrong_share``.
    - Entries that are read on purpose are better chosen by
      :func:`~uncertis.numerics.tensor.interpolate_tensor`.

References:
    [EQ-TEN-FIT-001], [EQ-TEN-FIT-002], [REF-GRASEDYCK-KLUGE-KRAMER-2015].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, seeded_generator
from uncertis.numerics.tensor._kernels import Block, Kernels, active_kernels
from uncertis.numerics.tensor._sweeps import Working
from uncertis.numerics.tensor.train import TensorTrain

__all__ = ["CompletedTrain", "complete_train"]

State = tuple[list[Block], list[int]]


@dataclass(frozen=True, slots=True)
class CompletedTrain:
    """A train that was fitted to some entries of a table.

    Attributes:
        train: The fitted table.
        fitted_error: Root of the weighted mean square of the differences at the
            entries that were used, relative to that of the entries.
        holdout_error: The same at the entries that were kept back. For the robust fit
            it is computed from the median of the differences.
        tolerance: The relative error that was asked for.
        converged: Whether ``holdout_error`` is within the tolerance and the entries
            determine the train: twice as many as unknowns, enough for every value of
            every index, and a second fit from disturbed cores that ends at the same
            table.
        sweeps: Passes over all cores.
        history: Error at the entries that were kept back after every rank.
        unknowns: Number of free parameters of the train.
        undetermined: Pairs of an index and one of its values for which there were
            fewer entries than unknowns.
        repeated_change: Relative change of the table when the cores are disturbed and
            fitted again. A large value means that other tables fit as well.
        kept_back: Number of places that were kept back.
        outliers: Positions of the entries that do not fit, for the robust fit.

    References:
        [EQ-TEN-FIT-001], [EQ-TEN-FIT-002].

    """

    train: TensorTrain
    fitted_error: float
    holdout_error: float
    tolerance: float
    converged: bool
    sweeps: int
    history: tuple[float, ...] = field(repr=False)
    unknowns: int
    undetermined: tuple[tuple[int, int], ...] = field(repr=False)
    repeated_change: float
    kept_back: int
    outliers: tuple[int, ...] = field(repr=False)

    @_equation("EQ-TEN-FIT-001")
    def wrong_share(self, confidence: float = 0.95) -> float:
        """Return a bound of the share of entries that this fit predicts badly.

        If a share ``p`` of all entries were wrong, ``h`` random places would all be
        right with the probability ``(1 - p)^h``. The bound applies to a fit that has
        converged, with known places that were chosen at random.

        Args:
            confidence: Probability with which the bound holds.

        Raises:
            ValueError: If the confidence is not between zero and one.

        Equation:
            [EQ-TEN-FIT-001].

        References:
            [EQ-TEN-FIT-001]. ``p = 1 - (1 - confidence)^(1 / h)``.

        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between zero and one")
        return -math.expm1(math.log1p(-confidence) / self.kept_back)


@_equation("EQ-TEN-FIT-001")
@_equation("EQ-TEN-FIT-002")
@_source("REF-GRASEDYCK-KLUGE-KRAMER-2015", where=None, relation="background")
def complete_train(
    indices: Sequence[Sequence[int]],
    values: Sequence[float],
    shape: Sequence[int],
    *,
    weights: Sequence[float] | None = None,
    max_rank: int = 8,
    tolerance: float = 1e-6,
    holdout: float = 0.1,
    loss: str = "squares",
    starts: int = 12,
    max_sweeps: int = 100,
    seed: int = 0,
) -> CompletedTrain:
    """Fit a train to scattered entries of a table.

    Args:
        indices: One index per known entry. An entry may occur more than once.
        values: The entries.
        shape: Length of every index of the table.
        weights: Importance of every entry, for example the inverse variances of its
            errors. Equal ones if ``None``.
        max_rank: Largest rank that is tried.
        tolerance: Relative error at the entries that are kept back.
        holdout: Share of the known places that is kept back, between zero and one half.
        loss: ``"squares"``, or ``"huber"`` for data in which some entries are wrong.
        starts: Number of random starts for every rank, beside the one that continues
            the last rank. A table with small ranks and many indices can need more of
            them; the search ends with the first success.
        max_sweeps: Largest number of passes over the cores for one rank.
        seed: Seed for the entries that are kept back and for new directions.

    Returns:
        The fit with the smallest error at the entries that were kept back.

    Raises:
        ValueError: If an index does not fit, there are too few entries, or an option
            has no meaning.

    Equation:
        [EQ-TEN-FIT-001], [EQ-TEN-FIT-002].

    References:
        [EQ-TEN-FIT-001], [EQ-TEN-FIT-002], [REF-GRASEDYCK-KLUGE-KRAMER-2015].

    """
    places = [tuple(map(int, index)) for index in indices]
    numbers = [float(v) for v in values]
    own = [1.0] * len(numbers) if weights is None else [float(w) for w in weights]
    _checked(places, numbers, own, shape, tolerance, holdout, loss)
    integer_at_least(max_rank, "max_rank")
    integer_at_least(max_sweeps, "max_sweeps")
    integer_at_least(starts, "starts", 0)
    rng = seeded_generator(seed)
    # An entry that is known twice is no test for itself: whole places are kept back.
    where: dict[tuple[int, ...], list[int]] = {}
    for k, place in enumerate(places):
        where.setdefault(place, []).append(k)
    groups = list(where.values())
    rng.shuffle(groups)
    count = max(1, round(holdout * len(groups)))
    kept = sorted(k for group in groups[:count] for k in group)
    used = sorted(k for group in groups[count:] for k in group)
    robust = loss == "huber"
    scale = _size([numbers[k] for k in used], robust) or max(map(abs, numbers)) or 1.0
    fit = _Fit(
        active_kernels(),
        [places[k] for k in used],
        [numbers[k] / scale for k in used],
        [own[k] for k in used],
        shape,
        rng,
        robust,
    )
    tests = [places[k] for k in kept]
    goals = [numbers[k] / scale for k in kept]
    mean = math.fsum(own[k] for k in kept) / len(kept)
    roots = [math.sqrt(own[k] / mean) for k in kept]
    unit = _size([r * v for r, v in zip(roots, goals, strict=True)], robust) or 1.0

    @_equation("EQ-TEN-FIT-001")
    def missed() -> float:
        """Return the error at the entries that were kept back.

        References:
            [EQ-TEN-FIT-001].

        """
        found = fit.predicted(tests)
        gaps = [r * (p - q) for r, p, q in zip(roots, found, goals, strict=True)]
        return _size(gaps, robust) / unit

    change = math.inf

    @_equation("EQ-TEN-FIT-001")
    def accepted() -> bool:
        """Remove ranks that are not needed and look for other tables that fit.

        Returns:
            Whether the search can end. If a value of an index never occurs, another
            start cannot help.

        References:
            [EQ-TEN-FIT-001]. The fit is disturbed and repeated.

        """
        nonlocal change
        error = missed()
        if error > tolerance:
            return False
        state = fit.copy()
        if fit.reduce(10.0 * tolerance):
            fit.settle(20, tolerance, patient=True)
            if missed() > tolerance:
                fit.restore(state)
        change = fit.repeated(tolerance)
        return change <= 10.0 * tolerance or fit.unseen()

    uneven = max(own) > 10.0 * min(own)
    best = (missed(), fit.copy())
    history: list[float] = []
    poor = 0
    found = False
    for rank in range(1, max_rank + 1):
        # The best fit so far with one more direction, and new starts: least squares
        # with missing entries has local minima.
        trials: list[tuple[float, State]] = []
        for trial in range(starts + 1):
            if trial == 0 and rank == 1:
                fit.start_with_a_product()
            elif trial == 0:
                fit.restore(best[1])
                if not fit.grow(max_rank):
                    continue
            elif trial % 2 or rank == 1:
                fit.scatter(rank)
            else:
                fit.scatter(1)
                while max(fit.ranks) < rank:
                    fit.settle(15, tolerance)
                    if not fit.grow(rank):
                        break
            # Weights of very different size make local minima; they come last.
            fit.temper(0.0)
            fit.settle(30, tolerance)
            found = not uneven and accepted()
            trials.append((missed(), fit.copy()))
            if found:
                break
        fit.restore(min(trials, key=lambda t: t[0])[1] if trials else best[1])
        if not found:
            for power in (0.5, 1.0) if uneven else (1.0,):
                fit.temper(power)
                fit.settle(max_sweeps, tolerance, patient=True)
            found = accepted()
        error = missed()
        history.append(error)
        poor = 0 if error < 0.7 * best[0] else poor + 1
        if error < best[0] or found:
            best = (error, fit.copy())
        # Three ranks without a gain are enough, and so are fewer entries than twice
        # the number of unknowns.
        if found or poor > 2 or 2 * fit.unknowns() > len(used):
            break
    fit.restore(best[1])
    if not found:
        # Ranks that the fit does not need are removed, if the prediction stays good.
        if fit.reduce(max(10.0 * tolerance, best[0])):
            fit.settle(20, tolerance, patient=True)
            if missed() > max(tolerance, best[0]):
                fit.restore(best[1])
        change = fit.repeated(tolerance)
    error = missed()
    train = TensorTrain(fit.working().nested())
    gaps = [
        abs(p - v / scale) for p, v in zip(fit.predicted(places), numbers, strict=True)
    ]
    outliers: tuple[int, ...] = ()
    if robust:
        limit = max(5.0 * _size(gaps, True), 10.0 * tolerance)
        outliers = tuple(k for k, gap in enumerate(gaps) if gap > limit)
    return CompletedTrain(
        train=train.scaled(scale),
        fitted_error=fit.error(),
        holdout_error=error,
        tolerance=tolerance,
        converged=error <= tolerance
        and change <= 10.0 * tolerance
        and fit.determined(),
        sweeps=fit.sweeps,
        history=tuple(history),
        unknowns=fit.unknowns(),
        undetermined=tuple(fit.undetermined()),
        repeated_change=change,
        kept_back=count,
        outliers=outliers,
    )


@_equation("EQ-TEN-FIT-001")
def _checked(
    places: Sequence[tuple[int, ...]],
    values: Sequence[float],
    weights: Sequence[float],
    shape: Sequence[int],
    tolerance: float,
    holdout: float,
    loss: str,
) -> None:
    """Refuse data and options that have no meaning.

    Raises:
        ValueError: If something does not fit.

    References:
        [EQ-TEN-FIT-001]. No equation is evaluated.

    """
    if not len(places) == len(values) == len(weights) or len(places) < 4:
        raise ValueError("at least four entries with one value and weight are needed")
    if not shape or min(shape) < 1:
        raise ValueError("every index needs a positive length")
    if any(
        len(p) != len(shape)
        or any(not 0 <= i < n for i, n in zip(p, shape, strict=True))
        for p in places
    ):
        raise ValueError("an index does not fit the shape")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("the values must be finite")
    if any(not 0.0 < w < math.inf for w in weights):
        raise ValueError("the weights must be positive and finite")
    if not tolerance > 0.0 or not 0.0 < holdout <= 0.5:
        raise ValueError("tolerance must be positive, holdout between zero and 1/2")
    if loss not in ("squares", "huber"):
        raise ValueError('loss must be "squares" or "huber"')


@_equation("EQ-TEN-FIT-002")
def _size(values: Sequence[float], robust: bool) -> float:
    """Return the root of the mean square, or its estimate from the median.

    References:
        [EQ-TEN-FIT-002]. For normal values the median of the absolute values is
        0.6745 standard deviations.

    """
    if not robust:
        return math.hypot(*values) / math.sqrt(len(values))
    return sorted(map(abs, values))[len(values) // 2] / 0.6744897501960817


class _Fit:
    """The state of the alternating least-squares fit.

    References:
        [EQ-TEN-FIT-001].

    """

    @_equation("EQ-TEN-FIT-001")
    def __init__(
        self,
        kernels: Kernels,
        places: Sequence[tuple[int, ...]],
        values: Sequence[float],
        weights: Sequence[float],
        shape: Sequence[int],
        rng: random.Random,
        robust: bool,
    ) -> None:
        """Start with a constant table.

        References:
            [EQ-TEN-FIT-001].

        """
        self.kernels = kernels
        self.places = places
        self.values = list(values)
        self.given = list(weights)
        self.weights = list(weights)
        self.shape = list(shape)
        self.rng = rng
        self.robust = robust
        self.sweeps = 0
        self.damping = 1.0
        self.marks: dict[int, Block] = {}
        self.ranks = [1] * (len(shape) + 1)
        self.cores: list[Block] = [kernels.matrix([1.0] * n, 1) for n in shape]
        # For every index the entries in the order of its values, and the way back.
        self.groups: list[list[list[int]]] = []
        self.back: list[list[int]] = []
        for k, n in enumerate(shape):
            groups: list[list[int]] = [[] for _ in range(n)]
            for position, place in enumerate(places):
                groups[place[k]].append(position)
            joined = [p for group in groups for p in group]
            back = [0] * len(joined)
            for new, old in enumerate(joined):
                back[old] = new
            self.groups.append(groups)
            self.back.append(back)

    @_equation("EQ-TEN-FIT-001")
    def temper(self, power: float) -> None:
        """Use a power of the given weights, zero for equal ones.

        References:
            [EQ-TEN-FIT-001]. No equation is evaluated.

        """
        self.weights = [w**power for w in self.given]

    @_equation("EQ-TEN-FIT-001")
    def copy(self) -> State:
        """Return the cores and ranks.

        References:
            [EQ-TEN-FIT-001]. No equation is evaluated.

        """
        return list(self.cores), list(self.ranks)

    @_equation("EQ-TEN-FIT-001")
    def restore(self, state: State) -> None:
        """Go back to earlier cores.

        References:
            [EQ-TEN-FIT-001]. No equation is evaluated.

        """
        self.cores, self.ranks = list(state[0]), list(state[1])

    @_equation("EQ-TEN-FIT-001")
    def working(self) -> Working:
        """Return the train in blocks.

        References:
            [EQ-TEN-FIT-001]. No equation is evaluated.

        """
        return Working(self.kernels, list(self.cores), self.shape, self.ranks)

    @_equation("EQ-TEN-TT-001")
    def predicted(self, places: Sequence[tuple[int, ...]]) -> list[float]:
        """Return entries of the train.

        References:
            [EQ-TEN-TT-001].

        """
        kernels = self.kernels
        rows = kernels.matrix([1.0] * len(places), len(places))
        for k, n in enumerate(self.shape):
            groups: list[list[int]] = [[] for _ in range(n)]
            for position, place in enumerate(places):
                groups[place[k]].append(position)
            joined = [p for group in groups for p in group]
            back = [0] * len(joined)
            for new, old in enumerate(joined):
                back[old] = new
            rows = self._passed(k, rows, groups, back, False)
        return kernels.numbers(rows)

    @_equation("EQ-TEN-TT-001")
    def _slice(self, k: int, i: int) -> Block:
        """Return the matrix of a core for one value of its index.

        References:
            [EQ-TEN-TT-001]. No equation is evaluated.

        """
        kernels = self.kernels
        rows = kernels.folded(self.cores[k], self.ranks[k] * self.shape[k])
        n = self.shape[k]
        return kernels.taken(rows, [a * n + i for a in range(self.ranks[k])])

    @_equation("EQ-TEN-TT-001")
    def _passed(
        self,
        k: int,
        rows: Block,
        groups: Sequence[Sequence[int]],
        back: Sequence[int],
        from_right: bool,
    ) -> Block:
        """Multiply the row of every entry with its matrix of one core.

        References:
            [EQ-TEN-TT-001].

        """
        kernels = self.kernels
        total: Block | None = None
        for i, group in enumerate(groups):
            if not group:
                continue
            matrix = self._slice(k, i)
            if from_right:
                matrix = kernels.turned(matrix)
            part = kernels.product(kernels.taken(rows, group), matrix)
            total = part if total is None else kernels.above(total, part)
        return kernels.taken(total, back)

    @_equation("EQ-TEN-FIT-001")
    def error(self) -> float:
        """Return the weighted relative error at the entries that are used.

        References:
            [EQ-TEN-FIT-001].

        """
        found = self.predicted(self.places)
        weights = self._importance(
            [v - p for v, p in zip(self.values, found, strict=True)]
        )
        gap = math.fsum(
            w * (v - p) ** 2
            for w, v, p in zip(weights, self.values, found, strict=True)
        )
        size = math.fsum(w * v * v for w, v in zip(weights, self.values, strict=True))
        return math.sqrt(gap / size) if size else math.sqrt(gap)

    @_equation("EQ-TEN-FIT-002")
    def _importance(self, gaps: Sequence[float]) -> list[float]:
        """Return the weights, reduced for entries that do not fit.

        References:
            [EQ-TEN-FIT-002]. Huber's weights with the scale of the median.

        """
        if not self.robust:
            return self.weights
        scaled = [g * math.sqrt(w) for g, w in zip(gaps, self.weights, strict=True)]
        limit = 1.345 * _size(scaled, True) + 1e-15
        return [
            w * min(1.0, limit / abs(g)) if g else w
            for g, w in zip(scaled, self.weights, strict=True)
        ]

    @_equation("EQ-TEN-FIT-001")
    def settle(self, sweeps: int, goal: float, patient: bool = False) -> None:
        """Repeat until the fit does not improve any more.

        Small problems are solved for all cores together, larger ones core by core. A
        patient fit goes on through slow stretches, which weights of very different
        size can cause.

        References:
            [EQ-TEN-FIT-001].

        """
        joint = self.unknowns() <= (800 if self.kernels.name == "numpy" else 100)
        self.damping = 1.0
        before = [math.inf] * (10 if patient else 5)
        slow = 0.99 if patient else 0.9
        for _ in range(sweeps):
            if joint:
                self._joint_step()
            else:
                self._sweep()
            error = self.error()
            if error <= 0.01 * goal or error > slow * before[0]:
                break
            before = [*before[1:], error]

    @_equation("EQ-TEN-FIT-001")
    def start_with_a_product(self) -> None:
        """Start from the table of rank one that fits the logarithms best.

        For a table of rank one the logarithms of the absolute values are sums with
        one unknown per value of every index, and the signs are sums modulo two. Both
        are linear, so that there is no local minimum.

        References:
            [EQ-TEN-FIT-001].

        """
        kernels = self.kernels
        starts = [0]
        for n in self.shape:
            starts.append(starts[-1] + n)
        size = starts[-1]
        known = [k for k, v in enumerate(self.values) if v]
        rows = [
            [start + i for start, i in zip(starts, self.places[k], strict=False)]
            for k in known
        ]
        gram = [[1e-8 * float(a == b) for b in range(size)] for a in range(size)]
        side = [0.0] * size
        for k, row in zip(known, rows, strict=True):
            value = math.log(abs(self.values[k]))
            for a in row:
                side[a] += value
                for b in row:
                    gram[a][b] += 1.0
        solve = kernels.solver(kernels.matrix([v for row in gram for v in row], 1))
        logs = kernels.numbers(solve(kernels.matrix(side, 1)))
        # Signs: large entries first; an equation that contradicts them is skipped.
        pivots: dict[int, tuple[int, int]] = {}
        order = sorted(range(len(known)), key=lambda p: -abs(self.values[known[p]]))
        for p in order:
            mask = sum(1 << a for a in rows[p])
            bit = int(self.values[known[p]] < 0.0)
            while mask:
                top = mask.bit_length() - 1
                if top not in pivots:
                    pivots[top] = (mask, bit)
                    break
                mask, bit = mask ^ pivots[top][0], bit ^ pivots[top][1]
        negative = 0
        for top in sorted(pivots):
            mask, bit = pivots[top]
            others = (mask ^ (1 << top)) & negative
            if (others.bit_count() + bit) % 2:
                negative |= 1 << top
        self.ranks = [1] * (len(self.shape) + 1)
        self.cores = [
            kernels.matrix(
                [
                    math.exp(min(50.0, max(-50.0, logs[a])))
                    * (-1.0 if negative >> a & 1 else 1.0)
                    for a in range(starts[k], starts[k + 1])
                ],
                1,
            )
            for k in range(len(self.shape))
        ]

    @_equation("EQ-TEN-FIT-001")
    def scatter(self, rank: int) -> None:
        """Start again from random cores.

        References:
            [EQ-TEN-FIT-001]. No equation is evaluated.

        """
        d = len(self.shape)
        self.ranks = [1]
        for k in range(1, d):
            self.ranks.append(
                min(rank, math.prod(self.shape[:k]), math.prod(self.shape[k:]))
            )
        self.ranks.append(1)
        self.cores = [
            self.kernels.gaussian(
                self.rng, self.ranks[k], self.shape[k] * self.ranks[k + 1]
            )
            for k in range(d)
        ]

    @_equation("EQ-TEN-FIT-001")
    def _joint_step(self) -> None:
        """Improve all cores together by a damped Gauss-Newton step.

        The damping also takes care of the directions that change the cores but not the
        table.

        References:
            [EQ-TEN-FIT-001].

        """
        kernels, d = self.kernels, len(self.shape)
        self.sweeps += 1
        gaps = [
            v - p for v, p in zip(self.values, self.predicted(self.places), strict=True)
        ]
        roots = [math.sqrt(w) for w in self._importance(gaps)]
        size = math.hypot(*roots) or 1.0
        roots = [r / size for r in roots]
        count = len(roots)
        side = kernels.matrix([r * g for r, g in zip(roots, gaps, strict=True)], count)
        present = kernels.norm(side)
        self._balance()
        rights = [kernels.matrix([1.0] * count, count)] * (d + 1)
        for k in range(d - 1, 0, -1):
            rights[k] = self._passed(
                k, rights[k + 1], self.groups[k], self.back[k], True
            )
        left = kernels.matrix(roots, count)
        design: Block | None = None
        for k in range(d):
            own = kernels.faces(kernels.faces(left, self._marks(k)), rights[k + 1])
            design = own if design is None else kernels.beside(design, own)
            if k < d - 1:
                left = self._passed(k, left, self.groups[k], self.back[k], False)
        turned = kernels.turned(design)
        gram = kernels.numbers(kernels.product(turned, design))
        slope = kernels.turned(kernels.product(turned, side))
        total = kernels.size(slope)[1]
        mean = math.fsum(gram[a * total + a] for a in range(total)) / total or 1.0
        old = self.copy()
        for _ in range(12):
            damped = list(gram)
            for a in range(total):
                damped[a * total + a] += self.damping * mean
            step = kernels.solver(kernels.matrix(damped, 1))(slope)
            self._moved(old, kernels.numbers(step))
            found = self.predicted(self.places)
            rest = math.hypot(
                *(
                    r * (v - p)
                    for r, v, p in zip(roots, self.values, found, strict=True)
                )
            )
            if rest < present:
                self.damping = max(1e-13, 0.2 * self.damping)
                return
            self.damping *= 4.0
        self.restore(old)

    @_equation("EQ-TEN-FIT-001")
    def _moved(self, old: State, step: Sequence[float]) -> None:
        """Add a change to all cores.

        References:
            [EQ-TEN-FIT-001]. No equation of its own is evaluated.

        """
        kernels = self.kernels
        start = 0
        for k, core in enumerate(old[0]):
            rows, columns = kernels.size(core)
            part = kernels.matrix(step[start : start + rows * columns], rows)
            self.cores[k] = kernels.combined(core, 1.0, part)
            start += rows * columns

    @_equation("EQ-TEN-FIT-001")
    def _balance(self) -> None:
        """Give all cores the same norm; the table does not change.

        References:
            [EQ-TEN-FIT-001]. The factors have the product one.

        """
        kernels = self.kernels
        sizes = [kernels.norm(core) for core in self.cores]
        if min(sizes) > 0.0:
            mean = math.exp(math.fsum(map(math.log, sizes)) / len(sizes))
            self.cores = [
                kernels.scaled(core, mean / size)
                for core, size in zip(self.cores, sizes, strict=True)
            ]

    @_equation("EQ-TEN-FIT-001")
    def _marks(self, k: int) -> Block:
        """Return a matrix with a one at the value of index ``k`` of every entry.

        References:
            [EQ-TEN-FIT-001]. No equation is evaluated.

        """
        if k not in self.marks:
            n = self.shape[k]
            self.marks[k] = self.kernels.matrix(
                [float(place[k] == i) for place in self.places for i in range(n)],
                len(self.places),
            )
        return self.marks[k]

    @_equation("EQ-TEN-FIT-001")
    @_source("REF-GRASEDYCK-KLUGE-KRAMER-2015", where=None, relation="background")
    def _sweep(self) -> None:
        """Fit every core once from the left to the right, then back.

        References:
            [EQ-TEN-FIT-001], [REF-GRASEDYCK-KLUGE-KRAMER-2015].

        """
        kernels, d = self.kernels, len(self.shape)
        self.sweeps += 1
        gaps = [
            v - p for v, p in zip(self.values, self.predicted(self.places), strict=True)
        ]
        roots = [math.sqrt(w) for w in self._importance(gaps)]
        size = math.hypot(*roots) or 1.0
        roots = [r / size for r in roots]
        goal = kernels.matrix(
            [r * v for r, v in zip(roots, self.values, strict=True)], len(roots)
        )
        work = self.working()
        work.orthogonal_rows()
        self.cores, self.ranks = work.cores, work.ranks
        self.cores[0] = kernels.scaled(self.cores[0], math.ldexp(1.0, work.exponent))
        ones = kernels.matrix([1.0] * len(roots), len(roots))
        rights = [ones] * (d + 1)
        for k in range(d - 1, 0, -1):
            rights[k] = self._passed(
                k, rights[k + 1], self.groups[k], self.back[k], True
            )
        lefts = [kernels.matrix(roots, len(roots))] * (d + 1)
        for k in range(d):
            self._fit_core(k, lefts[k], rights[k + 1], goal)
            if k == d - 1:
                break
            q, r = kernels.qr(
                kernels.folded(self.cores[k], self.ranks[k] * self.shape[k])
            )
            self.cores[k] = kernels.folded(q, self.ranks[k])
            self.ranks[k + 1] = kernels.size(q)[1]
            self.cores[k + 1] = kernels.product(r, self.cores[k + 1])
            lefts[k + 1] = self._passed(
                k, lefts[k], self.groups[k], self.back[k], False
            )
        for k in range(d - 1, 0, -1):
            q, r = kernels.qr(kernels.turned(self.cores[k]))
            rows = self.ranks[k - 1] * self.shape[k - 1]
            carried = kernels.product(
                kernels.folded(self.cores[k - 1], rows), kernels.turned(r)
            )
            self.cores[k] = kernels.turned(q)
            self.ranks[k] = kernels.size(q)[1]
            self.cores[k - 1] = kernels.folded(carried, self.ranks[k - 1])
            rights[k] = self._passed(
                k, rights[k + 1], self.groups[k], self.back[k], True
            )
            self._fit_core(k - 1, lefts[k - 1], rights[k], goal)

    @_equation("EQ-TEN-FIT-001")
    def _fit_core(self, k: int, left: Block, right: Block, goal: Block) -> None:
        """Improve one core with the others fixed.

        References:
            [EQ-TEN-FIT-001]. The unknown is the change of the core, so that the small
            damping has no effect on the final values.

        """
        kernels = self.kernels
        before, after, n = self.ranks[k], self.ranks[k + 1], self.shape[k]
        size = before * after
        grams, sides = [], []
        changes = []
        for i in range(n):
            group = self.groups[k][i]
            changes.append(bool(group))
            if not group:
                grams += [float(a == b) for a in range(size) for b in range(size)]
                sides += [0.0] * size
                continue
            design = kernels.faces(
                kernels.taken(left, group), kernels.taken(right, group)
            )
            present = kernels.folded(self._slice(k, i), size)
            gap = kernels.combined(
                kernels.taken(goal, group), -1.0, kernels.product(design, present)
            )
            turned = kernels.turned(design)
            gram = kernels.numbers(kernels.product(turned, design))
            top = max(gram[a * size + a] for a in range(size)) or 1.0
            grams += [
                v / top + (1e-13 if p // size == p % size else 0.0)
                for p, v in enumerate(gram)
            ]
            side = kernels.numbers(kernels.product(turned, gap))
            sides += [v / top for v in side]
        solve = kernels.solver(kernels.matrix(grams, n))
        change = kernels.folded(solve(kernels.matrix(sides, n)), 1)
        # (n, before, after) becomes (before, n * after).
        moved = kernels.exchanged(change, 1, n, before, after)
        self.cores[k] = kernels.combined(
            self.cores[k], 1.0, kernels.folded(moved, before)
        )

    @_equation("EQ-TEN-FIT-001")
    def grow(self, max_rank: int) -> bool:
        """Add one direction to every bond that can have one more.

        References:
            [EQ-TEN-FIT-001]. The new directions are random and small.

        """
        kernels, d = self.kernels, len(self.shape)
        fresh = [1]
        for k in range(1, d):
            limit = min(max_rank, math.prod(self.shape[:k]), math.prod(self.shape[k:]))
            fresh.append(min(limit, self.ranks[k] + 1))
        fresh.append(1)
        if fresh == self.ranks:
            return False
        for k in range(d):
            before, after, n = self.ranks[k], self.ranks[k + 1], self.shape[k]
            block = self.cores[k]
            size = kernels.norm(block) / math.sqrt(before * n * after)
            if fresh[k + 1] > after:
                more = kernels.gaussian(self.rng, before * n, fresh[k + 1] - after)
                block = kernels.beside(
                    kernels.folded(block, before * n), kernels.scaled(more, 0.1 * size)
                )
                block = kernels.folded(block, before)
            if fresh[k] > before:
                more = kernels.gaussian(self.rng, fresh[k] - before, n * fresh[k + 1])
                block = kernels.above(block, kernels.scaled(more, 0.1 * size))
            self.cores[k] = block
        self.ranks = fresh
        return True

    @_equation("EQ-TEN-FIT-001")
    def unknowns(self) -> int:
        """Return the number of free parameters.

        References:
            [EQ-TEN-FIT-001]. The entries of the cores without the freedom of a change
            of basis at every bond.

        """
        total = sum(
            a * n * b
            for a, n, b in zip(self.ranks, self.shape, self.ranks[1:], strict=False)
        )
        return total - sum(r * r for r in self.ranks[1:-1])

    @_equation("EQ-TEN-FIT-001")
    def repeated(self, goal: float) -> float:
        """Disturb the cores, fit again, and return the relative change of the table.

        If a part of the table cannot be seen at any known entry, the second fit keeps
        what the disturbance has done to it. The first fit is restored.

        References:
            [EQ-TEN-FIT-001].

        """
        kernels = self.kernels
        state, sweeps = self.copy(), self.sweeps
        first = TensorTrain(self.working().nested())
        for k, core in enumerate(self.cores):
            rows, columns = kernels.size(core)
            size = kernels.norm(core) / math.sqrt(rows * columns)
            noise = kernels.gaussian(self.rng, rows, columns)
            self.cores[k] = kernels.combined(core, 0.03 * size, noise)
        self.settle(60, goal, patient=True)
        second = TensorTrain(self.working().nested())
        self.restore(state)
        self.sweeps = sweeps
        size = first.norm
        return (second - first).norm / size if size else math.inf

    @_equation("EQ-TEN-FIT-001")
    def unseen(self) -> bool:
        """Return whether some value of an index has no entry.

        References:
            [EQ-TEN-FIT-001]. No equation is evaluated.

        """
        return not all(group for groups in self.groups for group in groups)

    @_equation("EQ-TEN-FIT-001")
    def determined(self) -> bool:
        """Return whether there are enough entries for the unknowns.

        A train with many unknowns can predict the entries that were kept back and
        still be wrong where no entry is known.

        References:
            [EQ-TEN-FIT-001].

        """
        return len(self.values) >= 2 * self.unknowns() and not self.undetermined()

    @_equation("EQ-TEN-TT-002")
    def reduce(self, tolerance: float) -> bool:
        """Remove directions that contribute less than a tolerance.

        Returns:
            Whether a rank has changed.

        References:
            [EQ-TEN-TT-002].

        """
        work = self.working()
        work.orthogonal_rows()
        work.truncate(tolerance, None)
        if sum(work.ranks) >= sum(self.ranks):
            return False
        self.cores, self.ranks = work.cores, work.ranks
        self.cores[0] = self.kernels.scaled(
            self.cores[0], math.ldexp(1.0, work.exponent)
        )
        return True

    @_equation("EQ-TEN-FIT-001")
    def undetermined(self) -> list[tuple[int, int]]:
        """Return the values of indices with fewer entries than unknowns.

        References:
            [EQ-TEN-FIT-001].

        """
        return [
            (k, i)
            for k, groups in enumerate(self.groups)
            for i, group in enumerate(groups)
            if len(group) < self.ranks[k] * self.ranks[k + 1]
        ]
