"""Variance-reduced stochastic gradient methods for finite sums: SVRG and SAGA.

The objective is a finite sum ``f(x) = (1/n) sum_i f_i(x)`` whose components
are available one at a time through ``component(x, i) -> (loss_i, grad_i)``
with ``i`` in ``range(n)`` (the sample identifier). :func:`svrg_minimize`
runs the stochastic variance-reduced gradient method (an outer loop that takes
a full gradient at a snapshot and an inner loop that corrects a component
gradient with the snapshot component gradient) and :func:`saga_minimize` runs
SAGA (a table with one stored gradient per component and its running mean).
Both accept a box through ``bounds`` and then apply the Euclidean projection
after every step (the proximal form for the indicator of a box).

What is counted and reported. Every call of ``component`` is counted. The
result separates the evaluations of the optimizer (inner steps, snapshot full
gradients, the SAGA table initialization) from the evaluations of optional
monitoring passes (``monitor=True`` or a ``tolerance``), reports the number
of full-gradient passes and the memory held between steps in floats (SVRG: the
iterate, the snapshot and its full gradient, plus the chosen iterate with
``snapshot="random"``; SAGA: the table of ``n`` gradients plus its mean), and
the sample identifiers: a digest of the identifiers consumed and, on request,
the sequence. The identifiers of epoch ``e`` are addressed by
``(seed, e, position)`` through :func:`sample_ids`, in blocks of 256 draws from
child streams of the seed, so any slice can be reproduced by any worker and the
sequence does not depend on how the work is split.

What the result does and does not say. The run stops after a fixed number of
epochs (``status="max_iterations"``) unless ``tolerance`` is given. With a
``tolerance`` the full gradient mapping at an epoch boundary is evaluated
exactly (all components, exactly rounded sums, not an estimate); if its norm is
at most the tolerance the run stops with ``status="converged"``, which is a
deterministic statement about that point. Without a tolerance no stationarity
is certified and ``converged`` is ``False``. A component whose loss or gradient
is not finite is never dropped: it is counted and either raises
(``on_nonfinite="raise"``) or stops the run with ``status="nonfinite"``. The
failing identifier is reported, but a non-finite evaluation may come from the
data or from an iterate that has diverged, and the run does not decide which.
The reported ``x`` is the last iterate at which an evaluation was finite: when
the failing evaluation was made at an iterate produced by an inner step, that
step is undone (iterate, SAGA table and mean, counters and digest return to the
state before it); a failure in a boundary pass (snapshot or monitoring) or at
the start keeps the boundary iterate. A step that would make the iterate
non-finite is refused and the previous (finite) iterate is kept
(``failure_kind="iterate"``).

Convergence statements, as read in the papers (Johnson and Zhang, NIPS 2013,
Theorem 1 on p. 3; Defazio, Bach and Lacoste-Julien, arXiv:1407.0202v3,
Theorem 1 and Corollary 1 on pp. 7 and 8, Theorem 2 on p. 11). SVRG: Theorem 1
holds for the procedure with option II (the snapshot is the iterate ``w_t`` of a
uniformly drawn ``t`` in ``{0, ..., m - 1}``; ``snapshot="random"`` here), not
for option I (``snapshot="last"``, the default, which the authors use in
practice); every component is convex and ``L``-smooth in the sense of their
inequality (5), the average ``P`` is ``gamma``-strongly convex, eq. (6) (with
``L >= gamma >= 0``, as the paper states after (6); the signs of (5) and (6)
were confirmed on the rendered page, and (5) is read with the square, which
the printed inequality lacks), and
``alpha = 1 / (gamma eta (1 - 2 L eta) m) + 2 L eta / (1 - 2 L eta) < 1``; the
conclusion is ``E P(w_s) <= P(w*) + alpha**s (P(w_0) - P(w*))`` for the
snapshots. The theorem is for the unconstrained problem: with ``bounds`` the
step is a projected variant that no theorem read here covers (the proximal
SVRG of Xiao and Zhang was not read). SAGA: Theorem 1 (Corollary 1) needs
every ``f_i`` to be ``mu``-strongly convex with an ``L``-Lipschitz gradient and
the step ``1 / (2 (mu n + L))``, and gives
``E||x_k - x*||**2 <= (1 - mu / (2 (mu n + L)))**k [||x_0 - x*||**2 +
n / (mu n + L) (f(x_0) - <f'(x*), x_0 - x*> - f(x*))]`` per single step
``k``, also with a proximal term (so the box projection is covered). Strong
convexity of the average only is a remark on p. 2 (rate
``1 - mu / (6 (mu n + L))``, step ``1 / (3 (mu n + L))``) that the paper does
not prove; Theorem 2 (each ``f_i`` convex, step ``1 / (3 L)``) bounds the
objective gap of the averaged iterate by ``(4 n / k) [(2 L / n) ||x_0 - x*||**2
+ f(x_0) - <f'(x*), x_0 - x*> - f(x*)]``. Nothing here checks these hypotheses
for a given problem by :func:`svrg_minimize` or :func:`saga_minimize`.
:func:`svrg_theorem_check` and :func:`saga_theorem_check` do it on request:
the caller describes the problem (smoothness and strong-convexity constants,
step, inner-loop length, snapshot rule, box) and gets back either the
contraction factor of the theorem above with every hypothesis listed as met or
not, or the reasons the theorem does not apply. The statements of Theorem 2 and
of the remarks on p. 2 are not implemented. Whether a constant the caller
passes is true for the problem is the caller's responsibility; the functions
check only the arithmetic relations among them.

Experimental (unreleased; ADR-0437).

References:
    [EQ-OPT-VR-001], [EQ-OPT-VR-002], [EQ-OPT-SGD-002],
    [REF-JOHNSON-ZHANG-2013], [REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014].

"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_integer as _positive_int
from uncertis.core._checks import strict_positive_real as _positive_real
from uncertis.core.random_streams import RandomStream
from uncertis.numerics.optimize.convex.proximal import project_box
from uncertis.numerics.optimize.stochastic.adam import StochasticObjective
from uncertis.numerics.optimize.stochastic.sgd import box_gradient_mapping

__all__ = [
    "ConvergenceTheoremCheck",
    "TheoremHypothesis",
    "VarianceReducedResult",
    "saga_initial_quantity",
    "saga_minimize",
    "saga_theorem_check",
    "sample_ids",
    "svrg_minimize",
    "svrg_theorem_check",
    "uniform_component_objective",
]

ComponentFunction = Callable[[tuple[float, ...], int], tuple[float, Sequence[float]]]
Bounds = tuple[float | Sequence[float] | None, float | Sequence[float] | None]

_BLOCK = 256


@dataclass(frozen=True, slots=True)
class VarianceReducedResult:
    """Outcome of :func:`svrg_minimize` or :func:`saga_minimize`.

    Args:
        method: ``"svrg"`` or ``"saga"``.
        x: Reported parameters (the last valid iterate, see the module
            docstring; for SVRG with ``snapshot="random"`` the iterate chosen
            at the end of the last completed epoch).
        objective_trace: Full objective at the epoch boundaries ``0, 1, ...``
            reached while tracking was on (empty otherwise).
        gradient_mapping_trace: Euclidean norm of the full gradient mapping
            (``box_gradient_mapping`` with step 1; the gradient norm without a
            box) at the same boundaries.
        epochs_completed: Completed epochs.
        iterations: Completed inner steps.
        gradient_evaluations: Component calls of the optimizer (inner steps,
            snapshot full gradients, SAGA table initialization); monitoring
            passes are not included.
        full_gradient_passes: Optimizer passes over all ``n`` components.
        full_gradient_evaluations: Component calls inside those passes.
        monitoring_evaluations: Component calls of monitoring passes only.
        nonfinite_evaluations: Component calls whose loss or gradient was not
            finite (at most 1: the run stops or raises at the first).
        failed_sample_ids: Identifiers of those calls (the cause, data or a
            diverged iterate, is not decided).
        failure_kind: ``"none"``, ``"component"`` (a non-finite evaluation) or
            ``"iterate"`` (a step would have produced a non-finite iterate).
        failure_rate: ``nonfinite_evaluations`` over all component calls.
        table_floats: Floats held between steps by the method (SVRG:
            ``3 d``, ``4 d`` with ``snapshot="random"``; SAGA: ``(n + 1) d``).
            A full pass accumulates in ``O(d)`` memory (exact partial sums).
        projected_steps: Steps in which the projection moved the point.
        sample_id_digest: SHA-256 hex digest of the ``epoch:id`` pairs of the
            inner steps taken, in order.
        sample_ids: The identifiers of the inner steps taken, or ``None``
            unless ``record_ids=True``.
        gradient_table: SAGA only: the stored gradients at the end.
        table_mean: SAGA only: the running mean of the table kept by the method.
        table_mean_drift: SAGA only: largest coordinate difference between the
            running mean and the mean recomputed from the table.
        status: ``"converged"`` (stationarity certified at an epoch boundary),
            ``"max_iterations"`` or ``"nonfinite"``.
        stop_reason: Human-readable reason.
        converged: ``True`` only for ``status="converged"``.

    References:
        [EQ-OPT-VR-001], [EQ-OPT-VR-002].

    """

    method: str
    x: tuple[float, ...]
    objective_trace: tuple[float, ...]
    gradient_mapping_trace: tuple[float, ...]
    epochs_completed: int
    iterations: int
    gradient_evaluations: int
    full_gradient_passes: int
    full_gradient_evaluations: int
    monitoring_evaluations: int
    nonfinite_evaluations: int
    failed_sample_ids: tuple[int, ...]
    failure_kind: str
    failure_rate: float
    table_floats: int
    projected_steps: int
    sample_id_digest: str
    sample_ids: tuple[int, ...] | None
    gradient_table: tuple[tuple[float, ...], ...] | None
    table_mean: tuple[float, ...] | None
    table_mean_drift: float | None
    status: str
    stop_reason: str
    converged: bool


class _NonFiniteComponent(Exception):
    """Internal signal: a component returned a non-finite loss or gradient.

    References:
        No mathematical equation is evaluated.

    """

    @_equation("EQ-OPT-VR-001")
    def __init__(self, sample_id: int) -> None:
        """Store the identifier of the failing component.

        References:
            [EQ-OPT-VR-001]. No mathematical equation is evaluated.

        """
        super().__init__(sample_id)
        self.sample_id = sample_id


class _NonFiniteIterate(Exception):
    """Internal signal: a step would have produced a non-finite iterate.

    References:
        [EQ-OPT-VR-001]. No mathematical equation is evaluated.

    """


class _ExactSum:
    """Streaming exactly rounded sum (Shewchuk partials, as in ``math.fsum``).

    The partial sums are non-overlapping floats; their number stays small, so a
    sum over ``n`` terms needs ``O(1)`` memory and its value is the correctly
    rounded sum, the same as ``math.fsum`` of all the terms.

    References:
        [EQ-OPT-VR-001]. No mathematical equation is evaluated.

    """

    __slots__ = ("partials",)

    @_equation("EQ-OPT-VR-001")
    def __init__(self) -> None:
        """Start with the empty sum.

        References:
            [EQ-OPT-VR-001]. No mathematical equation is evaluated.

        """
        self.partials: list[float] = []

    @_equation("EQ-OPT-VR-001")
    def add(self, value: float) -> None:
        """Add one finite float exactly.

        Args:
            value: Finite float.

        References:
            [EQ-OPT-VR-001]. No mathematical equation is evaluated.

        """
        x = value
        i = 0
        for y in self.partials:
            if abs(x) < abs(y):
                x, y = y, x
            high = x + y
            low = y - (high - x)
            if low:
                self.partials[i] = low
                i += 1
            x = high
        self.partials[i:] = [x]

    @_equation("EQ-OPT-VR-001")
    def value(self) -> float:
        """Return the correctly rounded value of the sum.

        Returns:
            The sum as a float.

        References:
            [EQ-OPT-VR-001]. No mathematical equation is evaluated.

        """
        return math.fsum(self.partials)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _start_vector(x0: Sequence[float]) -> list[float]:
    """Return a non-empty finite start as a list of floats.

    Args:
        x0: Candidate start.

    Returns:
        The entries as floats.

    Raises:
        ValueError: If it is empty or has a non-finite entry.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].
        No mathematical equation is evaluated.

    """
    out = [float(v) for v in x0]
    if not out or not all(math.isfinite(v) for v in out):
        raise ValueError("x0 must be a non-empty finite vector")
    return out


@_source("REF-STEELE-LEA-FLOOD-2014", where=None, relation="background")
def _resolve_stream(seed: int | RandomStream) -> RandomStream:
    """Return ``seed`` as a stream.

    Args:
        seed: Integer seed or stream.

    Returns:
        The stream.

    References:
        [REF-STEELE-LEA-FLOOD-2014]. No mathematical equation is evaluated.

    """
    return seed if isinstance(seed, RandomStream) else RandomStream(seed)


@_source("REF-STEELE-LEA-FLOOD-2014", where=None, relation="background")
@_scientific_method(
    "uncertis.sample_ids", operation="stats.sample.epoch_component_identifiers"
)
def sample_ids(
    n: int,
    seed: int | RandomStream,
    epoch: int,
    start: int,
    count: int,
) -> tuple[int, ...]:
    """Return ``count`` sample identifiers of one epoch from position ``start``.

    The draws of epoch ``e`` are arranged in blocks of 256: block ``b`` is
    ``randrange(n)`` called 256 times on the generator of the stream
    ``child("variance_reduced", "ids", e, b)`` of the seed. A slice therefore
    needs only the blocks it touches and equals the same slice of any longer
    request, whoever computes it (a design choice of this module).

    Args:
        n: Number of components.
        seed: Integer seed or :class:`RandomStream`.
        epoch: Non-negative epoch number.
        start: Non-negative first position.
        count: Non-negative number of identifiers.

    Returns:
        Identifiers in ``range(n)``.

    Raises:
        ValueError: For an invalid argument.

    References:
        [REF-STEELE-LEA-FLOOD-2014]. No mathematical equation is evaluated.

    """
    stream = _resolve_stream(seed)
    n = _positive_int(n, "n")
    for name, value in (("epoch", epoch), ("start", start), ("count", count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if count == 0:
        return ()
    root = stream.child("variance_reduced", "ids", epoch)
    out: list[int] = []
    stop = start + count
    for block in range(start // _BLOCK, (stop - 1) // _BLOCK + 1):
        rng = root.child(block).generator()
        draws = [rng.randrange(n) for _ in range(_BLOCK)]
        low = max(start, block * _BLOCK) - block * _BLOCK
        high = min(stop, (block + 1) * _BLOCK) - block * _BLOCK
        out.extend(draws[low:high])
    return tuple(out)


@_equation("EQ-OPT-SGD-001")
@_scientific_method(
    "uncertis.uniform_component_objective",
    operation="stats.optimization.component_sampled_objective",
)
def uniform_component_objective(
    component: ComponentFunction, n: int
) -> StochasticObjective:
    """Return a one-sample stochastic objective over the components.

    The returned function draws one component identifier uniformly from the
    child stream ``("component",)`` it is given and returns that component's
    loss and gradient: an unbiased estimate of the finite-sum loss and gradient
    [EQ-OPT-SGD-001]. It lets :func:`~uncertis.numerics.optimize.sgd_minimize` run on
    the same finite sum, one component gradient per iteration, so budgets can
    be compared in component evaluations.

    Args:
        component: ``(x, i) -> (loss_i, grad_i)``.
        n: Number of components.

    Returns:
        ``(x, stream) -> (loss, gradient)``.

    Raises:
        ValueError: If ``n`` is not a positive integer.

    References:
        [EQ-OPT-SGD-001].

    """
    count = _positive_int(n, "n")

    def draw(
        x: tuple[float, ...], stream: RandomStream
    ) -> tuple[float, Sequence[float]]:
        """Evaluate one uniformly drawn component.

        References:
            [EQ-OPT-SGD-001].

        """
        index = stream.child("component").generator().randrange(count)
        return component(x, index)

    return draw


class _Run:
    """Shared bookkeeping of one run: counts, tracking and projection.

    References:
        [EQ-OPT-VR-001], [EQ-OPT-VR-002].

    """

    @_equation("EQ-OPT-VR-001")
    def __init__(
        self,
        component: ComponentFunction,
        n: int,
        dimension: int,
        bounds: Bounds | None,
        tolerance: float | None,
        monitor: bool,
        record_ids: bool,
    ) -> None:
        """Set the counters and validate feasibility handling.

        References:
            [EQ-OPT-VR-001]. No further equation is evaluated.

        """
        self.component = component
        self.n = n
        self.dimension = dimension
        self.bounds = bounds
        self.tolerance = tolerance
        self.track = monitor or tolerance is not None
        self.calls = 0
        self.monitor_calls = 0
        self.full_passes = 0
        self.full_calls = 0
        self.failed: list[int] = []
        self.projected = 0
        self.step_projected0 = 0
        self.iterations = 0
        self.undo: tuple[Any, int, int, Any] | None = None
        self.validated = True
        self.digest = hashlib.sha256()
        self.ids: list[int] | None = [] if record_ids else None
        self.objective: list[float] = []
        self.mapping: list[float] = []

    @_equation("EQ-OPT-VR-001")
    def evaluate(
        self, x: Sequence[float], index: int, *, monitoring: bool = False
    ) -> tuple[float, list[float]]:
        """Call one component, count it and refuse a non-finite result.

        Args:
            x: Point.
            index: Component identifier.
            monitoring: Count the call as a monitoring evaluation.

        Returns:
            ``(loss, gradient)``.

        Raises:
            ValueError: For a gradient of the wrong length.
            _NonFiniteComponent: For a non-finite loss or gradient (counted).

        References:
            [EQ-OPT-VR-001]. No further equation is evaluated.

        """
        loss_raw, grad_raw = self.component(tuple(x), index)
        self.calls += 1
        if monitoring:
            self.monitor_calls += 1
        gradient = [float(g) for g in grad_raw]
        if len(gradient) != self.dimension:
            raise ValueError("gradient length does not match the parameters")
        loss = float(loss_raw)
        if not math.isfinite(loss) or not all(math.isfinite(g) for g in gradient):
            self.failed.append(index)
            raise _NonFiniteComponent(index)
        return loss, gradient

    @_equation("EQ-OPT-VR-001")
    def full_pass(
        self,
        x: Sequence[float],
        *,
        monitoring: bool,
        table: list[list[float]] | None = None,
    ) -> tuple[float, list[float]]:
        """Evaluate every component at ``x``: mean loss and mean gradient.

        Args:
            x: Point.
            monitoring: Count the calls as monitoring evaluations.
            table: If given, receives each component gradient (SAGA).

        Returns:
            Mean loss and mean gradient (exactly rounded sums, accumulated in
            ``O(d)`` memory; only the optional ``table`` grows with ``n``).

        References:
            [EQ-OPT-VR-001]. No further equation is evaluated.

        """
        self.undo = None
        loss_sum = _ExactSum()
        grad_sums = [_ExactSum() for _ in range(self.dimension)]
        for index in range(self.n):
            loss, gradient = self.evaluate(x, index, monitoring=monitoring)
            loss_sum.add(loss)
            for acc, value in zip(grad_sums, gradient, strict=True):
                acc.add(value)
            if table is not None:
                table.append(gradient)
        if not monitoring:
            self.full_passes += 1
            self.full_calls += self.n
        return loss_sum.value() / self.n, [acc.value() / self.n for acc in grad_sums]

    @_equation("EQ-OPT-SGD-002")
    def mapping_norm(self, x: Sequence[float], gradient: Sequence[float]) -> float:
        """Return the norm of the (box) gradient mapping with step 1.

        References:
            [EQ-OPT-SGD-002].

        """
        if self.bounds is None:
            return math.hypot(*gradient)
        lower, upper = self.bounds
        return math.hypot(*box_gradient_mapping(x, gradient, lower, upper, step=1.0))

    @_equation("EQ-OPT-SGD-002")
    def record(
        self, x: Sequence[float], loss: float, gradient: Sequence[float]
    ) -> bool:
        """Record one boundary and report whether the tolerance is met.

        References:
            [EQ-OPT-SGD-002].

        """
        norm = self.mapping_norm(x, gradient)
        self.objective.append(loss)
        self.mapping.append(norm)
        return self.tolerance is not None and norm <= self.tolerance

    @_equation("EQ-OPT-VR-001")
    def step(self, point: Sequence[float], direction: Sequence[float]) -> list[float]:
        """Return ``P(point - direction)`` and count a moved projection.

        Raises:
            _NonFiniteIterate: If the unprojected point is not finite (nothing
                is counted or changed in that case).

        References:
            [EQ-OPT-VR-001]. No further equation is evaluated.

        """
        trial = [p - d for p, d in zip(point, direction, strict=True)]
        if not all(math.isfinite(v) for v in trial):
            raise _NonFiniteIterate
        self.step_projected0 = self.projected
        if self.bounds is None:
            return trial
        moved = [float(v) for v in project_box(trial, *self.bounds)]
        if moved != trial:
            self.projected += 1
        return moved

    @_equation("EQ-OPT-VR-001")
    def commit(self, epoch: int, index: int, payload: Any) -> None:
        """Record one completed inner step and keep what is needed to undo it.

        Args:
            epoch: Epoch number.
            index: Identifier drawn for the step.
            payload: State before the step, returned by :meth:`rollback`.

        References:
            [EQ-OPT-VR-001]. No mathematical equation is evaluated.

        """
        self.undo = (
            self.digest.copy(),
            self.step_projected0,
            0 if self.ids is None else len(self.ids),
            payload,
        )
        self.validated = False
        self.digest.update(f"{epoch}:{index};".encode("ascii"))
        if self.ids is not None:
            self.ids.append(index)
        self.iterations += 1

    @_equation("EQ-OPT-VR-001")
    def rollback(self) -> Any | None:
        """Undo the last committed step if the iterate it made was not validated.

        Returns:
            The payload given to :meth:`commit`, or ``None`` when there is
            nothing to undo (no step since the last full pass, or an
            evaluation at the current iterate already succeeded).

        References:
            [EQ-OPT-VR-001]. No mathematical equation is evaluated.

        """
        if self.undo is None or self.validated:
            return None
        digest, projected, id_count, payload = self.undo
        self.digest = digest
        self.projected = projected
        if self.ids is not None:
            del self.ids[id_count:]
        self.iterations -= 1
        self.undo = None
        return payload


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _validate(
    n: int,
    x0: Sequence[float],
    step_size: float,
    epochs: int,
    steps_per_epoch: int,
    bounds: Bounds | None,
    tolerance: float | None,
    on_nonfinite: str,
) -> list[float]:
    """Validate the arguments common to both methods.

    Returns:
        The start as a list.

    Raises:
        ValueError: For an invalid setting or an infeasible start.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].
        No mathematical equation is evaluated.

    """
    _positive_int(n, "n")
    _positive_int(epochs, "epochs")
    _positive_int(steps_per_epoch, "steps_per_epoch")
    if not math.isfinite(step_size) or step_size <= 0.0:
        raise ValueError("step_size must be positive and finite")
    if tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0.0):
        raise ValueError("tolerance must be non-negative and finite")
    if on_nonfinite not in ("raise", "stop"):
        raise ValueError("on_nonfinite must be 'raise' or 'stop'")
    x = _start_vector(x0)
    if bounds is not None:
        feasible = [float(v) for v in project_box(x, *bounds)]
        if feasible != x:
            raise ValueError("x0 must lie in the box")
    return x


@_equation("EQ-OPT-VR-001")
@_equation("EQ-OPT-VR-002")
def _finish(
    run: _Run,
    method: str,
    x: Sequence[float],
    epochs_completed: int,
    status: str,
    reason: str,
    *,
    table: list[list[float]] | None = None,
    mean: Sequence[float] | None = None,
    floats: int,
    kind: str = "none",
) -> VarianceReducedResult:
    """Assemble the result from the run state.

    References:
        [EQ-OPT-VR-001], [EQ-OPT-VR-002].

    """
    drift: float | None = None
    stored: tuple[tuple[float, ...], ...] | None = None
    if table is not None and mean is not None and len(table) == run.n:
        stored = tuple(tuple(row) for row in table)
        drift = max(
            abs(mean[j] - math.fsum(row[j] for row in table) / run.n)
            for j in range(run.dimension)
        )
    return VarianceReducedResult(
        method=method,
        x=tuple(x),
        objective_trace=tuple(run.objective),
        gradient_mapping_trace=tuple(run.mapping),
        epochs_completed=epochs_completed,
        iterations=run.iterations,
        gradient_evaluations=run.calls - run.monitor_calls,
        full_gradient_passes=run.full_passes,
        full_gradient_evaluations=run.full_calls,
        monitoring_evaluations=run.monitor_calls,
        nonfinite_evaluations=len(run.failed),
        failed_sample_ids=tuple(run.failed),
        failure_kind=kind,
        failure_rate=len(run.failed) / run.calls if run.calls else 0.0,
        table_floats=floats,
        projected_steps=run.projected,
        sample_id_digest=run.digest.hexdigest(),
        sample_ids=None if run.ids is None else tuple(run.ids),
        gradient_table=stored,
        table_mean=None if stored is None or mean is None else tuple(mean),
        table_mean_drift=drift,
        status=status,
        stop_reason=reason,
        converged=status == "converged",
    )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _failure(
    failure: Exception, on_nonfinite: str, rolled_back: bool
) -> tuple[str, str]:
    """Turn a non-finite signal into ``(failure_kind, stop_reason)`` or raise.

    Args:
        failure: ``_NonFiniteComponent`` or ``_NonFiniteIterate``.
        on_nonfinite: ``"raise"`` or ``"stop"``.
        rolled_back: Whether the last inner step was undone.

    Returns:
        The failure kind and the reason text.

    Raises:
        ValueError: With ``on_nonfinite="raise"``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].
        No mathematical equation is evaluated.

    """
    if isinstance(failure, _NonFiniteComponent):
        text = f"non-finite loss or gradient of sample {failure.sample_id}"
        if on_nonfinite == "raise":
            raise ValueError(text) from None
        where = (
            "the last inner step was undone and the reported iterate is the last "
            "one with a finite evaluation"
            if rolled_back
            else "the reported iterate is the point of the last completed boundary "
            "or step"
        )
        return "component", (
            f"{text} (the data or a diverged iterate may be the cause; {where})"
        )
    text = "a step would make the iterate non-finite; the previous iterate is kept"
    if on_nonfinite == "raise":
        raise ValueError(text) from None
    return "iterate", text


@_equation("EQ-OPT-SGD-002")
@_equation("EQ-OPT-VR-001")
@_source("REF-JOHNSON-ZHANG-2013", where="Figure 1, Theorem 1", relation="background")
@_scientific_method(
    "uncertis.svrg_minimize",
    operation="stats.optimization.variance_reduced_minimization",
)
def svrg_minimize(
    component: ComponentFunction,
    n: int,
    x0: Sequence[float],
    *,
    step_size: float,
    epochs: int,
    steps_per_epoch: int | None = None,
    snapshot: str = "last",
    bounds: Bounds | None = None,
    tolerance: float | None = None,
    monitor: bool = False,
    record_ids: bool = False,
    on_nonfinite: str = "raise",
    seed: int | RandomStream = 0,
) -> VarianceReducedResult:
    """Minimize ``(1/n) sum_i f_i`` by SVRG with an optional box projection.

    Epoch ``s = 0, 1, ...``: take the snapshot ``w`` at the current point and
    its full gradient ``mu = (1/n) sum_i grad f_i(w)`` (``n`` component
    evaluations); then for ``t = 1, ..., m`` draw an identifier ``i_t``
    (:func:`sample_ids`) and set
    ``x <- P(x - eta (grad f_i(x) - grad f_i(w) + mu))``, two component
    evaluations per step [EQ-OPT-VR-001]. The correction has mean zero over
    ``i_t``, so the direction is an unbiased estimate of the full gradient
    whose variance vanishes as both ``x`` and ``w`` approach a minimizer.
    The next snapshot is the last iterate ``w_m`` (``snapshot="last"``, option I
    of Johnson and Zhang, Figure 1) or the iterate ``w_t`` of a step ``t``
    drawn uniformly in ``{0, ..., m - 1}`` before the epoch
    (``snapshot="random"``, option II, the option their Theorem 1 covers);
    ``t = 0`` keeps the snapshot of the epoch.

    Args:
        component: ``(x, i) -> (loss_i, grad_i)`` for ``i`` in ``range(n)``.
        n: Number of components.
        x0: Finite start; inside the box when ``bounds`` is given.
        step_size: Required positive step ``eta`` (there is no default: the
            admissible range depends on the smoothness constant).
        epochs: Positive number of epochs.
        steps_per_epoch: Inner steps ``m`` (default ``2 n``).
        snapshot: ``"last"`` or ``"random"``.
        bounds: Optional ``(lower, upper)`` box.
        tolerance: If given, stop with status ``"converged"`` when the full
            gradient mapping at an epoch boundary has norm at most this value
            (tracking is then on).
        monitor: Track the full objective and gradient mapping at every
            epoch boundary. The snapshot pass supplies the boundaries
            ``0 .. epochs - 1`` at no extra cost; the last boundary costs one
            extra pass counted as monitoring.
        record_ids: Keep the identifiers in the result.
        on_nonfinite: ``"raise"`` or ``"stop"`` (see the module docstring).
        seed: Integer seed or :class:`RandomStream`.

    Returns:
        :class:`VarianceReducedResult`.

    Raises:
        ValueError: For invalid settings, an infeasible start, a gradient of
            the wrong length, or a non-finite component with
            ``on_nonfinite="raise"``.

    Equation:
        [EQ-OPT-VR-001].

    References:
        [EQ-OPT-VR-001], [EQ-OPT-SGD-002], [REF-JOHNSON-ZHANG-2013].

    """
    count = _positive_int(n, "n")
    m = 2 * count if steps_per_epoch is None else steps_per_epoch
    if snapshot not in ("last", "random"):
        raise ValueError("snapshot must be 'last' or 'random'")
    x = _validate(n, x0, step_size, epochs, m, bounds, tolerance, on_nonfinite)
    stream = _resolve_stream(seed)
    run = _Run(component, n, len(x), bounds, tolerance, monitor, record_ids)
    epochs_done = 0
    status = "max_iterations"
    reason = "epoch budget spent"
    floats = (4 if snapshot == "random" else 3) * len(x)
    kind = "none"
    try:
        for epoch in range(epochs):
            loss, mu = run.full_pass(x, monitoring=False)
            if run.track and run.record(x, loss, mu):
                status = "converged"
                reason = f"gradient mapping norm <= tolerance at boundary {epoch}"
                break
            anchor = list(x)
            ids = sample_ids(n, stream, epoch, 0, m)
            pick = (
                stream.child("variance_reduced", "snapshot", epoch)
                .generator()
                .randrange(m)
                if snapshot == "random"
                else m
            )
            chosen = list(x)
            for t in range(1, m + 1):
                index = ids[t - 1]
                _, g_now = run.evaluate(x, index)
                run.validated = True
                _, g_old = run.evaluate(anchor, index)
                direction = [
                    step_size * (a - b + c)
                    for a, b, c in zip(g_now, g_old, mu, strict=True)
                ]
                x_new = run.step(x, direction)
                run.commit(epoch, index, x)
                x = x_new
                if t == pick:
                    chosen = list(x)
            x = chosen
            epochs_done += 1
        else:
            if run.track:
                loss, grad = run.full_pass(x, monitoring=True)
                if run.record(x, loss, grad):
                    status = "converged"
                    reason = f"gradient mapping norm <= tolerance at boundary {epochs}"
    except (_NonFiniteComponent, _NonFiniteIterate) as failure:
        previous = run.rollback() if isinstance(failure, _NonFiniteComponent) else None
        if previous is not None:
            x = previous
        kind, reason = _failure(failure, on_nonfinite, previous is not None)
        status = "nonfinite"
    return _finish(
        run, "svrg", x, epochs_done, status, reason, floats=floats, kind=kind
    )


@_equation("EQ-OPT-SGD-002")
@_equation("EQ-OPT-VR-002")
@_source(
    "REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014",
    where="Section 2, Theorem 1, Corollary 1, Theorem 2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.saga_minimize",
    operation="stats.optimization.variance_reduced_minimization",
)
def saga_minimize(
    component: ComponentFunction,
    n: int,
    x0: Sequence[float],
    *,
    step_size: float,
    epochs: int,
    steps_per_epoch: int | None = None,
    bounds: Bounds | None = None,
    tolerance: float | None = None,
    monitor: bool = False,
    record_ids: bool = False,
    on_nonfinite: str = "raise",
    seed: int | RandomStream = 0,
) -> VarianceReducedResult:
    """Minimize ``(1/n) sum_i f_i`` by SAGA with an optional box projection.

    The table ``phi_i = grad f_i(x0)`` and its mean ``a`` are initialized with
    one pass over the components (``n`` evaluations, counted as a full-gradient
    pass). Each step draws ``j`` (:func:`sample_ids`), evaluates
    ``g = grad f_j(x)`` and sets ``x <- P(x - gamma (g - phi_j + a))``, then
    ``a <- a + (g - phi_j) / n`` and ``phi_j <- g`` [EQ-OPT-VR-002]. One
    component evaluation per step; memory is ``(n + 1) d`` floats. The
    direction is unbiased for the full gradient because the table is fixed
    before ``j`` is drawn, so ``E_j[phi_j] = a`` (Defazio, Bach and
    Lacoste-Julien, Section 3). An epoch is
    ``steps_per_epoch`` steps (default ``n``).

    Args:
        component: ``(x, i) -> (loss_i, grad_i)`` for ``i`` in ``range(n)``.
        n: Number of components.
        x0: Finite start; inside the box when ``bounds`` is given.
        step_size: Required positive step ``gamma``.
        epochs: Positive number of epochs.
        steps_per_epoch: Steps per epoch (default ``n``).
        bounds: Optional ``(lower, upper)`` box.
        tolerance: If given, stop with status ``"converged"`` when the full
            gradient mapping at an epoch boundary has norm at most this value
            (tracking is then on; every boundary costs ``n`` monitoring
            evaluations because the table is stale).
        monitor: Track the full objective and gradient mapping at every
            epoch boundary (``n`` monitoring evaluations each).
        record_ids: Keep the identifiers in the result.
        on_nonfinite: ``"raise"`` or ``"stop"`` (see the module docstring).
        seed: Integer seed or :class:`RandomStream`.

    Returns:
        :class:`VarianceReducedResult` with the final table and the drift of
        the running mean.

    Raises:
        ValueError: For invalid settings, an infeasible start, a gradient of
            the wrong length, or a non-finite component with
            ``on_nonfinite="raise"``.

    Equation:
        [EQ-OPT-VR-002].

    References:
        [EQ-OPT-VR-002], [EQ-OPT-SGD-002], [REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014].

    """
    count = _positive_int(n, "n")
    m = count if steps_per_epoch is None else steps_per_epoch
    x = _validate(n, x0, step_size, epochs, m, bounds, tolerance, on_nonfinite)
    stream = _resolve_stream(seed)
    run = _Run(component, n, len(x), bounds, tolerance, monitor, record_ids)
    table: list[list[float]] = []
    mean = [0.0] * len(x)
    epochs_done = 0
    status = "max_iterations"
    reason = "epoch budget spent"
    floats = (n + 1) * len(x)
    kind = "none"
    try:
        _, mean = run.full_pass(x, monitoring=False, table=table)
        for epoch in range(epochs + 1):
            if run.track:
                loss, grad = run.full_pass(x, monitoring=True)
                if run.record(x, loss, grad):
                    status = "converged"
                    reason = f"gradient mapping norm <= tolerance at boundary {epoch}"
                    break
            if epoch == epochs:
                break
            ids = sample_ids(n, stream, epoch, 0, m)
            for index in ids:
                _, g_new = run.evaluate(x, index)
                run.validated = True
                old = table[index]
                delta = [a - b for a, b in zip(g_new, old, strict=True)]
                direction = [
                    step_size * (d + a) for d, a in zip(delta, mean, strict=True)
                ]
                x_new = run.step(x, direction)
                run.commit(epoch, index, (x, mean, index, old))
                x = x_new
                mean = [a + d / n for a, d in zip(mean, delta, strict=True)]
                table[index] = g_new
            epochs_done += 1
    except (_NonFiniteComponent, _NonFiniteIterate) as failure:
        previous = run.rollback() if isinstance(failure, _NonFiniteComponent) else None
        if previous is not None:
            x, mean, index, row = previous
            table[index] = row
        kind, reason = _failure(failure, on_nonfinite, previous is not None)
        status = "nonfinite"
    epochs_done = run.iterations // m
    return _finish(
        run,
        "saga",
        x,
        epochs_done,
        status,
        reason,
        table=table,
        mean=mean,
        floats=floats,
        kind=kind,
    )


@dataclass(frozen=True, slots=True)
class TheoremHypothesis:
    """One hypothesis of a convergence theorem and whether it is met.

    Args:
        name: Short name of the hypothesis.
        satisfied: Whether the declared setting meets it.
        detail: The relation that was checked, with the numbers used.

    References:
        [EQ-OPT-VR-001], [EQ-OPT-VR-002].

    """

    name: str
    satisfied: bool
    detail: str


@dataclass(frozen=True, slots=True)
class ConvergenceTheoremCheck:
    """Outcome of :func:`svrg_theorem_check` or :func:`saga_theorem_check`.

    Args:
        method: ``"svrg"`` or ``"saga"``.
        theorem: The statement that was checked, with its source.
        applies: ``True`` only if every hypothesis is met.
        factor: The contraction factor of the theorem when it applies
            (``alpha`` per stage of ``m`` inner steps for SVRG, option II;
            ``1 - mu / (2 (mu n + L))`` per single step for SAGA), else
            ``None``.
        unit: ``"stage"`` or ``"step"``: what one power of ``factor`` counts.
        quantity: What the theorem bounds, in words.
        hypotheses: Every hypothesis with its verdict.
        reasons: The unmet hypotheses, as text (empty when the theorem
            applies).

    References:
        [EQ-OPT-VR-001], [EQ-OPT-VR-002].

    """

    method: str
    theorem: str
    applies: bool
    factor: float | None
    unit: str
    quantity: str
    hypotheses: tuple[TheoremHypothesis, ...]
    reasons: tuple[str, ...]

    @_equation("EQ-OPT-VR-001")
    @_equation("EQ-OPT-VR-002")
    def bound(self, units: int, initial: float) -> float:
        """Return ``factor ** units * initial``, the theorem's bound.

        For SVRG ``initial`` is ``P(w_0) - P(w*)`` and ``units`` the number of
        stages (epochs of ``steps_per_epoch`` inner steps); the bound is on
        ``E P(w_s) - P(w*)``. For SAGA ``initial`` is the value of
        :func:`saga_initial_quantity` and ``units`` the number of single
        steps; the bound is on ``E ||x_k - x*||**2``.

        Args:
            units: Non-negative integer count of ``unit``.
            initial: Non-negative initial quantity.

        Returns:
            The bound.

        Raises:
            ValueError: If the theorem does not apply, or for an invalid
                count or initial quantity.

        References:
            [EQ-OPT-VR-001], [EQ-OPT-VR-002].

        """
        if not self.applies or self.factor is None:
            raise ValueError("the theorem does not apply: " + "; ".join(self.reasons))
        if isinstance(units, bool) or not isinstance(units, int) or units < 0:
            raise ValueError("units must be a non-negative integer")
        if not math.isfinite(initial) or initial < 0.0:
            raise ValueError("initial must be finite and non-negative")
        return self.factor**units * initial


@_equation("EQ-OPT-VR-001")
@_equation("EQ-OPT-VR-002")
def _verdict(
    method: str,
    theorem: str,
    quantity: str,
    unit: str,
    hypotheses: list[TheoremHypothesis],
    factor: float,
) -> ConvergenceTheoremCheck:
    """Assemble the check result from the hypothesis list.

    References:
        [EQ-OPT-VR-001], [EQ-OPT-VR-002]. No mathematical equation is evaluated.

    """
    unmet = tuple(f"{h.name}: {h.detail}" for h in hypotheses if not h.satisfied)
    ok = not unmet
    return ConvergenceTheoremCheck(
        method=method,
        theorem=theorem,
        applies=ok,
        factor=factor if ok else None,
        unit=unit,
        quantity=quantity,
        hypotheses=tuple(hypotheses),
        reasons=unmet,
    )


@_equation("EQ-OPT-VR-001")
@_source("REF-JOHNSON-ZHANG-2013", where="Figure 1, Theorem 1", relation="background")
@_scientific_method(
    "uncertis.svrg_theorem_check",
    operation="stats.optimization.convergence_theorem_check",
)
def svrg_theorem_check(
    *,
    smoothness: float,
    strong_convexity: float,
    step_size: float,
    steps_per_epoch: int,
    snapshot: str = "random",
    components_convex: bool = True,
    bounds: Bounds | None = None,
) -> ConvergenceTheoremCheck:
    """Check the hypotheses of Johnson and Zhang's Theorem 1 for SVRG.

    Theorem 1 (NIPS 2013, p. 3) covers the procedure of their Figure 1 with
    option II. It needs every component convex and ``L``-smooth in the sense
    of their inequality (5), ``psi_i(w) - psi_i(w') - <grad psi_i(w'), w - w'>
    <= (L/2) ||w - w'||**2``, the average ``P`` ``gamma``-strongly convex in
    the sense of (6) (the paper states ``L >= gamma >= 0`` right after (6),
    p. 2), and the step ``eta`` and the inner length ``m`` such that
    ``alpha = 1 / (gamma eta (1 - 2 L eta) m) + 2 L eta / (1 - 2 L eta) < 1``.
    The conclusion is ``E P(w_s) <= P(w*) + alpha**s [P(w_0) - P(w*)]`` for
    the snapshots ``w_s`` [EQ-OPT-VR-001].

    The function checks the arithmetic relations among the declared numbers,
    the snapshot rule and the absence of a box (the theorem is for the
    unconstrained problem; no theorem read covers the projected variant). It
    cannot verify that ``L`` and ``gamma`` are true constants of the problem or
    that the components are convex: ``components_convex`` is the caller's
    declaration. It also records ``gamma <= L``, the paper's assumption
    ``L >= gamma >= 0`` stated after (6) on p. 2 (it is also necessary for (5)
    and (6) to hold together). The signs of (5) (``<=``) and (6) (``>=``) were
    confirmed on the rendered page; (5) is read with the square on
    ``||w - w'||``, which the printed inequality lacks.

    Args:
        smoothness: ``L``, the constant of (5), positive.
        strong_convexity: ``gamma``, the constant of (6), positive.
        step_size: ``eta``, positive.
        steps_per_epoch: ``m``, positive integer (``svrg_minimize`` default
            ``2 n``).
        snapshot: The snapshot rule that will be run: only ``"random"``
            (option II) is covered.
        components_convex: The caller's declaration that every component is
            convex.
        bounds: The box that will be passed to the solver; any box makes the
            theorem inapplicable, even one with infinite limits (the caller
            passes ``None`` for no box).

    Returns:
        :class:`ConvergenceTheoremCheck` (``unit="stage"``).

    Raises:
        TypeError: If a constant or the step is not a real number.
        ValueError: If a constant or the step is not finite and positive or
            ``steps_per_epoch`` is not a positive integer.

    Equation:
        [EQ-OPT-VR-001].

    References:
        [EQ-OPT-VR-001], [REF-JOHNSON-ZHANG-2013].

    """
    big_l = _positive_real(smoothness, "smoothness")
    gamma = _positive_real(strong_convexity, "strong_convexity")
    eta = _positive_real(step_size, "step_size")
    m = _positive_int(steps_per_epoch, "steps_per_epoch")
    if snapshot not in ("last", "random"):
        raise ValueError("snapshot must be 'last' or 'random'")
    room = 1.0 - 2.0 * big_l * eta
    alpha = math.nan
    if room > 0.0:
        alpha = 1.0 / (gamma * eta * room * m) + 2.0 * big_l * eta / room
    hypotheses = [
        TheoremHypothesis(
            "option II",
            snapshot == "random",
            f"snapshot={snapshot!r}; only the random snapshot (option II) is covered",
        ),
        TheoremHypothesis(
            "unconstrained",
            bounds is None,
            "a box makes the step a projected variant that the theorem does not cover"
            if bounds is not None
            else "no box",
        ),
        TheoremHypothesis(
            "components convex",
            bool(components_convex),
            "declared by the caller, not checkable here",
        ),
        TheoremHypothesis(
            "gamma <= L",
            gamma <= big_l,
            f"gamma={gamma!r}, L={big_l!r}; (5) and (6) cannot both hold otherwise",
        ),
        TheoremHypothesis(
            "1 - 2 L eta > 0",
            room > 0.0,
            f"1 - 2 L eta = {room!r}; alpha is not defined unless it is positive",
        ),
        TheoremHypothesis(
            "alpha < 1",
            alpha < 1.0,
            f"alpha = {alpha!r} (m = {m}); a longer inner loop or a smaller step "
            "may bring it below 1",
        ),
    ]
    return _verdict(
        "svrg",
        "Johnson and Zhang 2013, Theorem 1 (option II)",
        "E P(w_s) - P(w*) after s stages",
        "stage",
        hypotheses,
        alpha,
    )


@_equation("EQ-OPT-VR-002")
@_source(
    "REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014",
    where="Section 2, Theorem 1, Corollary 1, Theorem 2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.saga_theorem_check",
    operation="stats.optimization.convergence_theorem_check",
)
def saga_theorem_check(
    *,
    n: int,
    component_strong_convexity: float,
    smoothness: float,
    step_size: float,
    components_strongly_convex: bool = True,
    bounds: Bounds | None = None,
) -> ConvergenceTheoremCheck:
    """Check the hypotheses of Defazio, Bach and Lacoste-Julien's Theorem 1.

    Theorem 1 with Corollary 1 (arXiv:1407.0202v3, pp. 7 and 8) covers SAGA
    with the step ``1 / (2 (mu n + L))`` when every ``f_i`` is ``mu``-strongly
    convex with an ``L``-Lipschitz gradient. The conclusion is, per single
    step ``k``, ``E ||x_k - x*||**2 <= (1 - mu / (2 (mu n + L)))**k
    [||x_0 - x*||**2 + n / (mu n + L) (f(x_0) - <f'(x*), x_0 - x*> - f(x*))]``
    (see :func:`saga_initial_quantity`). The paper states the result also for
    a composite objective with a proximal term, so a box handled by the
    Euclidean projection does not void it; then ``x*`` is the constrained
    minimizer and ``f'(x*)`` need not vanish, which the initial quantity
    accounts for [EQ-OPT-VR-002].

    Other steps are not covered here: the relaxations the paper mentions
    (strong convexity of the average only, step ``1 / (3 (mu n + L))``; the
    non-strongly convex Theorem 2) are not implemented, and the step must
    equal ``1 / (2 (mu n + L))``, up to the rounding of that quotient (four
    units in the last place; a step above or below it is refused, because the
    stated factor is proved for that step only).

    Args:
        n: Number of components, positive integer.
        component_strong_convexity: ``mu``, a strong-convexity modulus common
            to every component, positive.
        smoothness: ``L``, a Lipschitz constant of every component gradient.
        step_size: The step that will be run, positive.
        components_strongly_convex: The caller's declaration that every
            component is ``mu``-strongly convex; ``False`` makes the theorem
            inapplicable.
        bounds: Optional box that will be passed to the solver.

    Returns:
        :class:`ConvergenceTheoremCheck` (``unit="step"``).

    Raises:
        TypeError: If a number is not real.
        ValueError: If an argument is not a finite positive real (``n``: a
            positive integer).

    Equation:
        [EQ-OPT-VR-002].

    References:
        [EQ-OPT-VR-002], [REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014].

    """
    count = _positive_int(n, "n")
    mu = _positive_real(component_strong_convexity, "component_strong_convexity")
    big_l = _positive_real(smoothness, "smoothness")
    gamma = _positive_real(step_size, "step_size")
    target = 1.0 / (2.0 * (mu * count + big_l))
    factor = 1.0 - mu / (2.0 * (mu * count + big_l))
    hypotheses = [
        TheoremHypothesis(
            "components strongly convex",
            bool(components_strongly_convex),
            f"mu = {mu!r} declared for every component (not checkable here)",
        ),
        TheoremHypothesis(
            "mu <= L",
            mu <= big_l,
            f"mu={mu!r}, L={big_l!r}; a mu-strongly convex function with an "
            "L-Lipschitz gradient has mu <= L",
        ),
        TheoremHypothesis(
            "step = 1 / (2 (mu n + L))",
            abs(gamma - target) <= 4.0 * math.ulp(target),
            f"step {gamma!r}, theorem step {target!r}; no other step is covered",
        ),
    ]
    if bounds is not None:
        hypotheses.append(
            TheoremHypothesis(
                "proximal form",
                True,
                "a box is the proximal term of its indicator; x* is the "
                "constrained minimizer",
            )
        )
    return _verdict(
        "saga",
        "Defazio, Bach and Lacoste-Julien 2014, Theorem 1 and Corollary 1",
        "E ||x_k - x*||^2 after k single steps",
        "step",
        hypotheses,
        factor,
    )


@_equation("EQ-OPT-VR-002")
@_source(
    "REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014",
    where="arXiv:1407.0202, Corollary 1",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Section 2, Theorem "
        "1, Corollary 1, Theorem 2."
    ),
)
@_scientific_method(
    "uncertis.saga_initial_quantity", operation="stats.optimization.convergence_bound"
)
def saga_initial_quantity(
    *,
    n: int,
    component_strong_convexity: float,
    smoothness: float,
    distance_squared: float,
    gap: float,
) -> float:
    """Return the bracket ``||x_0 - x*||**2 + n / (mu n + L) * gap``.

    ``gap`` is ``f(x_0) - <f'(x*), x_0 - x*> - f(x*)``, the quantity of
    Corollary 1; it is non-negative for a convex ``f`` and equals
    ``f(x_0) - f(x*)`` when ``f'(x*) = 0`` (no active box)
    [EQ-OPT-VR-002].

    Args:
        n: Number of components.
        component_strong_convexity: ``mu``.
        smoothness: ``L``.
        distance_squared: ``||x_0 - x*||**2``, non-negative.
        gap: The quantity above, non-negative.

    Returns:
        The initial value that multiplies the contraction factor.

    Raises:
        TypeError: If a constant is not a real number.
        ValueError: For invalid arguments.

    References:
        [EQ-OPT-VR-002], [REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014].

    """
    count = _positive_int(n, "n")
    mu = _positive_real(component_strong_convexity, "component_strong_convexity")
    big_l = _positive_real(smoothness, "smoothness")
    for name, value in (("distance_squared", distance_squared), ("gap", gap)):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    return distance_squared + count / (mu * count + big_l) * gap
