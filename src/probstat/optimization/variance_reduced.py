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
of full-gradient passes and the memory held in floats (SVRG: the snapshot, its
gradient and the iterate; SAGA: the table of ``n`` gradients plus its mean), and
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
(``on_nonfinite="raise"``) or stops the run with ``status="nonfinite"``,
keeping the last valid iterate, the failing identifier and the count.

Convergence statements are cited, not proved here (the two papers were not
available to this work, so the statements below are recalled and unverified
against the sources): SVRG is analysed for components that are convex and
smooth with a strongly convex average, with a step below a multiple of the
inverse smoothness constant and an inner length proportional to the condition
number, giving a geometric decrease of the expected objective gap per epoch
(Johnson and Zhang 2013); SAGA is analysed for convex smooth components with a
strongly convex average and a step of the order of ``1 / (mu n + L)``, giving a
geometric decrease of the expected squared distance to the solution
(Defazio, Bach and Lacoste-Julien 2014). Nothing here checks these hypotheses
for a given problem and the tests assert only an empirical envelope.

Experimental (unreleased; ADR-0437).

References:
    [EQ-OPT-VR-001], [EQ-OPT-VR-002], [EQ-OPT-SGD-002]. Johnson and Zhang
    (NIPS 2013) and Defazio, Bach and Lacoste-Julien (NIPS 2014): classical,
    not read.

"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from probstat.foundations.random_streams import RandomStream
from probstat.optimization.proximal import project_box
from probstat.optimization.sgd import box_gradient_mapping
from probstat.optimization.stochastic import StochasticObjective

__all__ = [
    "VarianceReducedResult",
    "saga_minimize",
    "sample_ids",
    "svrg_minimize",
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
        x: Reported parameters (the last valid iterate; for SVRG with
            ``snapshot="random"`` the iterate chosen at the end of the last
            completed epoch).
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
        failed_sample_ids: Identifiers of those calls.
        failure_rate: ``nonfinite_evaluations`` over all component calls.
        table_floats: Floats held between steps by the method (SVRG:
            ``3 d``; SAGA: ``(n + 1) d``).
        projected_steps: Steps in which the projection moved the point.
        sample_id_digest: SHA-256 hex digest of the ``epoch:id`` pairs of the
            inner steps taken, in order.
        sample_ids: The identifiers of the inner steps taken, or ``None``
            unless ``record_ids=True``.
        gradient_table: SAGA only: the stored gradients at the end.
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
    failure_rate: float
    table_floats: int
    projected_steps: int
    sample_id_digest: str
    sample_ids: tuple[int, ...] | None
    gradient_table: tuple[tuple[float, ...], ...] | None
    table_mean_drift: float | None
    status: str
    stop_reason: str
    converged: bool


class _NonFiniteComponent(Exception):
    """Internal signal: a component returned a non-finite loss or gradient.

    References:
        No mathematical equation is evaluated.

    """

    def __init__(self, sample_id: int) -> None:
        """Store the identifier of the failing component.

        References:
            [EQ-OPT-VR-001]. No mathematical equation is evaluated.

        """
        super().__init__(sample_id)
        self.sample_id = sample_id


def _positive_int(value: object, name: str) -> int:
    """Return ``value`` as a positive integer.

    Args:
        value: Candidate.
        name: Parameter name for the message.

    Returns:
        The integer.

    Raises:
        ValueError: If it is not a positive ``int``.

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION].
        No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _start_vector(x0: Sequence[float]) -> list[float]:
    """Return a non-empty finite start as a list of floats.

    Args:
        x0: Candidate start.

    Returns:
        The entries as floats.

    Raises:
        ValueError: If it is empty or has a non-finite entry.

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION].
        No mathematical equation is evaluated.

    """
    out = [float(v) for v in x0]
    if not out or not all(math.isfinite(v) for v in out):
        raise ValueError("x0 must be a non-empty finite vector")
    return out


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
    n = _positive_int(n, "n")
    for name, value in (("epoch", epoch), ("start", start), ("count", count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if count == 0:
        return ()
    root = _resolve_stream(seed).child("variance_reduced", "ids", epoch)
    out: list[int] = []
    stop = start + count
    for block in range(start // _BLOCK, (stop - 1) // _BLOCK + 1):
        rng = root.child(block).generator()
        draws = [rng.randrange(n) for _ in range(_BLOCK)]
        low = max(start, block * _BLOCK) - block * _BLOCK
        high = min(stop, (block + 1) * _BLOCK) - block * _BLOCK
        out.extend(draws[low:high])
    return tuple(out)


def uniform_component_objective(
    component: ComponentFunction, n: int
) -> StochasticObjective:
    """Return a one-sample stochastic objective over the components.

    The returned function draws one component identifier uniformly from the
    child stream ``("component",)`` it is given and returns that component's
    loss and gradient: an unbiased estimate of the finite-sum loss and gradient
    [EQ-OPT-SGD-001]. It lets :func:`~probstat.optimization.sgd_minimize` run on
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
        self.iterations = 0
        self.digest = hashlib.sha256()
        self.ids: list[int] | None = [] if record_ids else None
        self.objective: list[float] = []
        self.mapping: list[float] = []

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
            Mean loss and mean gradient (exactly rounded sums).

        References:
            [EQ-OPT-VR-001]. No further equation is evaluated.

        """
        losses: list[float] = []
        grads: list[list[float]] = []
        for index in range(self.n):
            loss, gradient = self.evaluate(x, index, monitoring=monitoring)
            losses.append(loss)
            grads.append(gradient)
        if not monitoring:
            self.full_passes += 1
            self.full_calls += self.n
        if table is not None:
            table.extend(grads)
        mean_loss = math.fsum(losses) / self.n
        mean_grad = [
            math.fsum(g[j] for g in grads) / self.n for j in range(self.dimension)
        ]
        return mean_loss, mean_grad

    def mapping_norm(self, x: Sequence[float], gradient: Sequence[float]) -> float:
        """Return the norm of the (box) gradient mapping with step 1.

        References:
            [EQ-OPT-SGD-002].

        """
        if self.bounds is None:
            return math.hypot(*gradient)
        lower, upper = self.bounds
        return math.hypot(*box_gradient_mapping(x, gradient, lower, upper, step=1.0))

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

    def step(self, point: Sequence[float], direction: Sequence[float]) -> list[float]:
        """Return ``P(point - direction)`` and count a moved projection.

        References:
            [EQ-OPT-VR-001]. No further equation is evaluated.

        """
        trial = [p - d for p, d in zip(point, direction, strict=True)]
        if self.bounds is None:
            return trial
        moved = [float(v) for v in project_box(trial, *self.bounds)]
        if moved != trial:
            self.projected += 1
        return moved

    def use_id(self, epoch: int, index: int) -> None:
        """Record the identifier of one inner step.

        References:
            [EQ-OPT-VR-001]. No mathematical equation is evaluated.

        """
        self.digest.update(f"{epoch}:{index};".encode("ascii"))
        if self.ids is not None:
            self.ids.append(index)
        self.iterations += 1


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
        Project validation policy [REF-PROBSTAT-VALIDATION].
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
        failure_rate=len(run.failed) / run.calls if run.calls else 0.0,
        table_floats=floats,
        projected_steps=run.projected,
        sample_id_digest=run.digest.hexdigest(),
        sample_ids=None if run.ids is None else tuple(run.ids),
        gradient_table=stored,
        table_mean_drift=drift,
        status=status,
        stop_reason=reason,
        converged=status == "converged",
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
    The next snapshot is the last iterate (``snapshot="last"``) or the iterate
    of a step drawn uniformly in ``1..m`` before the epoch
    (``snapshot="random"``), the two options of the original method.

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
        [EQ-OPT-VR-001], [EQ-OPT-SGD-002]. Johnson and Zhang (2013): classical,
        not read.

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
    floats = 3 * len(x)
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
                .randrange(1, m + 1)
                if snapshot == "random"
                else m
            )
            chosen = list(x)
            for t in range(1, m + 1):
                index = ids[t - 1]
                _, g_now = run.evaluate(x, index)
                _, g_old = run.evaluate(anchor, index)
                direction = [
                    step_size * (a - b + c)
                    for a, b, c in zip(g_now, g_old, mu, strict=True)
                ]
                x = run.step(x, direction)
                run.use_id(epoch, index)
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
    except _NonFiniteComponent as failure:
        if on_nonfinite == "raise":
            raise ValueError(
                f"non-finite loss or gradient of sample {failure.sample_id}"
            ) from None
        status = "nonfinite"
        reason = f"non-finite loss or gradient of sample {failure.sample_id}"
    return _finish(run, "svrg", x, epochs_done, status, reason, floats=floats)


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
    direction is unbiased for the full gradient because ``phi_j`` is
    independent of the draw ``j`` given the table. An epoch is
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
        [EQ-OPT-VR-002], [EQ-OPT-SGD-002]. Defazio, Bach and Lacoste-Julien
        (2014): classical, not read.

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
                old = table[index]
                delta = [a - b for a, b in zip(g_new, old, strict=True)]
                direction = [
                    step_size * (d + a) for d, a in zip(delta, mean, strict=True)
                ]
                x = run.step(x, direction)
                mean = [a + d / n for a, d in zip(mean, delta, strict=True)]
                table[index] = g_new
                run.use_id(epoch, index)
            epochs_done += 1
    except _NonFiniteComponent as failure:
        if on_nonfinite == "raise":
            raise ValueError(
                f"non-finite loss or gradient of sample {failure.sample_id}"
            ) from None
        status = "nonfinite"
        reason = f"non-finite loss or gradient of sample {failure.sample_id}"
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
    )
