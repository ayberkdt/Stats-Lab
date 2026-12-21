"""Scenario provider and sample-average approximation of ``E[f(x, xi)]``.

Three layers, each usable alone.

* :class:`ScenarioProvider` draws immutable :class:`ScenarioSet` batches. A
  scenario carries a ``sample_id`` and the seed of its own stream, derived
  from the provider's root seed, a named seed partition (``"optimization"``,
  ``"tuning"``, ``"holdout"``), a replicate number, the logical block and the
  sample number [EQ-OPT-SAA-002]. The cut into blocks depends only on the
  sample count and the block size, so the sample identifiers, the seeds and
  the values are identical for the serial, thread and process executors and
  for any worker count, and a checkpoint can resume a partly finished draw.
  The three partitions use unrelated seeds (distinct with overwhelming
  probability, since each seed is the end of a 64-bit hash chain), so scenarios
  used to fit, to tune and to validate do not coincide in practice.
* :class:`SampleAverageObjective` is the fixed-sample objective
  ``F_N(x) = sum w_i f(x, xi_i) / sum w_i`` [EQ-OPT-SAA-001] with an exactly
  rounded sum (``math.fsum``), so its value does not depend on summation
  order or on how the scenarios were produced. The sample variance and the
  standard error of that mean are reported through the streaming
  accumulators of :mod:`uncertis.stats.descriptive.streaming`
  (:class:`~uncertis.stats.descriptive.RunningMoments` and its weighted
  counterpart), in separate fields whose names end in ``_streaming`` or say
  ``loss_variance``; the fields without that mark (``value``, ``optimal_values``,
  ``holdout_values``, ``lower_bound_estimate`` and the standard errors next to
  them) keep their exactly rounded ``math.fsum`` values. A scenario whose loss or
  gradient raises ``ValueError`` or ``ArithmeticError`` or is not finite is
  a *failed visit*. It is never dropped silently: the policy is declared
  (``"refuse"`` raises :class:`SampleFailureError`; ``"penalty"`` replaces
  the loss by a declared constant with a zero gradient; ``"exclude"`` leaves
  the scenario out of the average) and every failed visit is counted and
  reported. Excluding failures can bias the estimate, because a failure may
  depend on the decision or on the noise; the result carries the failure rate
  so the choice stays visible.
* :func:`solve_saa` minimizes ``F_N`` with an existing deterministic solver;
  :func:`replicated_saa` repeats this on independent batches and checks the
  decisions on a separate holdout batch: optimal values with their Monte Carlo
  standard error, a lower-bound estimate of the optimum, the empirical gap of
  every decision, the spread of the decisions, and the solver residuals, kept
  apart from the sampling uncertainty [EQ-OPT-SAA-003].

Limits stated here and not hidden. ``F_N`` is a random function; its
minimizer is a random variable, optimizing on one batch can overfit it, and
the report is only as good as the independence of the batches. The
lower-bound estimate is valid only if every replicate is solved to global
optimality; a solve that stops with a residual leaves an upward bias in it
(reported through ``max_stationarity``), and a local solver on a nonconvex
problem gives no bound. It also needs ``E F_N = F``, which fails when scenarios
fail under ``"penalty"`` or ``"exclude"``, and the report then marks the gap
unreliable. No guarantee of a global optimum
is made for nonconvex problems. Variance-reduced finite-sum methods and
multifidelity gradients are not part of this module.

Experimental (unreleased; ADR-0390).

References:
    [EQ-OPT-SAA-001], [EQ-OPT-SAA-002], [EQ-OPT-SAA-003],
    [EQ-RNG-BLOCK-001], [REF-STEELE-LEA-FLOOD-2014].

"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.evidence_records import canonical_json, sha256_digest
from uncertis.core.parallel_executor import (
    block_ranges,
    block_stream,
    run_blocks,
)
from uncertis.core.random_streams import RandomStream, derive_seed
from uncertis.numerics.optimize.convex.proximal import project_box
from uncertis.numerics.optimize.results import OptimizationResult
from uncertis.numerics.optimize.unconstrained.bfgs import minimize_bfgs
from uncertis.numerics.optimize.unconstrained.nelder_mead import minimize_nelder_mead

if TYPE_CHECKING:
    from uncertis.stats.descriptive.streaming import WeightedRunningMoments

__all__ = [
    "SAAResult",
    "SAAValidationReport",
    "SampleAverageObjective",
    "SampleFailureError",
    "Scenario",
    "ScenarioProvider",
    "ScenarioSet",
    "finite_sum_objective",
    "replicated_saa",
    "solve_saa",
    "streaming_objective",
]

SCENARIO_RNG_RULE = (
    "block_stream(derive_seed(root,'scenarios',partition,rep),b)"
    ".child('scenario',id)-v1"
)
PARTITIONS = ("optimization", "tuning", "holdout")
FAILURE_POLICIES = ("refuse", "penalty", "exclude")
SOLVERS = ("bfgs", "nelder_mead")

LossFunction = Callable[[tuple[float, ...], Any], float]
GradientFunction = Callable[[tuple[float, ...], Any], Sequence[float]]
Sampler = Callable[[RandomStream], Any]


class SampleFailureError(RuntimeError):
    """A scenario failed under the ``"refuse"`` policy, or none was usable.

    Attributes:
        sample_id: Identifier of the failed scenario, or ``None`` if the
            error concerns the whole batch.
        reason: Short description of what failed.

    References:
        [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

    """

    @_equation("EQ-OPT-SAA-001")
    def __init__(self, message: str, sample_id: int | None = None) -> None:
        """Store the message, the failed identifier and the reason.

        Args:
            message: Text of the error.
            sample_id: Identifier of the failed scenario, if one.

        References:
            [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

        """
        super().__init__(message)
        self.sample_id = sample_id
        self.reason = message


@_equation("EQ-OPT-SAA-002")
def _freeze(value: Any) -> Any:
    """Turn nested lists into tuples so JSON-decoded values equal fresh ones.

    Args:
        value: A number, a sequence of numbers, or any other object.

    Returns:
        The same data with every ``list`` replaced by a ``tuple``.

    References:
        [EQ-OPT-SAA-002]. No further equation is evaluated.

    """
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class Scenario:
    """One immutable scenario of a batch.

    Args:
        sample_id: Non-negative identifier, unique within its batch.
        seed: Seed of the stream that produced the value, or ``None`` for a
            value supplied by the caller.
        value: The realization ``xi`` (number or tuple of numbers).
        weight: Positive relative weight in the sample average.

    References:
        [EQ-OPT-SAA-002].

    """

    sample_id: int
    seed: int | None
    value: Any
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class ScenarioSet:
    """An immutable batch of scenarios with its lineage.

    Args:
        scenarios: The scenarios in identifier order.
        root_seed: Root seed of the provider, or ``None`` for caller values.
        partition: Seed partition (``"optimization"``, ``"tuning"``,
            ``"holdout"``) or ``"user"``.
        replicate: Replicate number inside the partition.
        block_size: Samples per logical block, or ``None`` for caller values.
        rng_rule: Name of the stream rule, or ``"user"``.
        units: Optional text naming the units of the realization.
        fidelity: Optional text naming the model fidelity that produced it.
        blocks_computed: Blocks computed by the call that drew the batch.
        blocks_resumed: Blocks read from a checkpoint by that call.

    References:
        [EQ-OPT-SAA-002].

    """

    scenarios: tuple[Scenario, ...]
    root_seed: int | None
    partition: str
    replicate: int
    block_size: int | None
    rng_rule: str
    units: str | None = None
    fidelity: str | None = None
    blocks_computed: tuple[int, ...] = ()
    blocks_resumed: tuple[int, ...] = ()

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate identifiers and weights.

        Raises:
            ValueError: If the batch is empty, an identifier is negative or
                repeated, or a weight is not positive and finite.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No mathematical equation is evaluated.

        """
        if not self.scenarios:
            raise ValueError("a scenario set needs at least one scenario")
        ids = [s.sample_id for s in self.scenarios]
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids):
            raise ValueError("sample identifiers must be non-negative integers")
        if len(set(ids)) != len(ids):
            raise ValueError("sample identifiers must be unique")
        for s in self.scenarios:
            if not math.isfinite(s.weight) or s.weight <= 0.0:
                raise ValueError("weights must be positive and finite")

    @classmethod
    @_equation("EQ-OPT-SAA-002")
    def from_values(
        cls,
        values: Sequence[Any],
        *,
        weights: Sequence[float] | None = None,
        units: str | None = None,
        fidelity: str | None = None,
    ) -> ScenarioSet:
        """Build a batch from caller-supplied realizations.

        Args:
            values: Realizations, numbered ``0, 1, ...``.
            weights: Optional positive relative weights (default 1 each).
            units: Optional units text.
            fidelity: Optional fidelity text.

        Returns:
            A batch with ``partition="user"`` and no seeds.

        Raises:
            ValueError: If ``values`` is empty or the weights do not match.

        References:
            [EQ-OPT-SAA-002]. No mathematical equation is evaluated.

        """
        if weights is not None and len(weights) != len(values):
            raise ValueError("weights must have one entry per value")
        scenarios = tuple(
            Scenario(
                sample_id=i,
                seed=None,
                value=_freeze(v),
                weight=1.0 if weights is None else float(weights[i]),
            )
            for i, v in enumerate(values)
        )
        return cls(scenarios, None, "user", 0, None, "user", units, fidelity)

    @property
    @_equation("EQ-OPT-SAA-002")
    def n(self) -> int:
        """Number of scenarios.

        References:
            [EQ-OPT-SAA-002]. No mathematical equation is evaluated.

        """
        return len(self.scenarios)

    @property
    @_equation("EQ-OPT-SAA-002")
    def sample_ids(self) -> tuple[int, ...]:
        """Sample identifiers in order.

        References:
            [EQ-OPT-SAA-002]. No mathematical equation is evaluated.

        """
        return tuple(s.sample_id for s in self.scenarios)

    @property
    @_equation("EQ-OPT-SAA-002")
    def values(self) -> tuple[Any, ...]:
        """Realizations in order.

        References:
            [EQ-OPT-SAA-002]. No mathematical equation is evaluated.

        """
        return tuple(s.value for s in self.scenarios)

    @_equation("EQ-OPT-SAA-002")
    def digest(self) -> str:
        """Return a SHA-256 digest of the lineage (not of the values).

        The digest covers the rule name, root seed, partition, replicate,
        block size, identifiers, seeds and weights, so two batches with equal
        digests were produced by the same lineage. It deliberately excludes
        the realizations, which are floating-point results of the sampler.

        Returns:
            ``"sha256:<hex>"``.

        References:
            [EQ-OPT-SAA-002]. No mathematical equation is evaluated.

        """
        return sha256_digest(
            canonical_json(
                {
                    "rule": self.rng_rule,
                    "root_seed": self.root_seed,
                    "partition": self.partition,
                    "replicate": self.replicate,
                    "block_size": self.block_size,
                    "ids": [s.sample_id for s in self.scenarios],
                    "seeds": [s.seed for s in self.scenarios],
                    "weights": [s.weight for s in self.scenarios],
                }
            )
        )


@dataclass(frozen=True, slots=True)
class _DrawBlock:
    """Picklable block task: draw the scenarios of one logical block.

    References:
        [EQ-OPT-SAA-002]. No further equation is evaluated.

    """

    sampler: Sampler
    ranges: tuple[tuple[int, int], ...]

    @_equation("EQ-OPT-SAA-002")
    def __call__(self, index: int, stream: RandomStream) -> list[Any]:
        """Return the realizations of block ``index``.

        Args:
            index: Logical block index.
            stream: The block stream.

        Returns:
            One realization per sample of the block.

        References:
            [EQ-OPT-SAA-002]. No further equation is evaluated.

        """
        start, stop = self.ranges[index]
        return [self.sampler(stream.child("scenario", i)) for i in range(start, stop)]


@dataclass(frozen=True, slots=True)
class ScenarioProvider:
    """Immutable source of scenario batches with seed lineage.

    Args:
        sampler: ``stream -> xi``. It must use only the stream it is given
            and, for the process executor, be a picklable top-level callable.
        root_seed: Non-negative root seed.
        block_size: Samples per logical block.
        units: Optional units text copied to every batch.
        fidelity: Optional fidelity text copied to every batch.
        config_digest: Text identifying the model and code version, required
            for a checkpoint and compared on resume.

    References:
        [EQ-OPT-SAA-002], [REF-STEELE-LEA-FLOOD-2014].

    """

    sampler: Sampler
    root_seed: int
    block_size: int = 64
    units: str | None = None
    fidelity: str | None = None
    config_digest: str = ""

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate the seed and the block size.

        Raises:
            ValueError: For a negative seed or a non-positive block size.
            TypeError: If the seed or the block size is not an integer.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No mathematical equation is evaluated.

        """
        derive_seed(self.root_seed)
        if (
            isinstance(self.block_size, bool)
            or not isinstance(self.block_size, int)
            or self.block_size < 1
        ):
            raise ValueError("block_size must be a positive integer")

    @_equation("EQ-OPT-SAA-002")
    @_equation("EQ-RNG-BLOCK-001")
    @_scientific_method(
        "uncertis.scenario_provider.draw", operation="uq.sampling.scenario_draw"
    )
    def draw(
        self,
        n: int,
        *,
        partition: str = "optimization",
        replicate: int = 0,
        executor: str = "serial",
        workers: int = 1,
        checkpoint: str | os.PathLike[str] | None = None,
    ) -> ScenarioSet:
        """Draw ``n`` scenarios of one partition and replicate.

        The scenario with identifier ``i`` in block ``b`` uses the stream
        ``block_stream(derive_seed(root, "scenarios", partition, replicate),
        b).child("scenario", i)``; nothing depends on the executor or on the
        number of workers [EQ-OPT-SAA-002].

        Args:
            n: Positive number of scenarios.
            partition: One of ``"optimization"``, ``"tuning"``, ``"holdout"``.
            replicate: Non-negative replicate number.
            executor: ``"serial"``, ``"thread"`` or ``"process"``.
            workers: Worker count (1 for ``"serial"``).
            checkpoint: Optional manifest path (needs a ``config_digest``);
                the realizations must then be finite JSON numbers or lists
                of them.

        Returns:
            The batch, with the blocks computed and resumed.

        Raises:
            ValueError: For invalid arguments.

        References:
            [EQ-OPT-SAA-002], [EQ-RNG-BLOCK-001].

        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if partition not in PARTITIONS:
            raise ValueError(f"partition must be one of {PARTITIONS}")
        if isinstance(replicate, bool) or not isinstance(replicate, int):
            raise ValueError("replicate must be a non-negative integer")
        if replicate < 0:
            raise ValueError("replicate must be a non-negative integer")
        root = derive_seed(self.root_seed, "scenarios", partition, replicate)
        ranges = block_ranges(n, self.block_size)
        digest = ""
        if checkpoint is not None:
            if not self.config_digest:
                raise ValueError("a checkpoint needs a non-empty config_digest")
            digest = sha256_digest(
                canonical_json(
                    {
                        "config": self.config_digest,
                        "partition": partition,
                        "replicate": replicate,
                        "rule": SCENARIO_RNG_RULE,
                    }
                )
            )
        run = run_blocks(
            _DrawBlock(self.sampler, ranges),
            len(ranges),
            root_seed=root,
            executor=executor,
            workers=workers,
            checkpoint=checkpoint,
            config_digest=digest,
            block_size=self.block_size,
            n_samples=n,
        )
        scenarios: list[Scenario] = []
        for b, (start, _stop) in enumerate(ranges):
            parent = block_stream(root, b)
            for offset, value in enumerate(run.results[b]):
                sid = start + offset
                scenarios.append(
                    Scenario(sid, parent.child("scenario", sid).seed, _freeze(value))
                )
        return ScenarioSet(
            tuple(scenarios),
            self.root_seed,
            partition,
            replicate,
            self.block_size,
            SCENARIO_RNG_RULE,
            self.units,
            self.fidelity,
            run.computed,
            run.resumed,
        )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _as_point(x: Sequence[float]) -> tuple[float, ...]:
    """Return a non-empty finite point as a tuple of floats.

    Args:
        x: Candidate point.

    Returns:
        The point.

    Raises:
        ValueError: If the point is empty or has a non-finite entry.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].
        No mathematical equation is evaluated.

    """
    point = tuple(float(v) for v in x)
    if not point or not all(math.isfinite(v) for v in point):
        raise ValueError("the point must be a non-empty finite vector")
    return point


class _GradientLengthError(Exception):
    """Internal signal: a gradient callback returned the wrong length.

    A wrong length is a defect of the callback, not a failed sample, so it is
    never counted as a failure.

    References:
        [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

    """

    @_equation("EQ-OPT-SAA-001")
    def __init__(self, got: int, want: int) -> None:
        """Store the two lengths.

        References:
            [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

        """
        super().__init__(f"{got} != {want}")
        self.got = got
        self.want = want


class SampleAverageObjective:
    """The fixed-sample objective ``F_N`` with counters and a failure rule.

    ``F_N(x) = sum_i w_i f(x, xi_i) / sum_i w_i`` and its gradient, with
    ``math.fsum`` sums [EQ-OPT-SAA-001]. The counters are cumulative over the
    lifetime of the object; the object is not thread-safe.

    Args:
        scenarios: The batch.
        loss: ``(x, xi) -> f``.
        gradient: Optional ``(x, xi) -> grad f``; without it
            :meth:`gradient` is unavailable and no finite-difference
            fallback is used silently.
        failure: ``"refuse"`` (default), ``"penalty"`` or ``"exclude"``.
        penalty: Finite constant replacing the loss of a failed scenario
            (with zero gradient); required for ``"penalty"`` and refused
            otherwise.

    Raises:
        ValueError: For an unknown policy or an inconsistent ``penalty``.

    References:
        [EQ-OPT-SAA-001].

    """

    @_equation("EQ-OPT-SAA-001")
    def __init__(
        self,
        scenarios: ScenarioSet,
        loss: LossFunction,
        gradient: GradientFunction | None = None,
        *,
        failure: str = "refuse",
        penalty: float | None = None,
    ) -> None:
        """Store the batch, the callbacks and the failure rule.

        References:
            [EQ-OPT-SAA-001].

        """
        if failure not in FAILURE_POLICIES:
            raise ValueError(f"failure must be one of {FAILURE_POLICIES}")
        if failure == "penalty":
            if penalty is None or not math.isfinite(penalty):
                raise ValueError("the penalty policy needs a finite penalty")
        elif penalty is not None:
            raise ValueError("penalty is only used with failure='penalty'")
        self.scenarios = scenarios
        self.failure = failure
        self.penalty = None if penalty is None else float(penalty)
        self._loss = loss
        self._gradient = gradient
        self._loss_evaluations = 0
        self._gradient_evaluations = 0
        self._visits = 0
        self._failed: dict[int, int] = {}
        self._last_terms: tuple[list[float], list[float]] | None = None

    @property
    @_equation("EQ-OPT-SAA-001")
    def has_gradient(self) -> bool:
        """Whether a gradient callback was supplied.

        References:
            [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

        """
        return self._gradient is not None

    @property
    @_equation("EQ-OPT-SAA-001")
    def loss_evaluations(self) -> int:
        """Calls of the loss callback so far (one per scenario and request).

        References:
            [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

        """
        return self._loss_evaluations

    @property
    @_equation("EQ-OPT-SAA-001")
    def gradient_evaluations(self) -> int:
        """Calls of the gradient callback so far.

        References:
            [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

        """
        return self._gradient_evaluations

    @property
    @_equation("EQ-OPT-SAA-001")
    def visits(self) -> int:
        """Scenario visits so far (a visit may use the loss, the gradient or both).

        References:
            [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

        """
        return self._visits

    @property
    @_equation("EQ-OPT-SAA-001")
    def failed_visits(self) -> int:
        """Visits in which the scenario failed, whatever the policy.

        References:
            [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

        """
        return sum(self._failed.values())

    @property
    @_equation("EQ-OPT-SAA-001")
    def failure_rate(self) -> float:
        """Failed visits over visits (0 before the first visit).

        References:
            [EQ-OPT-SAA-001].

        """
        return self.failed_visits / self._visits if self._visits else 0.0

    @_equation("EQ-OPT-SAA-001")
    def failure_counts(self) -> dict[int, int]:
        """Return the failed visits per sample identifier.

        Returns:
            A copy of the counts, keyed by identifier.

        References:
            [EQ-OPT-SAA-001]. No mathematical equation is evaluated.

        """
        return dict(self._failed)

    @_equation("EQ-OPT-SAA-001")
    def _visit(
        self,
        x: tuple[float, ...],
        scenario: Scenario,
        want_gradient: bool,
        want_value: bool,
    ) -> tuple[float | None, tuple[float, ...] | None]:
        """Evaluate one scenario; return ``(None, None)`` for an excluded one.

        Args:
            x: The point.
            scenario: The scenario.
            want_gradient: Evaluate the gradient callback.
            want_value: Evaluate the loss callback.

        Returns:
            Loss (or ``None`` if not requested or excluded) and gradient (or
            ``None``). Under ``"penalty"`` a failed scenario gives the
            penalty and a zero gradient.

        Raises:
            SampleFailureError: Under ``"refuse"`` when the scenario fails.
            TypeError: If a gradient has the wrong length (a defect of the
                callback, not a sample failure; not a ``ValueError``, which
                the line search of BFGS would swallow).

        References:
            [EQ-OPT-SAA-001].

        """
        if want_gradient and self._gradient is None:
            raise ValueError("no gradient callback was supplied")
        self._visits += 1
        reason: str | None = None
        value: float | None = None
        grad: tuple[float, ...] | None = None
        try:
            if want_value:
                self._loss_evaluations += 1
                value = float(self._loss(x, scenario.value))
                if not math.isfinite(value):
                    reason = f"non-finite loss {value!r}"
            if reason is None and want_gradient:
                assert self._gradient is not None
                self._gradient_evaluations += 1
                raw = tuple(float(g) for g in self._gradient(x, scenario.value))
                if len(raw) != len(x):
                    raise _GradientLengthError(len(raw), len(x))
                if all(math.isfinite(g) for g in raw):
                    grad = raw
                else:
                    reason = "non-finite gradient"
        except _GradientLengthError as error:
            # TypeError, not ValueError: solvers treat ValueError at a trial
            # point as "step too long" and would hide the defect.
            raise TypeError(
                f"gradient length {error.got} does not match the point ({error.want})"
            ) from None
        except (ValueError, ArithmeticError) as error:
            reason = f"{type(error).__name__}: {error}"
        if reason is None:
            return value, grad
        self._failed[scenario.sample_id] = self._failed.get(scenario.sample_id, 0) + 1
        if self.failure == "refuse":
            raise SampleFailureError(
                f"scenario {scenario.sample_id} failed: {reason}", scenario.sample_id
            )
        if self.failure == "penalty":
            zero = (0.0,) * len(x) if want_gradient else None
            return (self.penalty if want_value else None), zero
        return None, None

    @_equation("EQ-OPT-SAA-001")
    def _average(
        self, x: Sequence[float], want_value: bool, want_gradient: bool
    ) -> tuple[float | None, tuple[float, ...] | None]:
        """Average the requested quantities over the usable scenarios.

        Under ``"penalty"`` and ``"exclude"`` with a gradient callback both the
        loss and the gradient are evaluated whatever is requested, so the value
        and the gradient at a point always average the same scenarios.

        Args:
            x: The point.
            want_value: Compute ``F_N``.
            want_gradient: Compute the gradient.

        Returns:
            ``(F_N, gradient)`` with ``None`` for what was not requested.

        Raises:
            SampleFailureError: If no scenario is usable, or under ``"refuse"``.

        References:
            [EQ-OPT-SAA-001].

        """
        point = _as_point(x)
        asked_value, asked_gradient = want_value, want_gradient
        if self.failure != "refuse" and self._gradient is not None:
            # One scenario set per point: under "penalty" and "exclude" a
            # scenario that fails in the loss or in the gradient is treated
            # the same way by value() and gradient().
            want_value = want_gradient = True
        weights: list[float] = []
        values: list[float] = []
        raw: list[float] = []
        grads: list[tuple[float, ...]] = []
        for scenario in self.scenarios.scenarios:
            value, grad = self._visit(point, scenario, want_gradient, want_value)
            if want_value and value is None:
                continue
            if want_gradient and grad is None:
                continue
            weights.append(scenario.weight)
            if value is not None:
                values.append(scenario.weight * value)
                raw.append(value)
            if grad is not None:
                grads.append(tuple(scenario.weight * g for g in grad))
        total = math.fsum(weights)
        if not weights:
            raise SampleFailureError("every scenario failed; nothing to average")
        if asked_value:
            self._last_terms = (weights, raw)
        mean = math.fsum(values) / total if asked_value else None
        mean_grad = (
            tuple(math.fsum(g[j] for g in grads) / total for j in range(len(point)))
            if asked_gradient
            else None
        )
        return mean, mean_grad

    @_equation("EQ-OPT-SAA-001")
    def value(self, x: Sequence[float]) -> float:
        """Return ``F_N(x)``.

        Args:
            x: Finite point.

        Returns:
            The weighted sample mean of the loss over the usable scenarios.

        Raises:
            SampleFailureError: Under ``"refuse"`` when a scenario fails.

        References:
            [EQ-OPT-SAA-001].

        """
        mean, _ = self._average(x, True, False)
        assert mean is not None
        return mean

    @_equation("EQ-OPT-SAA-001")
    def gradient(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return the gradient of ``F_N`` at ``x``.

        Args:
            x: Finite point.

        Returns:
            The weighted mean of the scenario gradients.

        Raises:
            ValueError: If no gradient callback was supplied.
            SampleFailureError: Under ``"refuse"`` when a scenario fails.

        References:
            [EQ-OPT-SAA-001].

        """
        _, grad = self._average(x, False, True)
        assert grad is not None
        return grad

    @_equation("EQ-OPT-SAA-001")
    def value_and_gradient(self, x: Sequence[float]) -> tuple[float, tuple[float, ...]]:
        """Return ``F_N(x)`` and its gradient from one pass over the scenarios.

        A scenario counts as failed if its loss or its gradient fails, so the
        two outputs average the same scenarios.

        Args:
            x: Finite point.

        Returns:
            The pair ``(value, gradient)``.

        References:
            [EQ-OPT-SAA-001].

        """
        mean, grad = self._average(x, True, True)
        assert mean is not None and grad is not None
        return mean, grad

    @_equation("EQ-OPT-SAA-001")
    @_source("REF-WEST-1979", where=None, relation="background")
    def last_loss_moments(self) -> WeightedRunningMoments:
        """Return the streaming moments of the losses of the last value pass.

        The accumulator is built from the weights and losses that the most
        recent call of :meth:`value` or :meth:`value_and_gradient` already
        collected, so no scenario is evaluated again and no counter changes.
        Its weighted mean is the same quantity as the ``math.fsum`` mean of
        that call, computed by West's recurrence instead of one exactly
        rounded sum, so the two agree to rounding only [EQ-OPT-SAA-001].

        Returns:
            :class:`~uncertis.stats.descriptive.WeightedRunningMoments` holding
            one ``(loss, weight)`` pair per usable scenario.

        Raises:
            ValueError: If no value pass has been made yet.

        References:
            [EQ-OPT-SAA-001], [REF-WEST-1979].

        """
        # Imported here: ``stats.descriptive`` and ``numerics.optimize`` are on the
        # same layer and the descriptive package imports this one while it
        # initializes, so a module-level import would close a cycle.
        from uncertis.stats.descriptive.streaming import WeightedRunningMoments

        if self._last_terms is None:
            raise ValueError("no value pass has been made yet")
        weights, raw = self._last_terms
        moments = WeightedRunningMoments()
        for loss, weight in zip(raw, weights, strict=True):
            moments.push(loss, weight)
        return moments

    @_equation("EQ-OPT-SAA-001")
    def losses(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return the loss of every usable scenario at ``x`` (no weights).

        Used for standard errors of a holdout evaluation; failures follow the
        declared policy (a penalised scenario contributes the penalty, an
        excluded one nothing).

        Args:
            x: Finite point.

        Returns:
            Per-scenario losses in identifier order.

        References:
            [EQ-OPT-SAA-001].

        """
        point = _as_point(x)
        out: list[float] = []
        for scenario in self.scenarios.scenarios:
            value, _ = self._visit(point, scenario, False, True)
            if value is not None:
                out.append(value)
        if not out:
            raise SampleFailureError("every scenario failed; nothing to average")
        return tuple(out)

    @_equation("EQ-OPT-SAA-001")
    @_scientific_method(
        "uncertis.sample_average_objective.batch_value_and_gradient",
        operation="stats.optimization.sample_average_objective",
    )
    def batch_value_and_gradient(
        self, x: Sequence[float], indices: Sequence[int]
    ) -> tuple[float, tuple[float, ...]]:
        """Return the unweighted mean loss and gradient over chosen scenarios.

        Positions may repeat (sampling with replacement). Failures follow the
        declared policy.

        Args:
            x: Finite point.
            indices: Positions in the batch.

        Returns:
            The pair ``(mean loss, mean gradient)``.

        Raises:
            ValueError: If ``indices`` is empty or out of range.

        References:
            [EQ-OPT-SAA-001].

        """
        if not indices or any(not 0 <= i < self.scenarios.n for i in indices):
            raise ValueError("indices must be positions inside the batch")
        point = _as_point(x)
        values: list[float] = []
        grads: list[tuple[float, ...]] = []
        for i in indices:
            value, grad = self._visit(point, self.scenarios.scenarios[i], True, True)
            if value is not None and grad is not None:
                values.append(value)
                grads.append(grad)
        if not values:
            raise SampleFailureError("every scenario failed; nothing to average")
        count = len(values)
        return math.fsum(values) / count, tuple(
            math.fsum(g[j] for g in grads) / count for j in range(len(point))
        )


@_equation("EQ-OPT-SAA-001")
@_scientific_method(
    "uncertis.finite_sum_objective",
    operation="stats.optimization.sample_average_objective",
)
def finite_sum_objective(
    objective: SampleAverageObjective, *, batch_size: int = 1
) -> Callable[[tuple[float, ...], RandomStream], tuple[float, tuple[float, ...]]]:
    """Return a mini-batch stochastic objective over a fixed batch.

    The returned function draws ``batch_size`` positions with replacement from
    the child stream ``("batch",)`` it is given (uniform over the scenarios) and
    returns the mean loss and mean gradient of those scenarios. For equal
    weights this is an unbiased estimate of ``F_N`` and of its gradient
    [EQ-OPT-SAA-001]. It is meant for
    :func:`~uncertis.numerics.optimize.sgd_minimize`; the scenario evaluations are
    counted on ``objective``.

    Args:
        objective: A :class:`SampleAverageObjective` with a gradient callback
            and equal weights.
        batch_size: Positive mini-batch size.

    Returns:
        ``(x, stream) -> (loss, gradient)``.

    Raises:
        ValueError: If the weights differ or ``batch_size`` is invalid.

    References:
        [EQ-OPT-SAA-001].

    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError("batch_size must be a positive integer")
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    weights = {s.weight for s in objective.scenarios.scenarios}
    if len(weights) != 1:
        raise ValueError("mini-batch sampling needs equal weights")
    n = objective.scenarios.n

    def batch(
        x: tuple[float, ...], stream: RandomStream
    ) -> tuple[float, tuple[float, ...]]:
        """Evaluate one mini-batch drawn from ``stream``.

        References:
            [EQ-OPT-SAA-001].

        """
        rng = stream.child("batch").generator()
        picks = [rng.randrange(n) for _ in range(batch_size)]
        return objective.batch_value_and_gradient(x, picks)

    return batch


@_equation("EQ-OPT-SAA-001")
@_scientific_method(
    "uncertis.streaming_objective",
    operation="stats.optimization.stochastic_gradient_oracle",
)
def streaming_objective(
    sampler: Sampler,
    loss: LossFunction,
    gradient: GradientFunction,
    *,
    batch_size: int = 1,
) -> Callable[[tuple[float, ...], RandomStream], tuple[float, tuple[float, ...]]]:
    """Return a stochastic objective that draws fresh scenarios at every call.

    Realization ``j`` of a call uses the child ``("xi", j)`` of the stream it
    receives, so a seed fixes the whole run. The mean over ``batch_size``
    independent realizations is unbiased for ``F`` and its gradient when the
    exchange of gradient and expectation is justified (differentiable loss
    with an integrable dominating function), which this function cannot
    check.

    Args:
        sampler: ``stream -> xi``.
        loss: ``(x, xi) -> f``.
        gradient: ``(x, xi) -> grad f``.
        batch_size: Positive number of realizations per call.

    Returns:
        ``(x, stream) -> (loss, gradient)`` for
        :func:`~uncertis.numerics.optimize.sgd_minimize`.

    Raises:
        ValueError: If ``batch_size`` is invalid.

    References:
        [EQ-OPT-SAA-001].

    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError("batch_size must be a positive integer")
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    def draw(
        x: tuple[float, ...], stream: RandomStream
    ) -> tuple[float, tuple[float, ...]]:
        """Evaluate the mean loss and gradient of fresh realizations.

        References:
            [EQ-OPT-SAA-001].

        """
        xis = [sampler(stream.child("xi", j)) for j in range(batch_size)]
        values = [float(loss(x, xi)) for xi in xis]
        grads = [tuple(float(g) for g in gradient(x, xi)) for xi in xis]
        return math.fsum(values) / batch_size, tuple(
            math.fsum(g[k] for g in grads) / batch_size for k in range(len(x))
        )

    return draw


@dataclass(frozen=True, slots=True)
class SAAResult:
    """Outcome of :func:`solve_saa` on one fixed batch.

    Args:
        x: Minimizer of the sample average found by the solver.
        value: ``F_N(x)`` evaluated after the solve.
        stationarity: Norm of the gradient (the gradient mapping of the box
            when bounds were given) of ``F_N`` at ``x``, or ``nan`` without
            a gradient callback. This is the solve residual, not an error
            of the SAA estimate.
        converged: The solver's own convergence flag.
        status: ``"converged"``, ``"max_iterations"`` or ``"stagnation"``.
        solver: ``"bfgs"`` or ``"nelder_mead"``.
        solver_result: The solver's :class:`OptimizationResult`.
        n_scenarios: Scenarios in the batch.
        scenario_digest: Lineage digest of the batch.
        loss_evaluations: Loss callback calls (per scenario).
        gradient_evaluations: Gradient callback calls (per scenario).
        visits: Scenario visits.
        failed_visits: Failed visits.
        failure_rate: ``failed_visits / visits``.
        failure_policy: The declared policy.
        penalty: The declared penalty, or ``None``.
        value_streaming: The same ``F_N(x)`` as ``value``, taken from the
            streaming weighted accumulator (West's recurrence) instead of the
            exactly rounded sum; equal to ``value`` up to rounding.
        loss_variance: Variance of the scenario losses at ``x`` from the same
            accumulator, with weights read as relative precisions
            (``kind="reliability"``; with equal weights this is the sample
            variance with divisor ``N - 1``), or ``nan`` for one scenario or
            when no positive denominator exists.
        value_standard_error: ``sqrt(loss_variance / n_eff)`` with the
            weight-based effective sample size ``n_eff``; this is the sampling
            standard error of ``value`` if the scenarios are independent
            draws, and not the solve residual (``stationarity``). ``nan``
            when ``loss_variance`` is.

    References:
        [EQ-OPT-SAA-001].

    """

    x: tuple[float, ...]
    value: float
    stationarity: float
    converged: bool
    status: str
    solver: str
    solver_result: OptimizationResult
    n_scenarios: int
    scenario_digest: str
    loss_evaluations: int
    gradient_evaluations: int
    visits: int
    failed_visits: int
    failure_rate: float
    failure_policy: str
    penalty: float | None
    value_streaming: float = math.nan
    loss_variance: float = math.nan
    value_standard_error: float = math.nan


@_equation("EQ-OPT-SGD-002")
def _stationarity(
    objective: SampleAverageObjective,
    x: tuple[float, ...],
    bounds: Sequence[tuple[float | None, float | None]] | None,
) -> float:
    """Return the gradient norm, or the box gradient mapping norm.

    Args:
        objective: The objective (needs a gradient callback to be finite).
        x: The point.
        bounds: Optional box bounds.

    Returns:
        The norm, or ``nan`` without a gradient callback.

    References:
        [EQ-OPT-SGD-002].

    """
    if not objective.has_gradient:
        return math.nan
    g = objective.gradient(x)
    if bounds is None:
        return math.sqrt(math.fsum(v * v for v in g))
    low = [-math.inf if b[0] is None else b[0] for b in bounds]
    high = [math.inf if b[1] is None else b[1] for b in bounds]
    moved = project_box([a - b for a, b in zip(x, g, strict=True)], low, high)
    return math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(x, moved, strict=True)))


@_equation("EQ-OPT-SAA-001")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where=None,
    review="pending",
    relation="background",
    note=(
        "No matching sample-average approximation on a fixed random batch was "
        "located in this cited edition."
    ),
)
@_scientific_method(
    "uncertis.solve_saa", operation="stats.optimization.sample_average_minimization"
)
def solve_saa(
    loss: LossFunction,
    scenarios: ScenarioSet,
    x0: Sequence[float],
    *,
    gradient: GradientFunction | None = None,
    solver: str = "bfgs",
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    failure: str = "refuse",
    penalty: float | None = None,
    solver_options: Mapping[str, Any] | None = None,
) -> SAAResult:
    """Minimize the sample average on one fixed batch.

    The batch is fixed, so ``F_N`` is a deterministic function and the same
    draws are used at every evaluation; the result is a *conditional* answer
    for this batch and carries no statement about ``E f``. Use
    :func:`replicated_saa` for the sampling uncertainty.

    Args:
        loss: ``(x, xi) -> f``.
        scenarios: The batch.
        x0: Finite start (inside ``bounds``).
        gradient: Optional ``(x, xi) -> grad f``; ``"bfgs"`` then uses it,
            otherwise BFGS uses its own central differences (selected by
            omitting the callback, never as a hidden fallback).
        solver: ``"bfgs"`` (:func:`~uncertis.numerics.optimize.minimize_bfgs`) or
            ``"nelder_mead"``.
        bounds: Optional ``(low, high)`` per coordinate, passed to the solver.
        failure: ``"refuse"``, ``"penalty"`` or ``"exclude"``.
        penalty: Constant for the ``"penalty"`` policy.
        solver_options: Extra keyword arguments for the solver.

    Returns:
        :class:`SAAResult` with the counts and the failure report.

    Raises:
        ValueError: For an unknown solver or invalid inputs.
        SampleFailureError: Under ``"refuse"`` when a scenario fails.

    Equation:
        [EQ-OPT-SAA-001].

    References:
        [EQ-OPT-SAA-001], [REF-NOCEDAL-WRIGHT-2006].

    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    start = _as_point(x0)
    objective = SampleAverageObjective(
        scenarios, loss, gradient, failure=failure, penalty=penalty
    )
    options = dict(solver_options or {})
    result: OptimizationResult
    if solver == "bfgs":
        result = minimize_bfgs(
            objective.value,
            start,
            gradient=objective.gradient if gradient is not None else None,
            bounds=bounds,
            **options,
        )
    else:
        result = minimize_nelder_mead(objective.value, start, bounds=bounds, **options)
    x = tuple(result.x)
    value = objective.value(x)
    moments = objective.last_loss_moments()
    try:
        loss_variance = moments.variance(kind="reliability")
        standard_error = math.sqrt(loss_variance / moments.effective_sample_size)
    except ValueError:
        loss_variance = standard_error = math.nan
    stationarity = _stationarity(objective, x, bounds)
    if result.converged:
        status = "converged"
    elif "limit" in result.message:
        status = "max_iterations"
    else:
        status = "stagnation"
    return SAAResult(
        x=x,
        value=value,
        stationarity=stationarity,
        converged=result.converged,
        status=status,
        solver=solver,
        solver_result=result,
        n_scenarios=scenarios.n,
        scenario_digest=scenarios.digest(),
        loss_evaluations=objective.loss_evaluations,
        gradient_evaluations=objective.gradient_evaluations,
        visits=objective.visits,
        failed_visits=objective.failed_visits,
        failure_rate=objective.failure_rate,
        failure_policy=failure,
        penalty=objective.penalty,
        value_streaming=moments.mean,
        loss_variance=loss_variance,
        value_standard_error=standard_error,
    )


@_equation("EQ-OPT-SAA-003")
def _mean_and_se(values: Sequence[float]) -> tuple[float, float]:
    """Return the sample mean and its standard error (two-pass, ``fsum``).

    Args:
        values: At least one number.

    Returns:
        ``(mean, se)`` with ``se = s / sqrt(m)`` and ``s`` the sample
        standard deviation with divisor ``m - 1``; ``se`` is ``nan`` for one
        value.

    References:
        [EQ-OPT-SAA-003].

    """
    m = len(values)
    mean = math.fsum(values) / m
    if m < 2:
        return mean, math.nan
    var = math.fsum((v - mean) ** 2 for v in values) / (m - 1)
    return mean, math.sqrt(var / m)


@_equation("EQ-OPT-SAA-003")
@_source("REF-WELFORD-1962", where=None, relation="background")
def _streaming_mean_and_se(values: Sequence[float]) -> tuple[float, float]:
    """Return the sample mean and standard error from a streaming accumulator.

    The same quantities as :func:`_mean_and_se`, computed by one pass of
    :class:`~uncertis.stats.descriptive.RunningMoments` (Welford's
    recurrence) instead of the two-pass exactly rounded sums; the two agree
    up to rounding.

    Args:
        values: At least one finite number.

    Returns:
        ``(mean, se)``; ``se`` is ``nan`` for one value.

    References:
        [EQ-OPT-SAA-003], [REF-WELFORD-1962].

    """
    from uncertis.stats.descriptive.streaming import RunningMoments

    moments = RunningMoments(values)
    if moments.count < 2:
        return moments.mean, math.nan
    return moments.mean, moments.standard_error()


@dataclass(frozen=True, slots=True)
class SAAValidationReport:
    """Replicated SAA with a holdout evaluation (see :func:`replicated_saa`).

    Sampling uncertainty (the spread of the optimal values and decisions over
    independent batches, and the standard errors of the holdout) and solve
    residuals (``max_stationarity``, ``n_unconverged``) are reported in
    separate fields and are never combined.

    Args:
        replicates: The per-batch :class:`SAAResult`, in replicate order.
        n_scenarios: Scenarios per optimization batch.
        n_holdout: Scenarios of the holdout batch (before failures).
        holdout_digest: Lineage digest of the holdout batch.
        optimal_values: ``F_N(x_hat_r)`` of each replicate.
        lower_bound_estimate: Mean of the optimal values, an estimate of
            ``E[min F_N]``, itself at most ``min F`` (derived here); valid
            only for global solves.
        lower_bound_se: Standard error of that mean (``nan`` for one
            replicate).
        holdout_values: Holdout mean loss of each decision.
        holdout_ses: Standard error of each holdout mean.
        gap_estimates: ``holdout_values[r] - lower_bound_estimate``, an
            estimate of an upper bound of the optimality gap of decision
            ``r`` (conservative in expectation only if no scenario failed and
            every solve is global).
        gap_ses: ``sqrt(holdout_ses[r]^2 + lower_bound_se^2)``, valid if the
            holdout and the optimization batches are independent and the
            dependence of ``x_hat_r`` and the lower-bound mean is ignored.
        decision_mean: Mean decision over replicates.
        decision_std: Per-coordinate sample standard deviation (``nan`` for
            one replicate).
        decision_spread: Largest Euclidean distance of a decision to the mean.
        n_unconverged: Replicates whose solver did not report convergence.
        max_stationarity: Largest ``stationarity`` among replicates (``nan``
            without a gradient callback).
        gap_reliable: ``True`` only if every solve converged and no scenario
            failed (``failed_visits == 0``). Both are necessary and neither is
            sufficient for the lower bound: after failures under ``"penalty"``
            or ``"exclude"`` the averages estimate a modified objective, not
            ``E f``.
        loss_evaluations: Loss callback calls in all solves and the holdout.
        gradient_evaluations: Gradient callback calls in all solves.
        visits: Scenario visits in all solves and the holdout.
        failed_visits: Failed visits in all solves and the holdout.
        failure_rate: ``failed_visits / visits``.
        failure_policy: The declared policy.
        notes: Assumptions of the estimators, stated as text.
        lower_bound_streaming: ``lower_bound_estimate`` recomputed with the
            streaming accumulator (equal up to rounding; the fields without
            ``_streaming`` hold the exactly rounded ``math.fsum`` values).
        lower_bound_se_streaming: ``lower_bound_se`` by the same route.
        holdout_values_streaming: ``holdout_values`` by the same route.
        holdout_ses_streaming: ``holdout_ses`` by the same route.

    References:
        [EQ-OPT-SAA-003].

    """

    replicates: tuple[SAAResult, ...]
    n_scenarios: int
    n_holdout: int
    holdout_digest: str
    optimal_values: tuple[float, ...]
    lower_bound_estimate: float
    lower_bound_se: float
    holdout_values: tuple[float, ...]
    holdout_ses: tuple[float, ...]
    gap_estimates: tuple[float, ...]
    gap_ses: tuple[float, ...]
    decision_mean: tuple[float, ...]
    decision_std: tuple[float, ...]
    decision_spread: float
    n_unconverged: int
    max_stationarity: float
    gap_reliable: bool
    loss_evaluations: int
    gradient_evaluations: int
    visits: int
    failed_visits: int
    failure_rate: float
    failure_policy: str
    notes: tuple[str, ...]
    lower_bound_streaming: float = math.nan
    lower_bound_se_streaming: float = math.nan
    holdout_values_streaming: tuple[float, ...] = ()
    holdout_ses_streaming: tuple[float, ...] = ()


@_equation("EQ-OPT-SAA-002")
@_equation("EQ-OPT-SAA-003")
@_scientific_method(
    "uncertis.replicated_saa", operation="stats.optimization.sample_average_validation"
)
def replicated_saa(
    loss: LossFunction,
    provider: ScenarioProvider,
    x0: Sequence[float],
    *,
    n_scenarios: int,
    n_replicates: int,
    n_holdout: int,
    gradient: GradientFunction | None = None,
    solver: str = "bfgs",
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    failure: str = "refuse",
    penalty: float | None = None,
    solver_options: Mapping[str, Any] | None = None,
    executor: str = "serial",
    workers: int = 1,
) -> SAAValidationReport:
    """Solve SAA on independent batches and validate on a holdout batch.

    Replicate ``r`` uses the batch ``("optimization", r)`` of the provider and
    the holdout uses ``("holdout", 0)``; the partitions never share streams
    [EQ-OPT-SAA-002]. Every decision is evaluated on the same holdout batch,
    so decisions are compared on common scenarios while each holdout standard
    error treats the holdout losses as independent.

    Args:
        loss: ``(x, xi) -> f``.
        provider: The scenario source.
        x0: Finite start for every replicate (the same one, so replicates
            differ only by their batch).
        n_scenarios: Scenarios per optimization batch.
        n_replicates: Positive number of replicates (at least 2 for standard
            errors).
        n_holdout: Scenarios of the holdout batch.
        gradient: Optional gradient callback.
        solver: ``"bfgs"`` or ``"nelder_mead"``.
        bounds: Optional box bounds.
        failure: ``"refuse"``, ``"penalty"`` or ``"exclude"``.
        penalty: Constant for the ``"penalty"`` policy.
        solver_options: Extra solver keywords.
        executor: Executor for drawing the batches.
        workers: Worker count for drawing the batches.

    Returns:
        :class:`SAAValidationReport`.

    Raises:
        ValueError: For invalid counts.
        SampleFailureError: Under ``"refuse"`` when a scenario fails.

    Equation:
        [EQ-OPT-SAA-003].

    References:
        [EQ-OPT-SAA-003], [EQ-OPT-SAA-002].

    """
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int):
        raise ValueError("n_replicates must be a positive integer")
    if n_replicates < 1:
        raise ValueError("n_replicates must be a positive integer")
    results: list[SAAResult] = []
    for r in range(n_replicates):
        batch = provider.draw(
            n_scenarios,
            partition="optimization",
            replicate=r,
            executor=executor,
            workers=workers,
        )
        results.append(
            solve_saa(
                loss,
                batch,
                x0,
                gradient=gradient,
                solver=solver,
                bounds=bounds,
                failure=failure,
                penalty=penalty,
                solver_options=solver_options,
            )
        )
    holdout = provider.draw(
        n_holdout, partition="holdout", replicate=0, executor=executor, workers=workers
    )
    check = SampleAverageObjective(
        holdout, loss, gradient, failure=failure, penalty=penalty
    )
    held: list[float] = []
    held_se: list[float] = []
    held_streaming: list[float] = []
    held_se_streaming: list[float] = []
    for res in results:
        losses = check.losses(res.x)
        mean, se = _mean_and_se(losses)
        held.append(mean)
        held_se.append(se)
        mean_s, se_s = _streaming_mean_and_se(losses)
        held_streaming.append(mean_s)
        held_se_streaming.append(se_s)
    optimal = [res.value for res in results]
    lower, lower_se = _mean_and_se(optimal)
    lower_s, lower_se_s = _streaming_mean_and_se(optimal)
    dimension = len(results[0].x)
    centre = tuple(
        math.fsum(res.x[j] for res in results) / n_replicates for j in range(dimension)
    )
    spread_sd: tuple[float, ...]
    if n_replicates < 2:
        spread_sd = (math.nan,) * dimension
    else:
        spread_sd = tuple(
            math.sqrt(
                math.fsum((res.x[j] - centre[j]) ** 2 for res in results)
                / (n_replicates - 1)
            )
            for j in range(dimension)
        )
    distances = [
        math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(res.x, centre, strict=True)))
        for res in results
    ]
    stationarities = [res.stationarity for res in results]
    n_bad = sum(1 for res in results if not res.converged)
    visits = sum(res.visits for res in results) + check.visits
    failed = sum(res.failed_visits for res in results) + check.failed_visits
    return SAAValidationReport(
        replicates=tuple(results),
        n_scenarios=n_scenarios,
        n_holdout=n_holdout,
        holdout_digest=holdout.digest(),
        optimal_values=tuple(optimal),
        lower_bound_estimate=lower,
        lower_bound_se=lower_se,
        holdout_values=tuple(held),
        holdout_ses=tuple(held_se),
        gap_estimates=tuple(h - lower for h in held),
        gap_ses=tuple(math.sqrt(s * s + lower_se * lower_se) for s in held_se),
        decision_mean=centre,
        decision_std=spread_sd,
        decision_spread=max(distances),
        n_unconverged=n_bad,
        max_stationarity=(
            math.nan
            if any(math.isnan(s) for s in stationarities)
            else max(stationarities)
        ),
        gap_reliable=n_bad == 0 and failed == 0,
        loss_evaluations=sum(res.loss_evaluations for res in results)
        + check.loss_evaluations,
        gradient_evaluations=sum(res.gradient_evaluations for res in results),
        visits=visits,
        failed_visits=failed,
        failure_rate=failed / visits if visits else 0.0,
        failure_policy=failure,
        notes=(
            "the lower-bound estimate is valid only if every replicate is solved "
            "to global optimality",
            "the holdout batch is shared by all decisions and is independent of "
            "the optimization batches",
            "gap standard errors ignore the dependence of a decision on its own "
            "optimal value",
            "solve residuals (max_stationarity, n_unconverged) are separate from "
            "sampling uncertainty",
            *(
                (
                    "scenarios failed under the "
                    f"{failure!r} policy: the bounds refer to the modified "
                    "objective, not to E f, so the gap is not reliable",
                )
                if failed > 0
                else ()
            ),
        ),
        lower_bound_streaming=lower_s,
        lower_bound_se_streaming=lower_se_s,
        holdout_values_streaming=tuple(held_streaming),
        holdout_ses_streaming=tuple(held_se_streaming),
    )
