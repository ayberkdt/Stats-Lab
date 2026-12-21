"""Deterministic child seeds for named parallel tasks.

A study that runs tasks in parallel (replicates, chains, bootstrap batches)
must give every task a stream that depends only on the root seed and the
task name, never on the order in which workers start or on Python's salted
``hash``. :class:`SeedLineage` derives one 64-bit seed per task name by the
SplitMix64 path rule of :func:`uncertis.core.derive_seed`
[EQ-MEAS-OBS-006], refuses a repeated name (two tasks must not share a
stream), and records the ``(path, seed)`` pairs it issued so that a result
can store its seed lineage. :func:`run_named_tasks` runs the tasks in a
thread pool and returns the results in the order of the names, so serial and
parallel runs agree.

Experimental (unreleased; ADR-0170).

References:
    [REF-STEELE-LEA-FLOOD-2014]. Equation [EQ-MEAS-OBS-006].

"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core.random_streams import derive_seed

__all__ = ["SeedLineage", "run_named_tasks"]

T = TypeVar("T")


@dataclass
class SeedLineage:
    """Seeds of named tasks under one root seed and stage.

    Attributes:
        root: Non-negative root seed.
        stage: Text naming the stage; seeds of different stages differ even
            for equal task names.
        issued: The ``(task name, seed)`` pairs handed out so far, in order.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """

    root: int
    stage: str = "tasks"
    issued: dict[str, int] = field(default_factory=dict)

    @_equation("EQ-MEAS-OBS-006")
    def __post_init__(self) -> None:
        """Validate the root seed and the stage name.

        Raises:
            TypeError: If the root is not an integer.
            ValueError: If the root is negative or the stage is empty.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        derive_seed(self.root)
        if not self.stage:
            raise ValueError("stage must be nonempty")

    @_equation("EQ-MEAS-OBS-006")
    def seed(self, name: str) -> int:
        """Return the seed of a task, and record it.

        Args:
            name: Nonempty task name.

        Returns:
            ``derive_seed(root, stage, name)``; the same name always gives
            the same seed and different names give different seeds.

        Raises:
            ValueError: If the name is empty.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        if not isinstance(name, str) or not name:
            raise ValueError("task names must be nonempty text")
        value = derive_seed(self.root, self.stage, name)
        self.issued[name] = value
        return value

    @_equation("EQ-MEAS-OBS-006")
    def claim(self, names: Sequence[str]) -> dict[str, int]:
        """Issue seeds for several tasks, refusing repeated names.

        Args:
            names: Distinct task names; the result keeps this order.

        Returns:
            Mapping from name to seed in the order of ``names``.

        Raises:
            ValueError: If a name repeats.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        if len(set(names)) != len(names):
            raise ValueError("task names must be distinct")
        return {name: self.seed(name) for name in names}

    @_equation("EQ-MEAS-OBS-006")
    def generator(self, name: str) -> random.Random:
        """Return a fresh Mersenne Twister seeded for the task.

        Args:
            name: Task name.

        Returns:
            A new :class:`random.Random`; two calls restart the same stream.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        return random.Random(self.seed(name))

    @_equation("EQ-MEAS-OBS-006")
    def record(self) -> tuple[tuple[str, int], ...]:
        """Return the issued seeds as ``(path, seed)`` pairs, sorted by path.

        The path is ``"<stage>/<task name>"``; the sorted tuple can be
        stored as the ``seed_lineage`` of a result record.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        return tuple(
            sorted((f"{self.stage}/{name}", s) for name, s in self.issued.items())
        )


@_equation("EQ-MEAS-OBS-006")
@_scientific_method(
    "uncertis.run_named_tasks", operation="workflow.tasks.run_seeded_batch"
)
def run_named_tasks(
    lineage: SeedLineage,
    names: Sequence[str],
    task: Callable[[str, int], T],
    *,
    workers: int = 1,
) -> list[T]:
    """Run ``task(name, seed)`` for every name and return results in order.

    Args:
        lineage: The seed lineage that issues the task seeds.
        names: Distinct task names.
        task: Function of the task name and its seed; it must not share
            mutable state between tasks.
        workers: Number of threads; ``1`` runs serially.

    Returns:
        The results in the order of ``names``, whatever the completion order.

    Raises:
        ValueError: If ``workers`` is not a positive integer or a name
            repeats.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    seeds = lineage.claim(names)
    if workers == 1:
        return [task(name, seeds[name]) for name in names]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, name, seeds[name]) for name in names]
        return [future.result() for future in futures]
