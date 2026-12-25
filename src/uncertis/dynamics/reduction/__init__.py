"""Models with few states in place of large linear systems, with a bound of the error.

Guide: docs/foundations/large-linear-systems.md. The decisions are recorded in ADR-0652,
ADR-0667, ADR-0668 and ADR-0669.

Main entry points:
    ``LinearSystem``: ``M x' = A x + B u``, ``y = C x + D u``, with its transfer
        function and the standard deviation of its outputs under white noise.
    ``balanced_truncation``: the states that matter between inputs and outputs. The
        error of the transfer function is bounded at every frequency.
    ``project``: the motion inside of a space of given functions, with the same kind of
        bound.
    ``reduce_family``: one space and small models with a bound for all values of
        parameters. With a ``SystemFamily`` of fixed parts new models cost the same for
        all sizes. ``SpaceFamily`` interpolates spaces without a bound.
    ``memory_states``, ``with_memory``: springs, dampers and flows with memory as
        ordinary states.

Assumptions:
    Linear systems with constant coefficients that are stable. For sparse systems the
    bound needs an energy ``x' M x`` that falls from every start.

Common pitfalls:
    - The bound compares two models with each other. It says nothing about the distance
      of the large model from the real system.

References:
    [EQ-REDUCE-BT-001], [EQ-REDUCE-PROJ-001], [REF-ANTOULAS-2005].

"""

from uncertis.dynamics.reduction.affine import SystemFamily
from uncertis.dynamics.reduction.balancing import ReducedModel, balanced_truncation
from uncertis.dynamics.reduction.memory import (
    MemoryStates,
    memory_states,
    with_memory,
)
from uncertis.dynamics.reduction.parametric import (
    ModelFamily,
    SpaceFamily,
    reduce_family,
)
from uncertis.dynamics.reduction.projection import Projection, project
from uncertis.dynamics.reduction.systems import LinearSystem

__all__ = [
    "LinearSystem",
    "MemoryStates",
    "ModelFamily",
    "Projection",
    "ReducedModel",
    "SpaceFamily",
    "SystemFamily",
    "balanced_truncation",
    "memory_states",
    "project",
    "reduce_family",
    "with_memory",
]
