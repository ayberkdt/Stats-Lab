"""Where a system can go, and proofs that it stays away from somewhere.

Guide: docs/foundations/safe-sets.md, and docs/foundations/regions-of-safety.md for the
regions that a controller can keep. The decisions are recorded in ADR-0657, ADR-0658 and
ADR-0670.

Main entry points:
    ``forward_sets``: states of a linear system after some steps.
    ``controllable_sets``: states from which a target can be reached with limited
        inputs.
    ``smallest_invariant_set``: where a stable system stays under disturbances forever.
    ``largest_invariant_region``: states from which limits are never broken.
    ``worst_case_output``: the largest output of a linear system in continuous time for
        all forces of a given size, and the forces that cause it.
    ``verify_safety``: a proof that a nonlinear system does not enter a region, or an
        initial state that enters it.
    ``disturbed_tube``: boxes around all solutions with unknown forces.
    ``safe_region``: the states from which a controller can keep the limits of a
        nonlinear system for ever, between two proved bounds.
    ``arrival_times``: two bounds of the least time to a target.

Assumptions:
    Sets of linear systems are in discrete time; for boxes and zonotopes in continuous
    time see :func:`uncertis.numerics.verified.linear_reachable_sets`. Nonlinear
    systems are written with operators and ``admath``.

Common pitfalls:
    - Simulated trajectories do not prove that a set was found completely. Everything
      here that claims a proof uses bounds.
    - The proofs are about the equations. An error of the model has to enter as a
      disturbance.
    - For all times use ``safe_region``, or a barrier function for polynomials, see
      :func:`uncertis.dynamics.find_barrier`.

References:
    [EQ-REACH-LIN-001], [EQ-REACH-INV-001], [EQ-REACH-INV-002], [EQ-REACH-WORST-001],
    [EQ-REACH-TUBE-001], [EQ-REACH-KEEP-001], [EQ-REACH-TIME-001],
    [REF-RAKOVIC-ETAL-2005], [REF-KOLMANOVSKY-GILBERT-1998], [REF-AUBIN-2009].

"""

from uncertis.dynamics.reachability._decisions import HeldInput
from uncertis.dynamics.reachability.arrival import ArrivalTimes, arrival_times
from uncertis.dynamics.reachability.invariant import (
    InvariantRegion,
    InvariantSet,
    largest_invariant_region,
    smallest_invariant_set,
)
from uncertis.dynamics.reachability.linear import (
    ControllableSets,
    controllable_sets,
    forward_sets,
)
from uncertis.dynamics.reachability.nonlinear import (
    DisturbedTube,
    SafetyResult,
    Verdict,
    disturbed_tube,
    verify_safety,
)
from uncertis.dynamics.reachability.safe_region import SafeRegion, safe_region
from uncertis.dynamics.reachability.worst_case import (
    WorstCaseOutput,
    worst_case_output,
)

__all__ = [
    "ArrivalTimes",
    "ControllableSets",
    "DisturbedTube",
    "HeldInput",
    "InvariantRegion",
    "InvariantSet",
    "SafeRegion",
    "SafetyResult",
    "Verdict",
    "WorstCaseOutput",
    "arrival_times",
    "controllable_sets",
    "disturbed_tube",
    "forward_sets",
    "largest_invariant_region",
    "safe_region",
    "smallest_invariant_set",
    "verify_safety",
    "worst_case_output",
]
