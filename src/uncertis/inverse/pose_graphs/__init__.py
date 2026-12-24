"""Networks of attitudes and poses with relative measurements.

Guide: docs/foundations/uncertainty-on-groups.md. The decisions are recorded in
ADR-0641.

Main entry points:
    ``synchronize``, ``RelativePose``, ``SynchronizedPoses``: the best poses for errors
        of the same size in all directions, with a proof that no other choice is better.
    ``adjust_poses``, ``GroupLink``, ``AdjustedPoses``: any Lie group, full covariances,
        prior laws, wrong links, and the laws of the results.

Assumptions:
    The measurements are independent, and they connect all nodes.

Common pitfalls:
    - Relative measurements do not determine the pose of the whole network.
    - A result without a proof can be a local minimum. Look at ``gap``.

References:
    [EQ-POSE-SYNC-001], [EQ-POSE-SYNC-002], [EQ-POSE-ADJ-001], [REF-ROSEN-ETAL-2019],
    [REF-BARFOOT-2024].

"""

from uncertis.inverse.pose_graphs.certified import (
    RelativePose,
    SynchronizedPoses,
    synchronize,
)
from uncertis.inverse.pose_graphs.least_squares import (
    AdjustedPoses,
    GroupLink,
    adjust_poses,
)

__all__ = [
    "AdjustedPoses",
    "GroupLink",
    "RelativePose",
    "SynchronizedPoses",
    "adjust_poses",
    "synchronize",
]
