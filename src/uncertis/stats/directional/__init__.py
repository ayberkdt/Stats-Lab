"""Laws of directions, rotations and poses.

Guide: docs/foundations/uncertainty-on-groups.md. The decisions are recorded in
ADR-0639.

Main entry points:
    Directions: ``VonMisesFisher``, ``Bingham``.
    Rotations: ``MatrixFisher``, ``DiffusedRotation``.
    Rotations, poses and other groups: ``GroupNormal``, ``fuse``, ``FusedNormal``.

Assumptions:
    Every class states the measure to which its density belongs: the uniform probability
    measure on the sphere, the Haar probability measure on the rotations, or the Haar
    measure that is the volume of small vectors.

Common pitfalls:
    - Densities with respect to different measures cannot be compared.
    - Averages of angles or of quaternion components are not mean rotations.

References:
    [EQ-DIR-VMF-001], [EQ-DIR-BINGHAM-001], [EQ-DIR-FISHER-001],
    [EQ-DIR-NORMAL-001], [REF-MARDIA-JUPP-1999].

"""

from uncertis.stats.directional.group_normal import FusedNormal, GroupNormal, fuse
from uncertis.stats.directional.rotations import DiffusedRotation, MatrixFisher
from uncertis.stats.directional.sphere import Bingham, VonMisesFisher

__all__ = [
    "Bingham",
    "DiffusedRotation",
    "FusedNormal",
    "GroupNormal",
    "MatrixFisher",
    "VonMisesFisher",
    "fuse",
]
