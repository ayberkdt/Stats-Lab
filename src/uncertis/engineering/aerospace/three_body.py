"""The circular restricted three-body problem: equilibria, orbits and tubes.

A small body moves in the field of two large ones that circle their common
centre. In coordinates that turn with them, with their distance, their total
mass and the rate of turning as units, the motion depends on one number, the
mass ratio ``mu`` ([EQ-AERO-CR3BP-001]). It has five equilibria, the Lagrange
points. About each of the three collinear ones there is a family of planar
periodic orbits, the Lyapunov orbits, and from it the three-dimensional halo
orbits branch off. Both families are computed here by continuation
([EQ-AERO-CR3BP-002]); no table or series of the literature is needed as a
first guess. Their stable and unstable manifolds are the tubes along which a
transfer costs little.

Main entry points:
    ``ThreeBodyProblem``: ``lagrange_points``, ``lyapunov_orbit``,
        ``lyapunov_family``, ``halo_family``, ``manifold_seeds`` and
        ``jacobi_constant``.

Assumptions:
    Circular motion of the primaries and point masses. The third body has no
    influence on them.

Common pitfalls:
    - All quantities are normalized. A length is multiplied by the distance of
      the primaries, a time by the period of their motion over ``2 pi``.
    - The states are positions and velocities in the turning frame, not
      momenta. A velocity in a frame at rest differs by the rotation.
    - Halo orbits come in pairs above and below the plane. ``north`` selects the
      one with the positive initial ``z``.

References:
    [EQ-AERO-CR3BP-001], [EQ-AERO-CR3BP-002], [REF-SZEBEHELY-1967],
    [REF-HOWELL-PERNICKA-1993], [REF-KOON-ETAL-2000], [REF-RICHARDSON-1980].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_real
from uncertis.dynamics import (
    ContinuationError,
    OrbitFamily,
    PeriodicOrbit,
    continue_symmetric_orbits,
    find_symmetric_orbit,
    orbit_manifold_seeds,
)
from uncertis.numerics import TaylorFlow, admath
from uncertis.numerics.linalg import eigen_nonsymmetric

__all__ = ["LagrangePoint", "ThreeBodyProblem"]

#: The reflection ``y -> -y`` with reversed time: signs of (x, y, z, vx, vy, vz).
_MIRROR = (1, -1, 1, -1, 1, -1)


@dataclass(frozen=True, slots=True)
class LagrangePoint:
    """An equilibrium of the restricted three-body problem.

    Attributes:
        name: ``"L1"`` to ``"L5"``.
        position: ``(x, y, 0)``.
        jacobi_constant: Value of the integral there.
        eigenvalues: Eigenvalues of the linearized motion.

    References:
        [EQ-AERO-CR3BP-001], [REF-SZEBEHELY-1967].

    """

    name: str
    position: tuple[float, float, float]
    jacobi_constant: float
    eigenvalues: tuple[complex, ...]

    @property
    @_source("REF-SZEBEHELY-1967", where=None, relation="background")
    def linearly_stable(self) -> bool:
        """Return whether no eigenvalue has a positive real part.

        References:
            [REF-SZEBEHELY-1967]. No mathematical equation is evaluated.

        """
        return all(v.real < 1e-9 for v in self.eigenvalues)


@dataclass(frozen=True)
class ThreeBodyProblem:
    """The circular restricted three-body problem for one mass ratio.

    Attributes:
        mass_ratio: Mass of the smaller primary over the total mass, in ``(0,
            1/2]``. The primaries lie at ``-mu`` and ``1 - mu`` on the x-axis.
        flow: The recorded equations of motion for ``(x, y, z, vx, vy, vz)``.

    References:
        [EQ-AERO-CR3BP-001], [REF-SZEBEHELY-1967].

    """

    mass_ratio: float
    flow: TaylorFlow = field(init=False, repr=False, compare=False)

    @_equation("EQ-AERO-CR3BP-001")
    def __post_init__(self) -> None:
        """Check the mass ratio and record the equations.

        Raises:
            ValueError: If the mass ratio is not in ``(0, 1/2]``.

        References:
            [EQ-AERO-CR3BP-001]. The equations of motion are recorded.

        """
        if not positive_real(self.mass_ratio, "mass_ratio") <= 0.5:
            raise ValueError("mass_ratio must be at most one half")
        object.__setattr__(
            self, "flow", TaylorFlow(lambda t, state: self.motion(state), 6)
        )

    @_equation("EQ-AERO-CR3BP-001")
    @_source("REF-SZEBEHELY-1967", where=None, relation="background")
    def motion(self, state: Sequence[Any]) -> tuple[Any, ...]:
        """Return the velocities and accelerations for a state.

        The function is written with operators and
        :class:`~uncertis.numerics.admath`, so it also runs on intervals and
        series.

        Equation:
            [EQ-AERO-CR3BP-001].

        References:
            [EQ-AERO-CR3BP-001], [REF-SZEBEHELY-1967].

        """
        mu = self.mass_ratio
        x, y, z, u, v, w = state
        off = y * y + z * z
        first = (x + mu) ** 2 + off
        second = (x - 1.0 + mu) ** 2 + off
        a = (1.0 - mu) / (first * admath.sqrt(first))
        b = mu / (second * admath.sqrt(second))
        both = a + b
        return (
            u,
            v,
            w,
            2.0 * v + x - a * (x + mu) - b * (x - 1.0 + mu),
            -2.0 * u + y - both * y,
            -both * z,
        )

    @_equation("EQ-AERO-CR3BP-001")
    @_source("REF-SZEBEHELY-1967", where=None, relation="background")
    def jacobi_constant(self, state: Sequence[float]) -> float:
        """Return the integral ``x^2 + y^2 + 2 (1 - mu)/r1 + 2 mu/r2 - v^2``.

        Equation:
            [EQ-AERO-CR3BP-001].

        References:
            [EQ-AERO-CR3BP-001], [REF-SZEBEHELY-1967].

        """
        mu = self.mass_ratio
        x, y, z, u, v, w = state
        r1 = math.hypot(x + mu, y, z)
        r2 = math.hypot(x - 1.0 + mu, y, z)
        return math.fsum(
            (x * x, y * y, 2 * (1 - mu) / r1, 2 * mu / r2, -u * u, -v * v, -w * w)
        )

    @_equation("EQ-AERO-CR3BP-001")
    @_source("REF-SZEBEHELY-1967", where=None, relation="background")
    def lagrange_points(self) -> tuple[LagrangePoint, ...]:
        """Return the five equilibria with their eigenvalues.

        Equation:
            [EQ-AERO-CR3BP-001].

        References:
            [EQ-AERO-CR3BP-001], [REF-SZEBEHELY-1967].

        """
        mu = self.mass_ratio
        small = (mu / 3.0) ** (1.0 / 3.0)
        guesses = (
            1.0 - mu - 0.9 * small,
            1.0 - mu + small,
            -1.0 - 5.0 * mu / 12.0,
        )
        places = [(self._collinear(g), 0.0, 0.0) for g in guesses]
        height = 0.5 * math.sqrt(3.0)
        places += [(0.5 - mu, height, 0.0), (0.5 - mu, -height, 0.0)]
        found = []
        for k, place in enumerate(places, start=1):
            state = (*place, 0.0, 0.0, 0.0)
            values = eigen_nonsymmetric(self.flow.jacobian(0.0, state))[0]
            found.append(
                LagrangePoint(f"L{k}", place, self.jacobi_constant(state), values)
            )
        return tuple(found)

    @_equation("EQ-AERO-CR3BP-001")
    def _collinear(self, x: float) -> float:
        """Return the zero of the force on the axis near a guess.

        References:
            [EQ-AERO-CR3BP-001]. Newton's method with the exact slope.

        """
        mu = self.mass_ratio
        for _ in range(60):
            a, b = x + mu, x - 1.0 + mu
            force = x - (1 - mu) * a / abs(a) ** 3 - mu * b / abs(b) ** 3
            slope = 1.0 + 2 * (1 - mu) / abs(a) ** 3 + 2 * mu / abs(b) ** 3
            move = force / slope
            # The step never goes past a primary.
            limit = 0.5 * min(abs(a), abs(b))
            x -= max(-limit, min(limit, move))
            if abs(move) <= 2e-16 * abs(x):
                break
        return x

    @_equation("EQ-AERO-CR3BP-002")
    @_source("REF-RICHARDSON-1980", where=None, relation="background")
    def lyapunov_orbit(self, point: int, amplitude: float) -> PeriodicOrbit:
        """Return a small planar periodic orbit about a collinear point.

        Args:
            point: ``1``, ``2`` or ``3``.
            amplitude: Distance of the first crossing of the x-axis from the
                point toward the smaller primary for ``2``, away from it for ``1``
                and ``3``; at most about a tenth of the distance to the nearer
                primary. Follow the family with :meth:`lyapunov_family` for
                larger orbits.

        Returns:
            The orbit, starting on the x-axis on the side with the smaller x.

        Raises:
            ContinuationError: If the amplitude is too large for the linear
                guess.
            ValueError: If the point is not collinear.

        Equation:
            [EQ-AERO-CR3BP-002].

        References:
            [EQ-AERO-CR3BP-002], [REF-RICHARDSON-1980].

        """
        if point not in (1, 2, 3):
            raise ValueError("Lyapunov orbits exist about the points 1, 2 and 3")
        mu = self.mass_ratio
        away = positive_real(amplitude, "amplitude")
        x = self.lagrange_points()[point - 1].position[0]
        pull = (1 - mu) / abs(x + mu) ** 3 + mu / abs(x - 1 + mu) ** 3
        root = math.sqrt(pull * (9.0 * pull - 8.0))
        rate = math.sqrt(0.5 * (2.0 - pull + root))
        ratio = (rate * rate + 1.0 + 2.0 * pull) / (2.0 * rate)
        guess = (x - away, 0.0, 0.0, 0.0, ratio * rate * away, 0.0)
        return find_symmetric_orbit(
            self.flow, guess, math.pi / rate, _MIRROR, fixed=0
        )

    @_equation("EQ-AERO-CR3BP-002")
    @_source("REF-HOWELL-PERNICKA-1993", where=None, relation="background")
    def lyapunov_family(
        self,
        point: int,
        *,
        first: float | None = None,
        max_step: float = 0.03,
        max_points: int = 40,
        stop: Callable[[PeriodicOrbit], bool] | None = None,
    ) -> OrbitFamily:
        """Return the planar orbits about a collinear point, growing in size.

        The bifurcations of the family include the orbit at which the halo
        orbits begin.

        Args:
            point: ``1``, ``2`` or ``3``.
            first: Amplitude of the first orbit.
            max_step: Largest step of the arc length.
            max_points: Largest number of orbits.
            stop: The family ends at the first orbit where it is true.

        Equation:
            [EQ-AERO-CR3BP-002].

        References:
            [EQ-AERO-CR3BP-002], [REF-HOWELL-PERNICKA-1993].

        """
        mu = self.mass_ratio
        x = self.lagrange_points()[point - 1].position[0]
        near = min(abs(x + mu), abs(x - 1 + mu))
        size = 0.02 * near if first is None else first
        return continue_symmetric_orbits(
            self.flow,
            self.lyapunov_orbit(point, size),
            _MIRROR,
            direction=(-1.0, 0.0, 0.0, 0.0),
            step=size,
            max_step=max_step,
            max_points=max_points,
            stop=stop,
        )

    @_equation("EQ-AERO-CR3BP-002")
    @_source("REF-HOWELL-PERNICKA-1993", where=None, relation="background")
    def halo_family(
        self,
        point: int,
        *,
        north: bool = True,
        max_step: float = 0.03,
        max_points: int = 40,
        stop: Callable[[PeriodicOrbit], bool] | None = None,
    ) -> OrbitFamily:
        """Return the halo orbits about a collinear point.

        The planar family is followed to its first branch point with a
        direction out of the plane, and the second branch is taken there.

        Args:
            point: ``1``, ``2`` or ``3``.
            north: Whether the first crossing lies above the plane.
            max_step: Largest step of the arc length.
            max_points: Largest number of orbits.
            stop: The family ends at the first orbit where it is true.

        Raises:
            ContinuationError: If the planar family has no such branch point in
                its first eighty orbits.

        Equation:
            [EQ-AERO-CR3BP-002].

        References:
            [EQ-AERO-CR3BP-002], [REF-HOWELL-PERNICKA-1993].

        """
        family = self.lyapunov_family(
            point,
            max_points=80,
            max_step=max_step,
            # The index of the pair out of the plane passes one there.
            stop=lambda orbit: orbit.stability_indices[1] > 1.0 + 1e-9,
        )
        for special in family.bifurcations:
            direction = special.other_direction
            if special.kind == "branch" and direction and abs(direction[1]) > 0.5:
                sign = 1.0 if (direction[1] > 0.0) == north else -1.0
                return continue_symmetric_orbits(
                    self.flow,
                    special.orbit,
                    _MIRROR,
                    direction=[sign * v for v in direction],
                    step=0.005,
                    max_step=max_step,
                    max_points=max_points,
                    stop=stop,
                )
        raise ContinuationError("the planar family has no branch point here")

    @_equation("EQ-DYN-MAN-002")
    @_source("REF-KOON-ETAL-2000", where=None, relation="background")
    def manifold_seeds(
        self,
        orbit: PeriodicOrbit,
        *,
        stable: bool,
        count: int = 40,
        distance: float = 1e-6,
        side: int = 1,
    ) -> tuple[tuple[float, ...], ...]:
        """Return starting points on the tube of a periodic orbit.

        Integrate them forward for the unstable and backward for the stable
        manifold.

        Args:
            orbit: An unstable periodic orbit of this problem.
            stable: Which manifold.
            count: Number of points along the orbit.
            distance: Distance from the orbit.
            side: ``1`` or ``-1``, the side of the orbit.

        Equation:
            [EQ-DYN-MAN-002].

        References:
            [EQ-DYN-MAN-002], [REF-KOON-ETAL-2000].

        """
        return orbit_manifold_seeds(
            self.flow,
            orbit,
            stable=stable,
            count=count,
            distance=distance,
            side=side,
        )
