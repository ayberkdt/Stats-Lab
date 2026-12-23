"""Three-body laboratory: the space between two bodies has a structure.

A spacecraft between the Earth and the Moon has no closed solution, but its motion is
organized by a few objects: equilibria, families of periodic orbits, and the tubes that
lead to these orbits and away from them. All of them are computed here from the
equations alone, without a table of the literature.

Definitions:
    ``mu``: mass of the smaller body divided by the total mass.
    ``C``: the constant of Jacobi, the only integral of the motion. A smaller value
        means more energy.
    ``planar family``: periodic orbits about a collinear equilibrium in the plane of
        the two bodies.
    ``halo orbit``: a periodic orbit out of this plane that branches from the planar
        family.
    ``stability index``: half of the sum of a pair of reciprocal multipliers. An index
        between -1 and 1 belongs to a stable pair.
    ``tube``: the unstable manifold of a periodic orbit.

Assumptions:
    - Circular motion of the two bodies, point masses, no other forces.
    - Lengths in units of the distance of the bodies, times in units of the inverse
      rate of their motion.

Equations:
    EQ-AERO-CR3BP-001: motion and constant of Jacobi in the turning frame.
    EQ-AERO-CR3BP-002: symmetric periodic orbits and the start of the halo family.
    EQ-DYN-ORB-002: multipliers of a periodic orbit.
    EQ-DYN-MAN-002: starting points on a tube.
    EQ-AD-TAYLOR-001: integration by Taylor series.

Diagnostics:
    - Every orbit closes to better than ``1e-9``.
    - The constant of Jacobi is the same along every trajectory of the tube.
    - Close to the Moon the indices of the halo orbits lie near or within
      ``[-1, 1]``; such orbits need little control.

Cost and error:
    - Taylor series of high order with a step control for rounding errors; the
      constant of Jacobi drifts by less than ``1e-11``.
    - The families are found by continuation, with about a hundred halo orbits.
    - Real motion differs from this model by the eccentricity of the lunar orbit and
      the attraction of the Sun.

References:
    REF-SZEBEHELY-1967: the restricted problem.
    REF-HOWELL-PERNICKA-1993: halo orbits and their stability.
    REF-KOON-ETAL-2000: tubes and transport.

"""

from __future__ import annotations

import math
import random
from pathlib import Path

from uncertis.dynamics import OrbitFamily, PeriodicOrbit
from uncertis.engineering.aerospace import ThreeBodyProblem
from uncertis.visualization import save_figure
from uncertis.visualization.theme import (
    active_palette,
    axis_labels,
    band,
    direct_labels,
    line,
    new_axes,
    themed,
    title_block,
)

EARTH_MOON = 0.012150585609624
KILOMETRES = 384_400.0
# Seed of the choice of the trajectory whose integral is checked.
SEED = 2026


def path_of(
    problem: ThreeBodyProblem, orbit: PeriodicOrbit, count: int = 160
) -> tuple[list[float], list[float]]:
    """Return points of a periodic orbit in the plane.

    References:
        [EQ-AD-TAYLOR-001]. The dense output of one integration.

    """
    flow = problem.flow.integrate(orbit.state, orbit.period, dense=True)
    states = [flow(orbit.period * k / count) for k in range(count + 1)]
    return [s[0] for s in states], [s[1] for s in states]


@themed
def structure_figure(problem: ThreeBodyProblem, output: Path) -> None:
    """Draw two planar families and the tube of one orbit.

    References:
        [EQ-AERO-CR3BP-002], [EQ-DYN-MAN-002], [REF-KOON-ETAL-2000],
        [REF-MATPLOTLIB].

    """
    axes = new_axes(figsize=(7.6, 5.4))
    palette = active_palette()
    families: list[OrbitFamily] = []
    named = False
    for point in (1, 2):
        family = problem.lyapunov_family(point, max_points=16)
        families.append(family)
        worst = max(orbit.closure for orbit in family.orbits)
        print(f"L{point}: {len(family.orbits)} planar orbits, closure {worst:.1e}")
        for orbit in family.orbits[4::3]:
            x, y = path_of(problem, orbit)
            name = None if named else "periodic orbits about the equilibria"
            line(axes, x, y, color=palette.series[0], width=1.4, label=name)
            named = True
    orbit = families[0].orbits[7]
    energy = problem.jacobi_constant(orbit.state)
    seeds = problem.manifold_seeds(orbit, stable=False, count=36, side=1)
    chosen = random.Random(SEED).randrange(len(seeds))
    for index, seed in enumerate(seeds):
        span = 2.6 * orbit.period
        flow = problem.flow.integrate(seed, span, dense=True)
        states = [flow(span * k / 400) for k in range(401)]
        # The picture ends where a trajectory leaves the frame or meets the Moon.
        kept = []
        for s in states:
            if (
                abs(s[1]) > 0.2
                or math.dist(s[:2], (1.0 - problem.mass_ratio, 0.0)) < 0.005
            ):
                break
            kept.append(s)
        axes.plot(
            [s[0] for s in kept],
            [s[1] for s in kept],
            color=palette.series[1],
            linewidth=0.6,
            alpha=0.7,
            label="trajectories that leave one of them" if index == 0 else None,
        )
        if index == chosen:
            drift = max(abs(problem.jacobi_constant(s) - energy) for s in kept)
            print(f"trajectory {index}: constant of Jacobi changes by {drift:.1e}")
    moon = 1.0 - problem.mass_ratio
    axes.plot([moon], [0.0], "o", color=palette.ink, markersize=6)
    axes.text(moon, 0.108, "Moon", ha="center", color=palette.ink)
    axes.plot([moon, moon], [0.008, 0.103], color=palette.muted, linewidth=0.8)
    for point, height in zip(
        problem.lagrange_points()[:2], (0.078, 0.111), strict=True
    ):
        x, y, _ = point.position
        axes.plot([x], [y], "x", color=palette.ink, markersize=6)
        axes.text(x, height, point.name, ha="center", color=palette.ink)
    axes.set_aspect("equal")
    axes.set_xlim(0.72, 1.28)
    axes.set_ylim(-0.2, 0.2)
    axis_labels(axes, "x, toward the Moon", "y")
    title_block(
        axes,
        "A tube leads from the first equilibrium to the Moon",
        "Earth and Moon in the turning frame, lengths in units of their distance",
    )
    legend = axes.legend(loc="lower right", frameon=False)
    for handle in legend.get_lines():
        handle.set_linewidth(2.0)
        handle.set_alpha(1.0)
    save_figure(axes.figure, output / "three-body-structure.png")
    axes.figure.clear()


@themed
def stability_figure(problem: ThreeBodyProblem, output: Path) -> None:
    """Draw the stability of the halo family over its distance from the Moon.

    References:
        [EQ-AERO-CR3BP-002], [EQ-DYN-ORB-002], [REF-HOWELL-PERNICKA-1993],
        [REF-MATPLOTLIB].

    """
    moon = 1.0 - problem.mass_ratio
    family = problem.halo_family(
        2,
        max_points=120,
        max_step=0.03,
        stop=lambda o: math.dist(o.state[:3], (moon, 0.0, 0.0)) < 0.006,
    )
    distances, first, second = [], [], []
    stable = 0
    for orbit in family.orbits:
        half = problem.flow.integrate(orbit.state, 0.5 * orbit.period).final
        near = min(math.dist(s[:3], (moon, 0.0, 0.0)) for s in (orbit.state, half))
        indices = sorted((abs(v) for v in orbit.stability_indices), reverse=True)
        distances.append(near * KILOMETRES / 1000.0)
        first.append(indices[0])
        second.append(indices[1])
        stable += indices[0] <= 1.0 + 1e-9
    print(
        f"halo family of L2: {len(family.orbits)} orbits, closest approach "
        f"{min(distances):.1f} thousand km, {stable} with all indices in [-1, 1]"
    )
    axes = new_axes(figsize=(7.2, 4.4))
    palette = active_palette()
    band(axes, [0.0, 60.0], [0.1, 0.1], [1.0, 1.0], color=palette.series[0])
    line(axes, distances, first, color=palette.series[1])
    line(axes, distances, second, color=palette.series[2])
    axes.set_yscale("log")
    axes.set_ylim(0.1, 1500.0)
    axes.set_xlim(0.0, 60.0)
    axis_labels(
        axes, "Smallest distance from the Moon", "Stability index", x_unit="1000 km"
    )
    title_block(
        axes,
        "Halo orbits become almost stable close to the Moon",
        "Northern family of the second equilibrium; stable where both lie in the band",
    )
    k = distances.index(max(distances))
    direct_labels(
        axes,
        [
            (distances[k], first[k], "larger index", palette.series[1]),
            (distances[k], second[k], "smaller index", palette.series[2]),
        ],
    )
    save_figure(axes.figure, output / "three-body-halo-stability.png")
    axes.figure.clear()


def main() -> None:
    """Compute equilibria, families and tubes, and write the figures.

    References:
        [EQ-AERO-CR3BP-001], [REF-SZEBEHELY-1967].

    """
    output = Path(__file__).parent / "generated"
    problem = ThreeBodyProblem(EARTH_MOON)
    for point in problem.lagrange_points():
        x, y, _ = point.position
        print(
            f"{point.name}: x = {x:.6f}, y = {y:.6f}, stable: {point.linearly_stable}"
        )
    structure_figure(problem, output)
    stability_figure(problem, output)


if __name__ == "__main__":
    main()
