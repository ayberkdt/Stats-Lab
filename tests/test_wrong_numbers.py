"""Numbers that are infinite or no numbers must not lead to an answer.

A sensor that fails, an overflow or a gap in a table gives such numbers. ``max`` and
``min`` pass over them, and a comparison with them is never true, so a check like
``if x < 0: raise`` lets them through. Every call of the tables below is made once with
good numbers. Then one number after the other is replaced, and the call must refuse.

Places where an infinite number has a meaning, such as a limit that does not exist, are
in a table of their own.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import importlib.util
import math
import random
import unittest
from collections.abc import Callable, Iterator, Mapping
from fractions import Fraction
from typing import Any, NamedTuple

from uncertis import dynamics
from uncertis.core._checks import finite_entries, interval_ends, largest_error
from uncertis.dynamics import control, operators, reachability, reduction, symmetry
from uncertis.dynamics.geometric import (
    integrate_gauss,
    integrate_on_group,
    rotation_exponential,
    rotation_logarithm,
)
from uncertis.dynamics.stochastic import FieldNoise, StochasticField, simulate_reaction
from uncertis.inverse import filtering, pose_graphs
from uncertis.numerics import (
    Dual,
    admath,
    fractional,
    integral_equations,
    lie,
    matrix_equations,
    sets,
    spectral,
    topology,
)
from uncertis.numerics.lie import SE2, SE3, SE23, SO3
from uncertis.numerics.optimize import Grassmann
from uncertis.numerics.pde import effective_property
from uncertis.numerics.verified import smallest_value
from uncertis.stats import directional
from uncertis.stats.descriptive import count_modes
from uncertis.stats.multivariate import TracyWidom, largest_eigenvalue_test
from uncertis.stats.processes import BrownianMotion, SquaredPathLaw, first_passage

HAS_NUMPY = importlib.util.find_spec("numpy") is not None

TURN = [0.1, 0.2, 0.3]
SPREAD = [[0.02, 0.001, 0.0], [0.001, 0.01, 0.002], [0.0, 0.002, 0.015]]
STABLE = [[-1.0, 2.0, 0.1], [0.0, -2.0, 0.3], [0.0, 0.1, -1.5]]
EVEN = [[2.0, 0.1, 0.0], [0.1, 1.0, 0.2], [0.0, 0.2, 1.5]]
ENTRY = [[1.0], [0.5], [0.2]]
EXIT = [[1.0, 0.0, 1.0]]
SMALL = [[0.5, 0.1], [0.0, 0.4]]
WALLS = [[-1.0, 1.0], [-1.5, 1.5]]
CHAIN = [[0.9, 0.1, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0], [0.0, 0.0, 0.8, 0.2]]
CHAIN += [[0.0, 0.05, 0.15, 0.8]]


class Trial(NamedTuple):
    """A call and numbers that fit to it."""

    call: Callable[..., Any]
    numbers: tuple[Any, ...]


Trials = Mapping[str, Trial]


def places(value: Any, path: tuple[int, ...] = ()) -> Iterator[tuple[int, ...]]:
    """Yield the positions of all numbers in nested lists."""
    if isinstance(value, (list, tuple)):
        for k, entry in enumerate(value):
            yield from places(entry, (*path, k))
    else:
        yield path


def replaced(value: Any, path: tuple[int, ...], new: float) -> Any:
    """Return nested lists with another number at one position."""
    if not path:
        return new
    changed = list(value)
    changed[path[0]] = replaced(changed[path[0]], path[1:], new)
    return changed


def turns(vectors: Any) -> list[lie.GroupElement]:
    """Return rotations from their vectors."""
    return [SO3.exp(v) for v in vectors]


def spot(count: int, size: int) -> list[list[float]]:
    """Return a few random points."""
    draw = random.Random(4)
    return [[draw.uniform(-1.0, 1.0) for _ in range(size)] for _ in range(count)]


def features(s: Any) -> list[Any]:
    """Return four functions of a state."""
    return [1.0, s[0], s[1], s[0] ** 2]


def cart(x: Any, u: Any) -> tuple[Any, Any]:
    """Return speed and acceleration of a cart."""
    return x[1], u


STATES = spot(12, 2)
AFTER = [[0.9 * a, 0.5 * b + 0.3 * a * a] for a, b in STATES]
KOOPMAN = operators.koopman_operator(features, STATES, AFTER)
SWING = control.ControlAffineSystem(
    dimension=2,
    inputs=(lambda s: [0.0, 1.0],),
    drift=lambda s: [s[1], -admath.sin(s[0]) - 0.2 * s[1]],
)
ROLLING = control.ControlAffineSystem(
    dimension=3,
    inputs=(
        lambda s: [admath.cos(s[2]), admath.sin(s[2]), 0.0],
        lambda s: [0.0, 0.0, 1.0],
    ),
)
LIFTED = operators.lifted_predictor(SWING, [(-1.0, 1.0), (-2.0, 2.0)], 2)
SAFE = reachability.safe_region(cart, WALLS, [-1.0, 1.0], 0.3, cells=8)
TIMES = reachability.arrival_times(
    cart, WALLS, [(-0.4, 0.4), (-0.6, 0.6)], [-1.0, 1.0], 0.3, cells=8
)
SQUARE = sets.ConstrainedZonotope((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
ROUND = sets.Ellipsoid((0.0, 1.0), ((1.0, 0.1), (0.1, 2.0)))


def network(vectors: Any, spread: Any) -> pose_graphs.AdjustedPoses:
    """Return three attitudes from three relative measurements."""
    pairs = ((0, 1), (1, 2), (0, 2))
    return pose_graphs.adjust_poses(
        [
            pose_graphs.GroupLink(i, j, directional.GroupNormal(SO3.exp(v), spread))
            for (i, j), v in zip(pairs, vectors, strict=True)
        ]
    )


def model(noise: Any) -> filtering.GroupModel:
    """Return a turning body whose vertical is measured."""
    down = filtering.GroupSensor(lambda x: x.inverse().act((0.0, 0.0, 1.0)), noise)
    return filtering.GroupModel(
        directional.GroupNormal(SO3.identity(), noise),
        lambda x, u: x @ SO3.exp(u),
        noise,
        {"down": down},
    )


def filtered(run: Callable[..., Any]) -> Trial:
    """Return a filter with two readings and two controls."""
    return Trial(
        lambda y, u: run(model(SPREAD), [{"down": v} for v in y], u),
        ([[0.0, 0.0, 1.0], [0.0, 0.1, 1.0]], [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]),
    )


GROUPS: Trials = {
    "a rotation": Trial(SO3.exp, (TURN,)),
    "a pose": Trial(SE3.exp, ([*TURN, 1.0, 2.0, 3.0],)),
    "a pose in the plane": Trial(SE2.exp, (TURN,)),
    "stored numbers": Trial(SE3.element, ([1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0],)),
    "a matrix and a vector": Trial(
        SE3.from_matrix, ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], TURN)
    ),
    "a Jacobian": Trial(SO3.left_jacobian, (TURN,)),
    "a random pose": Trial(lambda s: SE3.random(1, s), (1.0,)),
    "a way between": Trial(
        lambda a, b, t: lie.interpolate(SO3.exp(a), SO3.exp(b), t),
        (TURN, [0.3, 0.2, 0.1], 0.5),
    ),
    "a mean": Trial(
        lambda v, w: lie.intrinsic_mean(turns(v), w), (spot(4, 3), [1.0, 2.0, 1.0, 1.0])
    ),
    "the last step of a mean": Trial(
        lambda t: lie.intrinsic_mean(turns(spot(4, 3)), tolerance=t), (1e-10,)
    ),
    "a median": Trial(lambda v: lie.intrinsic_median(turns(v)), (spot(4, 3),)),
    "a curve": Trial(
        lambda t, v, w: lie.interpolating_spline(t, turns(v), start_velocity=w),
        ([0.0, 1.0, 2.0], [[0.0, 0.0, 0.1 * k] for k in range(3)], TURN),
    ),
    "a series": Trial(
        lambda x, y: lie.logarithm_of_product(x, y, lie.named_algebra("so(3)")),
        ([0.1, 0.2, 0.05], [0.05, 0.02, 0.1]),
    ),
    "a splitting": Trial(
        lambda a: lie.splitting_error([("A", a), ("B", 1), ("A", 1.0 - a)], 3), (0.5,)
    ),
    "a motion with noise": Trial(
        lie.RotationFunction((((1.0,),), tuple(map(tuple, EVEN)))).evolved,
        (TURN, EVEN, 0.5),
    ),
    "a factor": Trial(
        lambda v: lie.RotationFunction((((1.0,),),)).multiplied(lambda _: v), (0.7,)
    ),
    "a mean value": Trial(
        lambda v: lie.RotationFunction((((1.0,),),)).expectation(lambda _: (v,)), (0.7,)
    ),
}

LAWS: Trials = {
    "a direction": Trial(
        lambda m, k: directional.VonMisesFisher(tuple(m), k), ([0.0, 0.0, 1.0], 3.0)
    ),
    "an axis": Trial(directional.Bingham, (EVEN,)),
    "an attitude": Trial(directional.MatrixFisher, (EVEN,)),
    "a spread": Trial(lambda s: directional.GroupNormal(SO3.identity(), s), (SPREAD,)),
    "estimates": Trial(
        lambda a, b: directional.fuse(
            [directional.GroupNormal(SO3.exp(v), SPREAD) for v in (a, b)]
        ),
        (TURN, [0.1, 0.1, 0.3]),
    ),
    "a network": Trial(network, ([TURN, TURN, [0.2, 0.4, 0.6]], SPREAD)),
    "an ordinary filter": filtered(filtering.group_kalman_filter),
    "a filter with points": filtered(filtering.group_unscented_filter),
    "a filter with particles": filtered(
        lambda m, y, u: filtering.group_particle_filter(m, y, u, particles=20, seed=1)
    ),
    "an inertial step": Trial(
        lambda w, f, t, g: filtering.inertial_step(SE23.identity(), w, f, t, g),
        (TURN, [0.0, 0.0, 9.8], 0.1, [0.0, 0.0, -9.8]),
    ),
    "modes": Trial(
        lambda v: count_modes(v, replicates=19, seed=1),
        ([0.1, 0.2, 0.25, 0.3, 2.0, 2.1, 2.2, 2.3],),
    ),
    "a law of eigenvalues": Trial(TracyWidom(1).cdf, (0.1,)),
    "a largest eigenvalue": Trial(
        lambda v, s: largest_eigenvalue_test(v, 100, 10, noise_variance=s), (2.0, 1.0)
    ),
    "a passage": Trial(
        lambda b, x, t: first_passage(BrownianMotion(0.0, 1.0), lambda _: b, x, t),
        (1.0, 0.0, 1.0),
    ),
    "a squared path": Trial(SquaredPathLaw, ([0.5, 0.3, 0.1],)),
}

MATRICES: Trials = {
    "a function": Trial(lambda a: spectral.matrix_function(admath.exp, a), (STABLE,)),
    "a function without a value": Trial(
        lambda v: spectral.matrix_function(lambda z: v * z, STABLE), (0.5,)
    ),
    "an exponential": Trial(
        lambda a, v, t: spectral.exponential_action(a, v, t),
        (STABLE, [1.0, 0.0, 2.0], 0.7),
    ),
    "a rate of growth": Trial(
        lambda g: spectral.exponential_action(STABLE, [1.0, 0.0, 2.0], 0.7, growth=g),
        (2.0,),
    ),
    "a bound of growth": Trial(spectral.growth_rate_bound, (STABLE,)),
    "a gain": Trial(spectral.h_infinity_norm, (STABLE, ENTRY, EXIT)),
    "a resolvent": Trial(spectral.resolvent_norm, (STABLE, 1.0)),
    "steps in time": Trial(
        lambda x, t: spectral.exponential_rosenbrock(lambda s: [-(s[0] ** 3)], x, t),
        ([1.0], [0.0, 0.5, 1.0]),
    ),
    "an equation": Trial(matrix_equations.solve_sylvester, (STABLE, SMALL, spot(3, 2))),
    "a large equation": Trial(matrix_equations.low_rank_lyapunov, (STABLE, ENTRY)),
    "a shift": Trial(
        lambda p: matrix_equations.low_rank_lyapunov(STABLE, ENTRY, shifts=[p]),
        (-1.0,),
    ),
    "a feedback": Trial(matrix_equations.low_rank_riccati, (STABLE, ENTRY, EXIT)),
    "a small model": Trial(
        lambda a, b, c: reduction.balanced_truncation(
            reduction.LinearSystem(a, b, c), order=1
        ),
        (STABLE, ENTRY, EXIT),
    ),
    "a model in a space": Trial(
        lambda v: reduction.project(reduction.LinearSystem(STABLE, ENTRY, EXIT), v),
        ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],),
    ),
    "states for a memory": Trial(reduction.memory_states, (0.5, [0.1, 10.0], 1e-2)),
    "a subspace": Trial(Grassmann(3, 2).spanned, ([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],)),
}

OPERATORS: Trials = {
    "pairs of states": Trial(
        lambda a, b: operators.koopman_operator(features, a, b), (STATES, AFTER)
    ),
    "weights": Trial(
        lambda w: operators.koopman_operator(features, STATES, AFTER, weights=w),
        ([1.0] * 12,),
    ),
    "a function without a value": Trial(
        lambda v: operators.koopman_operator(lambda s: [1.0, v * s[0]], STATES, AFTER),
        (0.5,),
    ),
    "a residual": Trial(KOOPMAN.residual, (0.9, [0.0, 1.0, 0.0, 0.0])),
    "a mode": Trial(KOOPMAN.best_mode, (0.9,)),
    "a bound of residuals": Trial(KOOPMAN.residual_floor, (0.9,)),
    "a smaller span": Trial(KOOPMAN.restricted, ([[1.0, 0.0, 0.0, 0.0]],)),
    "a density": Trial(KOOPMAN.spectral_density, ([0.0, 1.0, 0.0, 0.0], [0.0, 0.5])),
    "delays": Trial(
        lambda v: operators.delay_vectors(v, 2), ([0.1 * k for k in range(6)],)
    ),
    "boxes": Trial(
        lambda a, b, v: operators.box_transitions(
            lambda s: [v * s[0]], a, b, [4], samples=3
        ),
        ([-1.0], [1.0], 0.5),
    ),
    "sets that go together": Trial(lambda m: operators.coherent_sets(m, 2), (CHAIN,)),
    "a rate": Trial(
        lambda d, e: operators.relaxation_rate(lambda x: -x, d, tuple(e)),
        (1.0, [-4.0, 4.0]),
    ),
    "a polynomial system": Trial(
        lambda c, x, t: operators.carleman_system(
            lambda s: [-s[0] + 0.1 * s[0] ** 2], c
        ).solution(x, t),
        ([0.0], [0.3], 0.5),
    ),
    "a horizon": Trial(
        lambda x: operators.carleman_system(
            lambda s: [-s[0] + 0.1 * s[0] ** 2], [0.0]
        ).horizon(x),
        ([0.3],),
    ),
    "a region": Trial(
        lambda r: operators.lifted_predictor(SWING, [tuple(p) for p in r], 2),
        ([[-1.0, 1.0], [-2.0, 2.0]],),
    ),
    "a tube": Trial(
        lambda x, u, h, e: LIFTED.tube(x, u, h, start_error=e),
        ([0.1, 0.0], [[0.1], [0.2]], 0.05, [0.0, 0.01]),
    ),
    "a closed system": Trial(
        lambda x, t: symmetry.closed_observables(
            symmetry.polynomial_system(lambda s: [s[1], -s[0]], 2), 2
        ).solution([lambda q: q[0] ** 2], x, t),
        ([0.5, 0.2], 0.3),
    ),
    "a normal start": Trial(
        symmetry.normal_start, ([0.0, 1.0], [[1.0, 0.1], [0.1, 1.0]])
    ),
}

SETS: Trials = {
    "a polyhedron": Trial(
        lambda c, g: sets.ConstrainedZonotope(tuple(c), tuple(map(tuple, g))),
        ([0.0, 1.0], [[1.0, 0.0], [0.5, 0.5]]),
    ),
    "an ellipsoid": Trial(
        lambda c, q: sets.Ellipsoid(tuple(c), q), ([0.0, 1.0], [[1.0, 0.1], [0.1, 2.0]])
    ),
    "a largest value": Trial(SQUARE.support, ([1.0, 1.0],)),
    "a point": Trial(SQUARE.contains, ([0.5, 0.5],)),
    "a sum": Trial(lambda d: ROUND.plus(ROUND, direction=d), ([1.0, 0.5],)),
    "limits and inputs": Trial(
        lambda w, u, p: reachability.safe_region(cart, w, u, p, cells=8),
        (WALLS, [-1.0, 1.0], 0.3),
    ),
    "forces": Trial(
        lambda f: reachability.safe_region(
            cart, WALLS, [-1.0, 1.0], 0.3, forces=f, cells=8
        ),
        ([0.0, 0.1],),
    ),
    "a system without a value": Trial(
        lambda v: reachability.safe_region(
            lambda x, u: (v * x[1], u), WALLS, [-1.0, 1.0], 0.3, cells=8
        ),
        (1.0,),
    ),
    "a state": Trial(SAFE.verdict, ([0.1, 0.1],)),
    "a state for a guard": Trial(SAFE.allowed, ([0.1, 0.1],)),
    "a state for the least time": Trial(TIMES.bounds, ([0.1, 0.1],)),
    "a state for the next input": Trial(TIMES.next_input, ([0.1, 0.1],)),
    "a set around solutions": Trial(
        lambda x, t, f: reachability.disturbed_tube(lambda _, s: [-s[0]], x, t, f),
        ([0.5], 1.0, [0.1]),
    ),
    "starts": Trial(
        lambda x, t: reachability.verify_safety(
            lambda _, s: [-s[0]], [tuple(p) for p in x], [lambda s: s[0] - 3.0], t
        ),
        ([[0.4, 0.5]], 1.0),
    ),
    "worst forces": Trial(
        lambda a, b, c, w: reachability.worst_case_output(a, b, c, w, 1.0),
        (STABLE, ENTRY, [1.0, 0.0, 0.0], [0.5]),
    ),
    "an invariant region": Trial(
        lambda a, b: reachability.largest_invariant_region(a, [tuple(p) for p in b]),
        (SMALL, [[-1.0, 1.0], [-1.0, 1.0]]),
    ),
    "a way for a car": Trial(
        lambda a, b, t: control.steer(ROLLING, a, b, duration=t),
        ([0.0, 0.0, 0.0], [0.1, 0.1, 0.2], 1.0),
    ),
    "a wanted input": Trial(
        lambda x, u: control.SafetyFilter(
            SWING, [lambda s: 1.0 - s[0]], rate=2.0, delay=2
        )(x, u),
        ([0.1, 0.0], [0.5]),
    ),
    "a decay": Trial(
        lambda k: dynamics.find_barrier(
            lambda s: [-s[0]],
            1,
            start=[lambda s: Fraction(1, 4) - s[0] ** 2],
            unsafe=[lambda s: s[0] - 1],
            degree=2,
            decay=k,
        ),
        (1.0,),
    ),
}

EQUATIONS: Trials = {
    "an interval": Trial(
        lambda e, c: integral_equations.SmoothKernel(
            lambda x, t: admath.exp(-x * t), tuple(e)
        ).solve(lambda _: 1.0, factor=c),
        ([0.0, 1.0], 0.3),
    ),
    "a kernel": Trial(
        lambda v: integral_equations.SampledKernel(lambda x, t: v * x * t, (0.0, 1.0)),
        (0.5,),
    ),
    "a right-hand side": Trial(
        lambda v: integral_equations.SampledKernel(
            lambda x, t: 0.5 * x * t, (0.0, 1.0)
        ).solve(lambda x: v * x),
        (0.5,),
    ),
    "a memory": Trial(
        lambda e, c, p: integral_equations.solve_volterra(
            lambda x, t: 1.0, lambda x: 1.0, tuple(e), factor=c, power=p
        ),
        ([0.0, 1.0], 1.0, -0.5),
    ),
    "a memory without a value": Trial(
        lambda v: integral_equations.solve_volterra(
            lambda x, t: v, lambda x: 1.0, (0.0, 1.0)
        ),
        (0.5,),
    ),
    "a derivative": Trial(
        lambda a, t, s: fractional.fractional_derivative(lambda x: x**2, a, t, start=s),
        (0.5, 1.0, 0.0),
    ),
    "a derivative without a value": Trial(
        lambda v: fractional.fractional_derivative(lambda x: v * x, 0.5, 1.0), (0.5,)
    ),
    "a part of an integral": Trial(
        lambda v: fractional.fractional_integral(lambda x: v * x, 0.5, 1.0), (0.5,)
    ),
    "an equation with memory": Trial(
        lambda a, x, t, s: fractional.solve_fractional(
            lambda _, y: [-y[0]], a, x, t, switches=s
        ),
        (0.5, [1.0], 1.0, [0.5]),
    ),
    "samples": Trial(fractional.sampled_derivative, ([0.0, 0.1, 0.4, 0.9], 0.1, 0.5)),
    "values on a grid": Trial(
        lambda v, e: topology.grid_persistence(v, error=e),
        ([[0.0, 1.0, 0.5], [0.2, 0.7, 0.1], [0.4, 0.6, 0.9]], 0.01),
    ),
    "points": Trial(topology.point_persistence, (spot(6, 2),)),
    "distances": Trial(
        lambda d: topology.point_persistence(d, distances=True),
        ([[0.0, 1.0, 2.0], [1.0, 0.0, 1.5], [2.0, 1.5, 0.0]],),
    ),
    "a box": Trial(
        lambda b: topology.set_parts(lambda x: x[0] ** 2 - 0.5, [tuple(p) for p in b]),
        ([[-1.0, 1.0]],),
    ),
    "a picture": Trial(effective_property, ([[1.0, 10.0], [10.0, 1.0]],)),
}

#: Functions from before the packages above.
OLDER: Trials = {
    "a smallest value": Trial(smallest_value, ([1.0, 0.5, 0.2],)),
    "a rotation vector": Trial(rotation_exponential, (TURN,)),
    "a rotation matrix": Trial(
        rotation_logarithm, ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],)
    ),
    "steps with Gauss points": Trial(
        lambda x, h, v: integrate_gauss(
            lambda _, s: (v * s[1], -s[0]), x, step=h, count=5
        ),
        ([1.0, 0.0], 0.1, 1.0),
    ),
    "steps on a group": Trial(
        lambda x, h, v: integrate_on_group(
            lambda *_: ((0.0, -v), (v, 0.0)), x, step=h, count=5
        ),
        ([[1.0, 0.0], [0.0, 1.0]], 0.1, 1.0),
    ),
}

FIELD = StochasticField((1.0,), 0.1, FieldNoise(1.0, 0.1, 1.0))

FIELDS: Trials = {
    "readings": Trial(
        lambda p, t, v, s: FIELD.log_likelihood(p, t, v, s, modes=4),
        ([[0.3], [0.6]], [0.1, 0.2], [[0.1, 0.2], [0.0, 0.1]], 0.1),
    ),
    "times": Trial(
        lambda t: FIELD.simulate(t, modes=4, paths=2, seed=1), ([0.0, 0.5],)
    ),
    "a start": Trial(
        lambda v: FIELD.simulate([0.1], modes=4, paths=2, initial=lambda _: v, seed=1),
        (0.5,),
    ),
    "a reaction": Trial(
        lambda t: simulate_reaction(
            FIELD, lambda u: u - u**3, t, steps=4, modes=4, paths=2, seed=1
        ),
        (0.1,),
    ),
}

#: Here an infinite number has a meaning, and only what is no number is refused.
BOTH: Trials = {
    "a duration without end": Trial(
        lambda t: reachability.worst_case_output(
            STABLE, ENTRY, [1.0, 0.0, 0.0], [0.5], t
        ),
        (1.0,),
    ),
    "an angle beyond all": Trial(
        directional.DiffusedRotation(SO3.identity(), 0.3).angle_probability, (0.5,)
    ),
    "a level beyond all": Trial(
        topology.grid_persistence([[0.0, 1.0], [0.2, 0.7]]).numbers, (0.3,)
    ),
    "a length beyond all": Trial(
        lambda v: topology.grid_persistence([0.0, 1.0, 0.2]).lasting(0, v), (0.1,)
    ),
    "a largest distance": Trial(
        lambda v: topology.point_persistence(spot(6, 2), largest=v), (1.0,)
    ),
    "a number of parts and no size": Trial(
        lambda v: topology.set_parts(lambda x: x[0] ** 2 - 0.5, [(-1.0, 1.0)], gap=v),
        (0.05,),
    ),
    "a field at rest": Trial(lambda t: FIELD.mean_square(time=t), (0.5,)),
    "a cut that cuts nothing": Trial(lambda v: SQUARE.cut((1.0, 1.0), v), (0.5,)),
}


class WrongNumberTests(unittest.TestCase):
    """One number of a call is infinite or no number."""

    def refuse(
        self, trials: Trials, wrong: tuple[float, ...] = (math.nan, math.inf)
    ) -> None:
        """Replace a few numbers of every call, one at a time."""
        for name, trial in trials.items():
            trial.call(*trial.numbers)
            found = list(places(trial.numbers))
            if len(found) > 5:
                found = random.Random(7).sample(found, 5)
            for place in found:
                for number in wrong:
                    with (
                        self.subTest(name, place=place, number=number),
                        self.assertRaises((ValueError, ArithmeticError)),
                    ):
                        trial.call(*replaced(trial.numbers, place, number))

    def test_groups(self) -> None:
        """Elements of groups, means, curves and series."""
        self.refuse(GROUPS)

    def test_laws(self) -> None:
        """Laws on groups, filters and laws of a time or of an eigenvalue."""
        self.refuse(LAWS)

    def test_matrices(self) -> None:
        """Functions of matrices, equations and small models."""
        self.refuse(MATRICES)

    def test_operators(self) -> None:
        """Operators from data, chains and closed systems."""
        self.refuse(OPERATORS)

    def test_sets(self) -> None:
        """Sets, regions of safety and steering."""
        self.refuse(SETS)

    def test_equations(self) -> None:
        """Integral equations, derivatives of any order, topology and mixtures."""
        self.refuse(EQUATIONS)

    def test_older_functions(self) -> None:
        """Bounds of polynomials and the integration on groups."""
        self.refuse(OLDER)

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_fields(self) -> None:
        """Fields with noise."""
        self.refuse(FIELDS)

    def test_infinite_numbers_with_a_meaning(self) -> None:
        """A limit that does not exist is allowed, a missing number is not."""
        self.refuse(BOTH, (math.nan,))
        for name, trial in BOTH.items():
            with self.subTest(name):
                trial.call(math.inf)


class SilentErrorTests(unittest.TestCase):
    """Arguments that gave a wrong answer without a word before they were checked."""

    def test_shares_that_do_not_add_to_one(self) -> None:
        """A comparison with a missing number is never true."""
        for wrong in (0.5, math.nan):
            rows = [list(row) for row in CHAIN]
            rows[1][1] = wrong
            with self.assertRaisesRegex(ValueError, "add to one"):
                operators.coherent_sets(rows)

    def test_time_before_the_start(self) -> None:
        """The variance of a field at a negative time would be negative."""
        self.assertGreater(FIELD.mean_square(time=0.1).value, 0.0)
        for wrong in (-0.1, -math.inf):
            with self.assertRaisesRegex(ValueError, "negative"):
                FIELD.mean_square(time=wrong)
            with self.assertRaisesRegex(ValueError, "negative"):
                FIELD.covariance((0.5,), (0.5,), time=wrong)

    def test_number_of_coefficients(self) -> None:
        """Missing coefficients are not taken as zero."""
        self.assertEqual(KOOPMAN.evaluate([1.0, 2.0, 0.0, 0.0], (0.5, 1.0)), 2.0)
        for wrong in ([1.0, 2.0], [1.0, 2.0, 0.0, 0.0, 3.0]):
            with self.assertRaises(ValueError):
                KOOPMAN.evaluate(wrong, (0.5, 1.0))
            with self.assertRaises(ValueError):
                KOOPMAN.combination(wrong)

    def test_vectors_of_a_smaller_span(self) -> None:
        """They have to be orthonormal, or the matrix belongs to no operator."""
        self.assertEqual(KOOPMAN.restricted([[0.0, 0.6, 0.8, 0.0]]).size, 1)
        for wrong in ([[0.0, 2.0, 0.0, 0.0]], [[1.0, 0, 0, 0], [0.6, 0.8, 0, 0]], []):
            with self.assertRaisesRegex(ValueError, "orthonormal"):
                KOOPMAN.restricted(wrong)

    def test_matrix_that_is_not_square(self) -> None:
        """The rate of growth belongs to a square matrix."""
        for wrong in ([[1.0, 2.0]], [[1.0, 2.0, 5.0], [0.0, 1.0, 5.0]], []):
            with self.assertRaisesRegex(ValueError, "square"):
                spectral.growth_rate_bound(wrong)

    def test_covariance_of_a_motion(self) -> None:
        """The covariance of the noise is symmetric and not negative."""
        law = lie.RotationFunction((((1.0,),), tuple(map(tuple, EVEN))))
        for wrong in (
            [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
        ):
            with self.assertRaises(ValueError):
                law.evolved((0.0, 0.0, 0.0), wrong, 1.0)

    def test_number_of_rates(self) -> None:
        """A system with a missing or an additional rate is refused at once."""
        for wrong in (lambda x, u: (x[1],), lambda x, u: (x[1], u, 0.0)):
            with self.assertRaisesRegex(ValueError, "2 rates"):
                reachability.safe_region(wrong, WALLS, [-1.0, 1.0], 0.3, cells=8)
        with self.assertRaisesRegex(ValueError, "keep_out"):
            reachability.safe_region(
                cart, WALLS, [1.0], 0.3, cells=8, keep_out=[lambda x: x[0] * math.nan]
            )
        with self.assertRaisesRegex(ValueError, "entries"):
            SAFE.verdict([0.1])

    def test_distance_from_itself(self) -> None:
        """The diagonal of a matrix of distances is zero."""
        with self.assertRaisesRegex(ValueError, "itself"):
            topology.point_persistence([[1.0, 2.0], [2.0, 0.0]], distances=True)

    def test_logarithm_of_other_matrices(self) -> None:
        """Only a rotation has a vector: no reflection, no stretch, not zero."""
        turn = rotation_exponential(TURN)
        self.assertLess(math.dist(rotation_logarithm(turn), TURN), 1e-15)
        for wrong in (
            [[-v for v in row] for row in turn],
            [[1.001 * v for v in row] for row in turn],
            [[0.0] * 3 for _ in range(3)],
            [[1.0, 0.0], [0.0, 1.0]],
        ):
            with self.assertRaisesRegex(ValueError, "not a rotation"):
                rotation_logarithm(wrong)

    def test_reason_of_a_failure(self) -> None:
        """An equation with memory names what went wrong."""
        with self.assertRaisesRegex(ValueError, "2 entries"):
            fractional.solve_fractional(lambda _, y: [-y[0]], 0.5, [1.0, 1.0], 1.0)
        with self.assertRaisesRegex(ArithmeticError, "not finite"):
            fractional.solve_fractional(
                lambda _, y: [math.nan * y[0]], 0.5, [1.0], 1.0, largest=4
            )
        with self.assertRaisesRegex(ValueError, "right-hand side"):
            integral_equations.solve_volterra(
                lambda x, t: 1.0, lambda x: math.nan, (0.0, 1.0)
            )


class HelperTests(unittest.TestCase):
    """The checks that all packages share."""

    def test_entries(self) -> None:
        """Nested lists are searched, and other kinds of numbers pass."""
        good = [1.0, [2, Fraction(1, 3)], (3.0, [4j]), Dual(math.nan, (1.0,)), "name"]
        finite_entries(good, "entries")
        for wrong in (math.nan, -math.inf, complex(0.0, math.nan)):
            with self.assertRaisesRegex(ValueError, "entries must be finite"):
                finite_entries([1.0, [2.0, (3.0, wrong)]], "entries")

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_entries_of_arrays(self) -> None:
        """Rows of an array and short floats are numbers as well."""
        import numpy as np

        finite_entries(np.ones((2, 3)), "entries")
        finite_entries([np.float32(1.0), np.int64(2)], "entries")
        table = np.ones((2, 3))
        table[1, 2] = math.nan
        for wrong in (table, table[1], [table], [np.float32(math.inf)]):
            with self.assertRaisesRegex(ValueError, "entries must be finite"):
                finite_entries(wrong, "entries")

    def test_largest_error(self) -> None:
        """A difference that is no number is not small."""
        self.assertEqual(largest_error([]), 0.0)
        self.assertEqual(largest_error([0.5, -2.0, 1.0]), 2.0)
        for place in range(3):
            values = [1.0, 2.0, 3.0]
            values[place] = math.nan
            self.assertEqual(largest_error(values), math.inf)

    def test_ends_of_an_interval(self) -> None:
        """Two finite numbers in ascending order."""
        self.assertEqual(interval_ends((0, 1.5), "interval"), (0.0, 1.5))
        for wrong in ((1.0,), (0.0, 1.0, 2.0), (1.0, 1.0), (0.0, math.inf)):
            with self.assertRaisesRegex(ValueError, "interval"):
                interval_ends(wrong, "interval")


if __name__ == "__main__":
    unittest.main()
