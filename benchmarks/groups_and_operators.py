"""Compare the methods for groups, operators and sets with simpler ones.

Usage (from the repository root)::

    python benchmarks/groups_and_operators.py                 # about 20 minutes
    python benchmarks/groups_and_operators.py --case memory   # one of the cases

Every question was chosen before it was run, and nearly all contain a problem on which
the simpler method is as good or better. The results go to
``benchmarks/results/groups_and_operators.json``; a single case replaces its own part.
The report is ``docs/research/groups-and-operators/COMPARISONS.md``. NumPy is needed;
with SciPy one more column is measured.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.linalg import expm as scipy_expm
except ImportError:
    scipy_expm = None

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "groups_and_operators.json"
try:
    import uncertis  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.dynamics import find_barrier  # noqa: E402
from uncertis.dynamics.control import ControlAffineSystem  # noqa: E402
from uncertis.dynamics.operators import koopman_operator, lifted_predictor  # noqa: E402
from uncertis.dynamics.reachability import (  # noqa: E402
    SafeRegion,
    Verdict,
    safe_region,
    verify_safety,
)
from uncertis.dynamics.reduction import (  # noqa: E402
    LinearSystem,
    SpaceFamily,
    SystemFamily,
    balanced_truncation,
    project,
    reduce_family,
)
from uncertis.dynamics.symmetry import (  # noqa: E402
    closed_observables,
    polynomial_system,
)
from uncertis.engineering.reliability import (  # noqa: E402
    ModelLimitState,
    find_design_points,
)
from uncertis.inverse.filtering import (  # noqa: E402
    GroupModel,
    GroupSensor,
    group_kalman_filter,
)
from uncertis.inverse.pose_graphs import RelativePose, synchronize  # noqa: E402
from uncertis.numerics import admath  # noqa: E402
from uncertis.numerics.fractional import mittag_leffler, solve_fractional  # noqa: E402
from uncertis.numerics.lie import (  # noqa: E402
    SE2,
    SO3,
    DirectProduct,
    GroupElement,
    PlanarMotions,
    Translations,
)
from uncertis.numerics.linalg import (  # noqa: E402
    from_triplets,
    matrix_exponential,
    sparse_poisson_2d,
)
from uncertis.numerics.optimize.polynomial import CertificateError  # noqa: E402
from uncertis.numerics.pde import effective_property  # noqa: E402
from uncertis.numerics.spectral import exponential_action  # noqa: E402
from uncertis.stats.directional import GroupNormal  # noqa: E402
from uncertis.stats.distributions import LogNormal, Normal  # noqa: E402
from uncertis.uq import QuantityOfInterest  # noqa: E402
from uncertis.uq.modeling import (  # noqa: E402
    JointInput,
    ProbabilisticModel,
    RandomInput,
)
from uncertis.uq.monte_carlo import multilevel_monte_carlo  # noqa: E402
from uncertis.uq.propagation import certify_regions  # noqa: E402

Numbers = dict[str, Any]


def timed(call: Callable[[], Any]) -> tuple[Any, float]:
    """Return a result and the time it took."""
    start = time.perf_counter()
    found = call()
    return found, time.perf_counter() - start


def rows(matrix: Any) -> tuple[tuple[float, ...], ...]:
    """Return a NumPy matrix as rows of floats."""
    return tuple(tuple(map(float, row)) for row in matrix)


# -- Filters on groups -----------------------------------------------------------------

MARKS = ((3.0, 6.0), (-3.0, 6.0), (-3.0, 0.0), (3.0, 0.0))
STEP_ERRORS = (math.radians(1.0), 0.03, 0.03)
CAMERA_ERROR = 0.1
COMPASS_ERROR = math.radians(2.0)


def camera(x: GroupElement) -> list[Any]:
    """Return the positions of the landmarks as seen from the vehicle."""
    c, s, east, north, *rest = x.data
    seen: list[Any] = []
    for k in range(len(MARKS)):
        a, b = rest[2 * k] - east, rest[2 * k + 1] - north
        seen += [c * a + s * b, c * b - s * a]
    return seen


def mapping_model(space: str, start: float, compass: bool) -> GroupModel:
    """Return a vehicle with unknown landmarks, on the group or in usual coordinates."""
    count = 2 * len(MARKS)
    group = PlanarMotions(1 + len(MARKS))
    law_space = group if space == "group" else DirectProduct(SE2, Translations(count))
    frame = "base" if space == "group" else "body"
    errors = (math.radians(5.0) * start, 0.3 * start, 0.3 * start)
    common = np.zeros((3 + count, 3))
    common[0, 0] = 1.0
    for k, (a, b) in enumerate(((0.0, 0.0), *MARKS)):
        turned = (-b, a) if frame == "body" and k else (0.0, 0.0)
        common[1 + 2 * k] = [turned[0], 1.0, 0.0]
        common[2 + 2 * k] = [turned[1], 0.0, 1.0]
    covariance = common @ np.diag(np.square(errors)) @ common.T
    covariance += np.diag([0.0] * 3 + [CAMERA_ERROR**2] * count)
    mean = GroupElement(law_space, (1.0, 0.0, 0.0, 0.0, *(c for m in MARKS for c in m)))
    if frame == "base":
        back = np.array(mean.inverse().adjoint())
        covariance = back @ covariance @ back.T
    process = np.diag([v * v for v in STEP_ERRORS] + [0.0] * count)
    noise = [CAMERA_ERROR**2] * count

    def observed(x: GroupElement) -> list[Any]:
        """Return what the instruments see."""
        seen = camera(x)
        return [*seen, x.data[1]] if compass else seen

    if compass:
        noise.append(COMPASS_ERROR**2)

    def move(state: GroupElement, step: GroupElement) -> GroupElement:
        """Return the state after a step of the vehicle."""
        return state @ GroupElement(state.group, step.data)

    return GroupModel(
        GroupNormal(mean, rows(covariance)),
        move,
        rows(process),
        {"all": GroupSensor(observed, rows(np.diag(noise)), frame)},
    )


def case_filters() -> Numbers:
    """Compare a filter on the group with the usual one for a vehicle that maps.

    Without a compass nothing measures the common heading. In the second problem a
    compass does, and the start is known well.
    """
    steps, runs = 60, 40
    result: Numbers = {"steps": steps, "runs": runs}
    for name, start, compass in (("no compass", 1.0, False), ("compass", 0.1, True)):
        models = {k: mapping_model(k, start, compass) for k in ("group", "usual")}
        group = models["group"].initial.mean.group
        size = group.dimension
        move = GroupElement(
            group, (*SE2.exp((math.radians(12.0), 0.6, 0.0)).data, *(0.0,) * (size - 3))
        )
        claimed, squares = (dict.fromkeys(models, 0.0) for _ in range(2))
        normalized = dict.fromkeys(models, 0.0)
        seconds = dict.fromkeys(models, 0.0)
        for seed in range(runs):
            rng = random.Random(seed)
            x = models["group"].initial.sample(1, seed)[0]
            seen = []
            for _ in range(steps):
                slip = (*(rng.gauss(0.0, s) for s in STEP_ERRORS), *(0.0,) * (size - 3))
                x = (x @ move).plus(slip)
                values = [v + rng.gauss(0.0, CAMERA_ERROR) for v in camera(x)]
                if compass:
                    values.append(x.data[1] + rng.gauss(0.0, COMPASS_ERROR))
                seen.append({"all": tuple(values)})
            moves = [move] * steps
            for kind, model in models.items():
                found, spent = timed(
                    lambda model=model, seen=seen, moves=moves: group_kalman_filter(
                        model, seen, moves, iterations=1
                    )
                )
                law = found.filtered[-1]
                gap = SE2.element(law.mean.data[:4]).between(SE2.element(x.data[:4]))
                error = gap.log()[0] ** 2
                claimed[kind] += law.covariance[0][0] / runs
                squares[kind] += error / runs
                normalized[kind] += error / law.covariance[0][0] / runs
                seconds[kind] += spent / runs
        result[name] = {
            kind: {
                "claimed_degrees": math.degrees(math.sqrt(claimed[kind])),
                "real_degrees": math.degrees(math.sqrt(squares[kind])),
                "normalized_square": normalized[kind],
                "seconds": seconds[kind],
            }
            for kind in models
        }
    return result


# -- Networks of attitudes -------------------------------------------------------------


def improved(turns: Any, links: Sequence[tuple[int, int, Any]]) -> tuple[Any, float]:
    """Improve rotations one after the other until nothing changes."""

    def cost() -> float:
        """Return the sum of the squared distances of all links."""
        return sum(float(np.sum((turns[a] @ q - turns[b]) ** 2)) for a, b, q in links)

    value = cost()
    for _ in range(2000):
        for i in range(len(turns)):
            pull = np.zeros((3, 3))
            for a, b, q in links:
                if b == i:
                    pull += turns[a] @ q
                elif a == i:
                    pull += turns[b] @ q.T
            u, _, v = np.linalg.svd(pull)
            turns[i] = u @ np.diag([1.0, 1.0, np.linalg.det(u @ v)]) @ v
        found = cost()
        if value - found <= 1e-12 * (1.0 + value):
            break
        value = found
    return turns, found


def case_averaging() -> Numbers:
    """Compare a solution with a proof and a local search from a chain of links.

    Networks of twelve attitudes with a chain and twelve more links, for four sizes of
    the errors. With small errors the local search always finds the best solution.
    """
    count, extra, trials = 12, 12, 40
    result: Numbers = {"nodes": count, "links": count - 1 + extra, "trials": trials}
    for angle in (0.1, 0.4, 0.8, 1.2):
        rng = random.Random(f"averaging {angle}")
        worse = proved = 0
        spent, local = [], []
        for _ in range(trials):
            truth = [SO3.random(rng.getrandbits(40)) for _ in range(count)]
            pairs = [(i, i + 1) for i in range(count - 1)]
            pairs += [tuple(rng.sample(range(count), 2)) for _ in range(extra)]
            links = []
            for a, b in pairs:
                noise = [rng.gauss(0.0, angle) for _ in range(3)]
                seen = truth[a].between(truth[b]).plus(noise)
                links.append(RelativePose(a, b, seen, angle))
            best, seconds = timed(lambda links=links: synchronize(links))
            spent.append(seconds)
            proved += best.is_optimal()
            plain = [
                (m.first, m.second, np.array(SO3.rotation(m.measured))) for m in links
            ]
            start = [np.eye(3)]
            for _, _, q in plain[: count - 1]:
                start.append(start[-1] @ q)
            (_, value), seconds = timed(
                lambda start=start, plain=plain: improved(start, plain)
            )
            local.append(seconds)
            turns = [np.array(SO3.rotation(x)) for x in best.elements]
            reference = sum(
                float(np.sum((turns[a] @ q - turns[b]) ** 2)) for a, b, q in plain
            )
            worse += value > reference * (1.0 + 1e-6) + 1e-9
        result[f"{angle}"] = {
            "proved": proved,
            "local_search_missed": worse,
            "seconds_with_proof": float(np.median(spent)),
            "seconds_local": float(np.median(local)),
        }
    return result


# -- Small models ----------------------------------------------------------------------


def plate(m: int) -> LinearSystem:
    """Return a plate with a heater and a sensor in another corner."""
    h = 1.0 / (m + 1)

    def patch(left: float, right: float) -> list[float]:
        """Return one for the nodes in a square on the diagonal, zero elsewhere."""
        inside = [float(left <= (i + 1) * h <= right) for i in range(m)]
        return [a * b for a in inside for b in inside]

    spot = patch(0.6, 0.9)
    return LinearSystem(
        sparse_poisson_2d(m).scale(-0.0432 / h**2),
        [[v] for v in patch(0.1, 0.3)],
        [[v / math.fsum(spot) for v in spot]],
    )


def string(count: int, damping: float) -> LinearSystem:
    """Return masses in a row between springs, pushed at one end, seen at the other."""
    zero, one = np.zeros((count, count)), np.eye(count)
    stiff = 2.0 * one - np.eye(count, k=1) - np.eye(count, k=-1)
    state = np.block([[zero, one], [-stiff, -damping * one]])
    push = np.zeros((2 * count, 1))
    push[count, 0] = 1.0
    seen = np.zeros((1, 2 * count))
    seen[0, count - 1] = 1.0
    return LinearSystem(rows(state), rows(push), rows(seen))


def case_reduction() -> Numbers:
    """Compare balanced states, sine waves and a system that cannot be made small.

    A plate forgets high waves quickly, so few states are enough. A wave that runs along
    a chain of masses with little damping needs nearly all of them.
    """
    m = 24
    system = plate(m)
    grid = [0.0, *(10.0 ** (0.25 * k) for k in range(-4, 13))]
    exact = [system.transfer(1j * w)[0][0] for w in grid]

    def error(model: LinearSystem) -> float:
        """Return the largest error at some frequencies."""
        return max(
            abs(model.transfer(1j * w)[0][0] - g)
            for w, g in zip(grid, exact, strict=True)
        )

    result: Numbers = {"plate": {"states": m * m, "balanced": [], "waves": []}}
    for order in (2, 4, 6):
        found, seconds = timed(
            lambda order=order: balanced_truncation(system, order=order)
        )
        result["plate"]["balanced"].append(
            {
                "states": order,
                "bound": found.error,
                "error": error(found.model),
                "seconds": seconds,
            }
        )
    for reach in (5, 13, 41, 80):
        space = [
            [
                math.sin(math.pi * k * i / (m + 1))
                * math.sin(math.pi * n * j / (m + 1))
                for i in range(1, m + 1)
                for j in range(1, m + 1)
            ]
            for k in range(1, 9)
            for n in range(1, 9)
            if k * k + n * n <= reach
        ]
        part, seconds = timed(lambda space=space: project(system, space))
        result["plate"]["waves"].append(
            {
                "states": part.model.size,
                "bound": part.gain_error,
                "error": error(part.model),
                "seconds": seconds,
            }
        )
    chain = string(20, 0.02)
    size = max(abs(chain.transfer(1j * w)[0][0]) for w in np.linspace(0.0, 2.2, 2201))
    needed = []
    for tolerance in (0.1, 0.01):
        found = balanced_truncation(chain, tolerance=tolerance * size)
        needed.append({"relative_error": tolerance, "states": found.order})
    result["chain"] = {"states": chain.size, "needed": needed}
    return result


# -- Eigenvalues from data -------------------------------------------------------------


def case_spectra() -> Numbers:
    """Count eigenvalues from data that are taken for real, with and without residuals.

    The system has nine known eigenvalues in the span of the functions, and six bumps
    were added that belong to no finite set. Noise in the data disturbs also the true
    ones.
    """
    powers = [(i, j) for i in range(5) for j in range(3) if i + 2 * j <= 4]
    exact = [0.9**i * 0.5**j for i, j in powers]
    centers = (
        (-0.6, -0.5),
        (0.6, -0.5),
        (0.0, 0.0),
        (-0.6, 0.5),
        (0.6, 0.5),
        (0.1, -0.8),
    )

    def functions(s: Sequence[float]) -> list[float]:
        """Return monomials and bumps at a state."""
        found = [s[0] ** i * s[1] ** j for i, j in powers]
        for a, b in centers:
            found.append(math.exp(-6.0 * ((s[0] - a) ** 2 + (s[1] - b) ** 2)))
        return found

    result: Numbers = {"known": len(exact), "functions": len(exact) + len(centers)}
    for noise in (0.0, 1e-6, 1e-3):
        draw = random.Random(1)
        states = [
            (draw.uniform(-1.0, 1.0), draw.uniform(-1.0, 1.0)) for _ in range(600)
        ]
        after = {
            s: (
                0.9 * s[0] + draw.gauss(0.0, noise),
                0.5 * s[1] + 0.3 * s[0] ** 2 + draw.gauss(0.0, noise),
            )
            for s in states
        }
        operator = koopman_operator(functions, states, after.__getitem__)
        modes = [
            (min(abs(mode.value - v) for v in exact), mode.residual)
            for mode in operator.modes()
        ]
        entry = {}
        for limit in (1e-8, 1e-2, 0.1):
            kept = [near for near, residual in modes if residual <= limit]
            entry[f"{limit:g}"] = {
                "kept": len(kept),
                "false": sum(near > 0.01 for near in kept),
            }
        entry["all"] = {
            "kept": len(modes),
            "false": sum(near > 0.01 for near, _ in modes),
        }
        result[f"noise {noise:g}"] = entry
    return result


# -- Predictions with inputs -----------------------------------------------------------


def case_predictions() -> Numbers:
    """Compare proved tubes of a swinging arm for four lifted models.

    The tube of a linearization is as good as the others for small swings, and it costs
    nothing. For larger ones the products of the input and the functions matter.
    """
    arm = ControlAffineSystem(
        2,
        (lambda x: [0 * x[0], 1 + 0 * x[0]],),
        drift=lambda x: [x[1], -1 * admath.sin(x[0]) - 0.3 * x[1]],
    )
    result: Numbers = {}
    for start, push in ((0.02, 0.01), (0.4, 0.3)):
        rng = random.Random(1)
        torques = [(rng.uniform(-push, push),) for _ in range(60)]
        side = 0.1 if start < 0.1 else 1.0
        entry = {}
        for degree, products in ((1, True), (5, False), (3, True), (5, True)):
            model, build = timed(
                lambda degree=degree, products=products, side=side: lifted_predictor(
                    arm, [(-side, side)] * 2, degree, products=products
                )
            )
            tube, seconds = timed(
                lambda model=model, start=start, torques=torques: model.tube(
                    (start, 0.0), torques, 0.05
                )
            )
            entry[f"degree {degree}, {'with' if products else 'without'} products"] = {
                "radius": tube.radii[-1][0],
                "valid_steps": tube.valid,
                "seconds_model": build,
                "seconds_tube": seconds,
            }
        result[f"start {start}"] = entry
    return result


# -- Models for all parameters ---------------------------------------------------------


def woven_parts(m: int) -> SystemFamily:
    """Return a plate that conducts better along its fibres, for every ratio."""
    step = 1.0 / (m + 1)
    across, along = [], []
    for i in range(m):
        for j in range(m):
            k = m * i + j
            for entries, others in (
                (across, ((i - 1, j), (i + 1, j))),
                (along, ((i, j - 1), (i, j + 1))),
            ):
                entries.append((k, k, -2.0))
                entries += [
                    (k, m * a + b, 1.0) for a, b in others if 0 <= a < m and 0 <= b < m
                ]
    side = [(i + 1) * step for i in range(m)]
    warm = [[float(x < 0.35 and y < 0.35)] for x in side for y in side]
    seen = [float(x > 0.6 and y > 0.6) for x in side for y in side]
    return SystemFamily(
        tuple(
            from_triplets((m * m, m * m), entries).scale(0.0432 / step**2)
            for entries in (across, along)
        ),
        lambda ratio: (1.0, float(ratio)),
        warm,
        [[v / sum(seen) for v in seen]],
    )


def case_families() -> Numbers:
    """Compare ways to get a small model of a woven plate for every ratio.

    A new reduction for each ratio is the most accurate way and needs no preparation. It
    is the right choice for a few ratios.
    """
    places = [10.0 ** (0.25 * k) for k in range(-8, 9)]
    given = [1.0, 2.0, 3.5, 6.0]
    candidates = [1.0, 1.5, 2.2, 3.2, 4.5, 6.0]
    result: Numbers = {}
    for m, count in ((20, 30), (40, 8)):
        rng = random.Random(1)
        ratios = [rng.uniform(1.0, 6.0) for _ in range(count)]
        plates = woven_parts(m)
        start = time.perf_counter()
        models = [balanced_truncation(plates(r), order=4) for r in given]
        between = SpaceFamily(
            given, [x.lift for x in models], [x.restriction for x in models]
        )
        first = time.perf_counter() - start
        whole, second = timed(
            lambda plates=plates: reduce_family(plates.__call__, candidates, 1e-5)
        )
        tables, third = timed(
            lambda plates=plates: reduce_family(plates, candidates, 1e-5)
        )
        ways: dict[str, tuple[float, Callable[[float, LinearSystem], Any]]] = {
            "nearest given model": (
                first,
                lambda r, _, models=models: models[
                    min(range(4), key=lambda k: abs(given[k] - r))
                ],
            ),
            "interpolated spaces": (first, lambda r, x, f=between: f.model(x, r)),
            "one space, any matrix": (second, lambda r, _, f=whole: f.at(r, order=4)),
            "one space, fixed parts": (
                third,
                lambda r, _, f=tables: f.at(r, order=4, columns=False),
            ),
            "new reduction": (0.0, lambda _, x: balanced_truncation(x, order=4)),
        }
        entry: Numbers = {"ratios": count}
        for name, (before, way) in ways.items():
            errors, bounds, spent = [], [], []
            for r in ratios:
                system = plates(r)
                found, seconds = timed(
                    lambda way=way, r=r, system=system: way(r, system)
                )
                spent.append(seconds)
                small = found if isinstance(found, LinearSystem) else found.model
                if name.startswith(("one", "new")):
                    bounds.append(found.error)
                errors.append(
                    max(
                        abs(
                            small.transfer(1j * w)[0][0] - system.transfer(1j * w)[0][0]
                        )
                        for w in places
                    )
                )
            entry[name] = {
                "median_error": float(np.median(errors)),
                "largest_error": max(errors),
                "median_bound": float(np.median(bounds)) if bounds else None,
                "seconds_before": before,
                "seconds_each": float(np.median(spent)),
            }
        result[f"{m * m} states"] = entry
    return result


# -- Equations with memory -------------------------------------------------------------


def predictor_corrector(
    right: Callable[[float, float], float],
    order: float,
    start: float,
    end: float,
    steps: int,
) -> list[float]:
    """Solve ``D^a x = f`` with the method of Diethelm, Ford and Freed (2002)."""
    h, a = end / steps, order
    x, rates = [start], [right(0.0, start)]
    whole = [k ** (a + 1.0) for k in range(steps + 2)]
    plain = [k**a for k in range(steps + 2)]
    first = h**a / math.gamma(a + 1.0)
    second = h**a / math.gamma(a + 2.0)
    for n in range(steps):
        guess = start + first * math.fsum(
            (plain[n + 1 - j] - plain[n - j]) * rates[j] for j in range(n + 1)
        )
        total = (whole[n] - (n - a) * plain[n + 1]) * rates[0]
        total += math.fsum(
            (whole[n - j + 2] + whole[n - j] - 2.0 * whole[n - j + 1]) * rates[j]
            for j in range(1, n + 1)
        )
        t = (n + 1) * h
        x.append(start + second * (right(t, guess) + total))
        rates.append(right(t, x[-1]))
    return x


def case_memory() -> Numbers:
    """Compare two solvers for equations of order one half on two problems.

    The relaxation has a smooth right-hand side. In the second problem a force is
    switched on in the middle. The predictor and corrector does not need to know when;
    the collocation does.
    """
    a, end = 0.5, 2.0
    result: Numbers = {}

    def relaxation(t: float) -> float:
        """Return the solution without a force."""
        return mittag_leffler(-(t**a), a)

    def switched(t: float) -> float:
        """Return the solution with a force of size one after ``t = 0.7``."""
        late = max(t - 0.7, 0.0)
        return relaxation(t) + late**a * mittag_leffler(-(late**a), a, 1.0 + a)

    problems = {
        "smooth": (lambda t, x: -x, relaxation),
        "switched": (lambda t, x: float(t >= 0.7) - x, switched),
    }
    for name, (right, exact) in problems.items():
        rows = []
        for steps in (50, 200, 800, 3200):
            x, seconds = timed(
                lambda right=right, steps=steps: predictor_corrector(
                    right, a, 1.0, end, steps
                )
            )
            worst = max(
                abs(v - exact(end * k / steps))
                for k, v in enumerate(x)
                if k * 10 >= steps
            )
            rows.append(
                {
                    "steps": steps,
                    "error": worst,
                    "error_at_end": abs(x[-1] - exact(end)),
                    "seconds": seconds,
                }
            )
        entry: Numbers = {"predictor_corrector": rows, "collocation": []}
        for switches in ((), (0.7,)) if name == "switched" else ((),):
            start = time.perf_counter()
            try:
                found = solve_fractional(
                    lambda t, x, right=right: [right(t, x[0])],
                    a,
                    [1.0],
                    end,
                    switches=switches,
                )
            except ArithmeticError as reason:
                entry["collocation"].append(
                    {
                        "switches": switches,
                        "refused": str(reason),
                        "seconds": time.perf_counter() - start,
                    }
                )
                continue
            seconds = time.perf_counter() - start
            places = [end * (0.1 + 0.9 * k / 200) for k in range(201)]
            entry["collocation"].append(
                {
                    "switches": switches,
                    "pieces": found.pieces,
                    "error": max(abs(found(t)[0] - exact(t)) for t in places),
                    "error_at_end": abs(found(end)[0] - exact(end)),
                    "seconds": seconds,
                }
            )
        result[name] = entry
    return result


# -- Exponentials of large matrices ----------------------------------------------------


def case_actions() -> Numbers:
    """Compare ``exp(t A) v`` with a bound and the whole exponential.

    Heat and a flow on a line. The whole matrix exponential is as quick for some dozens
    of unknowns, and it serves all vectors at once.
    """
    result: Numbers = {}
    for n in (20, 80, 320, 5000):
        h = 1.0 / (n + 1)
        heat, flow = 0.01 / h**2, 0.5 / h
        entries = []
        for i in range(n):
            entries.append((i, i, -2.0 * heat))
            if i:
                entries.append((i, i - 1, heat + flow))
            if i + 1 < n:
                entries.append((i, i + 1, heat - flow))
        matrix = from_triplets((n, n), entries)
        start = [math.sin(math.pi * (i + 1) * h) for i in range(n)]
        time_ = 0.3 if n < 1000 else 3e-4
        action, seconds = timed(
            lambda m=matrix, v=start, t=time_: exponential_action(m, v, t)
        )
        entry: Numbers = {
            "products": action.products,
            "bound": action.bound,
            "seconds_action": seconds,
        }
        if n <= 320:
            dense = np.zeros((n, n))
            for i, j, v in entries:
                dense[i, j] += v
            table = rows(dense * time_)
            whole, seconds = timed(
                lambda table=table: np.array(matrix_exponential(table))
            )
            entry["seconds_whole"] = seconds
            if scipy_expm is not None:
                _, entry["seconds_whole_scipy"] = timed(
                    lambda dense=dense, t=time_: scipy_expm(dense * t)
                )
            entry["difference"] = float(
                np.linalg.norm(whole @ np.array(start) - np.array(action.value))
            )
        result[f"{n}"] = entry
    return result


# -- Proofs of safety ------------------------------------------------------------------


def case_safety() -> Numbers:
    """Find the largest set of starts for which four methods show safety.

    An oscillator whose limit cycle repels: solutions from inside come to rest, others
    leave. Starts lie in a disc. States farther from the origin than a limit are unsafe.
    A larger limit is an easier question for the simulation and for boxes, but not for
    a barrier, whose proof covers all states up to the limit. Simulations show the
    truth, but they prove nothing.
    """

    def rates(x: Sequence[Any]) -> tuple[Any, ...]:
        """Return the rates of both states."""
        return (-1 * x[1], x[0] + (x[0] ** 2 - 1) * x[1])

    def simulated(radius: float, limit: float) -> bool:
        """Return whether solutions from the edge of the disc stay inside."""
        angles = np.linspace(0.0, 2.0 * math.pi, 361)
        x = np.array([radius * np.cos(angles), radius * np.sin(angles)])
        h = 0.01
        for _ in range(1500):
            k1 = np.array(rates(x))
            k2 = np.array(rates(x + 0.5 * h * k1))
            k3 = np.array(rates(x + 0.5 * h * k2))
            k4 = np.array(rates(x + h * k3))
            x = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if np.max(np.hypot(*x)) >= limit:
                return False
        return True

    def barrier(radius: Fraction, limit: int, degree: int) -> bool:
        """Return whether a polynomial proves that the limit is never reached."""
        try:
            found = find_barrier(
                rates,
                2,
                start=[lambda x: radius**2 - x[0] ** 2 - x[1] ** 2],
                unsafe=[lambda x: x[0] ** 2 + x[1] ** 2 - limit**2],
                region=[lambda x: limit**2 + Fraction(1, 10) - x[0] ** 2 - x[1] ** 2],
                degree=degree,
            )
        except CertificateError:
            return False
        return found.verify()

    def boxes(radius: Fraction, limit: int) -> bool:
        """Return whether boxes around all solutions stay inside up to time six."""
        side = float(radius) / math.sqrt(2.0)
        found = verify_safety(
            lambda t, x: rates(x),
            [(-side, side)] * 2,
            [lambda x: x[0] ** 2 + x[1] ** 2 - float(limit) ** 2],
            6.0,
            max_parts=300,
        )
        return found.verdict is Verdict.SAFE

    def cells(limit: int) -> SafeRegion:
        """Return the answer for all states of a grid."""
        return safe_region(
            lambda x, _: rates(x),
            [(-limit, limit)] * 2,
            [None],
            0.1,
            keep_out=[lambda x: x[0] ** 2 + x[1] ** 2 - float(limit) ** 2],
            cells=128,
        )

    result: Numbers = {}
    for limit in (2, 3):
        ways: dict[str, Callable[[Fraction], bool]] = {
            "simulation": lambda r, m=limit: simulated(float(r), float(m)),
            "barrier of degree 2": lambda r, m=limit: barrier(r, m, 2),
            "barrier of degree 4": lambda r, m=limit: barrier(r, m, 4),
            "barrier of degree 6": lambda r, m=limit: barrier(r, m, 6),
            "boxes up to time 6": lambda r, m=limit: boxes(r, m),
        }
        entry: Numbers = {}
        for name, way in ways.items():
            shown, spent = 0.0, 0.0
            for r in (Fraction(k, 10) for k in range(2, 18, 2)):
                good, seconds = timed(lambda way=way, r=r: way(r))
                if not good:
                    break
                shown, spent = float(r), seconds
            entry[name] = {"radius": shown, "seconds": spent or seconds}
        region, spent = timed(lambda m=limit: cells(m))
        # The disc is safe if every cell that it touches is.
        nearest = min(
            math.hypot(*(max(a, -b, 0.0) for a, b in box))
            for verdict in (Verdict.UNSAFE, Verdict.UNDECIDED)
            for box in region.boxes(verdict)
        )
        entry["cells for all times"] = {
            "radius": float(Fraction(math.floor(5.0 * nearest), 5)),
            "seconds": spent,
            "safe share": region.safe / region.cells**2,
            "undecided share": region.undecided / region.cells**2,
        }
        result[f"limit {limit}"] = entry
    return result


# -- Moments without an approximation --------------------------------------------------


def case_moments() -> Numbers:
    """Compare exact moments, a linearization and samples.

    A direction that turns with a random rate has exact moments of all orders. A
    pendulum with noise has no finite closed set, and the exact method says so.
    """
    turn, spread, end = 1.0, 0.6, 3.0
    k, s = Fraction(1), Fraction(6, 10)
    system, build = timed(
        lambda: closed_observables(
            polynomial_system(
                lambda q: [
                    -k * q[1] - s * s / 2 * q[0],
                    k * q[0] - s * s / 2 * q[1],
                ],
                2,
                noise=lambda q: [[-s * q[1]], [s * q[0]]],
            ),
            2,
        )
    )
    first = [lambda q: q[0]]
    ((found,),), seconds = timed(lambda: system.covariance(first, [1, 0], Fraction(3)))
    exact = 0.5 * (1.0 + math.exp(-2.0 * spread**2 * end) * math.cos(2.0 * turn * end))
    exact -= math.exp(-(spread**2) * end) * math.cos(turn * end) ** 2
    result: Numbers = {
        "variance": exact,
        "exact": {
            "error": abs(float(found.value) - exact),
            "seconds": build + seconds,
        },
    }

    def linearized() -> float:
        """Return the variance if the noise is taken at the mean."""
        a = np.array([[-(spread**2) / 2.0, -turn], [turn, -(spread**2) / 2.0]])
        m, p = np.array([1.0, 0.0]), np.zeros((2, 2))
        steps = 3000
        h = end / steps
        for _ in range(steps):
            g = spread * np.array([[-m[1]], [m[0]]])
            p = p + h * (a @ p + p @ a.T + g @ g.T)
            m = m + h * a @ m
        return float(p[0, 0])

    value, seconds = timed(linearized)
    result["linearization"] = {"error": abs(value - exact), "seconds": seconds}
    for count in (1000, 100_000):

        def sampled(count: int = count) -> float:
            """Return the variance of samples of the angle."""
            draw = np.random.default_rng(1)
            angle = turn * end + spread * math.sqrt(end) * draw.normal(size=count)
            return float(np.var(np.cos(angle), ddof=1))

        value, seconds = timed(sampled)
        result[f"{count} samples"] = {"error": abs(value - exact), "seconds": seconds}
    pendulum = polynomial_system(
        lambda q: [q[1], -1 * admath.sin(q[0]) - Fraction(1, 5) * q[1]],
        2,
        noise=lambda q: [[0], [Fraction(1, 2)]],
    )
    closed = closed_observables(pendulum, 3)
    try:
        closed.covariance(first, [1, 0], Fraction(1))
        result["pendulum"] = "answered"
    except ValueError as reason:
        result["pendulum"] = str(reason)
    return result


# -- Separate regions of failure -------------------------------------------------------


def case_regions() -> Numbers:
    """Compare proved regions, design points and samples.

    A machine with an absorber moves too much in three separate regions of speed and
    damping. In the second problem the limit is a plane in one to four variables, where
    the design point is exact and the number of cells explodes.
    """
    tuned = 1.0 / 1.05

    def margin(speed: Any, damping: Any) -> Any:
        """Return the margin of the machine."""
        q, c = speed**2, (2.0 * damping * speed) ** 2
        above = c + (q - tuned**2) ** 2
        below = c * (q * 1.05 - 1.0) ** 2
        below = below + (0.05 * tuned**2 * q - (q - 1.0) * (q - tuned**2)) ** 2
        return 81.0 * below - above

    laws = [Normal(1.0, 0.05), LogNormal(math.log(0.1), 0.4)]
    found, seconds = timed(
        lambda: certify_regions(lambda x: margin(*x), laws, outside=1e-7, gap=0.02)
    )
    draw = np.random.default_rng(1)
    count = 4_000_000
    values, spent = timed(
        lambda: (
            margin(
                1.0 + 0.05 * draw.normal(size=count),
                0.1 * np.exp(0.4 * draw.normal(size=count)),
            )
            <= 0.0
        )
    )
    share = float(np.mean(values))

    inputs = JointInput.independent(
        RandomInput("speed", laws[0]), RandomInput("damping", laws[1])
    )
    model = ProbabilisticModel(
        inputs,
        lambda p: {"margin": margin(p["speed"], p["damping"])},
        (QuantityOfInterest("margin", "margin"),),
    )
    state = ModelLimitState(model, "margin", 0.0, "below")
    entry: Numbers = {
        "samples": {
            "count": count,
            "probability": share,
            "deviation": math.sqrt(share * (1.0 - share) / count),
            "seconds": spent,
        },
        "proved": {
            "regions": len(found.regions),
            "low": found.probability[0],
            "high": found.probability[1],
            "seconds": seconds,
        },
    }
    start = time.perf_counter()
    try:
        points = find_design_points(state, 4)
        entry["design points"] = {
            "found": len(points.betas),
            "sum_of_probabilities": math.fsum(
                0.5 * math.erfc(b / math.sqrt(2.0)) for b in points.betas
            ),
            "seconds": time.perf_counter() - start,
        }
    except ValueError as reason:
        entry["design points"] = {
            "refused": str(reason),
            "seconds": time.perf_counter() - start,
        }
    planes = []
    for n in (1, 2, 3, 4):
        plain = [Normal(0.0, 1.0)] * n
        exact = 0.5 * math.erfc(3.0 / math.sqrt(2.0))
        found, seconds = timed(
            lambda n=n, plain=plain: certify_regions(
                lambda x: 3.0 * math.sqrt(n) - sum(x[1:], x[0]), plain, gap=0.1
            )
        )
        planes.append(
            {
                "variables": n,
                "exact": exact,
                "low": found.probability[0],
                "high": found.probability[1],
                "complete": found.complete,
                "seconds": seconds,
            }
        )
    return {"absorber": entry, "plane": planes}


# -- Random mixtures -------------------------------------------------------------------


def random_picture(draw: Any, size: int, contrast: float) -> Any:
    """Return a picture in which every pixel is one of two materials."""
    return np.where(draw.random((size, size)) < 0.5, 1.0, contrast)


def conductivity(picture: Any, cells: int) -> float:
    """Return the middle of the calculated bounds along one direction."""
    low, high = effective_property(picture.tolist(), cells, accuracy=1e-5).along(
        [1.0, 0.0]
    )
    return 0.5 * (low + high)


def case_mixtures() -> Numbers:
    """Compare sampling on several grids with sampling on the finest one.

    The mean conductivity of random pictures of 6 x 6 pixels. The coarse grids are wrong
    by some percent, but they carry nearly all of the scatter.
    """
    contrast, size, levels = 20.0, 6, 4

    def cost(level: int) -> float:
        """Return the work of one picture, in cells."""
        return float((size * 2**level) ** 2)

    def sampler(level: int, count: int, stream: Any) -> tuple[list[float], list[float]]:
        """Return conductivities of the same pictures on two grids."""
        draw = np.random.default_rng(stream.integer_seed())
        fine, coarse = [], []
        for _ in range(count):
            picture = random_picture(draw, size, contrast)
            fine.append(conductivity(picture, 2**level))
            coarse.append(conductivity(picture, 2 ** (level - 1)) if level else 0.0)
        return fine, coarse

    counts = (600, 80, 20, 8)
    many, spent = timed(
        lambda: multilevel_monte_carlo(sampler, counts, path_cost=cost, seed=1)
    )
    plain = max(2, round(many.total_cost / cost(levels - 1)))
    draw = np.random.default_rng(2)
    values, seconds = timed(
        lambda: [
            conductivity(random_picture(draw, size, contrast), 2 ** (levels - 1))
            for _ in range(plain)
        ]
    )
    return {
        "several grids": {
            "estimate": many.estimate,
            "deviation": math.sqrt(many.variance),
            "samples": counts,
            "means": [level.mean for level in many.levels],
            "variances": [level.variance for level in many.levels],
            "cells": many.total_cost,
            "cells_for_one_grid": many.single_level_cost,
            "seconds": spent,
        },
        "finest grid only": {
            "estimate": float(np.mean(values)),
            "deviation": float(np.std(values, ddof=1) / math.sqrt(plain)),
            "samples": plain,
            "seconds": seconds,
        },
    }


CASES: dict[str, Callable[[], Numbers]] = {
    "actions": case_actions,
    "safety": case_safety,
    "moments": case_moments,
    "regions": case_regions,
    "mixtures": case_mixtures,
    "filters": case_filters,
    "averaging": case_averaging,
    "reduction": case_reduction,
    "spectra": case_spectra,
    "predictions": case_predictions,
    "families": case_families,
    "memory": case_memory,
}


def main(argv: Sequence[str]) -> int:
    """Run the cases and write the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=RESULTS)
    parser.add_argument("--case", choices=sorted(CASES), action="append")
    options = parser.parse_args(argv)
    result: Numbers = {}
    if options.json.exists():
        result = json.loads(options.json.read_text(encoding="utf-8"))
    result["schema"] = "uncertis-groups-and-operators/1"
    result["environment"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "cores": os.cpu_count(),
        "threads": os.environ.get("OPENBLAS_NUM_THREADS", "not set"),
    }
    cases = result.setdefault("cases", {})
    for name in options.case or CASES:
        found, seconds = timed(CASES[name])
        cases[name] = found
        print(f"{name}: {seconds:.0f} s", flush=True)
        print(json.dumps(found, indent=1), flush=True)
        options.json.parent.mkdir(parents=True, exist_ok=True)
        options.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
