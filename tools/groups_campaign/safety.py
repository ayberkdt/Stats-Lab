"""Sets, reachability, separating functions and filters for inputs.

References:
    [EQ-SETS-LP-001], [EQ-REACH-INV-001], [EQ-REACH-LIN-002], [EQ-REACH-SAFE-001],
    [EQ-DYN-BARRIER-001], [EQ-DYN-BARRIER-002], [EQ-CTRL-SAFE-001].

"""

from __future__ import annotations

import itertools
import math
import random
import time
from fractions import Fraction
from typing import Any

import numpy as np
import scipy.integrate
import scipy.linalg
import scipy.optimize

from tools.groups_campaign._tally import Tally
from uncertis.dynamics import bound_reach_probability, find_barrier
from uncertis.dynamics.control import ControlAffineSystem, SafetyFilter
from uncertis.dynamics.reachability import (
    Verdict,
    controllable_sets,
    disturbed_tube,
    largest_invariant_region,
    smallest_invariant_set,
    verify_safety,
    worst_case_output,
)
from uncertis.numerics import admath
from uncertis.numerics.optimize.polynomial import CertificateError
from uncertis.numerics.sets import ConstrainedZonotope, HalfSpaces

Array = Any


def _generator(rng: random.Random) -> Any:
    """Return a generator of random arrays.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    return np.random.default_rng(rng.getrandbits(64))


def _largest(goal: Array, rows: Array, levels: Array, box: Any) -> float | None:
    """Return the maximum of a linear function over a polyhedron, from HiGHS.

    References:
        [EQ-SETS-LP-001].

    """
    found = scipy.optimize.linprog(
        -goal, A_ub=rows, b_ub=levels, bounds=box, method="highs"
    )
    return None if found.status else -float(found.fun)


def sets(rng: random.Random, count: int) -> Tally:
    """Compare operations on sets, invariant sets and controllable sets.

    References:
        [EQ-SETS-SUPPORT-001], [EQ-SETS-CZ-001], [EQ-SETS-CZ-002],
        [EQ-REACH-INV-001], [EQ-REACH-INV-002], [EQ-REACH-LIN-002].

    """
    tally = Tally()
    draw = _generator(rng)
    for trial in range(count):
        _polyhedra(tally, draw, f"set {trial}")
    for trial in range(count // 2):
        _smallest(tally, draw, f"smallest invariant set {trial}")
    for trial in range(count // 5):
        _region(tally, draw, f"invariant region {trial}")
    for trial in range(count // 4):
        _targets(tally, draw, f"controllable sets {trial}")
    return tally


def _polyhedra(tally: Tally, draw: Any, where: str) -> None:
    """Compare images, sums, intersections and reductions with linear programs.

    References:
        [EQ-SETS-SUPPORT-001], [EQ-SETS-CZ-001], [EQ-SETS-CZ-002].

    """
    n = int(draw.integers(2, 5))
    box = [(-float(a), float(b)) for a, b in draw.uniform(0.5, 2.0, (n, 2))]
    given = []
    for low in (-0.3, 0.1):
        q = int(draw.integers(1, 7))
        given.append((draw.normal(size=(q, n)), draw.uniform(low, 1.5, q)))
    (h1, k1), (h2, k2) = given
    first, second = (
        ConstrainedZonotope.from_halfspaces(h.tolist(), k.tolist(), box)
        for h, k in given
    )
    empty = _largest(np.zeros(n), h1, k1, box) is None
    answer = first.is_empty()
    tally.outcomes[f"empty: {answer}"] += 1
    tally.expect(answer in (None, empty), f"{where} emptiness")
    if empty:
        return
    matrix = draw.normal(size=(n, n))
    total = first.linear_map(matrix.tolist()).plus(second)
    both = first.meet(second)
    small = total.reduced(max(n, len(total.generators) // 2), len(total.levels) // 2)
    for _ in range(3):
        d = draw.normal(size=n)
        image = _largest(matrix.T @ d, h1, k1, box)
        other = _largest(d, h2, k2, box)
        common = _largest(d, np.vstack([h1, h2]), np.concatenate([k1, k2]), box)
        assert image is not None and other is not None
        for name, found, exact in (
            ("sum", total.support(d.tolist()), image + other),
            ("common points", both.support(d.tolist()), common),
        ):
            if exact is None:
                tally.outcomes["no common points"] += 1
                continue
            excess = (found - exact) / (1.0 + abs(exact))
            tally.expect(-1e-9 <= excess <= 1e-7, f"{where} {name} {excess:.1e}")
            tally.note("support above the linear program", max(excess, 1e-17))
        larger = small.support(d.tolist())
        tally.expect(larger >= image + other - 1e-9, f"{where} reduction")
        opposite = (-d).tolist()
        width = total.support(d.tolist()) + total.support(opposite)
        tally.note(
            "width after a reduction / before",
            (larger + small.support(opposite)) / width,
        )
    for _ in range(5):
        x = np.array([draw.uniform(a, b) for a, b in box])
        room = float(np.min(k1 - h1 @ x))
        inside = first.contains(x.tolist())
        tally.outcomes["undecided points"] += inside is None
        tally.expect(inside in (None, room >= 0.0) or abs(room) < 1e-9, f"{where} {x}")


def _smallest(tally: Tally, draw: Any, where: str) -> None:
    """Compare a smallest invariant set with the sum of 1,500 terms.

    References:
        [EQ-REACH-INV-001].

    """
    n = int(draw.integers(1, 6))
    a = draw.normal(size=(n, n))
    a *= draw.uniform(0.2, 0.97) / max(abs(np.linalg.eigvals(a)))
    g = draw.normal(size=(n, int(draw.integers(1, n + 1))))
    c = 0.2 * draw.normal(size=n)
    push = ConstrainedZonotope(tuple(c.tolist()), tuple(map(tuple, g.T.tolist())))
    found = smallest_invariant_set(a.tolist(), push, tolerance=0.02, max_steps=3000)
    powers = [np.eye(n)]
    for _ in range(1499):
        powers.append(a @ powers[-1])
    for _ in range(4):
        d = draw.normal(size=n)
        exact = sum(d @ p @ c + float(np.abs(g.T @ p.T @ d).sum()) for p in powers)
        reach, excess = found.region.support(d.tolist()), found.excess(d.tolist())
        room = 1e-9 * (1.0 + abs(exact))
        tally.expect(exact - room <= reach <= exact + excess + room, f"{where} size")
        after = found.region.support((a.T @ d).tolist()) + push.support(d.tolist())
        tally.expect(after <= reach + 1e-12 * (1.0 + abs(reach)), f"{where} is left")


def _region(tally: Tally, draw: Any, where: str) -> None:
    """Compare a region without broken limits with the worst disturbances.

    References:
        [EQ-REACH-INV-002].

    """
    n = int(draw.integers(2, 4))
    a = draw.normal(size=(n, n))
    a *= draw.uniform(0.3, 0.9) / max(abs(np.linalg.eigvals(a)))
    size = 0.05 * draw.uniform(0.1, 1.0, n)
    extra = draw.normal(size=(2, n))
    rows = np.vstack([np.eye(n), -np.eye(n), extra])
    levels = np.concatenate([np.ones(2 * n), draw.uniform(0.5, 1.0, 2)])
    try:
        found = largest_invariant_region(
            a.tolist(),
            [(-1.0, 1.0)] * n,
            limits=HalfSpaces(
                tuple(map(tuple, extra.tolist())), tuple(levels[2 * n :])
            ),
            disturbance=ConstrainedZonotope.from_box([(-s, s) for s in size]),
        )
    except ValueError:
        tally.outcomes["no invariant region"] += 1
        return
    h, k = np.array(found.region.normals), np.array(found.region.levels)
    for _ in range(100):
        x = draw.uniform(-1.0, 1.0, n)
        power, loss, room = np.eye(n), np.zeros(len(rows)), math.inf
        for _ in range(200):
            room = min(room, float(np.min(levels - loss - rows @ power @ x)))
            loss = loss + np.abs(rows @ power) @ size
            power = a @ power
        inside = bool(np.all(h @ x <= k))
        tally.expect(inside == (room >= 0.0) or abs(room) < 1e-9, f"{where} {x}")


def _targets(tally: Tally, draw: Any, where: str) -> None:
    """Compare sets from which a target can be reached with one large linear program.

    References:
        [EQ-REACH-LIN-002].

    """
    n, m, steps = int(draw.integers(2, 4)), int(draw.integers(1, 3)), 4
    a, b = draw.normal(size=(n, n)), draw.normal(size=(n, m))
    a *= draw.uniform(0.6, 1.3) / max(abs(np.linalg.eigvals(a)))
    found = controllable_sets(
        a.tolist(),
        b.tolist(),
        ConstrainedZonotope.from_box([(-1.0, 1.0)] * m),
        ConstrainedZonotope.from_box([(-0.3, 0.3)] * n),
        steps,
        ConstrainedZonotope.from_box([(-3.0, 3.0)] * n),
    )
    # Unknowns: all states, then all inputs.
    size = n * (steps + 1) + m * steps
    equal = np.zeros((n * steps, size))
    for k in range(steps):
        equal[n * k : n * (k + 1), n * k : n * (k + 1)] = a
        equal[n * k : n * (k + 1), n * (k + 1) : n * (k + 2)] = -np.eye(n)
        at = n * (steps + 1) + m * k
        equal[n * k : n * (k + 1), at : at + m] = b
    bounds = [(-3.0, 3.0)] * (n * steps) + [(-0.3, 0.3)] * n + [(-1.0, 1.0)] * m * steps
    for _ in range(3):
        d = draw.normal(size=n)
        goal = np.zeros(size)
        goal[:n] = -d
        exact = scipy.optimize.linprog(
            goal, A_eq=equal, b_eq=np.zeros(n * steps), bounds=bounds, method="highs"
        )
        excess = found.sets[steps].support(d.tolist()) + exact.fun
        tally.expect(-1e-8 <= excess <= 1e-6, f"{where} support {excess:.1e}")
        # A state near the border is steered into the target.
        x = 0.95 * exact.x[:n]
        for k in range(steps, 0, -1):
            u = found.control(x.tolist(), k)
            x = a @ x + b @ np.array(u)
        tally.expect(np.max(np.abs(x)) <= 0.3 + 1e-9, f"{where} steering {x}")


def safety(rng: random.Random, count: int) -> Tally:
    """Compare proofs of safety, worst forces and tubes with simulated solutions.

    References:
        [EQ-REACH-SAFE-001], [EQ-REACH-WORST-001], [EQ-REACH-TUBE-001].

    """
    tally = Tally()
    draw = _generator(rng)
    for trial in range(count * 2 // 5):
        _pendulum(tally, draw, f"pendulum {trial}")
    for trial in range(count // 5):
        _tube(tally, draw, f"tube {trial}")
    for trial in range(count):
        _worst(tally, draw, f"worst case {trial}")
    return tally


def barriers(rng: random.Random, count: int) -> Tally:
    """Search for functions that separate, for ``count`` systems without one.

    These systems reach their unsafe states, and none of them may be certified. About as
    many others are examined as well.

    References:
        [EQ-DYN-BARRIER-001].

    """
    tally = Tally()
    draw = _generator(rng)
    unsafe = 0
    for trial in itertools.count():
        unsafe += _barrier(tally, draw, f"barrier {trial}", unsafe=trial % 2 == 0)
        if unsafe >= count:
            break
    return tally


def noise(rng: random.Random, count: int) -> Tally:
    """Compare bounds of probabilities with a grid, and safe inputs with all corners.

    References:
        [EQ-DYN-BARRIER-002], [EQ-CTRL-SAFE-001].

    """
    tally = Tally()
    draw = _generator(rng)
    for trial in range(count):
        _noisy(tally, draw, f"noise {trial}")
    for trial in range(7 * count):
        _filter(tally, draw, f"filter {trial}")
    return tally


def _solution(rhs: Any, start: Any, span: float) -> Any:
    """Return a solution as a function of time.

    References:
        [EQ-REACH-SAFE-001].

    """
    return scipy.integrate.solve_ivp(
        rhs, (0.0, span), start, method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.1
    )


def _pendulum(tally: Tally, draw: Any, where: str) -> None:
    """Compare the answer for a limit of an angle with the largest simulated one.

    References:
        [EQ-REACH-SAFE-001].

    """
    a, b, c = draw.uniform(0.5, 1.5), draw.uniform(0.05, 0.5), draw.uniform(-0.3, 0.3)
    low = draw.uniform(-0.5, 0.5, 2)
    high = low + draw.uniform(0.02, 0.2, 2)
    box = list(zip(low.tolist(), high.tolist(), strict=True))

    def rhs(t: Any, x: Any) -> tuple[Any, Any]:
        """Return the rates of a pendulum with an uneven spring.

        References:
            [EQ-REACH-SAFE-001].

        """
        return (x[1], -a * admath.sin(x[0]) - b * x[1] + c * x[0] * x[0])

    top = -math.inf
    for x, y in itertools.product(np.linspace(*box[0], 7), np.linspace(*box[1], 7)):
        path = _solution(rhs, [x, y], 4.0)
        top = max(top, float(path.y[0].max()))
    limit = top + float(draw.choice([-1.0, 1.0])) * 10.0 ** draw.uniform(-3.0, -1.0)
    start = time.perf_counter()
    found = verify_safety(rhs, box, [lambda x: x[0] - limit], 4.0, max_parts=100)
    tally.note("seconds for a proof or a witness", time.perf_counter() - start)
    tally.outcomes[f"pendulum {found.verdict.value}"] += 1
    if found.verdict is Verdict.SAFE:
        tally.expect(top < limit, f"{where} is not safe")
    elif found.verdict is Verdict.UNSAFE:
        path = _solution(rhs, found.witness, found.entered or 1e-9)
        tally.expect(path.y[0][-1] >= limit - 1e-8, f"{where} has a wrong witness")


def _tube(tally: Tally, draw: Any, where: str) -> None:
    """Follow solutions with random forces and look for one outside of the boxes.

    References:
        [EQ-REACH-TUBE-001].

    """
    a, b = draw.uniform(0.5, 1.5), draw.uniform(0.1, 1.0)
    size = 10.0 ** draw.uniform(-3.0, -1.0)

    def rhs(t: Any, x: Any) -> tuple[Any, Any]:
        """Return the rates of an oscillator with a cubic spring.

        References:
            [EQ-REACH-TUBE-001].

        """
        return (x[1], -a * x[0] - b * x[1] - 0.3 * x[0] ** 3)

    box = [(0.4, 0.5), (-0.1, 0.1)]
    tube = disturbed_tube(rhs, box, 2.0, forces=[0.0, size])
    ends = [s[1] for s in tube.segments]
    for k in range(20):
        turn, shift = draw.uniform(0.5, 6.0), draw.uniform(0.0, 6.3)

        def pushed(
            t: float, x: Any, turn: float = turn, shift: float = shift, k: int = k
        ) -> tuple[Any, Any]:
            """Return the rates with a force that is constant or changes its sign.

            References:
                [EQ-REACH-TUBE-001].

            """
            wave = 1.0 if k % 4 == 0 else math.copysign(1.0, math.sin(turn * t + shift))
            speed, force = rhs(t, x)
            return speed, force + size * wave

        path = _solution(pushed, [draw.uniform(*side) for side in box], 2.0)
        inside = True
        for t, state in zip(path.t, path.y.T, strict=True):
            place = next((i for i, end in enumerate(ends) if t <= end), len(ends) - 1)
            region = tube.segments[place][2]
            inside = inside and all(
                v.lo - 1e-8 <= x <= v.hi + 1e-8
                for v, x in zip(region, state, strict=True)
            )
        tally.expect(inside, f"{where} is left")


def _worst(tally: Tally, draw: Any, where: str) -> None:
    """Compare a largest output with a quadrature of matrix exponentials.

    References:
        [EQ-REACH-WORST-001].

    """
    n, m = int(draw.integers(1, 7)), int(draw.integers(1, 4))
    a, b, c = draw.normal(size=(n, n)), draw.normal(size=(n, m)), draw.normal(size=n)
    a -= draw.uniform(-0.3, 1.0) * np.eye(n)
    sizes, d = draw.uniform(0.0, 1.0, m), 0.3 * draw.normal(size=n)
    low, high = np.sort(draw.normal(size=(2, n)), axis=0)
    span = float(draw.uniform(0.5, 6.0))
    found = worst_case_output(
        a.tolist(),
        b.tolist(),
        c.tolist(),
        sizes.tolist(),
        span,
        initial=ConstrainedZonotope.from_box(
            list(zip(low.tolist(), high.tolist(), strict=True))
        ),
        constant=d.tolist(),
    )
    # The state ``exp(A't) c`` at many times, and a rule of the fourth order for each
    # interval on which no force changes its sign.
    cells = 4000
    h = span / cells
    step = scipy.linalg.expm(0.5 * h * a.T)
    path = [c]
    for _ in range(2 * cells):
        path.append(step @ path[-1])
    states = np.array(path)
    pulls = np.abs(states @ b) @ sizes + states @ d
    pieces = h / 6.0 * (pulls[:-2:2] + 4.0 * pulls[1::2] + pulls[2::2])
    gathered = np.concatenate([[0.0], np.cumsum(pieces)])
    free = states[::2] @ (0.5 * (low + high)) + np.abs(states[::2]) @ (
        0.5 * (high - low)
    )
    values = free + gathered
    size = 1.0 + float(np.max(np.abs(values)))
    # The rule is of second order in the few cells with a change of sign.
    room = 1e-5 * size
    error = found.largest[-1] - float(values[-1])
    tally.expect(-room <= error <= room, f"{where} at the end {error:.1e}")
    tally.expect(found.rounding <= 1e-9 * size, f"{where} rounding {found.rounding}")
    excess = found.peak - float(values.max())
    tally.expect(-room <= excess <= 1e-3 * size, f"{where} peak {excess:.1e}")


def _exact(value: float) -> Fraction:
    """Return a number with three decimal digits.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    return Fraction(round(1000.0 * float(value)), 1000)


def _barrier(tally: Tally, draw: Any, where: str, *, unsafe: bool) -> bool:
    """Search for a function that separates; return whether the system is unsafe.

    References:
        [EQ-DYN-BARRIER-001].

    """
    g = draw.normal(size=(2, 2))
    shift = np.linalg.eigvals(g).real.max() + draw.uniform(0.1, 0.8)
    a = [[_exact(v) for v in row] for row in g - shift * np.eye(2)]
    q = [[_exact(v) for v in row] for row in 0.3 * draw.normal(size=(2, 3))]

    def rhs(x: Any) -> tuple[Any, Any]:
        """Return a linear part and a quadratic one.

        References:
            [EQ-DYN-BARRIER-001].

        """
        squares = (x[0] * x[0], x[0] * x[1], x[1] * x[1])
        return tuple(  # type: ignore[return-value]
            sum(
                (c * v for c, v in zip((*p, *r), (*x, *squares), strict=True)), 0 * x[0]
            )
            for p, r in zip(a, q, strict=True)
        )

    turn = draw.uniform(0.0, 2.0 * math.pi)
    begin = [_exact(math.cos(turn)), _exact(math.sin(turn))]
    paths = []
    for k in range(25):
        angle, radius = 2.4 * k, 0.3 * math.sqrt(k / 24.0)
        point = [
            float(begin[0]) + radius * math.cos(angle),
            float(begin[1]) + radius * math.sin(angle),
        ]
        numbers = _solution(lambda t, x: [float(v) for v in rhs(x)], point, 15.0).y
        gone = np.flatnonzero(np.hypot(*numbers) > 2.0)
        paths.append(numbers[:, : gone[0]] if len(gone) else numbers)
    if unsafe:
        path = paths[int(draw.integers(0, 25))]
        middle = path[:, int(draw.integers(path.shape[1] // 10, path.shape[1]))]
        middle = middle + 0.25 * draw.uniform(-0.7, 0.7, 2)
    else:
        middle = 1.5 * draw.uniform(-1.0, 1.0, 2)
    place = [_exact(v) for v in middle]
    nearest = min(
        float(np.hypot(*(p - np.array(place, dtype=float)[:, None])).min())
        for p in paths
    )
    reached = nearest < 0.249
    start = time.perf_counter()
    try:
        found = find_barrier(
            rhs,
            2,
            start=[_disc(begin, Fraction(3, 10))],
            unsafe=[_disc(place, Fraction(1, 4))],
            region=[_disc([Fraction(0), Fraction(0)], Fraction(2))],
        )
    except CertificateError:
        tally.outcomes["refused, " + ("unsafe" if reached else "not reached")] += 1
        tally.expect(True, where)
        return reached
    tally.note("seconds for a barrier", time.perf_counter() - start)
    tally.outcomes["certified"] += 1
    tally.expect(not reached, f"{where} is certified and unsafe")
    tally.expect(found.verify(), f"{where} does not pass its check")
    highest = max(found(state) for path in paths for state in path.T[::3].tolist())
    tally.expect(highest <= 1e-9, f"{where} has a path with B = {highest:.1e}")
    return reached


def _disc(middle: list[Fraction], radius: Fraction) -> Any:
    """Return a polynomial that is not negative in a disc.

    References:
        [EQ-DYN-BARRIER-001].

    """
    return lambda x: radius**2 - (x[0] - middle[0]) ** 2 - (x[1] - middle[1]) ** 2


def _noisy(tally: Tally, draw: Any, where: str) -> None:
    """Compare a proved bound of a probability with a parabolic equation on a grid.

    References:
        [EQ-DYN-BARRIER-002].

    """
    pull, stiff = _exact(draw.uniform(-0.5, 1.5)), _exact(draw.uniform(0.0, 0.5))
    noise, span = _exact(draw.uniform(0.2, 0.8)), float(draw.uniform(0.3, 2.0))
    # ``p`` is the probability to reach one before minus two, for every start.
    cells = 1500
    x = np.linspace(-2.0, 1.0, cells + 1)[1:-1]
    h = 3.0 / cells
    drift = -float(pull) * x - float(stiff) * x**3
    wide = 0.5 * float(noise) ** 2 / h**2
    lower, upper = wide - 0.5 * drift / h, wide + 0.5 * drift / h
    steps = 600
    k = span / steps
    band = np.zeros((3, cells - 1))
    band[0, 1:] = -0.5 * k * upper[:-1]
    band[1] = 1.0 + k * wide
    band[2, :-1] = -0.5 * k * lower[1:]
    p = np.zeros(cells - 1)
    edge = np.zeros(cells - 1)
    edge[-1] = 0.5 * k * upper[-1]
    # Four half steps without the old rates damp the jump at the edge.
    for _ in range(4):
        p = scipy.linalg.solve_banded((1, 1), band, p + edge)
    for _ in range(steps - 2):
        rates = -2.0 * wide * p
        rates[1:] += lower[1:] * p[:-1]
        rates[:-1] += upper[:-1] * p[1:]
        p = scipy.linalg.solve_banded((1, 1), band, p + 0.5 * k * rates + 2.0 * edge)
    exact = float(np.interp([-0.2, 0.2], x, p).max())
    try:
        found = bound_reach_probability(
            lambda s: (-pull * s[0] - stiff * s[0] ** 3,),
            lambda s: ((noise,),),
            1,
            start=[lambda s: Fraction(1, 25) - s[0] ** 2],
            unsafe=[lambda s: s[0] - 1],
            region=[lambda s: (s[0] + 2) * (Fraction(1001, 1000) - s[0])],
            duration=span,
        )
    except CertificateError:
        tally.outcomes["no bound of the probability"] += 1
        return
    tally.expect(found.verify(), f"{where} does not pass its check")
    tally.expect(
        found.probability >= exact - 1e-4,
        f"{where}: {found.probability:.4f} below {exact:.4f}",
    )
    if exact > 1e-4:
        tally.note("bound of a probability / probability", found.probability / exact)


def _filter(tally: Tally, draw: Any, where: str) -> None:
    """Compare the closest safe input with all corners and projections.

    References:
        [EQ-CTRL-SAFE-001].

    """
    matrix, state = draw.normal(size=(2, 2)), draw.normal(size=2)
    centers = [
        state + 2.0 * v / np.hypot(*v) * draw.uniform(0.6, 1.5)
        for v in draw.normal(size=(int(draw.integers(1, 4)), 2))
    ]
    system = ControlAffineSystem(
        2,
        (lambda x: (1.0, 0.3 * x[0]), lambda x: (0.2, 1.0)),
        drift=lambda x: tuple(p[0] * x[0] + p[1] * x[1] for p in matrix.tolist()),
    )
    guard = SafetyFilter(
        system,
        [
            lambda x, c=c: (x[0] - c[0]) ** 2 + (x[1] - c[1]) ** 2 - 1.0
            for c in (v.tolist() for v in centers)
        ],
        rate=1.3,
        uncertainty=0.1,
    )
    wanted = 3.0 * draw.normal(size=2)
    # ``a_j u >= b_j`` for every obstacle.
    effect = np.array([[1.0, 0.2], [0.3 * state[0], 1.0]])
    slopes = np.array([2.0 * (state - c) for c in centers])
    values = np.array([np.sum((state - c) ** 2) - 1.0 for c in centers])
    a = slopes @ effect
    b = -1.3 * values + 0.1 * np.hypot(*slopes.T) - slopes @ matrix @ state
    choices = [wanted]
    for p, r in zip(a, b, strict=True):
        choices.append(wanted + (r - p @ wanted) / (p @ p) * p)
    for i, j in itertools.combinations(range(len(b)), 2):
        choices.append(np.linalg.solve(a[[i, j]], b[[i, j]]))
    allowed = [u for u in choices if np.all(a @ u >= b - 1e-9)]
    if not allowed:
        tally.outcomes["no safe input"] += 1
        try:
            guard(state.tolist(), wanted.tolist())
        except ArithmeticError:
            tally.expect(True, where)
        else:
            tally.expect(False, f"{where} has no safe input")
        return
    best = min(allowed, key=lambda u: float(np.hypot(*(u - wanted))))
    found = np.array(guard(state.tolist(), wanted.tolist()).value)
    error = float(np.hypot(*(found - best)) / (1.0 + np.hypot(*best)))
    tally.outcomes["input changed" if np.any(best != wanted) else "input kept"] += 1
    tally.expect(error <= 1e-7, f"{where} error {error:.1e}")
