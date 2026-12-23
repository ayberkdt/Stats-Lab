"""Attack the proofs of the library with random problems.

``uncertis.numerics.verified`` and ``uncertis.uq.propagation.certify_probability``
return statements that are meant to be proofs. A unit test looks at the cases its
author thought of. This script draws cases and compares every enclosure with a
reference that does not use the code under test:

- ``arithmetic``: operators and powers of intervals with operands beside zero, beside
  the smallest and the largest double, against exact fractions;
- ``programs``: random expressions on intervals, affine forms and Taylor models,
  against 220 bits of ``mpmath`` at random points and corners;
- ``functions``: integrals, minima and zeros of random functions of one variable,
  against ``mpmath`` quadrature and dense samples;
- ``flows``: random vector fields, sets, durations and sections, against the
  integrator without error bounds from random points of the set;
- ``probabilities``: random events of two or three inputs, against a large sample and
  against the same bound with another order and tolerance.

A point outside an enclosure is a violation, and the exit status is one. A proof that
the library refuses to give is counted and is no violation. The campaign for ADR-0619
found four errors that all unit tests had passed::

    PYTHONPATH=src python tools/verified_campaign.py --seed 1
    PYTHONPATH=src python tools/verified_campaign.py --part flows --count 2000

Needs ``mpmath``, and NumPy for ``probabilities``; both belong to the development
extras.

References:
    [EQ-VER-INT-001], [EQ-VER-AFF-001], [EQ-VER-TM-001], [EQ-VER-ODE-002],
    [EQ-CERT-PROB-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis.numerics import TaylorFlow, admath
from uncertis.numerics.verified import (
    AffineForm,
    FlowSet,
    Interval,
    certify_minimum,
    find_all_zeros,
    taylor_model_variables,
    verified_crossing,
    verified_flow,
    verified_flow_map,
    verified_integral,
)

LARGEST = sys.float_info.max
SMALLEST = 5e-324
REFUSALS = (ValueError, ArithmeticError)
SHOWN = 10

Expression = Callable[[Any, Sequence[Any]], Any]


@dataclass
class Tally:
    """Counts of one part of the campaign.

    Attributes:
        checks: Number of comparisons.
        outcomes: Number of enclosures and of refusals by name.
        violations: Descriptions of the points outside of an enclosure.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """

    checks: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    violations: list[str] = field(default_factory=list)

    def compare(self, box: Interval, value: Any, slack: float, where: str) -> None:
        """Note whether a value lies in an interval that is widened by a slack.

        References:
            [EQ-VER-INT-001]. The two ends are compared.

        """
        self.checks += 1
        low = box.lo == -math.inf or box.lo - slack <= value
        high = box.hi == math.inf or value <= box.hi + slack
        if not (low and high):
            self.violations.append(f"{where}: {value} is outside of {box}")


# -- arithmetic ---------------------------------------------------------------


def _operand(rng: random.Random) -> float:
    """Return a double, often at a delicate place of the number range.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    kind = rng.randrange(10)
    if kind == 0:
        value = 0.0
    elif kind == 1:
        value = rng.choice([SMALLEST, 3 * SMALLEST, sys.float_info.min])
    elif kind == 2:
        value = rng.choice([LARGEST, math.nextafter(LARGEST, 0.0), 0.5 * LARGEST])
    elif kind == 3:
        value = math.ldexp(rng.random(), rng.randint(-1074, -1000))
    elif kind == 4:
        value = math.ldexp(0.5 + 0.5 * rng.random(), rng.randint(1000, 1023))
    elif kind == 5:
        value = float(rng.randint(1, 10))
    elif kind == 6:
        value = math.ldexp(1.0 + rng.choice([0, 1]) * 2.0**-52, rng.randint(-60, 60))
    else:
        value = math.ldexp(0.5 + 0.5 * rng.random(), rng.randint(-80, 80))
    return -value if rng.random() < 0.5 else value


def _side(rng: random.Random) -> Interval:
    """Return a point, a thin or a wide interval.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    a = _operand(rng)
    b = rng.choice([a, math.nextafter(a, LARGEST), _operand(rng), _operand(rng)])
    return Interval(min(a, b), max(a, b))


def arithmetic(rng: random.Random, count: int) -> Tally:
    """Compare the operators with exact fractions at the ends and in the middle.

    References:
        [EQ-VER-INT-001].

    """
    tally = Tally()
    for _ in range(count):
        x, y = _side(rng), _side(rng)
        power = rng.choice([2, 3, 4, 5, 7, 8, 65])
        images: list[tuple[str, Interval, Callable[..., Fraction]]] = [
            ("sum", x + y, lambda a, b, n: a + b),
            ("difference", x - y, lambda a, b, n: a - b),
            ("product", x * y, lambda a, b, n: a * b),
        ]
        if power < 65 or x.magnitude < 1e4:
            images.append((f"power {power}", x**power, lambda a, b, n: a**n))
        if not y.contains(0.0):
            images.append(("quotient", x / y, lambda a, b, n: a / b))
        for name, image, exact in images:
            tally.outcomes[name.split()[0]] += 1
            for a in _places(x):
                for b in _places(y):
                    where = f"{name} of {x} and {y}"
                    tally.compare(image, exact(a, b, power), 0.0, where)
    return tally


def _places(side: Interval) -> tuple[Fraction, Fraction, Fraction]:
    """Return the ends and the middle of an interval as fractions.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    low, high = Fraction(side.lo), Fraction(side.hi)
    return low, (low + high) / 2, high


# -- random programs ----------------------------------------------------------


class _Precise:
    """``mpmath`` with the names of ``admath``.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """

    def __getattr__(self, name: str) -> Any:
        """Return the function of the same name.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        import mpmath

        return getattr(mpmath, name)


def _binary(rng: random.Random, a: Expression, b: Expression) -> Expression:
    """Return a random combination of two expressions that is always defined.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    choices: tuple[Expression, ...] = (
        lambda m, x: a(m, x) + b(m, x),
        lambda m, x: a(m, x) - b(m, x),
        lambda m, x: a(m, x) * b(m, x),
        lambda m, x: a(m, x) / (b(m, x) * b(m, x) + 1.5),
    )
    return rng.choice(choices)


def _unary(rng: random.Random, a: Expression) -> Expression:
    """Return a random function of an expression that is always defined.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    n, p = rng.choice([2, 3, 4, 5]), rng.choice([0.5, 1.5, -0.5, 2.3])
    smooth = rng.choice(["sin", "cos", "tanh", "atan", "erf", "erfc"])
    growing = rng.choice(["exp", "expm1", "sinh", "cosh"])
    inverse = rng.choice(["asin", "acos"])
    rooted = rng.choice(["sqrt", "log", "log1p"])
    choices: tuple[Expression, ...] = (
        lambda m, x: a(m, x) ** n,
        lambda m, x: (a(m, x) ** 2 + 0.7) ** -n,
        lambda m, x: (a(m, x) * a(m, x) + 0.3) ** p,
        lambda m, x: getattr(m, smooth)(a(m, x)),
        lambda m, x: getattr(m, smooth)(a(m, x)),
        lambda m, x: getattr(m, growing)(2 * m.tanh(a(m, x))),
        lambda m, x: getattr(m, inverse)(0.9 * m.sin(a(m, x))),
        lambda m, x: getattr(m, rooted)(a(m, x) * a(m, x) + 0.2),
        lambda m, x: m.tan(1.2 * m.sin(a(m, x))),
    )
    return rng.choice(choices)


def _expression(rng: random.Random, inputs: int, depth: int) -> Expression:
    """Return a random program with the given depth.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    if depth == 0 or rng.random() < 0.12:
        i = rng.randrange(inputs)
        c = rng.choice([rng.uniform(-3, 3), float(rng.randint(-3, 3))])
        leaves: tuple[Expression, ...] = (
            lambda m, x: x[i],
            lambda m, x: x[i],
            lambda m, x: 0 * x[0] + c,
        )
        return rng.choice(leaves)
    a = _expression(rng, inputs, depth - 1)
    if rng.random() < 0.55:
        return _binary(rng, a, _expression(rng, inputs, depth - 1))
    return _unary(rng, a)


def _box(rng: random.Random, inputs: int) -> list[Interval]:
    """Return a random box with a width between ``1e-9`` and one.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    radius = 10.0 ** rng.uniform(-9, -0.2)
    sides = []
    for _ in range(inputs):
        centre = rng.choice([0.0, 1.0, rng.uniform(-2, 2), rng.uniform(-1e-3, 1e-3)])
        sides.append(
            Interval(centre - radius * rng.random(), centre + radius * rng.random())
        )
    return sides


def _point(rng: random.Random, box: Sequence[Interval]) -> list[float]:
    """Return a random point or corner of a box.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    found = []
    for side in box:
        inner = min(max(rng.uniform(side.lo, side.hi), side.lo), side.hi)
        found.append(rng.choice([side.lo, side.hi, inner]))
    return found


def programs(rng: random.Random, count: int) -> Tally:
    """Compare three kinds of enclosures of random programs with ``mpmath``.

    References:
        [EQ-VER-INT-001], [EQ-VER-AFF-001], [EQ-VER-TM-001], [EQ-VER-TM-003].

    """
    import mpmath

    tally = Tally()
    for number in range(count):
        inputs = rng.choice([1, 2, 3])
        program = _expression(rng, inputs, rng.choice([2, 3, 4]))
        box = _box(rng, inputs)
        order = rng.choice([1, 2, 3, 5, 8])
        kinds: dict[str, Sequence[Any]] = {
            "interval": box,
            "affine": [AffineForm.from_interval(side) for side in box],
            "model": taylor_model_variables(box, order),
        }
        images: dict[str, Interval] = {}
        for name, arguments in kinds.items():
            try:
                value = program(admath, arguments)
            except REFUSALS:
                tally.outcomes[f"{name} refused"] += 1
                continue
            tally.outcomes[name] += 1
            if name == "affine":
                value = value.to_interval()
            elif name == "model":
                images["tight model"] = value.tight_bound()
                value = value.bound()
            images[name] = value
        with mpmath.workprec(220):
            for _ in range(5):
                point = [mpmath.mpf(v) for v in _point(rng, box)]
                exact = program(_Precise(), point)
                for name, image in images.items():
                    tally.compare(image, exact, 0.0, f"program {number}, {name}")
    return tally


# -- functions of one variable ------------------------------------------------


def functions(rng: random.Random, count: int) -> Tally:
    """Compare integrals, minima and zeros of random functions with references.

    References:
        [EQ-VER-QUAD-001], [EQ-VER-OPT-001], [EQ-VER-ZERO-002].

    """
    import mpmath

    tally = Tally()
    for number in range(count):
        program = _expression(rng, 1, rng.choice([2, 3]))
        low = rng.uniform(-1.5, 0.5)
        high = low + rng.uniform(0.1, 1.5)
        where = f"function {number}"

        def f(x: Any, program: Expression = program) -> Any:
            """Return the value for the library.

            References:
                [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

            """
            return program(admath, x if isinstance(x, Sequence) else [x])

        def g(x: float, program: Expression = program) -> float:
            """Return the value as a double.

            References:
                [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

            """
            return float(program(_Precise(), [mpmath.mpf(x)]))

        grid = [low + (high - low) * k / 400 for k in range(401)]
        values = [g(x) for x in grid]
        try:
            found = verified_integral(f, low, high)
        except REFUSALS:
            tally.outcomes["integral refused"] += 1
        else:
            tally.outcomes["integral"] += 1
            exact = mpmath.quad(
                lambda x, program=program: program(_Precise(), [x]),
                # Functions that swing ten times need more than a few pieces.
                [low + (high - low) * k / 32 for k in range(33)],
            )
            size = 1e-13 * (1.0 + max(map(abs, values)))
            tally.compare(found.value, exact, size, where + ", integral")
        try:
            best = certify_minimum(f, [(low, high)], max_boxes=2000)
        except REFUSALS:
            tally.outcomes["minimum refused"] += 1
        else:
            tally.outcomes["minimum"] += 1
            slack = 1e-14 * (1.0 + max(map(abs, values)))
            tally.compare(
                Interval(best.lower, math.inf), min(values), slack, where + ", minimum"
            )
            tally.compare(
                Interval(best.lower, best.upper),
                g(best.point[0]),
                slack,
                where + ", value at the best point",
            )
        level = 0.5 * (min(values) + max(values))
        if max(values) - min(values) < 1e-6:
            continue
        try:
            search = find_all_zeros(
                lambda x, level=level: [f(x) - level], [(low, high)], max_boxes=2000
            )
        except REFUSALS:
            tally.outcomes["zeros refused"] += 1
            continue
        tally.outcomes["zeros"] += 1
        places = [c.box[0] for c in (*search.zeros, *search.on_boundary)] + [
            b[0] for b in search.undecided
        ]
        for a, b, u, v in zip(grid, grid[1:], values, values[1:], strict=False):
            if (u - level) * (v - level) < 0.0:
                tally.checks += 1
                if not any(p.hi >= a and p.lo <= b for p in places):
                    tally.violations.append(f"{where}: a zero in [{a}, {b}] is missing")
    return tally


# -- flows --------------------------------------------------------------------


def _term(rng: random.Random, states: int) -> Callable[[Any, Any], Any]:
    """Return a random term of a vector field.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    c = round(rng.uniform(-1.5, 1.5), 3)
    i, j = rng.randrange(states), rng.randrange(states)
    choices: tuple[Callable[[Any, Any], Any], ...] = (
        lambda t, x: c * x[i],
        lambda t, x: c * x[i],
        lambda t, x: c * x[i] * x[j],
        lambda t, x: -abs(c) * x[i] * x[i] * x[i],
        lambda t, x: c * admath.sin(1.3 * x[i] + t),
        lambda t, x: c / (1 + x[i] * x[i]),
        lambda t, x: c * admath.exp(-x[j] * x[j]),
        lambda t, x: c + 0 * x[0],
    )
    return rng.choice(choices)


def _field(rng: random.Random, states: int) -> Callable[[Any, Any], Any]:
    """Return a random vector field.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    rows = [
        [_term(rng, states) for _ in range(rng.randint(1, 4))] for _ in range(states)
    ]

    def slopes(t: Any, x: Any) -> Any:
        """Return the sums of the terms.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        found = []
        for row in rows:
            total = row[0](t, x)
            for term in row[1:]:
                total = total + term(t, x)
            found.append(total)
        return tuple(found)

    return slopes


def _initial(rng: random.Random, states: int) -> tuple[Any, Callable[[], list[float]]]:
    """Return a random set of initial states and a function that draws from it.

    References:
        [EQ-VER-ODE-002]. A box or the image of a box.

    """
    radius = 10.0 ** rng.uniform(-9, -0.7)
    centre = [rng.uniform(-1.2, 1.2) for _ in range(states)]
    if states > 1 and rng.random() < 0.3:
        matrix = [
            [radius * rng.uniform(-1, 1) for _ in range(states)] for _ in range(states)
        ]

        def skew() -> list[float]:
            """Return a point of the image.

            References:
                [EQ-VER-ODE-002]. The linear map is evaluated.

            """
            e = [rng.choice([-1.0, 1.0, rng.uniform(-1, 1)]) for _ in range(states)]
            return [
                c + sum(a * b for a, b in zip(row, e, strict=True))
                for c, row in zip(centre, matrix, strict=True)
            ]

        return FlowSet.from_map(centre, matrix, [(-1.0, 1.0)] * states), skew
    box = [
        Interval(c - radius * rng.random(), c + radius * rng.random()) for c in centre
    ]
    return box, lambda: _point(rng, box)


def flows(rng: random.Random, count: int) -> Tally:
    """Compare sets, derivatives, polynomials and crossings with single solutions.

    The reference has an error near the rounding level, which is allowed for.

    References:
        [EQ-VER-ODE-001], [EQ-VER-ODE-002], [EQ-VER-ODE-003], [EQ-VER-ODE-005].

    """
    tally = Tally()
    for number in range(count):
        states = rng.choice([1, 2, 2, 3])
        slopes = _field(rng, states)
        initial, draw = _initial(rng, states)
        duration = rng.choice([1, -1]) * 10.0 ** rng.uniform(-1.3, 0.6)
        width = rng.choice([0.0, 0.0, 1e-6, 0.01, 0.3])
        ends = sorted((duration, duration + math.copysign(width, duration)))
        start = rng.choice([0.0, rng.uniform(-2, 2)])
        plain = TaylorFlow(slopes, states)
        kind = rng.choice(["flow", "map", "crossing"])
        normal = [rng.uniform(-1, 1) for _ in range(states)]
        level = sum(a * b for a, b in zip(normal, draw(), strict=True))
        level += rng.choice([-1, 1]) * rng.uniform(0.05, 0.6)

        def section(x: Any, normal: Any = normal, level: float = level) -> Any:
            """Return the signed distance from a plane.

            References:
                [EQ-VER-ODE-003]. The section of the crossing.

            """
            return sum((a * v for a, v in zip(normal, x, strict=True)), -level)

        turn, passed = rng.choice([0, 1, -1]), rng.choice([1, 1, 2])
        result: Any
        try:
            if kind == "flow":
                result = verified_flow(
                    slopes,
                    initial,
                    Interval(*ends),
                    start=start,
                    order=rng.choice([8, 14, 20]),
                    derivative=True,
                    max_steps=150,
                )
            elif kind == "map":
                result = verified_flow_map(
                    slopes,
                    initial,
                    Interval(*ends),
                    start=start,
                    degree=rng.choice([1, 2, 4]),
                    max_steps=60,
                )
            else:
                result = verified_crossing(
                    slopes,
                    initial,
                    section,
                    horizon=4.0 * duration,
                    direction=turn,
                    crossings=passed,
                    start=start,
                    max_steps=150,
                )
        except REFUSALS:
            tally.outcomes[f"{kind} refused"] += 1
            continue
        tally.outcomes[kind] += 1
        for _ in range(4):
            state = draw()
            where = f"field {number}, {kind} from {state}"
            try:
                if kind == "crossing":
                    seen: Any = plain.crossing(
                        state,
                        section,
                        horizon=4.0 * duration,
                        direction=turn,
                        crossings=passed,
                        start=start,
                    )
                    _compare_all(tally, result.state, seen.state, 1e-11, where)
                    tally.compare(result.time, seen.time, 1e-11, where + ", time")
                    continue
                time = rng.choice([*ends, rng.uniform(*ends)])
                run = plain.integrate(
                    state, time, start=start, derivative=kind == "flow"
                )
            except ArithmeticError:
                tally.outcomes["no reference"] += 1
                continue
            _compare_all(tally, result.state, run.final, 2e-13, where)
            if kind == "flow":
                for boxes, row in zip(result.derivative, run.derivative, strict=True):
                    _compare_all(tally, boxes, row, 1e-11, where + ", derivative")
                earlier = rng.random() * time
                values = run(start + earlier)[:states]
                _compare_all(tally, result.range, values, 2e-13, where + ", range")
    return tally


def _compare_all(
    tally: Tally,
    boxes: Sequence[Interval],
    values: Sequence[float],
    accuracy: float,
    where: str,
) -> None:
    """Compare a vector with a box and allow for the error of the reference.

    References:
        [EQ-VER-INT-001]. The entries are compared.

    """
    for box, value in zip(boxes, values, strict=True):
        tally.compare(box, value, accuracy * (1.0 + abs(value)), where)


# -- probabilities ------------------------------------------------------------


def probabilities(rng: random.Random, count: int, size: int = 200_000) -> Tally:
    """Compare proved probabilities with a sample and with each other.

    References:
        [EQ-CERT-PROB-001], [EQ-CERT-PROB-002].

    """
    import numpy

    from uncertis.numerics.autodiff.graph import trace_program
    from uncertis.numerics.ode.ensemble import evaluate_arrays
    from uncertis.stats.distributions import Normal, Uniform
    from uncertis.uq.propagation import certify_probability

    tally = Tally()
    for number in range(count):
        inputs = rng.choice([2, 2, 3])
        program = _expression(rng, inputs, rng.choice([2, 3]))
        laws: list[Any] = []
        draws = numpy.random.default_rng(rng.randrange(2**32))
        columns = []
        for _ in range(inputs):
            if rng.random() < 0.6:
                mean, deviation = rng.uniform(-1, 1), rng.uniform(0.1, 0.6)
                laws.append(Normal(mean, deviation))
                columns.append(draws.normal(mean, deviation, size))
            else:
                low = rng.uniform(-1.5, 0.5)
                high = low + rng.uniform(0.3, 1.5)
                laws.append(Uniform(low, high))
                columns.append(draws.uniform(low, high, size))
        record = trace_program(lambda x, p=program: (p(admath, x),), inputs)
        (values,) = evaluate_arrays(record, columns, size)
        limit = float(numpy.quantile(values, rng.uniform(0.02, 0.98)))
        if float(values.max() - values.min()) < 1e-9:
            continue
        share = float((values <= limit).mean())
        slack = 6.0 * math.sqrt(max(share * (1.0 - share), 1e-6) / size)
        found = []
        for order, tolerance in ((5, 5e-3), (3, 2e-2)):
            try:
                bounds = certify_probability(
                    lambda x, p=program: p(admath, x),
                    laws,
                    limit,
                    order=order,
                    tolerance=tolerance,
                    max_boxes=3000,
                )
            except REFUSALS:
                tally.outcomes["refused"] += 1
                continue
            tally.outcomes["converged" if bounds.converged else "open"] += 1
            box = Interval(bounds.lower, bounds.upper)
            tally.compare(box, share, slack, f"event {number}, order {order}")
            found.append(box)
        if len(found) == 2 and found[0].intersection(found[1]) is None:
            tally.violations.append(f"event {number}: {found[0]} and {found[1]}")
    return tally


PARTS: dict[str, tuple[Callable[[random.Random, int], Tally], int]] = {
    "arithmetic": (arithmetic, 20_000),
    "programs": (programs, 5_000),
    "functions": (functions, 200),
    "flows": (flows, 300),
    "probabilities": (probabilities, 40),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the wanted parts; return 1 if any value was outside of an enclosure.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--part", action="append", choices=sorted(PARTS))
    parser.add_argument("--count", type=int, help="problems per part")
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args(argv)
    failed = False
    for name, (run, usual) in PARTS.items():
        if arguments.part and name not in arguments.part:
            continue
        rng = random.Random(f"{name}-{arguments.seed}")
        tally = run(rng, arguments.count or usual)
        outcomes = ", ".join(f"{v} {k}" for k, v in sorted(tally.outcomes.items()))
        print(
            f"{name}: {tally.checks} comparisons, {len(tally.violations)} violations "
            f"({outcomes})"
        )
        for text in tally.violations[:SHOWN]:
            print("  " + text)
        failed = failed or bool(tally.violations)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
