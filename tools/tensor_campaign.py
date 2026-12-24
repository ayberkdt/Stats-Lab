"""Attack the error statements of the tensor methods with random problems.

A unit test looks at the cases its author thought of. This script draws cases and
compares every bound with a reference that does not use the code under test:

- ``expressions``: random functions of one to five variables as trains with a proved
  error (``train_model``), against ``mpmath`` with 40 digits at random points and
  corners, with random tolerances and with rank limits down to two;
- ``statistics``: mean value, standard deviation, central moments and Sobol indices from
  ``certify_response`` for uniform, normal, lognormal and exponential inputs, against
  Gauss rules on many panels in NumPy;
- ``moments``: mean values of Chebyshev polynomials of the values of a model, with a
  random shortening of the train and random limits, against the same rules;
- ``systems``: linear systems with uncertain parameters, against dense solutions at the
  points of a Gauss rule and at all corners of the box.

A bound that is broken is a violation, and the exit status is one. A statement that the
library refuses to give is counted and is no violation. The largest share of a bound
that a true error has used is printed too, since a bound can also be right because it is
far too large::

    PYTHONPATH=src python tools/tensor_campaign.py --seed 1
    PYTHONPATH=src python tools/tensor_campaign.py --part expressions --count 5000

Needs ``mpmath`` and NumPy; both belong to the development extras.

References:
    [EQ-TEN-ENC-001], [EQ-TEN-ENC-007], [EQ-CERT-TEN-001], [EQ-TEN-PAR-002],
    [EQ-TEN-PAR-003].

"""

from __future__ import annotations

import argparse
import itertools
import math
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import mpmath
import numpy as np

from uncertis.numerics import admath
from uncertis.numerics.linalg import use_backend
from uncertis.numerics.tensor import (
    ParametricSystem,
    solve_parametric_system,
    train_model,
)
from uncertis.numerics.verified import Interval
from uncertis.stats.distributions import Exponential, LogNormal, Normal, Uniform
from uncertis.uq.propagation import certify_response

REFUSALS = (ValueError, ArithmeticError)
SHOWN = 10
Tree = tuple[Any, ...]


@dataclass
class Tally:
    """Counts of one part of the campaign.

    Attributes:
        checks: Number of comparisons.
        outcomes: Number of statements and of refusals by name.
        shares: True errors divided by their bounds.
        violations: Descriptions of the bounds that were broken.

    References:
        [EQ-TEN-ENC-001]. No equation is evaluated.

    """

    checks: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    shares: list[float] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    def compare(self, error: Any, bound: Any, where: str) -> None:
        """Note whether an error is above its bound.

        References:
            [EQ-TEN-ENC-001]. No equation is evaluated.

        """
        self.checks += 1
        if error > bound:
            self.violations.append(f"{where}: {float(error):.3e} > {float(bound):.3e}")
        elif bound > 0:
            self.shares.append(float(error / bound))


# -- random functions ---------------------------------------------------------


def _tree(rng: random.Random, depth: int, inputs: int) -> Tree:
    """Return a random expression that is defined for all numbers."""
    if depth == 0 or rng.random() < 0.12:
        if rng.random() < 0.8:
            return ("x", rng.randrange(inputs))
        return ("c", round(rng.uniform(-2.0, 2.0), 3))
    kind = rng.choice(
        ("+", "-", "*", "*", "+", "/", "**")
        + ("exp", "sin", "cos", "tanh", "atan", "sqrt", "log", "square", "cube")
    )
    first = _tree(rng, depth - 1, inputs)
    if kind in ("+", "-", "*", "/"):
        return (kind, first, _tree(rng, depth - 1, inputs))
    if kind == "**":
        return (kind, first, rng.choice((0.5, 1.5, -0.7, 2.3)))
    return (kind, first)


def _value(tree: Tree, x: Sequence[Any], functions: Any, number: Any) -> Any:
    """Return the value of an expression in the arithmetic of its arguments."""
    kind = tree[0]
    if kind == "x":
        return x[tree[1]]
    if kind == "c":
        return number(tree[1])
    a = _value(tree[1], x, functions, number)
    if kind in ("sin", "cos", "tanh", "atan"):
        return getattr(functions, kind)(a)
    if kind == "exp":
        return functions.exp(a * number(0.5))
    if kind == "sqrt":
        return functions.sqrt(a * a + number(0.3))
    if kind == "log":
        return functions.log(a * a + number(0.4))
    if kind == "square":
        return a * a
    if kind == "cube":
        return a**3
    if kind == "**":
        power = mpmath.mpf(tree[2]) if functions is mpmath else tree[2]
        return (a * a + number(0.5)) ** power
    b = _value(tree[2], x, functions, number)
    if kind == "+":
        return a + b
    if kind == "-":
        return a - b
    if kind == "*":
        return a * b
    return a / (b * b + number(0.7))


class _Arrays:
    """The functions of the expressions for arrays."""

    exp = staticmethod(np.exp)
    sin = staticmethod(np.sin)
    cos = staticmethod(np.cos)
    tanh = staticmethod(np.tanh)
    atan = staticmethod(np.arctan)
    sqrt = staticmethod(np.sqrt)
    log = staticmethod(np.log)


def _model(tree: Tree) -> Callable[[Sequence[Any]], Any]:
    """Return an expression as a function for models."""
    return lambda x: _value(tree, x, admath, Interval)


def _polynomial(cores: Sequence[Any], s: Sequence[Any]) -> Any:
    """Return the value of a train of Chebyshev coefficients with many digits."""
    row = [mpmath.mpf(1)]
    for core, y in zip(cores, s, strict=True):
        waves = [mpmath.mpf(1), y]
        while len(waves) < len(core):
            waves.append(2 * y * waves[-1] - waves[-2])
        after = range(len(core[0][0]))
        row = [
            mpmath.fsum(
                row[a] * waves[j] * mpmath.mpf(part[a][b])
                for j, part in enumerate(core)
                for a in range(len(row))
            )
            for b in after
        ]
    return row[0]


def _backend(rng: random.Random) -> Any:
    """Return a random backend as a context."""
    return use_backend(rng.choice(("python", "numpy", "numpy")))


def expressions(rng: random.Random, count: int) -> Tally:
    """Compare trains with a proved error with the exact function.

    References:
        [EQ-TEN-ENC-001], [EQ-TEN-ENC-002], [EQ-TEN-ENC-004].

    """
    tally = Tally()
    for case in range(count):
        d = rng.randint(1, 5)
        tree, box = _tree(rng, rng.randint(2, 4), d), []
        for _ in range(d):
            centre, half = rng.uniform(-1.5, 1.5), 10.0 ** rng.uniform(-3.0, 0.2)
            box.append((centre - half, centre + half))
        try:
            with _backend(rng):
                model = train_model(
                    _model(tree),
                    box,
                    tolerance=10.0 ** rng.uniform(-13.0, -3.0),
                    max_rank=rng.choice((2, 4, 20, 40)),
                    max_degree=rng.choice((6, 20, 60)),
                )
        except REFUSALS:
            tally.outcomes["refused"] += 1
            continue
        tally.outcomes["models"] += 1
        cores, whole = model.coefficients.cores, model.bound()
        for _ in range(12):
            with mpmath.workdps(40):
                x, s = [], []
                for low, high in box:
                    u = rng.uniform(-1.0, 1.0)
                    if rng.random() < 0.4:
                        u = rng.choice((-1.0, 1.0))
                    a, length = mpmath.mpf(low), mpmath.mpf(high) - mpmath.mpf(low)
                    x.append(a + length * (mpmath.mpf(u) + 1) / 2)
                    s.append(2 * (x[-1] - a) / length - 1)
                exact = _value(tree, x, mpmath, mpmath.mpf)
                gap = abs(_polynomial(cores, s) - exact)
                tally.compare(gap, mpmath.mpf(model.error.total), f"case {case} {tree}")
                over = max(exact - whole.hi, whole.lo - exact, mpmath.mpf(0))
            tally.compare(over, 0.0, f"range of case {case} {tree}")
    return tally


# -- random laws --------------------------------------------------------------


def _law(rng: random.Random) -> Any:
    """Return a random law."""
    centre, size = rng.uniform(-1.0, 1.0), 10.0 ** rng.uniform(-2.0, -0.3)
    return rng.choice(
        (
            Uniform(centre - size, centre + size),
            Normal(centre, size),
            LogNormal(centre, size),
            Exponential(1.0 / size),
        )
    )


def _rule(law: Any, low: float, high: float) -> tuple[Any, Any]:
    """Return points and weights for a law between two standard values."""
    nodes, weights = np.polynomial.legendre.leggauss(40)
    ends = np.linspace(low, high, 4)
    z = np.concatenate(
        [
            a + (b - a) * (nodes + 1.0) / 2.0
            for a, b in zip(ends, ends[1:], strict=False)
        ]
    )
    w = np.concatenate([weights] * 3)
    if isinstance(law, Uniform):
        x = law.lower + (law.upper - law.lower) * (z + 1.0) / 2.0
    elif isinstance(law, Exponential):
        x, w = z / law.rate, w * np.exp(-z)
    else:
        x, w = law.mu + law.sigma * z, w * np.exp(-0.5 * z * z)
        x = np.exp(x) if isinstance(law, LogNormal) else x
    return x, w / w.sum()


def _table(tree: Tree, laws: Sequence[Any], box: Sequence[Any]) -> tuple[Any, Any, Any]:
    """Return values, weights and the weights of single inputs for a box."""
    rules = [_rule(law, *side) for law, side in zip(laws, box, strict=True)]
    points = np.meshgrid(*(x for x, _ in rules), indexing="ij")
    weights = np.ones_like(points[0])
    for k, (_, w) in enumerate(rules):
        weights = weights * w.reshape([-1 if i == k else 1 for i in range(len(rules))])
    values = _value(tree, points, _Arrays, float)
    values = np.broadcast_to(np.asarray(values, float), weights.shape)
    return values, weights, [w for _, w in rules]


def _response(
    rng: random.Random, finest: float, coarsest: float
) -> tuple[Tree, list[Any], Any]:
    """Return a random function, laws of its inputs and the certified response."""
    inputs = rng.randint(1, 3)
    tree = _tree(rng, rng.randint(2, 4), inputs)
    laws = [_law(rng) for _ in range(inputs)]
    with _backend(rng):
        tolerance = 10.0 ** rng.uniform(math.log10(finest), math.log10(coarsest))
        found = certify_response(_model(tree), laws, tolerance=tolerance, outside=1e-6)
    return tree, laws, found


def statistics(rng: random.Random, count: int) -> Tally:
    """Compare certified statistics with Gauss rules.

    References:
        [EQ-CERT-TEN-001], [EQ-TEN-ENC-006].

    """
    tally = Tally()
    for case in range(count):
        try:
            tree, laws, found = _response(rng, 1e-10, 1e-3)
        except REFUSALS:
            tally.outcomes["refused"] += 1
            continue
        tally.outcomes["responses"] += 1
        f, w, single = _table(tree, laws, found.model.box)
        # What a sum of a million products loses, for values of this size.
        size = float(np.abs(f).max()) + 1e-300
        mean = float((w * f).sum())
        c = f - mean
        variance = float((w * c * c).sum())

        def check(name: str, value: Any, exact: float, slack: float) -> None:
            """Compare one interval with a number."""
            over = max(value.lower - exact, exact - value.upper, 0.0) - slack
            where = f"{name} of case {case}"  # noqa: B023
            tally.compare(max(over, 0.0), 0.0, where)

        check("mean", found.mean(), mean, 1e-12 * size)
        check("deviation", found.standard_deviation(), math.sqrt(variance), 1e-7 * size)
        for order, slack in ((3, 1e-11 * size**3), (4, 1e-11 * size**4)):
            exact = float((w * c**order).sum())
            check(f"moment {order}", found.central_moment(order), exact, slack)
        if variance < 1e-8 * size * size:
            continue
        try:
            indices = found.sensitivity_indices()
        except ArithmeticError:
            tally.outcomes["indices refused"] += 1
            continue
        for k, (first, total) in enumerate(indices):
            others = tuple(i for i in range(len(laws)) if i != k)
            own = (w * c).sum(axis=others) / single[k]
            check(
                "first index", first, float((single[k] * own**2).sum() / variance), 1e-6
            )
            rest = w.sum(axis=k)
            kept = (w * c).sum(axis=k) / np.where(rest > 0.0, rest, 1.0)
            left = 1.0 - float((rest * kept**2).sum()) / variance
            check("total index", total, left, 1e-6)
    return tally


def moments(rng: random.Random, count: int) -> Tally:
    """Compare mean values of Chebyshev polynomials of the values with Gauss rules.

    The polynomials belong to a function near the model. The difference between both
    enters with its two parts, the largest one and the one in the mean square.

    References:
        [EQ-TEN-ENC-007].

    """
    tally = Tally()
    for case in range(count):
        try:
            # An accurate train, so that the steps of the recurrence are what is seen.
            tree, laws, found = _response(rng, 1e-13, 1e-10)
            with use_backend("numpy"):
                law = found.model.value_moments(
                    found._moments,
                    rng.randint(1, 9),
                    tolerance=10.0 ** rng.uniform(-8.0, -2.0),
                    scatter=rng.choice((0.0, 0.0, 10.0 ** rng.uniform(-10.0, -2.0))),
                    max_rank=rng.choice((2, 5, 64)),
                )
        except REFUSALS:
            tally.outcomes["refused"] += 1
            continue
        tally.outcomes["laws"] += 1
        f, w, _ = _table(tree, laws, found.model.box)
        angle = np.arccos(np.clip((f - law.centre) / law.radius, -1.0, 1.0))
        away = (law.distance + law.scatter) / law.radius
        for k, value in enumerate(law.means):
            # The derivative of T_k is k^2 at most.
            slack = k * k * away + 1e-12 * (1 + k * k)
            gap = abs(float((w * np.cos(k * angle)).sum()) - value.midpoint) - slack
            tally.compare(max(gap, 0.0), value.radius, f"T_{k} of case {case}")
    return tally


# -- random systems -----------------------------------------------------------


def _system(rng: random.Random) -> ParametricSystem:
    """Return a random system that is positive definite in the whole box."""
    n, d = rng.randint(1, 5), rng.randint(1, 3)

    def normal(rows: int, columns: int) -> Any:
        """Return a random matrix."""
        return np.array(
            [[rng.gauss(0.0, 1.0) for _ in range(columns)] for _ in range(rows)]
        )

    root = normal(n, n)
    base = root @ root.T / n + 10.0 ** rng.uniform(-2.0, 0.0) * np.eye(n)
    parts, ranges = [base], []
    definite = rng.random() < 0.67
    for _ in range(d):
        if definite:
            # Parts like conductors: no negative eigenvalues, positive parameters.
            v = normal(n, rng.randint(1, 2))
            low = 10.0 ** rng.uniform(-1.0, 0.5)
            ranges.append((low, low * (1.0 + 10.0 ** rng.uniform(-1.0, 1.0))))
            parts.append(v @ v.T)
        else:
            v = normal(n, n)
            v = v + v.T
            room = 0.8 * np.linalg.eigvalsh(base)[0] / d
            size = room / np.abs(np.linalg.eigvalsh(v)).max()
            ranges.append((-size * rng.uniform(0.2, 1.0), size * rng.uniform(0.2, 1.0)))
            parts.append(v)
    unit = 10.0 ** rng.choice((0, 0, -40, 40))
    right = [rng.gauss(0.0, 1.0) for _ in range(n)]
    loads = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(d)]
    return ParametricSystem(
        [(0.5 * unit * (m + m.T)).tolist() for m in parts],
        right,
        ranges,
        loads if rng.random() < 0.4 else (),
    )


def systems(rng: random.Random, count: int) -> Tally:
    """Compare the bounds of systems with parameters with dense solutions.

    References:
        [EQ-TEN-PAR-001], [EQ-TEN-PAR-002], [EQ-TEN-PAR-003].

    """
    tally = Tally()
    for case in range(count):
        try:
            system = _system(rng)
            with _backend(rng):
                found = solve_parametric_system(
                    system,
                    tolerance=10.0 ** rng.uniform(-4.0, -1.0),
                    max_degree=rng.choice((3, 8, 20)),
                    max_rank=rng.choice((None, None, 2)),
                )
                weights = [rng.gauss(0.0, 1.0) for _ in system.right]
                quantity = found.quantity(weights)
        except REFUSALS:
            tally.outcomes["refused"] += 1
            continue
        tally.outcomes["converged" if found.converged else "limited"] += 1
        d = len(system.ranges)
        nodes, single = np.polynomial.legendre.leggauss(26 if d < 3 else 16)
        middle = np.array(system.at([0.5 * (a + b) for a, b in system.ranges])[0])
        square = spread = mean = 0.0
        for index in itertools.product(range(len(nodes)), repeat=d):
            p = [
                0.5 * (a + b) + 0.5 * (b - a) * nodes[k]
                for k, (a, b) in zip(index, system.ranges, strict=True)
            ]
            w = math.prod(0.5 * single[k] for k in index)
            matrix, load = (np.array(v) for v in system.at(p))
            x = np.linalg.solve(matrix, load)
            gap, output = x - np.array(found(p)), float(np.dot(weights, x))
            square += w * float(gap @ middle @ gap)
            spread += w * (output - quantity(p)) ** 2
            mean += w * output
        where = f"case {case}"
        tally.compare(math.sqrt(square), found.error, f"solution of {where}")
        tally.compare(math.sqrt(spread), quantity.error, f"quantity of {where}")
        room = quantity.mean_error + 1e-13 * abs(mean)
        tally.compare(abs(mean - quantity.mean), room, f"mean of {where}")
        for corner in itertools.product((0, 1), repeat=d):
            p = [side[k] for side, k in zip(system.ranges, corner, strict=True)]
            pencil = np.linalg.solve(middle, np.array(system.at(p)[0]))
            least = float(np.linalg.eigvals(pencil).real.min())
            over = max(found.lowest / least - 1.0, 0.0)
            tally.compare(over, 1e-9, f"lowest eigenvalue of {where}")
    return tally


PARTS: dict[str, tuple[Callable[[random.Random, int], Tally], int]] = {
    "expressions": (expressions, 1_000),
    "statistics": (statistics, 200),
    "moments": (moments, 200),
    "systems": (systems, 100),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the wanted parts; return 1 if any bound was broken.

    References:
        [EQ-TEN-ENC-001]. No equation is evaluated.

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
            f"{name}: {tally.checks} comparisons, {len(tally.violations)} violations, "
            f"largest share of a bound {max(tally.shares, default=0.0):.2f} "
            f"({outcomes})",
            flush=True,
        )
        for text in tally.violations[:SHOWN]:
            print("  " + text)
        failed = failed or bool(tally.violations)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
