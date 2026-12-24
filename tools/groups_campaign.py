"""Measure the methods for groups and operators against targets fixed in advance.

The targets are in section 4 of ``docs/research/groups-and-operators/README.md``;
they were written before the code. This script draws random problems and compares every
result with a reference that does not use the code under test. A bound that is broken or
a target that is missed is a violation, and the exit status is one::

    PYTHONPATH=src python tools/groups_campaign.py --seed 1
    PYTHONPATH=src python tools/groups_campaign.py --part densities --count 20

Needs ``mpmath``, NumPy and SciPy for the references.

References:
    [EQ-OPER-RES-001], [EQ-OPER-GAP-001], [EQ-OPER-ULAM-003], [EQ-CARL-002].

"""

from __future__ import annotations

import argparse
import cmath
import math
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np
from scipy.integrate import solve_ivp

from uncertis.dynamics.operators import (
    ExpandingMap,
    carleman_system,
    generator_operator,
    invariant_density,
    koopman_operator,
    rate_bounds,
    relaxation_rate,
)
from uncertis.dynamics.stochastic import DiffusionProcess
from uncertis.numerics import admath
from uncertis.numerics.quadrature.gauss import normal_gauss_rule, uniform_gauss_rule

REFUSALS = (ValueError, ArithmeticError)
SHOWN = 8


@dataclass
class Tally:
    """Counts of one part of the campaign.

    Attributes:
        checks: Number of comparisons.
        outcomes: Counts by name.
        numbers: Measured numbers by name, of which the report gives quantiles.
        violations: Descriptions of broken bounds and missed targets.

    References:
        [EQ-OPER-RES-001]. No equation is evaluated.

    """

    checks: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    numbers: dict[str, list[float]] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)

    def expect(self, holds: Any, where: str) -> None:
        """Count a comparison and note a failure.

        References:
            [EQ-OPER-RES-001]. No equation is evaluated.

        """
        self.checks += 1
        if not holds:
            self.violations.append(where)

    def note(self, name: str, value: float) -> None:
        """Store a measured number.

        References:
            [EQ-OPER-RES-001]. No equation is evaluated.

        """
        self.numbers.setdefault(name, []).append(float(value))


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


def koopman(rng: random.Random, count: int) -> Tally:
    """Look for false eigenvalues that pass the residual test.

    Systems with a known discrete spectrum get a random function that does not belong
    to their eigenfunctions. Every eigenvalue of the matrix with a residual below the
    tolerance has to be near one of the system. For a map with no eigenfunctions only
    the constant may pass.

    References:
        [EQ-OPER-RES-001].

    """
    tally, tolerance = Tally(), 1e-6
    for case in range(count):
        kind = case % 4
        if kind == 0:
            # A rational rotation with harmonics and a foreign function.
            q, p, top = rng.randint(3, 11), rng.randint(1, 2), rng.randint(2, 6)
            turn, a, b = math.tau * p / q, rng.uniform(0.3, 2.0), rng.uniform(0.0, 6.0)
            points = [(math.tau * k / 96,) for k in range(96)]

            def functions(
                x: Any, a: float = a, b: float = b, top: int = top
            ) -> list[float]:
                """Return harmonics and one other function."""
                waves = [
                    f(k * x[0]) for k in range(1, top + 1) for f in (math.cos, math.sin)
                ]
                return [1.0, *waves, math.exp(a * math.cos(x[0] - b))]

            found = koopman_operator(functions, points, lambda x, t=turn: (x[0] + t,))
            exact = [cmath.exp(1j * math.tau * k / q) for k in range(q)]
        elif kind == 1:
            # A linear map of the plane with a triangular or a turned matrix.
            r, s, shear = (
                rng.uniform(0.2, 0.95),
                rng.uniform(-0.9, 0.9),
                rng.gauss(0.0, 0.5),
            )
            points = [(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(150)]
            c = rng.uniform(1.0, 3.0)

            def functions(x: Any, c: float = c) -> list[float]:
                """Return monomials of degree two and one other function."""
                u, v = x
                return [1.0, u, v, u * u, u * v, v * v, math.sin(c * u) / (1.0 + v * v)]

            found = koopman_operator(
                functions,
                points,
                lambda x, r=r, s=s, h=shear: (r * x[0] + h * x[1], s * x[1]),
            )
            exact = [complex(r**i * s**j) for i in range(3) for j in range(3 - i)]
        elif kind == 2:
            # Two oscillators whose frequencies have the ratio of two small numbers.
            m, n = rng.choice(((1, 2), (2, 3), (1, 3)))
            step = rng.uniform(0.2, 0.6)
            size = 24
            points = [
                (math.tau * i / size, math.tau * j / size)
                for i in range(size)
                for j in range(size)
            ]
            c = rng.uniform(0.5, 1.5)

            def functions(x: Any, c: float = c) -> list[float]:
                """Return harmonics of both angles and one other function."""
                waves = [
                    f(k * v) for v in x for k in (1, 2) for f in (math.cos, math.sin)
                ]
                return [1.0, *waves, math.exp(c * math.cos(x[0] + x[1]))]

            found = koopman_operator(
                functions,
                points,
                lambda x, m=m, n=n, h=step: (x[0] + m * h, x[1] + n * h),
            )
            exact = [cmath.exp(1j * step * k) for k in range(-40, 41)]
        else:
            # Maps without eigenfunctions besides the constant.
            which = rng.randint(0, 2)
            top = rng.randint(2, 4)
            if which == 0:
                points = [(math.tau * k / 256,) for k in range(256)]
                factor = rng.choice((2, 3))

                def functions(x: Any, top: int = 4 * top) -> list[float]:
                    """Return harmonics."""
                    return [1.0] + [
                        f(k * x[0]) for k in range(1, top) for f in (math.cos, math.sin)
                    ]

                def image(x: Any, factor: int = factor) -> tuple[float, ...]:
                    """Return the image under a multiple of the angle."""
                    return (factor * x[0],)
            else:
                size = 29
                points = [
                    (i / size, j / size) for i in range(size) for j in range(size)
                ]
                pairs = [
                    (i, j)
                    for i in range(-2, 3)
                    for j in range(-2, 3)
                    if (i, j) > (0, 0)
                ]
                matrix = rng.choice(((2, 1, 1, 1), (3, 1, 2, 1), (3, 2, 1, 1)))

                def functions(x: Any, pairs: Any = pairs) -> list[float]:
                    """Return harmonics of the torus."""
                    angles = [math.tau * (i * x[0] + j * x[1]) for i, j in pairs]
                    return [1.0] + [f(v) for v in angles for f in (math.cos, math.sin)]

                def image(x: Any, m: Any = matrix) -> tuple[float, ...]:
                    """Return the image under an automorphism of the torus."""
                    return (m[0] * x[0] + m[1] * x[1], m[2] * x[0] + m[3] * x[1])

            found = koopman_operator(functions, points, image)
            passed = [v for v in found.modes() if v.residual < 0.1]
            tally.expect(
                len(passed) == 1 and abs(passed[0].value - 1.0) < 1e-9,
                f"case {case}: {len(passed)} functions pass for a mixing map",
            )
            lower, upper = found.without_constants().least_residual(tolerance=0.05)
            tally.note("least residual of a mixing map", lower)
            tally.expect(0.1 < lower <= upper, f"case {case}: least residual {lower}")
            continue
        for mode in found.modes():
            gap = min(abs(mode.value - v) for v in exact)
            if mode.residual <= tolerance:
                tally.outcomes["passed"] += 1
                tally.expect(
                    gap <= 1e-4, f"case {case}: {mode.value} passed, gap {gap:.1e}"
                )
            else:
                tally.outcomes["held back"] += 1
                tally.outcomes["held back and false"] += gap > 1e-3
    return tally


def rates(rng: random.Random, count: int) -> Tally:
    """Compare the bounds of rates with closed forms.

    References:
        [EQ-OPER-RATE-001], [EQ-OPER-GAP-001], [EQ-OPER-GAP-002].

    """
    tally = Tally()

    def proved(name: str, exact: float, *arguments: Any, **options: Any) -> None:
        """Compare proved bounds with an exact rate."""
        found = relaxation_rate(*arguments, **options)
        tally.expect(
            found.lower <= exact <= found.upper,
            f"{name}: {exact} not in [{found.lower}, {found.upper}]",
        )
        tally.note(
            "relative width of proved bounds", (found.upper - found.lower) / exact
        )

    for case in range(count):
        kind = case % 7
        k, d = math.exp(rng.uniform(-2.0, 2.0)), math.exp(rng.uniform(-2.0, 2.0))
        spread = math.sqrt(d / k)
        shift = rng.uniform(-2.0, 2.0)
        if kind == 0:
            ends = (shift - 7.0 * spread, shift + 7.5 * spread)
            proved("normal law", k, lambda x, k=k, m=shift: k * (m - x), d, ends)
        elif kind == 1:
            length = math.exp(rng.uniform(-1.0, 2.0))
            proved(
                "box",
                d * (math.pi / length) ** 2,
                lambda x: 0.0 * x,
                d,
                (shift, shift + length),
                ends=("reflecting", "reflecting"),
            )
        elif kind == 2:
            proved(
                "half of a normal law",
                2.0 * k,
                lambda x, k=k: -k * x,
                d,
                (0.0, 8.0 * spread),
                ends=("reflecting", "open"),
            )
        elif kind == 3:
            # Jacobi polynomials: b = beta - alpha - (alpha + beta + 2) x, D = 1 - x^2.
            alpha, beta = rng.uniform(0.0, 3.0), rng.uniform(0.0, 3.0)
            proved(
                "Jacobi",
                alpha + beta + 2.0,
                lambda x, a=alpha, b=beta: b - a - (a + b + 2.0) * x,
                lambda x: 1.0 - x * x,
                (-0.999, 0.999),
                support=(-1.0, 1.0),
            )
        elif kind == 4:
            # Laguerre polynomials: b = k (a - x), D = c x with a/c k above one.
            shape = rng.uniform(1.5, 6.0)
            mean = shape * d / k
            proved(
                "Laguerre",
                k,
                lambda x, k=k, m=mean: k * (m - x),
                lambda x, d=d: d * x,
                (1e-3 * mean, mean * (1.0 + 40.0 / shape)),
                support=(0.0, math.inf),
            )
        elif kind == 5:
            a = rng.uniform(1.3, 4.0)
            proved(
                "sech",
                2.0 * a - 1.0,
                lambda x, a=a: -2.0 * a * admath.tanh(x),
                1.0,
                (-14.0, 14.0),
            )
        else:
            # Ritz values and lower bounds with a known later rate.
            nodes, weights = normal_gauss_rule(60)
            process = DiffusionProcess(
                lambda t, x, k=k: [-k * x[0]],
                lambda t, x, d=d: [[math.sqrt(2.0 * d)]],
                1,
            )
            waves = [rng.uniform(0.3, 1.5) / spread for _ in range(5)]

            def functions(x: Any, waves: Any = waves) -> list[Any]:
                """Return the constant and waves."""
                return [
                    1.0,
                    *(admath.sin(w * x[0]) for w in waves),
                    *(admath.cos(w * x[0]) for w in waves[:3]),
                ]

            points = [(spread * x,) for x in nodes]
            found = generator_operator(functions, process, points, weights=weights)
            for position, bound in enumerate(
                rate_bounds(found, beyond=(3, 3.0 * k))[:3]
            ):
                exact, slack = position * k, 1e-8 * k
                tally.expect(
                    bound.lower is not None
                    and bound.lower <= exact + slack
                    and exact <= bound.upper + slack,
                    f"case {case}: rate {position}",
                )
    nodes, weights = uniform_gauss_rule(24)
    process = DiffusionProcess(
        lambda t, x: [-2.0 * x[0]],
        lambda t, x: [[admath.sqrt(2.0 * (1.0 - x[0] ** 2))]],
        1,
    )
    found = generator_operator(
        lambda x: [1.0, admath.sin(x[0]), admath.exp(x[0]), x[0] ** 3],
        process,
        [(x,) for x in nodes],
        weights=weights,
    )
    for position, bound in enumerate(rate_bounds(found, beyond=(3, 11.99))[:3]):
        exact = position * (position + 1.0)
        tally.expect(
            bound.lower is not None
            and bound.lower <= exact + 1e-8 <= bound.upper + 2e-8,
            f"Legendre: rate {position}",
        )
    return tally


def _markov_map(
    rng: random.Random,
) -> tuple[ExpandingMap, list[Fraction], list[Fraction]]:
    """Return a piecewise linear map with its exact density.

    The interval is divided at points of a grid; every piece is mapped onto a union of
    neighbouring pieces, so the density is constant on the pieces and solves a linear
    system in fractions.

    References:
        [EQ-OPER-ULAM-004]. The exact equation ``f = L f`` for step functions.

    """
    while True:
        pieces = rng.randint(3, 6)
        cuts = sorted(rng.sample(range(1, 32), pieces - 1))
        edges = [Fraction(0), *(Fraction(c, 32) for c in cuts), Fraction(1)]
        branches, images = [], []
        for left, right in zip(edges, edges[1:], strict=False):
            low = rng.randint(0, pieces - 1)
            high = rng.randint(low + 1, pieces)
            slope = (edges[high] - edges[low]) / (right - left)
            if slope < Fraction(13, 10):
                break
            if rng.random() < 0.5:
                branch = (slope, edges[low] - slope * left)
            else:
                branch = (-slope, edges[high] + slope * left)
            branches.append((left, right, branch))
            images.append((low, high, slope))
        else:
            # f_j = sum of f_i/slope_i over the pieces i that cover j; the sum is one.
            system = [
                [Fraction(int(low <= j < high)) / slope for low, high, slope in images]
                for j in range(pieces)
            ]
            density = _fixed_point(system, edges)
            if density is None or min(density) <= 0:
                continue
            maps = [
                (left, right, lambda x, s=slope, c=shift: s * x + c)
                for left, right, (slope, shift) in branches
            ]
            return ExpandingMap(maps), edges, density


def _fixed_point(
    system: list[list[Fraction]], edges: list[Fraction]
) -> list[Fraction] | None:
    """Solve ``f = P f`` with the integral one in fractions, or return nothing.

    References:
        [EQ-OPER-ULAM-004]. Elimination without rounding.

    """
    n = len(system)
    rows = [
        [system[i][j] - (i == j) for j in range(n)] + [Fraction(0)] for i in range(n)
    ]
    rows.append([b - a for a, b in zip(edges, edges[1:], strict=False)] + [Fraction(1)])
    used = 0
    for k in range(n):
        pivot = next((r for r in range(used, n + 1) if rows[r][k] != 0), None)
        if pivot is None:
            return None
        rows[used], rows[pivot] = rows[pivot], rows[used]
        top = rows[used]
        rows[used] = [v / top[k] for v in top]
        for r in range(n + 1):
            if r != used and rows[r][k] != 0:
                factor = rows[r][k]
                rows[r] = [
                    a - factor * b for a, b in zip(rows[r], rows[used], strict=True)
                ]
        used += 1
    return [rows[k][n] for k in range(n)]


def _exact(value: Fraction) -> Any:
    """Return a fraction with the digits of the reference.

    References:
        [EQ-OPER-ULAM-005]. No equation is evaluated.

    """
    return mpmath.mpf(value.numerator) / value.denominator


def densities(rng: random.Random, count: int) -> Tally:
    """Compare enclosures of densities and exponents with exact ones, for 4,096 cells.

    References:
        [EQ-OPER-ULAM-003], [EQ-OPER-ULAM-004], [EQ-OPER-ULAM-005].

    """
    tally = Tally()
    for case in range(count):
        system, edges, density = _markov_map(rng)
        slopes = [
            abs(Fraction(b.high.midpoint) - Fraction(b.low.midpoint))
            / (Fraction(b.right.midpoint) - Fraction(b.left.midpoint))
            for b in system.branches
        ]
        exponent = mpmath.fsum(
            _exact(f) * _exact(q - p) * mpmath.log(_exact(s))
            for f, p, q, s in zip(density, edges, edges[1:], slopes, strict=False)
        )
        ends = [(p, q) for p, q in zip(edges, edges[1:], strict=False)]
        ends.append(
            tuple(sorted(Fraction(v, 512) for v in rng.sample(range(513), 2)))  # type: ignore[arg-type]
        )
        for name, degree in (("4096 cells", 0), ("pieces", None)):
            try:
                found = invariant_density(system, degree=degree, cells=4096)
            except ArithmeticError:
                # Maps that do not mix, or that forget very slowly.
                tally.outcomes[f"{name}: refused"] += 1
                continue
            tally.outcomes[f"{name}: enclosed"] += 1
            value = found.lyapunov_exponent()
            tally.expect(
                value.lo <= exponent <= value.hi, f"case {case}: {name}, exponent"
            )
            widths = [value.width]
            for low, high in ends:
                exact = sum(
                    f * max(Fraction(0), min(q, high) - max(p, low))
                    for f, p, q in zip(density, edges, edges[1:], strict=False)
                )
                share = found.probability(low, high)
                tally.expect(share.contains(exact), f"case {case}: {name}, probability")
                widths.append(share.width)
            tally.note(f"{name}: largest width", max(widths))
            tally.outcomes[f"{name}: wider than 1e-2"] += max(widths) > 1e-2
    for weight in (0.0, 0.05, 0.1):
        # Conjugates of squaring on the circle: the density of Poisson.
        def lift(x: Any, r: float = weight) -> Any:
            """Return the lift of the map in turns."""
            t = math.tau * x
            u = t + 2 * admath.atan(r * admath.sin(t) / (1 - r * admath.cos(t)))
            v = 2 * u
            y = v - 2 * admath.atan(r * admath.sin(v) / (1 + r * admath.cos(v)))
            return y / math.tau

        for degree in (0, 40):
            found = invariant_density(ExpandingMap.folded(lift), degree=degree)
            value = found.lyapunov_exponent()
            tally.expect(
                value.lo <= mpmath.log(2) <= value.hi, f"circle map {weight}: exponent"
            )
            if degree:
                for _ in range(20):
                    x = rng.random()
                    z = mpmath.expjpi(2 * mpmath.mpf(x)) - weight
                    exact = (1 - mpmath.mpf(weight) ** 2) / abs(z) ** 2
                    inside = found(x)
                    tally.expect(
                        inside.lo <= exact <= inside.hi, f"circle map {weight}: {x}"
                    )
                tally.note("width for smooth maps", value.width)
            else:
                tally.note("4096 cells: largest width", value.width)
    return tally


def carleman(rng: random.Random, count: int) -> Tally:
    """Compare the bound of the linearization with accurate integration.

    References:
        [EQ-CARL-001], [EQ-CARL-002].

    """
    tally = Tally()
    done = 0
    while done < count:
        n, degree = rng.randint(1, 4), rng.randint(2, 4)
        order = rng.randint(2, 6 if n < 3 else 4)
        size = math.exp(rng.uniform(-3.0, 0.0))
        linear = np.array([[rng.gauss(0.0, 0.7) for _ in range(n)] for _ in range(n)])
        linear -= rng.uniform(0.0, 2.0) * np.eye(n)
        terms = []
        for _ in range(rng.randint(1, 5)):
            powers = [0] * n
            for _ in range(rng.randint(2, degree)):
                powers[rng.randrange(n)] += 1
            terms.append((rng.randrange(n), rng.gauss(0.0, 0.5), tuple(powers)))
        push = [rng.gauss(0.0, 0.1) if rng.random() < 0.3 else 0.0 for _ in range(n)]

        def value(
            x: Sequence[Any], a: Any = linear, q: Any = terms, c: Any = push, n: int = n
        ) -> list[Any]:
            """Return the polynomial vector field."""
            found = [
                sum((float(a[i][j]) * x[j] for j in range(n)), c[i] + 0.0 * x[0])
                for i in range(n)
            ]
            for place, factor, powers in q:
                product: Any = factor
                for v, k in zip(x, powers, strict=True):
                    for _ in range(k):
                        product = product * v
                found[place] = found[place] + product
            return found

        system = carleman_system(value, (0.0,) * n, degree=degree, order=order)
        start = [rng.gauss(0.0, size / math.sqrt(n)) for _ in range(n)]
        horizon = math.exp(rng.uniform(-2.0, 1.5))
        try:
            found = system.solution(start, horizon)
        except ValueError:
            tally.outcomes["refused"] += 1
            tally.expect(
                system.horizon(start) <= 1.1 * horizon,
                f"refused before {system.horizon(start)}",
            )
            continue
        done += 1
        exact = solve_ivp(
            lambda _, x, f=value: f(x),
            (0.0, horizon),
            start,
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        ).y[:, -1]
        gap = float(np.linalg.norm(exact - np.array(found.state)))
        slack = 1e-10 * (1.0 + float(np.linalg.norm(exact)))
        tally.expect(
            gap <= found.error + slack, f"system {done}: {gap} above {found.error}"
        )
        if gap > slack:
            tally.note("bound divided by error", found.error / gap)
    return tally


PARTS: dict[str, tuple[Callable[[random.Random, int], Tally], int]] = {
    "koopman": (koopman, 200),
    "rates": (rates, 70),
    "densities": (densities, 40),
    "carleman": (carleman, 300),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the parts and report.

    References:
        [EQ-OPER-RES-001]. No equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=str(__doc__).split("\n", 1)[0])
    parser.add_argument("--part", action="append", choices=sorted(PARTS))
    parser.add_argument("--count", type=int, help="problems per part")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args(argv)
    failed = False
    for name in options.part or PARTS:
        run, count = PARTS[name]
        start = time.perf_counter()
        tally = run(random.Random(f"{name}-{options.seed}"), options.count or count)
        print(
            f"{name}: {tally.checks} checks, {len(tally.violations)} violations, "
            f"{time.perf_counter() - start:.0f} s"
        )
        for key, number in sorted(tally.outcomes.items()):
            print(f"    {key}: {number}")
        for key, values in tally.numbers.items():
            values.sort()
            middle = values[len(values) // 2]
            print(
                f"    {key}: least {values[0]:.2e}, median {middle:.2e}, "
                f"largest {values[-1]:.2e} ({len(values)} numbers)"
            )
        for line in tally.violations[:SHOWN]:
            print(f"    VIOLATION {line}")
        failed = failed or bool(tally.violations)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
