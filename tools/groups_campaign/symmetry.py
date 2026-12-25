"""Conserved quantities, symmetries and exact models of polynomial systems.

References:
    [EQ-SYM-CON-001], [EQ-SYM-FIELD-001], [EQ-SYM-POIS-002], [EQ-SYM-OBS-001],
    [EQ-SYM-OBS-002].

"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import mpmath

from tools.groups_campaign._tally import Tally
from uncertis.dynamics.symmetry import (
    canonical_bracket,
    closed_observables,
    conserved_algebra,
    conserved_quantities,
    polynomial_system,
    symmetries,
)
from uncertis.numerics import admath
from uncertis.numerics.lie import familiar_name

F = Fraction
Rates = Callable[[Sequence[Any], Any], list[Any]]


def _cross(a: Sequence[Any], b: Sequence[Any]) -> list[Any]:
    """Return a vector product.

    References:
        [REF-UNCERTIS-REPORTING]. No numbered equation is evaluated.

    """
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _centers(places: Sequence[Sequence[Any]], masses: Sequence[Any]) -> Rates:
    """Return the motion under the attraction of fixed centers.

    References:
        [REF-MARSDEN-RATIU-1999].

    """

    def rates(state: Sequence[Any], m: Any) -> list[Any]:
        """Return velocities and accelerations.

        References:
            [REF-MARSDEN-RATIU-1999].

        """
        n = len(state) // 2
        pull: list[Any] = [0] * n
        for place, mass in zip(places, masses, strict=True):
            way = [q - c for q, c in zip(state[:n], place, strict=True)]
            r = m.sqrt(sum(w * w for w in way))
            pull = [a - mass * w / r**3 for a, w in zip(pull, way, strict=True)]
        return [*state[n:], *pull]

    return rates


def _top(inertia: Sequence[Any], arm: Sequence[Any]) -> Rates:
    """Return a heavy top: angular velocity and direction of the weight.

    References:
        [REF-MARSDEN-RATIU-1999].

    """

    def rates(state: Sequence[Any], m: Any) -> list[Any]:
        """Return the equations of Euler and Poisson.

        References:
            [REF-MARSDEN-RATIU-1999].

        """
        turn, weight = state[:3], state[3:]
        momentum = [i * w for i, w in zip(inertia, turn, strict=True)]
        torque = [
            a + b
            for a, b in zip(_cross(momentum, turn), _cross(weight, arm), strict=True)
        ]
        return [
            *(t / i for t, i in zip(torque, inertia, strict=True)),
            *_cross(weight, turn),
        ]

    return rates


def _oscillators(frequencies: Sequence[int]) -> Rates:
    """Return oscillators without coupling.

    References:
        [REF-MARSDEN-RATIU-1999].

    """
    n = len(frequencies)
    return lambda s, m: [
        *s[n:],
        *(-w * w * q for w, q in zip(frequencies, s[:n], strict=True)),
    ]


def _plane(e: Fraction) -> Rates:
    """Return a particle in a cubic potential with a parameter.

    References:
        [REF-GUCKENHEIMER-HOLMES-1983].

    """
    return lambda s, m: [
        s[2],
        s[3],
        -s[0] - 2 * s[0] * s[1],
        -s[1] - s[0] ** 2 - e * s[1] ** 2,
    ]


def _lattice(state: Sequence[Any], m: Any) -> list[Any]:
    """Return three particles of the periodic lattice of Toda.

    References:
        [REF-MARSDEN-RATIU-1999].

    """
    a, b = state[:3], state[3:]
    return [a[i] * (b[(i + 1) % 3] - b[i]) for i in range(3)] + [
        2 * (a[i] ** 2 - a[i - 1] ** 2) for i in range(3)
    ]


def _open_lattice(state: Sequence[Any], m: Any) -> list[Any]:
    """Return three particles of the open lattice of Toda.

    References:
        [REF-MARSDEN-RATIU-1999].

    """
    a, b = state[:2], state[2:]
    return [
        a[0] * (b[1] - b[0]),
        a[1] * (b[2] - b[1]),
        2 * a[0] ** 2,
        2 * (a[1] ** 2 - a[0] ** 2),
        -2 * a[1] ** 2,
    ]


def _three_bodies(state: Sequence[Any], m: Any) -> list[Any]:
    """Return the restricted problem of three bodies.

    References:
        [REF-SZEBEHELY-1967].

    """
    x, y, z, u, v, w = state
    mu = F(1, 82) if m is admath else mpmath.mpf(1) / 82
    a = 1 / m.sqrt((x + mu) ** 2 + y * y + z * z) ** 3
    b = 1 / m.sqrt((x - 1 + mu) ** 2 + y * y + z * z) ** 3
    return [
        u,
        v,
        w,
        2 * v + x - (1 - mu) * (x + mu) * a - mu * (x - 1 + mu) * b,
        -2 * u + y - (1 - mu) * y * a - mu * y * b,
        -(1 - mu) * z * a - mu * z * b,
    ]


def _double_pendulum(state: Sequence[Any], m: Any) -> list[Any]:
    """Return two equal rods with their momenta.

    References:
        [REF-MARSDEN-RATIU-1999].

    """
    a, b, p, q = state
    below = 16 - 9 * m.cos(a - b) ** 2
    first = 6 * (2 * p - 3 * m.cos(a - b) * q) / below
    second = 6 * (8 * q - 3 * m.cos(a - b) * p) / below
    pull = first * second * m.sin(a - b)
    return [
        first,
        second,
        -(pull + 3 * m.sin(a)) / 2,
        -(-pull + m.sin(b)) / 2,
    ]


def _vortices(state: Sequence[Any], m: Any) -> list[Any]:
    """Return three point vortices of different strength.

    References:
        [REF-MARSDEN-RATIU-1999].

    """
    x, y, strengths = state[:3], state[3:], (1, 2, -1)
    across: list[Any] = [0] * 3
    along: list[Any] = [0] * 3
    for i, j in itertools.permutations(range(3), 2):
        square = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2
        across[i] = across[i] - strengths[j] * (y[i] - y[j]) / square
        along[i] = along[i] + strengths[j] * (x[i] - x[j]) / square
    return across + along


def _three_waves(state: Sequence[Any], m: Any) -> list[Any]:
    """Return three waves in resonance, real and imaginary parts.

    References:
        [REF-GUCKENHEIMER-HOLMES-1983].

    """
    a, b, c, d, e, f = state
    return [
        d * e - c * f,
        c * e + d * f,
        b * e - a * f,
        a * e + b * f,
        -(a * d + b * c),
        a * c - b * d,
    ]


#: Name, rates, number of states, degree, independent quantities, a start.
SYSTEMS: list[tuple[str, Rates, int, int, int, tuple[float, ...]]] = [
    ("one center, plane", _centers([(0, 0)], [1]), 4, 3, 3, (1, 0.2, 0.1, 0.8)),
    (
        "one center, space",
        _centers([(0, 0, 0)], [1]),
        6,
        3,
        5,
        (1, 0.2, -0.1, 0.1, 0.9, 0.3),
    ),
    (
        "two centers",
        _centers([(-1, 0), (1, 0)], [1, 2]),
        4,
        4,
        2,
        (0.3, 1.1, 0.5, -0.2),
    ),
    (
        "three centers",
        _centers([(-1, 0), (1, 0), (0, 2)], [1, 2, 1]),
        4,
        4,
        1,
        (0.3, 1.1, 0.5, -0.2),
    ),
    ("equal oscillators", _oscillators([1, 1]), 4, 2, 3, (1, 0.2, 0.1, 0.8)),
    ("oscillators 1:2", _oscillators([1, 2]), 4, 3, 3, (1, 0.2, 0.1, 0.8)),
    ("oscillators 1:3", _oscillators([1, 3]), 4, 4, 3, (1, 0.2, 0.1, 0.8)),
    (
        "three oscillators",
        _oscillators([1, 1, 1]),
        6,
        2,
        5,
        (1, 0.2, 0.1, 0.8, 0.3, 0.4),
    ),
    (
        "rigid body",
        lambda s, m: [-s[1] * s[2] / 6, 2 * s[2] * s[0] / 3, -s[0] * s[1] / 2],
        3,
        3,
        2,
        (0.4, 0.5, 0.6),
    ),
    ("heavy top", _top([3, 2, 1], [1, 0, 0]), 6, 4, 3, (0.4, -0.3, 0.8, 0.6, 0, 0.8)),
    (
        "top of Lagrange",
        _top([2, 2, 1], [0, 0, 1]),
        6,
        2,
        4,
        (0.4, -0.3, 0.8, 0.6, 0, 0.8),
    ),
    (
        "top of Kovalevskaya",
        _top([2, 2, 1], [1, 0, 0]),
        6,
        4,
        4,
        (0.4, -0.3, 0.8, 0.6, 0, 0.8),
    ),
    ("periodic lattice", _lattice, 6, 3, 4, (0.3, 0.5, 0.7, 0.1, -0.2, 0.4)),
    ("open lattice", _open_lattice, 5, 3, 3, (0.3, 0.5, 0.1, -0.2, 0.4)),
    ("cubic potential, -1", _plane(F(-1)), 4, 4, 1, (0.1, 0.2, 0.1, -0.1)),
    ("cubic potential, 1", _plane(F(1)), 4, 4, 2, (0.1, 0.2, 0.1, -0.1)),
    ("cubic potential, 6", _plane(F(6)), 4, 4, 2, (0.1, 0.2, 0.1, -0.1)),
    (
        "predators and prey",
        lambda s, m: [s[0] * (2 - 4 * s[1]) / 3, s[1] * (s[0] - 1)],
        2,
        2,
        1,
        (1.5, 0.7),
    ),
    (
        "epidemic",
        lambda s, m: [-3 * s[0] * s[1] / 10, (3 * s[0] - 1) * s[1] / 10, s[1] / 10],
        3,
        2,
        2,
        (0.99, 0.01, 0.0),
    ),
    ("three bodies", _three_bodies, 6, 4, 1, (0.8, 0.1, 0.05, 0, 0.3, 0.1)),
    ("pendulum", lambda s, m: [s[1], -m.sin(s[0])], 2, 3, 1, (0.5, 0.2)),
    ("double pendulum", _double_pendulum, 4, 5, 1, (0.5, -0.3, 0.2, 0.1)),
    ("three vortices", _vortices, 6, 2, 3, (0, 1, 0.3, 0, 0.2, 1.1)),
    ("three waves", _three_waves, 6, 3, 3, (0.3, 0.1, 0.5, 0.2, 0.4, -0.1)),
    (
        "charge in a magnetic field",
        lambda s, m: [s[3], s[4], s[5], s[4], -s[3], 0 * s[5]],
        6,
        2,
        4,
        (0, 0.1, 0.2, 1, 0.5, 0.3),
    ),
]


def _own_value(quantity: Any, system: Any, state: Sequence[Any]) -> Any:
    """Return a conserved quantity in the arithmetic of mpmath.

    References:
        [EQ-SYM-CON-001]. The additional variables are computed from their text.

    """
    values = list(state) + [mpmath.mpf(0)] * (system.dimension - system.states)

    def value(polynomial: Any) -> Any:
        """Return a polynomial at the current values.

        References:
            [EQ-OPT-POLY-001].

        """
        total = mpmath.mpf(0)
        for index, number in polynomial.coefficients.items():
            term = mpmath.mpf(number.numerator) / number.denominator
            for v, k in zip(values, index, strict=True):
                if k:
                    term *= v**k
            total += term
        return total

    for place, item in enumerate(system.definitions, system.states):
        argument = value(item.arguments[0])
        if item.kind == "root":
            values[place] = argument ** (-mpmath.mpf(1) / item.degree)
        else:
            values[place] = getattr(mpmath, item.kind)(argument)
    total = value(quantity.polynomial)
    for weight, argument in quantity.logarithms:
        scale = mpmath.mpf(weight.numerator) / weight.denominator
        total += scale * mpmath.log(abs(value(argument)))
    return total


def conserved(rng: random.Random, count: int) -> Tally:
    """Count quantities of known systems and follow them with thirty digits.

    References:
        [EQ-SYM-CON-001], [EQ-SYM-CON-002], [EQ-SYM-POIS-002].

    """
    tally = Tally()
    for name, rates, size, degree, wanted, start in SYSTEMS[:count]:
        system = polynomial_system(lambda s, r=rates: r(s, admath), size)
        found = conserved_quantities(system, degree)
        tally.expect(found.independent == wanted, f"{name}: {found.independent}")
        with mpmath.workdps(40):
            begin = [mpmath.mpf(str(v)) + rng.random() / 50 for v in start]
            path = mpmath.odefun(lambda t, y, r=rates: r(y, mpmath), 0, begin)
            end = path(0.7)
            for item in found.quantities:
                first = _own_value(item, system, begin)
                change = abs(_own_value(item, system, end) - first)
                tally.expect(change <= 1e-30 * (1 + abs(first)), f"{name}: {item.text}")
                tally.note("change of a quantity", float(change))
    names = {
        2: ("so(3)", "se(2)", "sl(2)"),
        3: ("so(4)", "se(3)", "so(3,1)"),
    }
    for n, wanted_names in names.items():
        bracket = canonical_bracket(
            [f"q{i}" for i in range(n)], [f"p{i}" for i in range(n)]
        )

        def energy(state: Sequence[Any], n: int = n) -> Any:
            """Return the energy of the motion around one center.

            References:
                [EQ-SYM-POIS-002].

            """
            return sum(p * p for p in state[n:]) / 2 - 1 / admath.sqrt(
                sum(q * q for q in state[:n])
            )

        found = conserved_quantities(bracket.system(energy), 3)
        for sign, name in zip((-1, 0, 1), wanted_names, strict=True):
            level = sign * F(rng.randint(1, 9), rng.randint(1, 9))
            algebra = conserved_algebra(bracket, found, {energy: level})
            tally.expect(familiar_name(algebra) == name, f"center {n} {level}")
    for n, name in ((2, "so(3) + R"), (3, "su(3) + R"), (4, "so(6) + R")):
        bracket = canonical_bracket(
            [f"q{i}" for i in range(n)], [f"p{i}" for i in range(n)]
        )
        system = bracket.system(lambda s: sum(v * v for v in s) / 2)
        algebra = conserved_algebra(bracket, conserved_quantities(system, 2))
        tally.expect(familiar_name(algebra) == name, f"{n} oscillators")
    # Matrices that commute with a matrix whose blocks of Jordan are known.
    for trial in range(2 * count):
        blocks = [(rng.randint(-1, 1), rng.randint(1, 2)) for _ in range(3)]
        commuting = sum(
            min(a, b)
            for (u, a), (v, b) in itertools.product(blocks, repeat=2)
            if u == v
        )
        matrix = _hidden_blocks(rng, blocks)
        system = polynomial_system(
            lambda s, m=matrix: [
                sum(a * v for a, v in zip(row, s, strict=True)) for row in m
            ],
            len(matrix),
        )
        found_fields = [
            f
            for f in symmetries(system, time_scaling=False).fields
            if any(p.degree for p in f)
        ]
        tally.expect(
            len(found_fields) == commuting, f"commuting {trial}: {len(found_fields)}"
        )
    return tally


def _hidden_blocks(
    rng: random.Random, blocks: Sequence[tuple[int, int]]
) -> list[list[Fraction]]:
    """Return a matrix with given blocks of Jordan in random coordinates.

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    size = sum(n for _, n in blocks)
    table = [[F(0)] * size for _ in range(size)]
    place = 0
    for value, n in blocks:
        for i in range(n):
            table[place + i][place + i] = F(value)
            if i:
                table[place + i - 1][place + i] = F(1)
        place += n
    # Elementary changes of the basis: add a row and subtract the column.
    for _ in range(3 * size):
        i, j = rng.sample(range(size), 2)
        c = F(rng.randint(-2, 2))
        for k in range(size):
            table[i][k] += c * table[j][k]
        for k in range(size):
            table[k][j] -= c * table[k][i]
    return table


def models(rng: random.Random, count: int) -> Tally:
    """Compare exact models and mean values with references of forty digits.

    References:
        [EQ-SYM-OBS-001], [EQ-SYM-OBS-002].

    """
    tally = Tally()
    with mpmath.workdps(40):
        for trial in range(count):
            _changed_coordinates(rng, trial, tally)
        for trial in range(max(count // 10, 2)):
            _known_processes(rng, trial, tally)
    return tally


def _exact(value: Any) -> Any:
    """Return a fraction in the arithmetic of mpmath.

    References:
        [REF-UNCERTIS-REPORTING]. No numbered equation is evaluated.

    """
    value = F(value)
    return mpmath.mpf(value.numerator) / value.denominator


def _changed_coordinates(rng: random.Random, trial: int, tally: Tally) -> None:
    """Hide a linear system behind a polynomial change of coordinates and find it.

    With ``y1 = x1``, ``y2 = x2 + p(x1)``, ``y3 = x3 + q(x1, x2)`` and ``y' = M y``.

    References:
        [EQ-SYM-OBS-001].

    """
    size = 2 + trial % 2
    matrix = [[F(rng.randint(-4, 4), 4) for _ in range(size)] for _ in range(size)]
    shifts: list[dict[tuple[int, ...], Fraction]] = [{}]
    for k in range(1, size):
        pairs = list(itertools.combinations_with_replacement(range(k), 2))
        shifts.append({pair: F(rng.randint(-3, 3), 2) for pair in pairs})

    def shift(k: int, x: Sequence[Any], number: Callable[[Fraction], Any]) -> Any:
        """Return the polynomial that is added to one coordinate.

        References:
            [EQ-SYM-OBS-001].

        """
        return sum((number(c) * x[i] * x[j] for (i, j), c in shifts[k].items()), 0)

    def rates(x: Sequence[Any]) -> list[Any]:
        """Return the rates of the hidden system.

        References:
            [EQ-SYM-OBS-001]. The chain rule.

        """
        y = [x[k] + shift(k, x, F) for k in range(size)]
        found: list[Any] = []
        for k in range(size):
            rate = sum(a * v for a, v in zip(matrix[k], y, strict=True))
            for (i, j), c in shifts[k].items():
                rate = rate - c * (found[i] * x[j] + x[i] * found[j])
            found.append(rate)
        return found

    system = polynomial_system(rates, size)
    closed = closed_observables(system, 4 if size == 2 else 8)
    tally.expect(closed.linearizes, f"model {trial} not found")
    if not closed.linearizes:
        return
    start = [rng.uniform(-1.0, 1.0) for _ in range(size)]
    time = rng.uniform(0.1, 2.0)
    begin = [mpmath.mpf(v) for v in start]
    image = mpmath.matrix([begin[k] + shift(k, begin, _exact) for k in range(size)])
    grown = mpmath.expm(
        mpmath.matrix([[_exact(a) * mpmath.mpf(time) for a in row] for row in matrix])
    )
    y = grown * image
    end: list[Any] = []
    for k in range(size):
        end.append(y[k] - shift(k, end, _exact))
    states = [lambda s, k=k: s[k] for k in range(size)]
    for value, exact in zip(closed.solution(states, start, time), end, strict=True):
        error = abs(mpmath.mpf(value.value) - exact)
        tally.expect(error <= value.error, f"model {trial}: {error}")
        tally.expect(error <= 1e-10 * (1 + abs(exact)), f"model {trial}: {error}")
        tally.note(
            "error of a state relative to its size", float(error / (1 + abs(exact)))
        )


def _known_processes(rng: random.Random, trial: int, tally: Tally) -> None:
    """Compare means and variances of processes with their closed forms.

    References:
        [EQ-SYM-OBS-002].

    """
    exp, sin, cos = mpmath.exp, mpmath.sin, mpmath.cos
    k, m, s, x0 = (F(rng.randint(1, 20), 10) for _ in range(4))
    w = F(rng.randint(1, 20), 10)
    time = F(rng.randint(1, 30), 10)
    kk, mm, ss, xx, ww, t = (_exact(v) for v in (k, m, s, x0, w, time))
    a, b = exp(-kk * t), exp(-2 * kk * t)
    half = ss * ss / 2
    rate = mpmath.mpc(-half, ww)
    way = (exp(rate * t) - 1) / rate
    cases = [
        # Decay to a mean value with constant noise.
        (lambda q: [k * (m - q[0])], {"noise": lambda q: [[s]]}, [x0], [0], [0],
         mm + (xx - mm) * a, ss**2 * (1 - b) / (2 * kk)),
        # Growth with noise that is proportional to the state.
        (lambda q: [m * q[0]], {"noise": lambda q: [[s * q[0]]]}, [x0], [0], [0],
         xx * exp(mm * t), xx**2 * exp(2 * mm * t) * (exp(ss**2 * t) - 1)),
        # Noise that grows with the root of the state.
        (lambda q: [k * (m - q[0])], {"covariance_rate": lambda q: [[s * s * q[0]]]},
         [x0], [0], [0], mm + (xx - mm) * a,
         xx * ss**2 * (a - b) / kk + mm * ss**2 * (1 - a) ** 2 / (2 * kk)),
        # A share between zero and one.
        (lambda q: [k * (F(1, 2) - q[0])],
         {"covariance_rate": lambda q: [[s * s * q[0] * (1 - q[0])]]},
         [F(1, 2)], [0], [0], mpmath.mpf(1) / 2,
         ss**2 / (4 * (2 * kk + ss**2)) * (1 - exp(-(2 * kk + ss**2) * t))),
        # A vehicle whose heading turns and wanders.
        (lambda q: [admath.cos(q[2]), admath.sin(q[2]), w + 0 * q[0]],
         {"noise": lambda q: [[0], [0], [s]]}, [0, 0, 0], [0], None,
         way.real, None),
        # A square of an oscillator with noise drives a second state.
        (lambda q: [-k * q[0], q[0] ** 2 - q[1]], {"noise": lambda q: [[s], [0]]},
         [x0, 0], [1], None, _driven(kk, ss, xx, t), None),
        # An oscillation with random frequency.
        (lambda q: [-w * q[1] - s * s / 2 * q[0], w * q[0] - s * s / 2 * q[1]],
         {"noise": lambda q: [[-s * q[1]], [s * q[0]]]}, [x0, 0], [0], [0],
         xx * a**0 * exp(-half * t) * cos(ww * t),
         xx**2 * ((1 + exp(-4 * half * t) * cos(2 * ww * t)) / 2
                  - exp(-2 * half * t) * cos(ww * t) ** 2)),
    ]  # fmt: skip
    assert sin is not None
    for number, (drift, options, start, mean, spread, value, variance) in enumerate(
        cases
    ):
        system = polynomial_system(drift, len(start), **options)
        closed = closed_observables(system, 2)
        tally.expect(closed.moments_exist or number == 5, f"moments of {number}")
        chosen = [lambda q, i=i: q[i] for i in mean]
        (found,) = closed.solution(chosen, start, time)
        error = abs(mpmath.mpf(found.value) - value)
        tally.expect(error <= found.error, f"mean {trial} {number}: {error}")
        if spread is not None:
            ((found,),) = closed.covariance(chosen, start, time)
            error = abs(mpmath.mpf(found.value) - variance)
            tally.expect(error <= found.error, f"variance {trial} {number}: {error}")
            tally.note("error of a variance", float(error))


def _driven(k: Any, s: Any, x: Any, t: Any) -> Any:
    """Return the mean of ``y' = x^2 - y`` for a decaying state with noise.

    References:
        [EQ-SYM-OBS-002]. ``E x^2 = x0^2 e^(-2kt) + s^2 (1 - e^(-2kt))/(2k)``.

    """
    level = s * s / (2 * k)
    rest = x * x - level
    if abs(1 - 2 * k) < mpmath.mpf(10) ** -30:
        moving = t * mpmath.exp(-t)
    else:
        moving = (mpmath.exp(-2 * k * t) - mpmath.exp(-t)) / (1 - 2 * k)
    return level * (1 - mpmath.exp(-t)) + rest * moving
