"""Lie algebras, series of brackets, maps of groups, means and Fourier series.

References:
    [EQ-LIE-ALG-001], [EQ-LIE-BCH-001], [EQ-LIE-BCH-002], [EQ-LIE-HARM-001],
    [EQ-LIE-HARM-002].

"""

from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction
from typing import Any

import numpy as np
import scipy.linalg

from tests.test_lie_algebras import LOW_DIMENSIONS, NAMED, random_basis
from tests.test_lie_groups import GROUPS as TESTED
from tests.test_lie_groups import random_vector
from tools.groups_campaign._tally import Tally
from uncertis.numerics.lie import (
    SO2,
    SO3,
    CutLocusError,
    GroupElement,
    RotationFunction,
    baker_campbell_hausdorff,
    bracket_bound,
    classify,
    intrinsic_mean,
    logarithm_of_product,
    named_algebra,
)

Array = Any
BITS = 260


def algebras(rng: random.Random, count: int) -> Tally:
    """Compare parts of algebras with tables, and in ``count`` random bases each.

    References:
        [EQ-LIE-ALG-001].

    """
    tally = Tally()
    chosen = {}
    for name, (algebra, wanted) in LOW_DIMENSIONS.items():
        series = algebra.derived_series()
        found = (
            len(series[1]) if len(series) > 1 else algebra.dimension,
            len(algebra.center()),
            len(algebra.nilradical()),
            algebra.index(),
        )
        tally.expect(found == wanted, f"algebra {name}")
        chosen[name] = algebra
    for name, dimension, kind, radical, nilradical, signature in NAMED:
        algebra = named_algebra(name)
        found = classify(algebra)
        same = (
            found.dimension,
            found.type,
            found.radical,
            found.nilradical,
            found.signature,
        )
        wanted = (dimension, kind, radical, nilradical, signature)
        tally.expect(same == wanted, f"algebra {name}: {same}")
        if dimension <= 6:
            chosen[name] = algebra
    tally.outcomes["algebras in tables"] = len(LOW_DIMENSIONS) + len(NAMED)
    tally.outcomes["algebras in other bases"] = len(chosen)
    for name, algebra in chosen.items():
        wanted = classify(algebra)
        lengths = [len(v) for v in algebra.derived_series()]
        for _ in range(count):
            other = random_basis(algebra, rng)
            tally.expect(
                classify(other) == wanted
                and [len(v) for v in other.derived_series()] == lengths,
                f"algebra {name} in another basis",
            )
    return tally


def _strict(rng: random.Random, n: int) -> list[list[Fraction]]:
    """Return a triangular matrix without a diagonal, with small numbers.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    return [
        [Fraction(rng.randint(-3, 3) if j > i else 0) for j in range(n)]
        for i in range(n)
    ]


def _exact(a: Array, b: Array) -> Array:
    """Return the product of two triangular matrices of fractions.

    References:
        [EQ-LIE-BCH-001].

    """
    n = len(a)
    return [
        [
            sum((a[i][k] * b[k][j] for k in range(i, j + 1)), Fraction(0))
            for j in range(n)
        ]
        for i in range(n)
    ]


def series(rng: random.Random, count: int) -> Tally:
    """Compare the series of brackets with exact logarithms and with SciPy.

    For triangular matrices with eleven rows all products of eleven factors vanish, so
    the series up to the degree ten is the logarithm itself.

    References:
        [EQ-LIE-BCH-001], [EQ-LIE-BCH-002].

    """
    tally = Tally()
    n = 11
    whole = baker_campbell_hausdorff(10)

    def flat(m: Array) -> list[Fraction]:
        """Return the entries of a matrix.

        References:
            [EQ-LIE-BCH-001].

        """
        return [v for row in m for v in row]

    def bracket(x: Array, y: Array) -> tuple[Fraction, ...]:
        """Return the commutator of two matrices, given by their entries.

        References:
            [EQ-LIE-BCH-001].

        """
        a = [x[n * i : n * i + n] for i in range(n)]
        b = [y[n * i : n * i + n] for i in range(n)]
        pairs = zip(flat(_exact(a, b)), flat(_exact(b, a)), strict=True)
        return tuple(p - q for p, q in pairs)

    unit = [[Fraction(i == j) for j in range(n)] for i in range(n)]
    for trial in range(3):
        x, y = _strict(rng, n), _strict(rng, n)
        factors = []
        for m in (x, y):
            total, term = unit, unit
            for k in range(1, n):
                term = [[v / k for v in row] for row in _exact(term, m)]
                total = [
                    [p + q for p, q in zip(r, s, strict=True)]
                    for r, s in zip(total, term, strict=True)
                ]
            factors.append(total)
        rest = _exact(*factors)
        rest = [[v - (i == j) for j, v in enumerate(row)] for i, row in enumerate(rest)]
        logarithm, power = [[Fraction(0)] * n for _ in range(n)], unit
        for k in range(1, n):
            power = _exact(power, rest)
            logarithm = [
                [
                    p + Fraction((-1) ** (k + 1), k) * q
                    for p, q in zip(r, s, strict=True)
                ]
                for r, s in zip(logarithm, power, strict=True)
            ]
        found = whole.evaluate({"X": flat(x), "Y": flat(y)}, bracket)
        tally.expect(list(found) == flat(logarithm), f"series {trial} is not exact")
    names = ("so(3)", "sl(2)", "se(3)", "so(3,1)", "heis(2)", "sl(3)", "su(2)")
    for trial in range(count):
        name = rng.choice(names)
        algebra = named_algebra(name)
        size = rng.uniform(0.02, 1.0) / bracket_bound(algebra)
        vectors = []
        for _ in range(2):
            w = [rng.gauss(0.0, 1.0) for _ in range(algebra.dimension)]
            vectors.append([size * v / math.hypot(*w) for v in w])
        basis = np.array(
            [[[float(v) for v in row] for row in m] for m in algebra.matrices or ()]
        )
        a, b = (np.tensordot(np.array(v), basis, 1) for v in vectors)
        exact = scipy.linalg.logm(scipy.linalg.expm(a) @ scipy.linalg.expm(b)).real
        columns = basis.reshape(len(basis), -1).T
        exact = np.linalg.lstsq(columns, exact.reshape(-1), rcond=None)[0]
        found = logarithm_of_product(*vectors, algebra, order=rng.randint(1, 8))
        error = float(np.linalg.norm(np.array(found.value) - exact))
        tally.expect(
            error <= found.remainder + 1e-13,
            f"series {trial} {name}: {error:.1e} > {found.remainder:.1e}",
        )
        if error > 1e-12:
            tally.note("bound of the rest / rest", found.remainder / error)
    return tally


def _fixed(matrix: Any) -> Array:
    """Return a matrix of integers, in units of ``2^-BITS``.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    rows = [[int(Fraction(v) * 2**BITS) for v in row] for row in matrix]
    return np.array(rows, dtype=object)


def _sums(matrix: Any) -> tuple[Array, Array]:
    """Return ``exp(M)`` and ``sum_n M^n/(n + 1)!`` with 260 binary digits.

    References:
        [EQ-LIE-BCH-001].

    """
    n = len(matrix)
    big = np.zeros((2 * n, 2 * n), dtype=object)
    big[:n, :n] = _fixed(matrix)
    unit = np.array([[int(i == j) << BITS for j in range(2 * n)] for i in range(2 * n)])
    big[:n, n:] = unit[:n, :n]
    size = max(sum(abs(v) for v in row) for row in big) >> BITS
    halvings = int(size).bit_length() + 6
    scaled = big >> halvings
    total = term = unit
    for k in range(1, 40):
        term = (term.dot(scaled) >> BITS) // k
        total = total + term
    for _ in range(halvings):
        total = total.dot(total) >> BITS
    return total[:n, :n], total[:n, n:]


def _miss(found: Any, exact: Array) -> float:
    """Return the largest error relative to the largest entry.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    gap = np.abs(_fixed(found) - exact).max()
    return float(Fraction(int(gap), int(np.abs(exact).max())))


def maps(rng: random.Random, count: int) -> Tally:
    """Compare all maps of the groups with sums in integers.

    References:
        [EQ-LIE-GROUP-001].

    """
    tally = Tally()
    for group in TESTED[:5]:
        for trial in range(count):
            v = random_vector(group, rng)
            where = f"{group.name} {trial} {v}"
            element = group.exp(v)
            whole, _ = _sums(group.hat(v))
            adjoint, left = _sums(group.small_adjoint(v))
            _, right = _sums([[-x for x in row] for row in group.small_adjoint(v)])
            errors = {
                "exponential": _miss(element.matrix(), whole),
                "adjoint": _miss(element.adjoint(), adjoint),
                "left Jacobian": _miss(group.left_jacobian(v), left),
                "right Jacobian": _miss(group.right_jacobian(v), right),
                "logarithm": max(
                    abs(a - b) for a, b in zip(element.log(), v, strict=True)
                )
                / max(map(abs, v)),
            }
            for name, error in errors.items():
                tally.expect(error <= 1e-14, f"{where} {name} {error:.1e}")
                tally.note(name, error)
    for trial in range(count):
        axis = [rng.gauss(0.0, 1.0) for _ in range(3)]
        half = SO3.exp([math.pi * x / math.hypot(*axis) for x in axis])
        try:
            half.log()
        except CutLocusError:
            tally.expect(True, "")
        else:
            tally.expect(False, f"half turn {trial} has one logarithm")
        a = SO3.random(rng.getrandbits(32))
        b = GroupElement(SO3, tuple(-x for x in a.data))
        tally.expect(a.log() == b.log(), f"signs {trial}")
    return tally


def means(rng: random.Random, count: int) -> Tally:
    """Look for better means from 20 other starts, and for wrong claims.

    References:
        [EQ-LIE-MEAN-001].

    """
    tally = Tally()

    def total(m: GroupElement, data: Any) -> float:
        """Return the sum of the squared angles.

        References:
            [EQ-LIE-MEAN-001].

        """
        return math.fsum(SO3.angle(m, x) ** 2 for x in data)

    for trial in range(count):
        size = rng.choice((0.2, 0.5, 0.9, 1.4))
        center = SO3.random(rng.getrandbits(32))
        data = [
            center.plus([rng.gauss(0.0, size) for _ in range(3)])
            for _ in range(rng.randint(3, 10))
        ]
        found = intrinsic_mean(data, search=trial % 5 == 0, max_cells=3000)
        tally.outcomes[f"unique: {found.unique}"] += 1
        if not found.unique:
            continue
        best = total(found.element, data)
        for _ in range(20):
            try:
                other = intrinsic_mean(data, start=SO3.random(rng.getrandbits(32)))
            except CutLocusError:
                tally.outcomes["start opposite to an element"] += 1
                continue
            value = total(other.element, data)
            tally.expect(value >= best * (1.0 - 1e-10), f"mean {trial} is not the best")
            same = SO3.angle(other.element, found.element) < 1e-6
            tally.outcomes["same mean" if same else "worse local mean"] += 1
    for trial in range(count // 2):
        left, right = (SO3.random(rng.getrandbits(32)) for _ in range(2))
        kind = trial % 3
        if kind == 0:
            data = [
                left @ SO3.element(q) @ right
                for q in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
            ]
        elif kind == 1:
            data = [left, left @ SO3.exp((math.pi, 0.0, 0.0))]
        else:
            steps, shift = rng.randint(2, 7), rng.uniform(0.0, 6.0)
            data = [SO2.exp((shift + 2.0 * math.pi * k / steps,)) for k in range(steps)]
        start = (
            None if kind == 2 else left.plus([rng.gauss(0.0, 0.3) for _ in range(3)])
        )
        try:
            answer = intrinsic_mean(data, start=start, search=kind == 0).unique
        except CutLocusError:
            answer = None
        tally.expect(answer is not True, f"symmetric set {trial} called unique")
    return tally


def _powers(rng: random.Random, degree: int) -> Any:
    """Return a random function of a rotation, a sum of powers of matrix entries.

    References:
        [EQ-LIE-HARM-001].

    """
    parts = []
    for _ in range(3):
        a, b = ([rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(2))
        a, b = ([v / math.hypot(*w) for v in w] for w in (a, b))
        parts.append((rng.uniform(-1.0, 1.0), a, b, rng.randint(0, degree)))
    parts.append((1.0, *parts[0][1:3], degree))

    def function(g: GroupElement) -> float:
        """Return the value for a rotation.

        References:
            [EQ-LIE-HARM-001].

        """
        value = 0.0
        for weight, a, b, power in parts:
            turned = g.act(b)
            cosine = math.fsum(p * q for p, q in zip(a, turned, strict=True))
            value += weight * (0.5 + 0.5 * cosine) ** power
        return value

    return function


def harmonic(rng: random.Random, count: int) -> Tally:
    """Compare series on rotations with the functions, and products with sums.

    References:
        [EQ-LIE-HARM-001], [EQ-LIE-HARM-002].

    """
    tally = Tally()
    for trial in range(count):
        degree = (4, 8, 16, 32)[trial % 4]
        function = _powers(rng, degree)
        found = RotationFunction.from_function(function, degree)
        for _ in range(10):
            g = SO3.random(rng.getrandbits(32))
            error = abs(found.at(g) - function(g))
            tally.expect(error <= 1e-11, f"series {trial} {degree}: {error:.1e}")
            tally.note(f"error of the series of degree {degree}", max(error, 1e-18))
    degree = 5
    nodes, weights = np.polynomial.legendre.leggauss(degree + 1)
    circle = [math.pi * k / (degree + 1) for k in range(2 * degree + 2)]
    for trial in range(max(count // 4, 1)):
        f, h = _powers(rng, degree), _powers(rng, degree)
        both = RotationFunction.from_function(f, degree).convolve(
            RotationFunction.from_function(h, degree)
        )
        targets = [SO3.random(rng.getrandbits(32)) for _ in range(3)]
        sums = [0.0] * len(targets)
        # The density of ``g h`` at ``x`` is the mean of ``f(g) h(g^-1 x)``.
        for a, c in itertools.product(circle, repeat=2):
            for node, weight in zip(nodes, weights, strict=True):
                g = SO3.exp((0.0, 0.0, a)) @ SO3.exp((0.0, math.acos(node), 0.0))
                g = g @ SO3.exp((0.0, 0.0, c))
                share = 0.5 * weight / len(circle) ** 2 * f(g)
                for k, x in enumerate(targets):
                    sums[k] += share * h(g.inverse() @ x)
        for k, x in enumerate(targets):
            error = abs(both.at(x) - sums[k])
            tally.expect(error <= 1e-10, f"product {trial}: {error:.1e}")
            tally.note("error of a product", max(error, 1e-18))
    return tally
