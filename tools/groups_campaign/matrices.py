"""Functions, exponentials and pseudospectra of matrices that need not be normal.

References:
    [EQ-SPEC-FUN-001], [EQ-SPEC-FUN-004], [EQ-SPEC-ACT-001], [EQ-SPEC-PSEUDO-002],
    [EQ-SPEC-PSEUDO-004].

"""

from __future__ import annotations

import math
import random
from typing import Any

import mpmath
import numpy as np
import scipy.linalg
import scipy.optimize

from tools.groups_campaign._tally import Tally
from uncertis.numerics import admath
from uncertis.numerics.spectral import (
    distance_to_instability,
    exponential_action,
    h_infinity_norm,
    matrix_function,
    matrix_logarithm,
    matrix_power,
    matrix_square_root,
    power_growth,
    pseudospectral_abscissa,
    transient_growth,
)

Array = Any

# Name, function for this library, function for the reference, kind: 0 for functions
# without a branch cut, 1 for the general method, 2 for a method of its own.
FUNCTIONS: tuple[tuple[str, Any, Any, int], ...] = (
    ("exp", admath.exp, mpmath.exp, 0),
    ("cos", admath.cos, mpmath.cos, 0),
    ("sin", admath.sin, mpmath.sin, 0),
    ("resolvent", lambda x: 1 / (x - 7), lambda x: 1 / (x - 7), 0),
    ("log", admath.log, mpmath.log, 1),
    ("sqrt", admath.sqrt, mpmath.sqrt, 1),
    ("logarithm", matrix_logarithm, mpmath.log, 2),
    ("square root", matrix_square_root, mpmath.sqrt, 2),
    ("power", lambda a: matrix_power(a, 0.3), lambda x: x ** mpmath.mpf(0.3), 2),
)
KINDS = ("random", "symmetric", "normal", "not normal", "defective", "nearly defective")


def _matrix(kind: str, n: int, draw: Any) -> Array:
    """Return a random matrix of a kind.

    References:
        [EQ-SPEC-FUN-001].

    """
    g = draw.normal(size=(n, n))
    if kind == "random":
        return g
    if kind == "symmetric":
        return 0.5 * (g + g.T)
    if kind == "normal":
        q, _ = np.linalg.qr(g + 1j * draw.normal(size=(n, n)))
        values = draw.normal(size=n) + 1j * draw.normal(size=n)
        return (q * values) @ q.conj().T
    q, _ = np.linalg.qr(g)
    if kind == "not normal":
        t = np.triu(3.0 * draw.normal(size=(n, n)), 1) + np.diag(draw.normal(size=n))
    else:
        t = np.triu(draw.normal(size=(n, n)), 1)
        values = draw.choice([-1.0, 0.5, 1.0], n)
        if kind == "nearly defective":
            values = values + 10.0 ** draw.uniform(-12, -1, n) * draw.normal(size=n)
        t += np.diag(values)
    return q @ t @ q.T


def _reference(function: Any, a: Array, rng: random.Random) -> tuple[Any, float, float]:
    """Return a function of a matrix, its relative condition and its size.

    A change of the size ``1e-35`` makes all eigenvalues different, and 70 digits are
    enough for the eigenvectors that follow.

    References:
        [EQ-SPEC-FUN-004].

    """
    n = len(a)
    size = float(np.abs(a).max()) or 1.0
    b = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            shift = mpmath.mpf(10) ** -35 * size * mpmath.mpf(rng.random())
            b[i, j] = mpmath.mpmathify(complex(a[i, j])) + shift
    e, v = mpmath.eig(b)
    w = v**-1
    f = [function(x) for x in e]
    whole = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            whole[i, j] = mpmath.fsum(v[i, k] * f[k] * w[k, j] for k in range(n))
    quotients = [
        [
            (f[i] - f[j]) / (e[i] - e[j]) if i != j else mpmath.diff(function, e[i])
            for j in range(n)
        ]
        for i in range(n)
    ]
    kronecker = np.zeros((n * n, n * n), complex)
    for p in range(n):
        for q in range(n):
            inner = [
                [quotients[i][j] * w[i, p] * v[q, j] for j in range(n)]
                for i in range(n)
            ]
            half = [
                [mpmath.fsum(v[i, k] * inner[k][j] for k in range(n)) for j in range(n)]
                for i in range(n)
            ]
            kronecker[:, p * n + q] = [
                complex(mpmath.fsum(row[k] * w[k, j] for k in range(n)))
                for row in half
                for j in range(n)
            ]
    norm = float(mpmath.mnorm(whole, "f"))
    condition = np.linalg.norm(kronecker, 2) * np.linalg.norm(a) / norm
    return whole, float(condition), norm


def functions(rng: random.Random, count: int) -> Tally:
    """Compare functions of matrices with 70 digits, relative to their condition.

    References:
        [EQ-SPEC-FUN-001], [EQ-SPEC-FUN-002], [EQ-SPEC-FUN-003].

    """
    tally = Tally()
    draw = np.random.default_rng(rng.getrandbits(64))
    mpmath.mp.dps = 70
    for trial in range(count):
        kind, n = KINDS[trial % 6], rng.choice((2, 3, 4, 6, 8))
        name, function, reference, way = rng.choice(FUNCTIONS)
        a = _matrix(kind, n, draw)
        if way:
            low = np.linalg.eigvals(a).real.min()
            a = a + (0.3 - low) * np.eye(n)
        rows = a.tolist()
        found = function(rows) if way == 2 else matrix_function(function, rows)
        exact, condition, size = _reference(reference, a, rng)
        error = math.sqrt(
            sum(
                abs(complex(mpmath.mpmathify(found[i][j]) - exact[i, j])) ** 2
                for i in range(n)
                for j in range(n)
            )
        )
        ratio = error / size / (max(condition, 1.0) * n * 2.0**-53)
        tally.expect(ratio <= 50.0, f"{name} of a {kind} matrix, n={n}: {ratio:.0f}")
        tally.note("error / (n condition 2^-53)", ratio)
        tally.outcomes[kind] += 1
    return tally


def actions(rng: random.Random, count: int) -> Tally:
    """Compare ``exp(t A) v`` and its bound with SciPy.

    References:
        [EQ-SPEC-ACT-001].

    """
    tally = Tally()
    draw = np.random.default_rng(rng.getrandbits(64))
    for trial in range(count):
        n = int(draw.integers(2, 60))
        kind = trial % 4
        a = draw.normal(size=(n, n)) / math.sqrt(n)
        if kind == 1:
            a = -a @ a.T * 10.0 ** draw.uniform(0, 2)
        elif kind == 2:
            a = 5.0 * (a - a.T)
        elif kind == 3:
            a = np.triu(3.0 * a) - 2.0 * np.eye(n)
        v, time = draw.normal(size=n), 10.0 ** draw.uniform(-2, 0.5)
        goal = 10.0 ** draw.uniform(-11, -3)
        found = exponential_action(a.tolist(), v.tolist(), time, tolerance=goal)
        exact = scipy.linalg.expm(time * a) @ v
        error = float(np.linalg.norm(np.array(found.value) - exact))
        blur = 1e-13 * float(np.linalg.norm(scipy.linalg.expm(time * a), 2))
        blur *= float(np.linalg.norm(v)) * (1.0 + time * float(np.linalg.norm(a, 2)))
        tally.expect(
            error <= found.bound + blur, f"action {trial}: {error} > {found.bound}"
        )
        if error > 10.0 * blur:
            tally.note("bound of the error / error", found.bound / error)
    ratios = sorted(tally.numbers.get("bound of the error / error", [1.0]))
    middle = ratios[len(ratios) // 2]
    tally.expect(middle <= 100.0, f"the bound is {middle} times the error")
    return tally


def _smallest(z: Array, a: Array) -> Array:
    """Return the smallest singular values of ``z - A`` for many numbers.

    References:
        [EQ-SPEC-PSEUDO-001].

    """
    whole = np.asarray(z)[..., None, None] * np.eye(len(a)) - a
    return np.linalg.svd(whole, compute_uv=False)[..., -1]


def _polished(value: Any, grid: Array, coarse: Array, count: int = 6) -> float:
    """Return the smallest value of a function near the best points of a grid.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    best = float(coarse.min())
    last = len(grid) - 1
    for k in np.argsort(coarse)[:count]:
        ends = grid[max(k - 1, 0)], grid[min(k + 1, last)]
        found = scipy.optimize.minimize_scalar(
            value, bounds=ends, method="bounded", options={"xatol": 1e-13}
        )
        best = min(best, float(found.fun))
    return best


def _abscissa(a: Array, size: float) -> float:
    """Return the largest real part of the pseudospectrum, line by line.

    References:
        [EQ-SPEC-PSEUDO-003].

    """
    values = np.linalg.eigvals(a)
    low = values.real.max()
    high = np.linalg.eigvalsh(0.5 * (a + a.T))[-1] + 1.0001 * size
    points = np.linspace(low, high, 60)

    def left(y: float) -> float:
        """Return the largest real part on a horizontal line, with a minus sign.

        References:
            [EQ-SPEC-PSEUDO-003].

        """
        inside = np.flatnonzero(_smallest(points + 1j * y, a) <= size)
        if not len(inside):
            return 1.0 - low
        k = int(inside[-1])
        if k == len(points) - 1:
            return -float(high)
        return -scipy.optimize.brentq(
            lambda x: float(_smallest(x + 1j * y, a)) - size,
            points[k],
            points[k + 1],
            xtol=1e-14,
        )

    heights = np.linspace(
        values.imag.min() - 3 * size - 0.3, values.imag.max() + 3 * size + 0.3, 241
    )
    # A small set around an eigenvalue can lie between two lines of the grid.
    near = [v.imag + s * size for v in values for s in (-0.5, 0.0, 0.5)]
    grid = np.sort(np.concatenate([heights, near]))
    return -_polished(left, grid, np.array([left(y) for y in grid]))


def growth(rng: random.Random, count: int) -> Tally:
    """Compare lower and upper bounds with dense scans that are polished.

    References:
        [EQ-SPEC-PSEUDO-001], [EQ-SPEC-PSEUDO-002], [EQ-SPEC-PSEUDO-003],
        [EQ-SPEC-PSEUDO-004].

    """
    tally = Tally()
    draw = np.random.default_rng(rng.getrandbits(64))
    for trial in range(count):
        n = int(draw.integers(2, 8))
        if draw.random() < 0.5:
            a = draw.normal(size=(n, n))
            top = np.linalg.eigvals(a).real.max()
            a = a - (top + 10.0 ** draw.uniform(-1.5, 0.0)) * np.eye(n)
        else:
            q, _ = np.linalg.qr(draw.normal(size=(n, n)))
            t = np.triu(draw.normal(size=(n, n)) * 10.0 ** draw.uniform(-0.5, 0.8), 1)
            a = q @ (t - np.diag(10.0 ** draw.uniform(-1.0, 0.5, n))) @ q.T
        name = ("growth", "abscissa", "distance", "gain", "powers")[trial % 5]
        size = float(np.linalg.norm(a, 2))
        line = np.linspace(-size, size, 4001)
        if name == "growth":
            found = transient_growth(a.tolist())
            span = 1.0
            while np.linalg.norm(scipy.linalg.expm(span * a), 2) > 0.5:
                span *= 2.0
            grid = np.linspace(0.0, span, 3001)
            step, power, norms = scipy.linalg.expm(grid[1] * a), np.eye(n), []
            for _ in grid:
                norms.append(-float(np.linalg.norm(power, 2)))
                power = power @ step
            exact = -_polished(
                lambda t, a=a: -float(np.linalg.norm(scipy.linalg.expm(t * a), 2)),
                grid,
                np.array(norms),
            )
        elif name == "abscissa":
            change = 10.0 ** draw.uniform(-4.0, 0.0)
            found = pseudospectral_abscissa(a.tolist(), change)
            exact = _abscissa(a, change)
        elif name == "distance":
            found = distance_to_instability(a.tolist())
            exact = _polished(
                lambda w, a=a: float(_smallest(1j * w, a)),
                line,
                _smallest(1j * line, a),
            )
        elif name == "gain":
            b, c = draw.normal(size=(n, 2)), draw.normal(size=(1, n))
            found = h_infinity_norm(a.tolist(), b.tolist(), c.tolist())

            def gain(w: float, a: Array = a, b: Array = b, c: Array = c) -> float:
                """Return the gain at a frequency with a minus sign.

                References:
                    [EQ-SPEC-PSEUDO-002].

                """
                inner = np.linalg.solve(1j * w * np.eye(len(a)) - a, b)
                return -float(np.linalg.norm(c @ inner, 2))

            wide = 1.2 * line
            exact = -_polished(gain, wide, np.array([gain(w) for w in wide]))
        else:
            a *= draw.uniform(0.3, 0.98) / np.abs(np.linalg.eigvals(a)).max()
            found = power_growth(a.tolist())
            exact, power = 0.0, np.eye(n)
            for _ in range(600):
                exact = max(exact, float(np.linalg.norm(power, 2)))
                power = power @ a
        room = 2e-9 * (abs(exact) + size * (name == "abscissa"))
        tally.expect(
            found.lower <= exact + room and found.upper >= exact - room,
            f"{name} {trial} n={n}: {exact} not in {found.lower}, {found.upper}",
        )
        tally.outcomes[name] += 1
        tally.note(f"width for {name}", (found.upper - found.lower) / abs(exact))
    return tally
