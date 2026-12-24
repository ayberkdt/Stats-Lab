"""Integral equations and the laws that follow from them.

References:
    [EQ-INTEQ-DEG-002], [EQ-INTEQ-VOLT-001], [EQ-MVA-TW-001], [EQ-PROC-ENERGY-002],
    [EQ-PROC-PASSAGE-001].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

import mpmath as mp
import numpy as np
import scipy.linalg

from tools.groups_campaign._tally import REFUSALS, Tally
from uncertis.numerics import admath
from uncertis.numerics.integral_equations import (
    MemoryKernel,
    SampledKernel,
    SmoothKernel,
    solve_volterra,
)
from uncertis.stats.multivariate import TracyWidom
from uncertis.stats.processes import (
    BrownianMotion,
    OrnsteinUhlenbeck,
    SquaredPathLaw,
    first_passage,
)

Array = Any


def _kernel(rng: random.Random) -> tuple[Callable[..., Any], Callable[..., Array]]:
    """Return a random smooth kernel, once for the library and once for NumPy.

    References:
        [EQ-INTEQ-DEG-001].

    """
    p, q, r, w = (rng.uniform(-1.0, 1.0) for _ in range(4))
    d, turn = rng.uniform(0.3, 1.5), rng.uniform(0.5, 4.0)

    def ours(x: Any, t: Any) -> Any:
        """Return the kernel for models with proved errors.

        References:
            [EQ-INTEQ-DEG-001].

        """
        first = p * admath.exp(q * x * t) + r * admath.cos(turn * (x - t))
        return first + w / (d + (x + t) ** 2)

    def theirs(x: Array, t: Array) -> Array:
        """Return the same kernel for arrays.

        References:
            [EQ-INTEQ-DEG-001].

        """
        first = p * np.exp(q * x * t) + r * np.cos(turn * (x - t))
        return first + w / (d + (x + t) ** 2)

    return ours, theirs


def _fredholm(tally: Tally, rng: random.Random, count: int) -> None:
    """Compare solutions and determinants with a Gauss rule of 80 nodes.

    References:
        [EQ-INTEQ-DEG-002], [EQ-INTEQ-DET-001], [EQ-INTEQ-NYS-001].

    """
    y, weights = np.polynomial.legendre.leggauss(80)
    for trial in range(count):
        where = f"fredholm {trial}"
        ours, theirs = _kernel(rng)
        a = rng.uniform(-0.5, 0.5)
        b = a + rng.uniform(0.3, 1.2)
        factor, slope = rng.uniform(-3.0, 3.0), rng.uniform(-2.0, 2.0)
        x, w = a + 0.5 * (b - a) * (y + 1.0), 0.5 * (b - a) * weights
        matrix = np.eye(80) - factor * theirs(x[:, None], x[None, :]) * w
        reference = np.linalg.solve(matrix, np.exp(slope * x))
        kernel = SmoothKernel(ours, (a, b))
        try:
            solution = kernel.solve(lambda x, s=slope: admath.exp(s * x), factor=factor)
            found = kernel.determinant(factor)
        except REFUSALS:
            tally.outcomes["refused"] += 1
            continue
        size = float(np.abs(reference).max())
        errors = []
        for k in range(0, 80, 11):
            value = solution(float(x[k]))
            miss = abs(value.midpoint - reference[k])
            errors.append(miss / size)
            # The reference has rounding errors of its own.
            blur = 1e-13 * size * np.linalg.cond(matrix)
            tally.expect(miss <= 0.5 * value.width + blur, f"{where} solution")
        exact = float(np.linalg.det(matrix))
        tally.expect(
            abs(found.midpoint - exact)
            <= 0.5 * found.width + 1e-12 * (1.0 + abs(exact)),
            f"{where} determinant",
        )
        tally.expect(max(errors) <= 1e-10, f"{where} target 1e-10: {max(errors):.1e}")
        tally.note("Fredholm: relative error", max(errors))
        tally.note("Fredholm: relative bound", solution.error / size)


def _memory(tally: Tally, rng: random.Random, count: int) -> None:
    """Compare equations with a memory with matrix exponentials and series.

    For ``K = sum p_i exp(-q_i (x - t))`` the integrals solve linear differential
    equations.

    References:
        [EQ-INTEQ-VOLT-001], [EQ-INTEQ-VOLT-002].

    """
    for trial in range(count):
        p = [rng.uniform(-2.0, 2.0) for _ in range(2)]
        q = [rng.uniform(0.0, 5.0) for _ in range(2)]
        slope, end = rng.uniform(-1.0, 1.0), rng.uniform(0.5, 3.0)
        # The states are the two integrals, one and ``x``.
        system = np.zeros((4, 4))
        for i in range(2):
            system[i, :2] = p
            system[i, i] -= q[i]
            system[i, 2:] = (1.0, slope)
        system[3, 2] = 1.0
        kernel = MemoryKernel(
            lambda x, t, p=p, q=q: (
                p[0] * admath.exp(-q[0] * (x - t)) + p[1] * admath.exp(-q[1] * (x - t))
            ),
            (0.0, end),
        )
        solution = kernel.solve(lambda x, s=slope: 1.0 + s * x)
        errors, size = [], 1.0
        for share in (0.1, 0.5, 1.0):
            x = share * end
            states = scipy.linalg.expm(x * system) @ np.array([0.0, 0.0, 1.0, 0.0])
            exact = 1.0 + slope * x + p[0] * states[0] + p[1] * states[1]
            value = solution(x)
            size = max(size, abs(exact))
            miss = abs(value.midpoint - exact)
            tally.expect(
                miss <= 0.5 * value.width + 1e-12 * size, f"volterra {trial} at {x:.2f}"
            )
            errors.append(miss)
        tally.expect(max(errors) <= 1e-10 * size, f"volterra {trial} target 1e-10")
        tally.note("Volterra: bound", solution.error)
    mp.mp.dps = 40
    for trial in range(count // 4):
        order, q = rng.choice(((0.5, 2), (1 / 3, 3), (2 / 3, 3), (0.25, 4), (0.75, 4)))
        rate, end = rng.uniform(-2.0, 1.0), rng.uniform(0.5, 2.0)
        size = rate / math.gamma(order)
        solution_ = solve_volterra(
            lambda x, t, s=size: s,
            lambda x: 1.0,
            (0.0, end),
            power=order - 1.0,
            grading=q,
            nodes=60,
        )
        for share in (0.01, 0.3, 1.0):
            x = share * end
            z, a = mp.mpf(rate) * mp.mpf(x) ** mp.mpf(order), mp.mpf(order)
            exact = float(
                mp.nsum(lambda k, z=z, a=a: z**k / mp.gamma(a * k + 1), [0, mp.inf])
            )
            miss = abs(solution_(x) - exact)
            tally.expect(miss <= 1e-10 * max(1.0, abs(exact)), f"memory {trial}")
            tally.note("memory of fractional order: error", miss)


def _painleve(tally: Tally) -> None:
    """Compare the laws of Tracy and Widom with the equation of Painleve.

    The equation is integrated with power series and 50 digits from ``x = 20`` down to
    ``-8``.

    References:
        [EQ-MVA-TW-001].

    """
    mp.mp.dps = 50
    s, h = mp.mpf(20), -mp.mpf(1) / 4
    q, p = mp.airyai(s), mp.airyai(s, derivative=1)
    ends = [s, s + 4, s + 16]
    # Integrals from ``s`` to infinity of ``q``, ``q^2`` and ``(x - s) q^2``.
    first = mp.quad(mp.airyai, ends)
    second = mp.quad(lambda x: mp.airyai(x) ** 2, ends)
    third = mp.quad(lambda x, s=s: (x - s) * mp.airyai(x) ** 2, ends)
    laws = [TracyWidom(beta) for beta in (1, 2, 4)]
    while s > -8:
        a = [q, p]
        for k in range(44):
            square = [
                mp.fsum(a[i] * a[m - i] for i in range(m + 1)) for m in range(k + 1)
            ]
            cube = mp.fsum(a[i] * square[k - i] for i in range(k + 1))
            before = a[k - 1] if k else mp.mpf(0)
            a.append((s * a[k] + before + 2 * cube) / ((k + 1) * (k + 2)))
        square = [mp.fsum(a[i] * a[m - i] for i in range(m + 1)) for m in range(len(a))]
        gone = mp.fsum(c * h ** (k + 1) / (k + 1) for k, c in enumerate(square))
        moment = mp.fsum(c * h ** (k + 2) / (k + 2) for k, c in enumerate(square))
        first -= mp.fsum(c * h ** (k + 1) / (k + 1) for k, c in enumerate(a))
        third += -h * second - moment + h * gone
        second -= gone
        q = mp.fsum(c * h**k for k, c in enumerate(a))
        p = mp.fsum(k * c * h ** (k - 1) for k, c in enumerate(a) if k)
        s += h
        if s != mp.floor(s) or s > 14:
            continue
        x = float(s)
        exact = (
            mp.exp(-(third + first) / 2),
            mp.exp(-third),
            mp.exp(-third / 2) * mp.cosh(first / 2),
        )
        for law, value in zip(laws, exact, strict=True):
            at = x / math.sqrt(2.0) if law.beta == 4 else x
            miss = abs(law.cdf(at) - float(value))
            tally.expect(miss <= 1e-10, f"Tracy-Widom {law.beta} at {x}")
            tally.note(f"Tracy-Widom {law.beta}: error", miss)
            if law.beta < 4:
                tail = float(abs(law.sf(at) / (1 - value) - 1))
                tally.note(f"Tracy-Widom {law.beta}: relative error above", tail)


def _energy(tally: Tally, rng: random.Random, count: int) -> None:
    """Compare laws of energies with sums of exponential laws and known kernels.

    With every weight twice, the energy is a sum of independent exponential times.

    References:
        [EQ-PROC-ENERGY-001], [EQ-PROC-ENERGY-002].

    """
    mp.mp.dps = 60
    for trial in range(count):
        n = rng.randint(1, 7)
        weights = [10.0 ** rng.uniform(-2.0, 0.5) for _ in range(n)]
        law = SquaredPathLaw([w for w in weights for _ in range(2)])
        rates = [1 / (2 * mp.mpf(w)) for w in weights]
        shares = [
            mp.fprod(b / (b - a) for j, b in enumerate(rates) if j != i)
            for i, a in enumerate(rates)
        ]
        for level in (0.003, 0.2, 1.0, 3.0, 30.0):
            x = level * law.mean
            above = mp.fsum(
                c * mp.exp(-a * mp.mpf(x)) for c, a in zip(shares, rates, strict=True)
            )
            for value, exact in ((law.sf(x), above), (law.cdf(x), 1 - above)):
                miss = float(abs(value / exact - 1))
                tally.expect(miss <= 1e-9, f"energy {trial} at {level}: {miss:.1e}")
                tally.note("energy: relative error", miss)


def _passage(tally: Tally, rng: random.Random, count: int) -> None:
    """Compare first passage times with the known laws for lines and curved limits.

    References:
        [EQ-PROC-PASSAGE-001].

    """

    def curved(d: float, near: float, far: float) -> Callable[[Any], Any]:
        """Return a limit for which the density is a sum of three images.

        References:
            [EQ-PROC-PASSAGE-001].

        """

        def limit(t: Any) -> Any:
            """Return the limit.

            References:
                [EQ-PROC-PASSAGE-001].

            """
            if float(getattr(t, "value", t)) <= 0.0:
                return 0.5 * d + 0.0 * t
            root = admath.sqrt(0.25 * near * near + far * admath.exp(-(d * d) / t))
            return 0.5 * d - t / d * admath.log(0.5 * near + root)

        return limit

    for trial in range(count):
        kind = trial % 3
        end = rng.uniform(1.0, 6.0)
        if kind == 0:
            mu, sigma = rng.uniform(-0.5, 0.5), rng.uniform(0.3, 1.5)
            gap, slope = rng.uniform(0.3, 2.0), rng.uniform(-0.3, 0.5)
            side = rng.choice((-1.0, 1.0))
            process: Any = BrownianMotion(side * mu, sigma)
            limit: Any = lambda t, a=side * gap, b=side * slope: a + b * t  # noqa: E731

            def density(t: float, m: float = mu, s: float = sigma) -> float:
                """Return the inverse Gaussian density.

                References:
                    [EQ-PROC-PASSAGE-001].

                """
                z = gap + (slope - m) * t  # noqa: B023
                size = s * math.sqrt(2.0 * math.pi * t**3)
                return gap * math.exp(-0.5 * z * z / (s * s * t)) / size  # noqa: B023
        else:
            d, near = rng.uniform(0.6, 2.0), rng.uniform(0.1, 0.9)
            far = rng.uniform(0.05, 1.0 - near)
            plain, k = curved(d, near, far), rng.uniform(0.2, 1.0)

            def images(
                t: float, d: float = d, near: float = near, far: float = far
            ) -> float:
                """Return the density of three images.

                References:
                    [EQ-PROC-PASSAGE-001].

                """
                place = float(plain(t))  # noqa: B023
                total = 0.0
                for weight, shift in ((1.0, 0.0), (-near, d), (-far, 2.0 * d)):
                    z = place - shift
                    total += weight * z * math.exp(-0.5 * z * z / t)
                return total / (2.0 * t * math.sqrt(2.0 * math.pi * t))

            if kind == 1:
                process, limit, density = BrownianMotion(0.0, 1.0), plain, images
            else:
                end = min(end, 2.0)
                process = OrnsteinUhlenbeck(k, 0.0, 1.0)

                def limit(t: Any, k: float = k, plain: Any = plain) -> Any:
                    """Return the limit after a change of time.

                    References:
                        [EQ-PROC-PASSAGE-001].

                    """
                    clock = (admath.exp(2.0 * k * t) - 1.0) / (2.0 * k)
                    return admath.exp(-k * t) * plain(clock)

                def density(t: float, k: float = k, images: Any = images) -> float:
                    """Return the density after a change of time.

                    References:
                        [EQ-PROC-PASSAGE-001].

                    """
                    clock = math.expm1(2.0 * k * t) / (2.0 * k)
                    return float(images(clock)) * math.exp(2.0 * k * t)

        found = first_passage(process, limit, 0.0, end)
        grid = [end * (j / 40.0) ** 2 for j in range(1, 41)]
        miss = max(abs(found.density(t) - density(t)) for t in grid)
        tally.expect(miss <= found.error + 1e-12, f"passage {trial}: {miss:.1e}")
        name = ("line", "curved limit", "returning process")[kind]
        tally.note(f"first passage, {name}: error", miss)


def integrals(rng: random.Random, count: int) -> Tally:
    """Check integral equations and four laws against other methods.

    References:
        [EQ-INTEQ-DEG-002], [EQ-INTEQ-VOLT-001], [EQ-INTEQ-NYS-001].

    """
    tally = Tally()
    _fredholm(tally, rng, count)
    _memory(tally, rng, count)
    for k, (value, error) in enumerate(
        SampledKernel(min, (0.0, 1.0), split=True).eigenvalues(12), start=1
    ):
        miss = abs(value - ((k - 0.5) * math.pi) ** -2)
        tally.expect(miss <= max(error, 1e-13), f"Brownian motion, eigenvalue {k}")
    _painleve(tally)
    _energy(tally, rng, count)
    _passage(tally, rng, count)
    return tally
