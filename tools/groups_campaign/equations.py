"""Equations for matrices and models with few states.

References:
    [EQ-MATEQ-SYL-001], [EQ-MATEQ-ADI-003], [EQ-REDUCE-BT-001], [EQ-REDUCE-PROJ-001].

"""

from __future__ import annotations

import math
import random
import time
from typing import Any

import numpy as np
import scipy.linalg

from tools.groups_campaign._tally import REFUSALS, Tally
from uncertis.dynamics.reduction import LinearSystem, balanced_truncation
from uncertis.numerics.linalg import COOBuilder, CSRMatrix
from uncertis.numerics.matrix_equations import (
    low_rank_lyapunov,
    low_rank_riccati,
    lyapunov_factor,
    solve_stein,
    solve_sylvester,
)

Array = Any


def _normal(rng: random.Random, *shape: int) -> Array:
    """Return an array of normal numbers.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    seed = np.random.default_rng(rng.getrandbits(64))
    return seed.normal(size=shape)


def _falling(rng: random.Random, n: int, skew: float) -> Array:
    """Return a matrix whose energy falls, with a part that only turns.

    References:
        [EQ-MATEQ-DECAY-001].

    """
    g, k = _normal(rng, n, n), _normal(rng, n, n)
    return -g @ g.T / n - 0.05 * np.eye(n) + skew * (k - k.T)


def _stable(rng: random.Random, n: int) -> Array:
    """Return a stable matrix that need not lose energy.

    References:
        [EQ-MATEQ-LYAP-001].

    """
    g = _normal(rng, n, n)
    return g - (np.linalg.eigvals(g).real.max() + rng.uniform(0.05, 1.0)) * np.eye(n)


def equations(rng: random.Random, count: int) -> Tally:
    """Compare full and low-rank solutions with SciPy, and time 10,000 states.

    References:
        [EQ-MATEQ-SYL-001], [EQ-MATEQ-LYAP-001], [EQ-MATEQ-ADI-001],
        [EQ-MATEQ-ADI-003].

    """
    tally = Tally()
    for trial in range(count):
        n, m, p = rng.randint(2, 30), rng.randint(1, 3), rng.randint(1, 3)
        where = f"equations {trial} n={n}"
        # Sylvester and Stein through the linear system for all entries.
        size = min(n, 9)
        a, b = _normal(rng, size, size), _normal(rng, m, m)
        c = _normal(rng, size, m)
        for name, solver, whole in (
            (
                "sylvester",
                solve_sylvester,
                np.kron(a, np.eye(m)) + np.kron(np.eye(size), b.T),
            ),
            ("stein", solve_stein, np.eye(size * m) - np.kron(a, b.T)),
        ):
            values = np.linalg.svd(whole, compute_uv=False)
            exact = np.linalg.solve(whole, c.reshape(-1)).reshape(size, m)
            found = solver(a.tolist(), b.tolist(), c.tolist())
            error = np.linalg.norm(np.array(found.solution) - exact)
            limit = 1e-13 * values[0] / values[-1] * np.linalg.norm(exact)
            tally.expect(error <= limit, f"{where} {name}: {error:.1e} > {limit:.1e}")
            tally.expect(found.residual <= 1e-10, f"{where} {name} residual")
            ratio = found.separation / values[-1]
            tally.expect(0.99 <= ratio <= 3.0, f"{where} {name} separation {ratio}")
        kind = trial % 4
        state = _stable(rng, n) if kind == 3 else _falling(rng, n, float(kind))
        mass, given = np.eye(n), None
        if trial % 3 == 1:
            g = _normal(rng, n, n)
            mass = g @ g.T / n + 0.3 * np.eye(n)
            given = mass.tolist()
        root = scipy.linalg.sqrtm(mass).real
        b, c = _normal(rng, n, m), _normal(rng, p, n)
        inverse = np.linalg.inv(mass)
        exact = scipy.linalg.solve_continuous_lyapunov(
            inverse @ state, -(inverse @ b) @ (inverse @ b).T
        )
        full = np.array(lyapunov_factor(state.tolist(), b.tolist(), mass=given))
        change = np.linalg.norm(full @ full.T - exact) / np.linalg.norm(exact)
        tally.expect(change <= 1e-9, f"{where} full factor {change:.1e}")
        found = low_rank_lyapunov(state.tolist(), b.tolist(), mass=given)
        z = np.array(found.factor).T
        rest = state @ z @ z.T @ mass
        rest = np.linalg.norm(rest + rest.T + b @ b.T, 2) / np.linalg.norm(b, 2) ** 2
        _judge(tally, where + " lyapunov", found, exact - z @ z.T, rest, root, exact)
        found = low_rank_riccati(state.tolist(), b.tolist(), c.tolist(), mass=given)
        z = np.array(found.factor).T
        cost = z @ z.T
        rest = state.T @ cost @ mass
        rest = rest + rest.T - mass @ cost @ b @ b.T @ cost @ mass + c.T @ c
        rest = np.linalg.norm(rest, 2) / np.linalg.norm(c, 2) ** 2
        try:
            best = scipy.linalg.solve_continuous_are(
                state, b, c.T @ c, np.eye(m), e=mass
            )
        except np.linalg.LinAlgError:
            tally.outcomes["riccati without a reference"] += 1
            tally.expect(rest <= found.residual * 1.001 + 1e-13, f"{where} riccati")
            continue
        _judge(tally, where + " riccati", found, best - cost, rest, root, best)
    for wind in (0.0, 30.0):
        plate = _plate(100, wind)
        start = time.perf_counter()
        inputs = [
            [float(10 <= k // 100 < 30 and 10 <= k % 100 < 30)] for k in range(10_000)
        ]
        found = low_rank_lyapunov(plate, inputs)
        seconds = time.perf_counter() - start
        tally.note(f"seconds for 10,000 states with transport {wind:.0f}", seconds)
        tally.expect(found.residual <= 1e-10, f"plate {wind} residual")
        tally.expect(seconds <= 60.0, f"plate {wind}: {seconds:.0f} s")
    return tally


def _judge(
    tally: Tally,
    where: str,
    found: Any,
    gap: Array,
    rest: float,
    root: Array,
    exact: Array,
) -> None:
    """Check the residual and the error of a low-rank solution against their bounds.

    References:
        [EQ-MATEQ-ADI-001], [EQ-MATEQ-ADI-003].

    """
    tally.outcomes["converged" if found.converged else "stopped by rounding"] += 1
    tally.expect(rest <= found.residual * 1.001 + 1e-13, f"{where} residual {rest:.1e}")
    if found.converged:
        tally.expect(found.residual <= 1e-10, f"{where} claims to have converged")
    if found.error is None:
        tally.outcomes["without falling energy"] += 1
        return
    noise = 1e-11 * np.linalg.norm(root @ exact @ root, 2)
    values = np.linalg.eigvalsh(root @ (0.5 * (gap + gap.T)) @ root)
    tally.expect(values[-1] <= found.error + noise, f"{where} error {values[-1]:.1e}")
    tally.expect(values[0] >= -noise, f"{where} above the solution {values[0]:.1e}")
    if values[-1] > 10.0 * noise:
        tally.note(f"bound/error {where.split()[-1]}", found.error / values[-1])


def _plate(m: int, wind: float) -> CSRMatrix:
    """Return diffusion and transport on a grid of a square.

    References:
        [EQ-REDUCE-SYS-001].

    """
    n, h = m * m, 1.0 / (m + 1)
    builder = COOBuilder((n, n))
    for i in range(m):
        for j in range(m):
            k = i * m + j
            builder.add(k, k, -4.0 / h**2)
            for di, dj, v in (
                (1, 0, -wind),
                (-1, 0, wind),
                (0, 1, -0.5 * wind),
                (0, -1, 0.5 * wind),
            ):
                if 0 <= i + di < m and 0 <= j + dj < m:
                    builder.add(k, (i + di) * m + j + dj, 1.0 / h**2 + 0.5 * v / h)
    return builder.to_csr()


def reduction(rng: random.Random, count: int) -> Tally:
    """Compare the error of reduced models with their bounds at many frequencies.

    References:
        [EQ-REDUCE-BT-001], [EQ-REDUCE-BT-002], [EQ-REDUCE-PROJ-001],
        [EQ-REDUCE-PROJ-002].

    """
    tally = Tally()
    for trial in range(count):
        sparse = trial % 4 == 0
        steady = trial % 3 == 2
        m, p = rng.randint(1, 3), rng.randint(1, 3)
        mass, given = None, None
        if sparse:
            side = rng.randint(6, 12)
            n = side * side
            matrix = _plate(side, rng.choice((0.0, 20.0, 80.0)))
            state = np.array(matrix.to_dense(max_entries=n * n))
        else:
            n = rng.randint(2, 24)
            state = _stable(rng, n)
            if trial % 5 == 1:
                g = _normal(rng, n, n)
                mass = g @ g.T / n + 0.3 * np.eye(n)
                given, state = mass.tolist(), mass @ state
            matrix = state.tolist()
        b, c = _normal(rng, n, m), _normal(rng, p, n)
        d = _normal(rng, p, m) if trial % 2 else np.zeros((p, m))
        weights = np.eye(n) if mass is None else mass
        system = LinearSystem(
            matrix, b.tolist(), c.tolist(), d.tolist() if trial % 2 else None, given
        )
        where = f"reduction {trial} n={n} sparse={sparse} steady={steady}"
        order = rng.randint(1, min(n, 12))
        try:
            found = balanced_truncation(system, order=order, steady=steady)
        except REFUSALS as error:
            tally.outcomes[f"refused: {str(error)[:40]}"] += 1
            continue
        tally.expect(found.proved, f"{where} not proved")
        model = found.model
        a_, b_, c_ = (np.array(v) for v in (model.state, model.inputs, model.outputs))
        d_ = (
            np.zeros((p, m))
            if model.feedthrough is None
            else np.array(model.feedthrough)
        )
        poles = np.linalg.eigvals(np.linalg.solve(weights, state))
        tally.expect(np.linalg.eigvals(a_).real.max() < 0.0, f"{where} not stable")
        grid = [0.0, *np.geomspace(1e-3, 1e4, 150).tolist()]
        grid += [abs(v.imag) for v in poles]
        worst = 0.0
        for w in grid:
            first = c @ np.linalg.solve(1j * w * weights - state, b) + d
            second = c_ @ np.linalg.solve(1j * w * np.eye(order) - a_, b_) + d_
            worst = max(worst, float(np.linalg.norm(first - second, 2)))
        tally.expect(worst <= found.error, f"{where}: {worst:.3e} > {found.error:.3e}")
        tally.note("bound/error", found.error / worst)
        if found.noise_error is None:
            continue
        moved = np.linalg.solve(weights, state), np.linalg.solve(weights, b)
        joint = scipy.linalg.block_diag(moved[0], a_)
        drive = np.vstack([moved[1], b_])
        covariance = scipy.linalg.solve_continuous_lyapunov(joint, -drive @ drive.T)
        rows = np.hstack([c, -c_])
        for i, bound in enumerate(found.noise_error):
            square = rows[i] @ covariance @ rows[i]
            noise = 1e-13 * np.abs(rows[i]) @ np.abs(covariance) @ np.abs(rows[i])
            exact = math.sqrt(max(square - noise, 0.0))
            tally.expect(exact <= bound, f"{where} noise {exact:.2e} > {bound:.2e}")
    return tally
