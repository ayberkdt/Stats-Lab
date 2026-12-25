"""Measure the acceptance targets of the tensor mathematics branch.

Usage (from the repository root)::

    python benchmarks/tensor_targets.py                  # every class, about an hour
    python benchmarks/tensor_targets.py --share 0.05     # a twentieth of the cases
    python benchmarks/tensor_targets.py --only truncation operators

The targets were fixed in ``docs/research/tensor-mathematics/README.md`` before the
first line of code of the branch and before the first run. Every class of problem has
one function here. It returns the measured numbers and whether the target is met; a
target that is missed is written like one that is met.

References are computed apart from the code under test: dense arrays and the linear
algebra of NumPy, closed forms, or rational arithmetic. NumPy is needed.

Results go to ``benchmarks/results/tensor_targets.json``. A run with ``--only`` replaces
these classes in the file and keeps the others.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "tensor_targets.json"
try:
    import uncertis  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.dynamics.control import solve_tensor_feedback  # noqa: E402
from uncertis.dynamics.stochastic import (  # noqa: E402
    DiffusionGrid,
    DiffusionProcess,
    TensorDiffusionGrid,
)
from uncertis.inverse import tensor_posterior  # noqa: E402
from uncertis.numerics import admath  # noqa: E402
from uncertis.numerics.geometry import Chart, Metric  # noqa: E402
from uncertis.numerics.linalg import use_backend  # noqa: E402
from uncertis.numerics.pde import BoxProblem, solve_box_problem  # noqa: E402
from uncertis.numerics.tensor import (  # noqa: E402
    IndefiniteError,
    TensorMatrix,
    TensorRankWarning,
    TensorTrain,
    approximate_density,
    complete_train,
    core_direction,
    core_gradients,
    evolve_projected,
    evolve_train,
    invert_kronecker_sum,
    solve_tensor_system,
    truncation_derivative,
)
from uncertis.stats.distributions import Normal  # noqa: E402
from uncertis.uq.modeling import JointInput, RandomInput  # noqa: E402

Numbers = dict[str, Any]
Outcome = tuple[bool, Numbers]


def dense(train: TensorTrain) -> np.ndarray:
    """Return all entries of a train as a vector."""
    return np.array(train.to_array(), dtype=float).ravel()


def dense_matrix(matrix: TensorMatrix) -> np.ndarray:
    """Return all entries of a matrix."""
    return np.array(matrix.to_matrix(), dtype=float)


def random_train(
    rng: random.Random, shape: list[int], rank: int, decay: float = 0.0
) -> TensorTrain:
    """Return a train with normal entries in its cores.

    With ``decay`` the k-th column of a core is smaller by ``10^(-k decay)``.
    """
    ranks = [1, *(rng.randint(1, rank) for _ in shape[1:]), 1]
    return TensorTrain(
        [
            [
                [
                    [
                        rng.gauss(0, 1) * 10.0 ** (-decay * j)
                        for j in range(ranks[k + 1])
                    ]
                    for _ in range(ranks[k])
                ]
                for _ in range(n)
            ]
            for k, n in enumerate(shape)
        ]
    )


def random_operator(
    rng: random.Random, rows: list[int], columns: list[int], rank: int, zeros: float
) -> TensorMatrix:
    """Return a matrix in train form with normal entries in its cores."""
    ranks = [1, *(rng.randint(1, rank) for _ in rows[1:]), 1]
    return TensorMatrix(
        [
            [
                [
                    [
                        [
                            0.0 if rng.random() < zeros else rng.gauss(0, 1)
                            for _ in range(ranks[k + 1])
                        ]
                        for _ in range(ranks[k])
                    ]
                    for _ in range(n)
                ]
                for _ in range(m)
            ]
            for k, (m, n) in enumerate(zip(rows, columns, strict=True))
        ]
    )


def definite(rng: random.Random, n: int, digits: float) -> np.ndarray:
    """Return a symmetric matrix with eigenvalues from ``10^-digits`` to one."""
    q, _ = np.linalg.qr([[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)])
    values = np.array([10.0 ** (-digits * rng.random()) for _ in range(n)])
    full = (q * values) @ q.T
    return 0.5 * (full + full.T)


def laplacian(n: int) -> list[list[float]]:
    """Return the second difference on ``n`` inner points of (0, 1)."""
    h = 1.0 / (n + 1)
    return [
        [(2.0 if i == j else -1.0 if abs(i - j) == 1 else 0.0) / h**2 for j in range(n)]
        for i in range(n)
    ]


def truncation(share: float) -> Outcome:
    """Compare reported errors with full tables: 2,000 cases, 600 powers of ten."""
    rng = random.Random(1)
    cases = round(2000 * share)
    worst = above = 0.0
    capped = silent = 0
    for case in range(cases):
        shape = [rng.randint(2, 6) for _ in range(rng.randint(2, 5))]
        train = random_train(rng, shape, 6, rng.choice((0.0, 1.0, 3.0)))
        scale = 10.0 ** rng.uniform(-300.0, 300.0)
        tolerance = 10.0 ** rng.uniform(-12.0, -0.5)
        limit = rng.choice((None, None, 1, 2, 3))
        backend = "numpy" if case % 2 else "python"
        with use_backend(backend):
            found = train.scaled(scale).truncated(tolerance, max_rank=limit)
        table = dense(train)
        size = np.linalg.norm(table)
        error = np.linalg.norm(dense(found.train) / scale - table) / size
        worst = max(worst, abs(found.relative_error - error))
        if limit is None:
            above = max(above, error / tolerance)
        if error > tolerance * (1.0 + 1e-6):
            capped += 1
            # The report says so, and the short form of the call gives a warning.
            with (
                use_backend(backend),
                warnings.catch_warnings(record=True) as seen,
            ):
                warnings.simplefilter("always")
                train.scaled(scale).round(tolerance, max_rank=limit)
            named = any(issubclass(w.category, TensorRankWarning) for w in seen)
            silent += not (found.limited and not found.met and named)
    return worst <= 1e-12 and silent == 0, {
        "cases": cases,
        "largest_difference_of_reported_and_true_error": worst,
        "largest_error_over_tolerance_without_a_rank_limit": above,
        "cases_where_a_rank_limit_broke_the_tolerance": capped,
        "of_these_without_a_report": silent,
    }


def operators(share: float) -> Outcome:
    """Compare the algebra of matrices with dense arrays: 1,000 cases."""
    rng = random.Random(2)
    cases = round(1000 * share)
    worst: dict[str, float] = {}
    broken = 0
    low, high = 1.0, 1.0

    def note(name: str, difference: Any, size: float) -> None:
        """Keep the largest relative difference of an operation."""
        found = float(np.linalg.norm(difference)) / max(size, 1e-300)
        worst[name] = max(worst.get(name, 0.0), found)

    for case in range(cases):
        d = rng.randint(1, 4)
        m, n, k = ([rng.randint(1, 3) for _ in range(d)] for _ in range(3))
        zeros = rng.choice((0.0, 0.5, 0.8))
        with use_backend("numpy" if case % 2 else "python"):
            a, c = (random_operator(rng, m, n, 3, zeros) for _ in range(2))
            b = random_operator(rng, n, k, 3, zeros)
            s = random_operator(rng, m, m, 3, zeros)
            x, y = random_train(rng, n, 3), random_train(rng, m, 3)
            fa, fb, fc, fs = map(dense_matrix, (a, b, c, s))
            fx, fy = dense(x), dense(y)
            na, nb, nc, ns = (float(np.linalg.norm(v)) for v in (fa, fb, fc, fs))
            nx, ny = float(np.linalg.norm(fx)), float(np.linalg.norm(fy))
            note("matrix times train", dense(a @ x) - fa @ fx, na * nx)
            note("matrix times matrix", dense_matrix(a @ b) - fa @ fb, na * nb)
            note("transpose", dense_matrix(a.transposed()) - fa.T, na)
            note("bilinear form", a.bilinear(y, x) - fy @ fa @ fx, na * nx * ny)
            note("sum", dense_matrix(a + c) - fa - fc, na + nc)
            note("difference", dense_matrix(a - c) - fa + fc, na + nc)
            note("Frobenius norm", a.frobenius_norm - na, na)
            note("Frobenius product", a.inner(c) - np.sum(fa * fc), na * nc)
            note("trace", s.trace() - np.trace(fs), ns * len(fs) ** 0.5)
            note("diagonal", dense(s.diagonal_entries()) - np.diag(fs), ns)
            back = TensorMatrix.from_matrix(fa.tolist(), m, n)
            note("from a full matrix", dense_matrix(back) - fa, na)
            lower, upper = a.norm_bounds()
            true = float(np.linalg.norm(fa, 2))
            if na > 0.0:
                broken += not (lower <= true * (1 + 1e-12) <= upper * (1 + 2e-12))
                low, high = min(low, lower / true), max(high, upper / true)
    top = max(worst.values())
    return top <= 1e-12 and broken == 0, {
        "cases": cases,
        "largest_relative_difference": top,
        "by_operation": worst,
        "broken_bounds_of_the_spectral_norm": broken,
        "bounds_over_norm": [low, high],
    }


def random_system(rng: random.Random) -> tuple[str, TensorMatrix, list[int]]:
    """Return a random system matrix of one of six kinds."""
    kind = rng.choice(("sum", "product", "terms", "diagonal", "coercive", "general"))
    n = [rng.randint(2, 5) for _ in range(rng.randint(2, 4))]
    digits = rng.choice((1.0, 3.0, 6.0, 10.0))
    d = len(n)

    def parts(power: float) -> list[list[list[float]]]:
        """Return one definite matrix for every index."""
        return [definite(rng, m, power).tolist() for m in n]

    if kind == "sum":
        matrix = TensorMatrix.kronecker_sum(parts(digits))
    elif kind == "product":
        matrix = TensorMatrix.kronecker_product(parts(digits / d))
    elif kind == "terms":
        terms = [parts(digits / d) for _ in range(rng.randint(2, 3))]
        matrix = TensorMatrix.sum_of_products(terms, n)
    elif kind == "diagonal":
        x = random_train(rng, n, 2)
        square = TensorMatrix.diagonal(x.product(x))
        matrix = TensorMatrix.kronecker_sum(parts(digits / 2)) + square
    elif kind == "coercive":
        turned = []
        for m in n:
            skew = np.array([[rng.gauss(0, 1) for _ in range(m)] for _ in range(m)])
            weight = rng.choice((0.1, 1.0, 3.0))
            both = definite(rng, m, min(digits, 3.0)) + weight * (skew - skew.T)
            turned.append(both.tolist())
        matrix = TensorMatrix.kronecker_sum(turned)
    else:
        terms = [
            [[[rng.gauss(0, 1) for _ in range(m)] for _ in range(m)] for m in n]
            for _ in range(2)
        ]
        matrix = TensorMatrix.sum_of_products(terms, n)
    return kind, matrix.scaled(10.0 ** rng.choice((0, 0, -80, 80))), n


def honesty(share: float) -> Outcome:
    """Look for systems that are called converged and are not: 1,000 cases."""
    rng = random.Random(3)
    cases = round(1000 * share)
    false = refused = 0
    counts: dict[str, dict[str, int]] = {}
    for case in range(cases):
        with use_backend("numpy" if case % 2 else "python"):
            kind, matrix, n = random_system(rng)
            right = random_train(rng, n, 3).scaled(10.0 ** rng.choice((0, 0, -60, 60)))
            tolerance = 10.0 ** rng.choice((-4, -8, -10))
            limit = rng.choice((None, None, None, 1, 2, 3))
            structure = kind if kind in ("coercive", "general") else "definite"
            row = counts.setdefault(kind, {"converged": 0, "not": 0, "limited": 0})
            try:
                found = solve_tensor_system(
                    matrix,
                    right,
                    tolerance=tolerance,
                    structure=structure,
                    method=rng.choice(("amen", "amen", "mals")),
                    max_rank=limit,
                    seed=case,
                )
            except IndefiniteError:
                refused += 1
                continue
        full, b, x = dense_matrix(matrix), dense(right), dense(found.solution)
        size = np.linalg.norm(b)
        true = np.linalg.norm(full @ x - b) / size
        # What the dense product itself may be off by.
        floor = 4e-15 * np.linalg.norm(full, 2) * np.linalg.norm(x) / size
        floor *= len(b) ** 0.5
        false += bool(found.converged and true > tolerance * (1 + 1e-3) + floor)
        if limit is not None:
            row["limited"] += 1
        row["converged" if found.converged else "not"] += 1
    return false == 0, {
        "cases": cases,
        "called_converged_with_a_larger_dense_residual": false,
        "refused_as_indefinite": refused,
        "by_kind": counts,
    }


def accuracy(share: float) -> Outcome:
    """Solve Poisson problems with 3 to 20 indices of length 32."""
    n, tolerance = 32, 1e-8
    h = 1.0 / (n + 1)
    rows = []
    met = True
    dimensions = (3, 4, 6, 8, 10, 14, 20)[: max(2, round(7 * share))]
    for d in dimensions:
        rng = random.Random(d)
        waves = [[rng.randint(1, 6) for _ in range(d)] for _ in range(3)]
        matrix = TensorMatrix.kronecker_sum([laplacian(n)] * d)

        def eigenvalue(wave: list[int]) -> float:
            """Return the eigenvalue of a product of sines."""
            return math.fsum((2 - 2 * math.cos(math.pi * k * h)) / h**2 for k in wave)

        right = exact = None
        with use_backend("numpy"):
            for wave in waves:
                term = TensorTrain.from_vectors(
                    [
                        [math.sin(math.pi * k * h * (i + 1)) for i in range(n)]
                        for k in wave
                    ]
                )
                part = term.scaled(1.0 / eigenvalue(wave))
                right = term if right is None else right + term
                exact = part if exact is None else exact + part
            start = time.perf_counter()
            found = solve_tensor_system(matrix, right, tolerance=tolerance)
            seconds = time.perf_counter() - start
            error = (found.solution - exact).norm / exact.norm
        condition = eigenvalue([n] * d) / eigenvalue([1] * d)
        good = found.converged and error <= condition * found.residual + 1e-13
        met = met and good
        rows.append(
            {
                "indices": d,
                "residual": found.residual,
                "error": error,
                "condition_number": condition,
                "largest_rank": max(found.solution.ranks),
                "seconds": seconds,
                "met": good,
            }
        )
    return met, {"rows": rows}


def timing(share: float) -> Outcome:
    """Solve ten indices of length 32 with a tolerance of 1e-6 on both backends."""
    n, d = 32, 10
    del share
    result = {}
    for backend, limit in (("numpy", 5.0), ("python", 60.0)):
        with use_backend(backend):
            matrix = TensorMatrix.kronecker_sum([laplacian(n)] * d)
            right = TensorTrain.from_vectors([[1.0] * n] * d)
            times = []
            for _ in range(3):
                start = time.perf_counter()
                found = solve_tensor_system(matrix, right, tolerance=1e-6)
                times.append(time.perf_counter() - start)
        result[backend] = {
            "median_seconds": sorted(times)[1],
            "limit": limit,
            "residual": found.residual,
            "converged": found.converged,
        }
    met = all(
        r["converged"] and r["median_seconds"] <= r["limit"] for r in result.values()
    )
    return met, result


def inverse(share: float) -> Outcome:
    """Check the proved error of the inverse of a Kronecker sum in random cases."""
    rng = random.Random(4)
    cases = round(400 * share)
    broken, ratio = 0, 0.0
    for case in range(cases):
        n = [rng.randint(2, 5) for _ in range(rng.randint(1, 4))]
        digits = rng.choice((1.0, 3.0, 6.0))
        parts = [definite(rng, m, digits).tolist() for m in n]
        tolerance = 10.0 ** rng.choice((-1, -3, -6, -10))
        with use_backend("numpy" if case % 2 else "python"):
            found = invert_kronecker_sum(parts, tolerance=tolerance)
            right = random_train(rng, n, 3)
            answer = found.solve(right, tolerance=0.1 * tolerance)
            full = dense_matrix(TensorMatrix.kronecker_sum(parts))
        x = np.linalg.solve(full, dense(right))
        error = np.linalg.norm(x - dense(answer.solution)) / np.linalg.norm(
            dense(answer.solution)
        )
        broken += error > answer.relative_error * (1 + 1e-9) + 1e-11
        ratio = max(ratio, error / answer.relative_error)
    spread = [
        [10.0 ** (-6.0 * k / 7) if j == k else 0.0 for j in range(8)] for k in range(8)
    ]
    terms = invert_kronecker_sum([spread] * 3, tolerance=1e-8).terms
    return broken == 0 and terms <= 80, {
        "cases": cases,
        "broken_bounds": broken,
        "largest_true_error_over_bound": ratio,
        "terms_for_condition_1e6_and_error_1e-8": terms,
    }


def completion(share: float) -> Outcome:
    """Find tables from five entries per unknown, and refuse tables with too few."""
    found_all, missed = 0, []
    cases = round(100 * share)
    false = false_cases = 0
    for case in range(cases):
        rng = random.Random(1000 + case)
        while True:
            shape = [rng.randint(4, 8) for _ in range(rng.randint(3, 5))]
            rank = rng.randint(1, 3)
            d = len(shape)
            ranks = [1, *([rank] * (d - 1)), 1]
            unknowns = sum(ranks[k] * shape[k] * ranks[k + 1] for k in range(d))
            unknowns -= sum(r * r for r in ranks[1:-1])
            # The target needs a table with five different entries per unknown.
            if 5 * unknowns <= math.prod(shape):
                break
        table = TensorTrain(
            [
                [
                    [
                        [rng.gauss(0, 1) for _ in range(ranks[k + 1])]
                        for _ in range(ranks[k])
                    ]
                    for _ in range(shape[k])
                ]
                for k in range(d)
            ]
        )
        everywhere = list(itertools.product(*(range(n) for n in shape)))
        places = rng.sample(everywhere, 5 * unknowns)
        with use_backend("numpy"):
            fit = complete_train(places, [table[i] for i in places], shape, seed=case)
            error = (fit.train - table).norm / table.norm
        if fit.converged and fit.holdout_error < 1e-6 and error < 1e-5:
            found_all += 1
        else:
            missed.append({"case": case, "converged": fit.converged, "error": error})
            false += fit.converged and error > 1e-3
    few = round(200 * share)
    for case in range(few):
        rng = random.Random(5000 + case)
        shape = [rng.randint(4, 7) for _ in range(rng.randint(3, 5))]
        # Rank three, and fewer entries than unknowns: no method can know the table.
        table = random_train(rng, shape, 1)
        for _ in range(2):
            table = table + random_train(rng, shape, 1)
        unknowns = 3 * sum(shape) * 2
        places = [
            tuple(rng.randrange(n) for n in shape)
            for _ in range(max(12, unknowns // 3))
        ]
        with use_backend("numpy"):
            fit = complete_train(places, [table[i] for i in places], shape, seed=case)
            error = (fit.train - table).norm / table.norm
        false_cases += fit.converged and error > 1e-3
    return found_all == cases and false_cases == 0, {
        "cases": cases,
        "found": found_all,
        "not_found": missed,
        "false_success_among_these": false,
        "cases_with_too_few_entries": few,
        "false_success_with_too_few_entries": false_cases,
    }


def low_rank_dynamics(share: float) -> Outcome:
    """Measure orders of the projected flow and the effect of small singular values."""

    def skew(rng: random.Random, m: int) -> list[list[float]]:
        """Return a skew matrix with norm one."""
        a = np.array([[rng.gauss(0, 1) for _ in range(m)] for _ in range(m)])
        a = a - a.T
        return (a / np.linalg.norm(a)).tolist()

    orders: dict[str, list[float]] = {}
    rng = random.Random(3)
    n = [6, 5, 4]
    with use_backend("numpy"):
        base = TensorMatrix.kronecker_sum([skew(rng, m) for m in n])
        extra = TensorMatrix.kronecker_product(
            [[[rng.gauss(0, 1) for _ in range(m)] for _ in range(m)] for m in n]
        )
        rate = base.scaled(2.0) + extra.scaled(1.0 / extra.frobenius_norm)
        start = random_train(rng, n, 2).round(1e-12)
        fine = evolve_projected(rate, start, (0, 1.0), steps=512).states[-1]
        for order in (1, 2):
            errors = [
                (
                    evolve_projected(
                        rate, start, (0, 1.0), steps=s, order=order
                    ).states[-1]
                    - fine
                ).norm
                for s in (8, 16, 32, 64)
            ]
            orders[str(order)] = [
                math.log2(a / b) for a, b in itertools.pairwise(errors)
            ]
        rows = []
        for seed in range(max(2, round(8 * share))):
            for coupling in (0.05, 1e-4, 0.0):
                rng = random.Random(seed)
                n = [8, 8, 8] if seed % 2 else [12, 12]
                rate = TensorMatrix.kronecker_sum([skew(rng, m) for m in n])
                extra = TensorMatrix.kronecker_product(
                    [[[rng.gauss(0, 1) for _ in range(m)] for _ in range(m)] for m in n]
                )
                if coupling:
                    rate = rate + extra.scaled(coupling / extra.norm_bounds()[1])
                terms = [random_train(rng, n, 1) for _ in range(3)]
                terms = [t.scaled(1.0 / t.norm) for t in terms]
                errors = []
                for small in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
                    start = terms[0] + terms[1].scaled(0.5) + terms[2].scaled(small)
                    projected = evolve_projected(rate, start, (0, 1.0), steps=16)
                    full = evolve_train(rate, start, (0, 1.0), tolerance=1e-9)
                    errors.append((projected.states[-1] - full.states[-1]).norm)
                rows.append(
                    {
                        "seed": seed,
                        "coupling": coupling,
                        "errors": errors,
                        "largest_over_smallest": max(errors) / min(errors),
                        "largest_over_first": max(errors) / errors[0],
                    }
                )
    right = all(abs(v - int(o)) <= 0.2 for o, row in orders.items() for v in row[1:])
    changes = [r["largest_over_smallest"] for r in rows]
    return right and max(changes) < 3.0, {
        "observed_orders": orders,
        "smallest_singular_values": [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12],
        "cases": len(rows),
        "cases_with_a_change_of_three_or_more": sum(c >= 3.0 for c in changes),
        "largest_change": max(changes),
        "largest_growth": max(r["largest_over_first"] for r in rows),
        "rows": rows,
    }


def derivatives(share: float) -> Outcome:
    """Compare derivatives with dense Jacobians and with extrapolated differences."""
    worst = {"direction": 0.0, "gradient": 0.0, "truncation": 0.0}
    cases = round(200 * share)

    def flat(cores: Any) -> np.ndarray:
        """Return the entries of cores as a vector."""
        return np.array([v for c in cores for s in c for r in s for v in r])

    for case in range(cases):
        rng = random.Random(case)
        n = [rng.randint(2, 4) for _ in range(rng.randint(1, 4))]
        with use_backend("numpy" if case % 2 else "python"):
            table = random_train(rng, n, 3)
            outer = random_train(rng, n, 2)
            changes = [
                [[[rng.gauss(0, 1) for _ in r] for r in s] for s in c]
                for c in table.cores
            ]
            moved = dense(core_direction(table, changes))
            gradient = flat(core_gradients(table, outer))
        exact = sum(
            dense(TensorTrain([*table.cores[:k], c, *table.cores[k + 1 :]]))
            for k, c in enumerate(changes)
        )
        size = np.linalg.norm(exact)
        worst["direction"] = max(
            worst["direction"], np.linalg.norm(moved - exact) / size
        )
        both = abs(dense(outer) @ exact - gradient @ flat(changes))
        worst["gradient"] = max(
            worst["gradient"], both / (size * np.linalg.norm(dense(outer)))
        )
        rows, columns = rng.randint(3, 6), rng.randint(3, 6)
        rank = rng.randint(1, min(rows, columns) - 1)
        x, e = (
            np.array([[rng.gauss(0, 1) for _ in range(columns)] for _ in range(rows)])
            for _ in range(2)
        )
        values = np.linalg.svd(x, compute_uv=False)
        gap = (values[rank - 1] - values[rank]) / values[0]
        if gap < 0.05:
            continue

        def best(z: np.ndarray, rank: int = rank) -> np.ndarray:
            """Return the best approximation with a rank."""
            u, s, v = np.linalg.svd(z, full_matrices=False)
            return (u[:, :rank] * s[:rank]) @ v[:rank]

        def slope(h: float, x: np.ndarray = x, e: np.ndarray = e) -> np.ndarray:
            """Return a central difference."""
            return (best(x + h * e) - best(x - h * e)) / (2 * h)

        h = 4e-2 * gap
        table_ = [slope(h / 2**k) for k in range(5)]
        for order in range(1, 5):
            table_ = [
                (4**order * b - a) / (4**order - 1)
                for a, b in itertools.pairwise(table_)
            ]
        found = truncation_derivative(
            TensorTrain.from_array(x.tolist(), tolerance=1e-15),
            TensorTrain.from_array(e.tolist(), tolerance=1e-15),
            rank,
        )
        change = dense(found.change).reshape(rows, columns)
        worst["truncation"] = max(
            worst["truncation"],
            np.linalg.norm(change - table_[0]) / np.linalg.norm(table_[0]),
        )
    worst = {k: float(v) for k, v in worst.items()}
    return max(worst.values()) <= 1e-9, {"cases": cases, "largest_difference": worst}


def densities(share: float) -> Outcome:
    """Approximate normal laws, and count how often corrected intervals are right."""
    rows, met = [], True
    dimensions = (2, 5, 10) if share >= 1.0 else (2,)
    law = NormalDist()
    for d in dimensions:
        for rho in (0.5, 0.9):
            cover = np.array([[rho ** abs(i - j) for j in range(d)] for i in range(d)])
            precision = np.linalg.inv(cover)
            diagonal = np.diag(precision).tolist()
            beside = np.diag(precision, 1).tolist()

            def target(
                x: Any, diagonal: list = diagonal, beside: list = beside
            ) -> float:
                """Return the logarithm of the density without its constant."""
                total = sum(a * v * v for a, v in zip(diagonal, x, strict=True))
                total += 2 * sum(
                    b * u * v for b, u, v in zip(beside, x[:-1], x[1:], strict=True)
                )
                return -0.5 * total

            start = time.perf_counter()
            with use_backend("numpy"):
                found = approximate_density(
                    target, [(-6, 6)] * d, tolerance=1e-3, starts=[[0.0] * d]
                )
                margins = [found.density.margin(k) for k in range(d)]
            seconds = time.perf_counter() - start
            exact = 0.5 * d * math.log(2 * math.pi) + 0.5 * np.linalg.slogdet(cover)[1]
            evidence = abs(found.log_evidence - exact)
            quantile = max(
                abs(m.quantile(p) - law.inv_cdf(p))
                for m in margins
                for p in (0.01, 0.05, 0.5, 0.95, 0.99)
            )
            good = evidence <= 1e-4 and quantile <= 1e-3
            met = met and good
            rows.append(
                {
                    "variables": d,
                    "correlation": rho,
                    "error_of_log_evidence": evidence,
                    "error_of_quantiles": quantile,
                    "evaluations": found.evaluations,
                    "seconds": seconds,
                    "met": good,
                }
            )
    covered = {}
    repeats = max(40, round(1000 * share))
    prior = JointInput(tuple(RandomInput(f"x{i}", Normal(0.0, 1.0)) for i in range(3)))
    rng = np.random.default_rng(5)
    design = rng.normal(size=(6, 3))
    data = design @ np.array([0.4, -0.3, 0.8]) + 0.2 * rng.normal(size=6)
    lines, seen = design.tolist(), data.tolist()

    def linear(x: Any) -> float:
        """Return the logarithm of the likelihood of a linear model."""
        return (
            -0.5
            * sum(
                (sum(a * v for a, v in zip(line, x, strict=True)) - y) ** 2
                for line, y in zip(lines, seen, strict=True)
            )
            / 0.2**2
        )

    inner = np.linalg.inv(np.eye(3) + design.T @ design / 0.2**2)
    centre = inner @ design.T @ data / 0.2**2

    def bent(x: Any) -> float:
        """Return the logarithm of a likelihood whose law lies along a parabola."""
        return -0.5 * ((x[1] - 0.5 * x[0] ** 2 + 0.5) / 0.2) ** 2

    # Its mean value from sums over a fine grid, which converge very fast here.
    first, second = np.meshgrid(np.linspace(-9, 9, 3001), np.linspace(-9, 9, 3001))
    weight = np.exp(-0.5 * (first**2 + second**2) + bent((first, second)))
    mean = float((weight * second).sum() / weight.sum())
    cases = {
        "linear model": (linear, prior, lambda x: x[0], float(centre[0])),
        "bent law": (bent, prior, lambda x: x[1], mean),
    }
    for name, (likelihood, law_, quantity, exact) in cases.items():
        with use_backend("numpy"):
            found = tensor_posterior(likelihood, law_, tolerance=0.2)
            inside, sizes = 0, []
            for seed in range(repeats):
                draws = found.sample(400, seed=seed)
                value = draws.expectation(quantity)
                inside += abs(value.estimate - exact) <= 1.96 * value.standard_error
                sizes.append(draws.effective_size)
        part = inside / repeats
        good = 0.92 <= part <= 0.98
        met = met and good
        covered[name] = {
            "repeats": repeats,
            "coverage_of_95_percent_intervals": part,
            "mean_effective_size_of_400": sum(sizes) / len(sizes),
            "distance_of_the_approximation": found.layers[-1].distance,
            "met": good,
        }
    return met, {"normal_laws": rows, "coverage": covered}


def elliptic(share: float) -> Outcome:
    """Compare the proved bound of the energy error with closed forms."""
    rows, met = [], True
    dimensions = (1, 2, 3, 6, 10)[: max(2, round(5 * share))]
    with use_backend("numpy"):
        for d in dimensions:
            for degree in (3, 5, 9, 14):
                wave = [lambda x: math.sin(math.pi * x)] * d
                wave[-1] = lambda x, d=d: d * math.pi**2 * math.sin(math.pi * x)
                found = solve_box_problem(
                    BoxProblem(box=[(0.0, 1.0)] * d, source=[wave]),
                    tolerance=1e-12,
                    degree=degree,
                    max_degree=degree,
                )
                # Energy of the exact solution; the error is orthogonal to the solution.
                exact = d * math.pi**2 / 2.0**d
                gap = exact - found.energy**2
                true = math.sqrt(max(gap, 0.0))
                # The difference of two numbers near ``exact`` has this error.
                floor = math.sqrt(4e-15 * exact)
                good = true <= found.energy_error + floor
                met = met and good
                rows.append(
                    {
                        "variables": d,
                        "degree": max(found.degrees),
                        "bound": found.energy_error,
                        "true_error": true,
                        "true_error_known_to": floor,
                        "met": good,
                    }
                )
    return met, {"rows": rows}


def fokker_planck(share: float) -> Outcome:
    """Measure mass, moments of linear processes, and the agreement in two states."""
    result: Numbers = {}
    pull = [[1.0, 0.4], [-0.3, 0.8]]

    def bent(t: float, x: Any) -> list[Any]:
        """Return a coupled drift that is not linear."""
        del t
        return [x[1] * 0.3 - x[0] ** 3 + x[0], -x[1] + 0.4 * x[0] * x[1]]

    process = DiffusionProcess(bent, lambda t, x: [[0.7, 0.0], [0.0, 0.8]], 2)
    axes = [(-2.0, 2.0, 12), (-2.0, 3.0, 10)]
    grid = DiffusionGrid(process, axes)
    start = [
        lambda x: math.exp(-((x - 0.5) ** 2) / 0.3),
        lambda x: math.exp(-((x + 0.2) ** 2) / 0.3),
    ]
    with use_backend("numpy"):
        tensor = TensorDiffusionGrid(process, axes)
        rates = np.zeros((grid.cells, grid.cells))
        for i, row in enumerate(grid.rates):
            for j, value in row.items():
                rates[i, j] += value
                rates[i, i] -= value
        begin = dense(tensor.density(start))
        w, v = np.linalg.eig(rates.T)
        exact = ((v * np.exp(0.7 * w)) @ np.linalg.solve(v, begin.astype(complex))).real
        found = tensor.evolve(start, (0.0, 0.7), tolerance=1e-7)[-1]
        result["two_states"] = {
            "difference_of_the_matrices": float(
                np.abs(rates - dense_matrix(tensor.generator)).max()
                / np.abs(rates).max()
            ),
            "difference_of_the_densities": float(
                np.linalg.norm(dense(found.values) - exact) / np.linalg.norm(exact)
            ),
            "mass": tensor.total(found.values) - 1.0,
        }
        good = result["two_states"]["difference_of_the_densities"] <= 1e-6
        good = good and abs(result["two_states"]["mass"]) <= 1e-10
        rows = []
        for d in (2, 3) if share >= 1.0 else (2,):
            rate = np.eye(d) + 0.3 * (np.eye(d, k=1) - np.eye(d, k=-1))
            table = rate.tolist() if d > 2 else pull
            rate = np.array(table)

            def drift(t: float, x: Any, table: list = table) -> list[Any]:
                """Return a linear drift towards the origin."""
                del t
                return [
                    -sum(a * v for a, v in zip(row, x, strict=True) if a)
                    for row in table
                ]

            def noise(t: float, x: Any, d: int = d) -> list[list[float]]:
                """Return independent noise."""
                del t, x
                return [[0.7 * (i == j) for j in range(d)] for i in range(d)]

            ornstein = TensorDiffusionGrid(
                DiffusionProcess(drift, noise, d), [(-3.2, 3.2, 64)] * d
            )
            means = [1.0 - 0.3 * i for i in range(d)]
            shape = [lambda x, m=m: math.exp(-0.5 * (x - m) ** 2 / 0.15) for m in means]
            states = ornstein.evolve(shape, (0.0, 0.5, 1.0), tolerance=1e-4)
            mean, cover = (np.array(v) for v in ornstein.moments(states[0].values))
            for t, state in zip((0.5, 1.0), states[1:], strict=True):
                # Moments of the exact process from many small steps of their equations.
                steps = 20000
                m, c = mean.copy(), cover.copy()
                flow = (
                    np.eye(d)
                    - rate * t / steps
                    + 0.5 * (rate @ rate) * (t / steps) ** 2
                )
                added = 0.49 * np.eye(d) * t / steps
                added = added - 0.5 * (rate @ added + added @ rate.T) * t / steps
                for _ in range(steps):
                    m, c = flow @ m, flow @ c @ flow.T + added
                now, spread = (np.array(v) for v in ornstein.moments(state.values))
                size = math.sqrt(c.max())
                rows.append(
                    {
                        "states": d,
                        "time": t,
                        "error_of_the_mean_over_sd": float(
                            np.abs(now - m).max() / size
                        ),
                        "relative_error_of_the_covariance": float(
                            np.abs(spread - c).max() / c.max()
                        ),
                        "mass": ornstein.total(state.values) - 1.0,
                        "converged": state.converged,
                    }
                )
                good = good and rows[-1]["error_of_the_mean_over_sd"] <= 0.01
                good = good and rows[-1]["relative_error_of_the_covariance"] <= 0.01
                good = good and abs(rows[-1]["mass"]) <= 1e-10
    result["linear_processes_64_cells"] = rows
    return good, result


def feedback(share: float) -> Outcome:
    """Solve linear-quadratic problems with up to six states."""
    rows, met = [], True
    for n in (1, 2, 3, 4, 5, 6) if share >= 1.0 else (1, 2, 3):
        a = -0.5 * np.eye(n) + 0.6 * np.eye(n, k=1) - 0.4 * np.eye(n, k=-1)
        if n > 1:
            a[0, 0] = 0.3  # not stable without control
        m = max(1, n // 2)
        b = np.zeros((n, m))
        for j in range(m):
            b[2 * j, j] = 1.0
        weights = [0.5 + 0.2 * j for j in range(m)]
        pull, push = a.tolist(), b.tolist()
        # The Riccati equation from the stable subspace of the Hamiltonian matrix.
        both = np.block(
            [[a, -b @ np.diag(1 / np.array(weights)) @ b.T], [-np.eye(n), -a.T]]
        )
        w, v = np.linalg.eig(both)
        stable = v[:, w.real < 0]
        value = (stable[n:] @ np.linalg.inv(stable[:n])).real
        start = time.perf_counter()
        with use_backend("numpy"):
            found = solve_tensor_feedback(
                lambda x, a=pull: [
                    sum(c * v for c, v in zip(row, x, strict=True)) for row in a
                ],
                lambda x, b=push: b,
                lambda x: sum(v * v for v in x),
                weights,
                [(-1.0, 1.0)] * n,
                start=lambda x, m=m: [-x[0], *([0.0] * (m - 1))],
                degree=2,
                tolerance=1e-9,
            )
            points = np.random.default_rng(1).uniform(-1, 1, (50, n))
            error = max(abs(found.value(x) / (x @ value @ x) - 1.0) for x in points)
        good = bool(found.converged and error <= 1e-6)
        met = met and good
        rows.append(
            {
                "states": n,
                "relative_error_of_the_value": float(error),
                "residual": found.residual,
                "steps": found.iterations,
                "seconds": time.perf_counter() - start,
                "met": good,
            }
        )
    return met, {"rows": rows}


def calculus(share: float) -> Outcome:
    """Compare curvatures with closed forms and check identities in fractions."""
    del share
    errors: dict[str, float] = {}

    def sphere(x: Any, n: int, radius: float) -> list[list[Any]]:
        """Return the metric of a sphere in angles."""
        rows = [[0.0] * n for _ in range(n)]
        factor: Any = radius**2
        for k in range(n):
            rows[k][k] = factor
            factor = factor * admath.sin(x[k]) ** 2
        return rows

    rng = random.Random(6)
    for n in (2, 3, 4):
        names = tuple(f"a{k}" for k in range(n))
        ball = Metric(Chart(f"S{n}", names), lambda x, n=n: sphere(x, n, 1.7))
        half = Metric(
            Chart(f"H{n}", names),
            lambda x, n=n: [
                [1.0 / x[-1] ** 2 if i == j else 0.0 for j in range(n)]
                for i in range(n)
            ],
        )
        for name, metric, exact in (
            (f"sphere {n}", ball, n * (n - 1) / 1.7**2),
            (f"hyperbolic space {n}", half, -float(n * (n - 1))),
        ):
            for _ in range(5):
                point = tuple(rng.uniform(0.4, 1.4) for _ in range(n))
                value = metric.scalar_curvature.at(point).components[0]
                errors[name] = max(errors.get(name, 0.0), abs(value / exact - 1.0))
    # The rotating black hole with u = cos(theta), once in fractions and once in floats.
    spin = Fraction(3, 5)

    def kerr(x: Any) -> list[list[Any]]:
        """Return the metric of Kerr with mass one."""
        _, r, u, _ = x
        s = 1 - u * u
        sigma = r * r + spin**2 * u * u
        delta = r * r - 2 * r + spin**2
        cross = -2 * spin * r * s / sigma
        last = (r * r + spin**2 + 2 * spin**2 * r * s / sigma) * s
        return [
            [-(1 - 2 * r / sigma), 0, 0, cross],
            [0, sigma / delta, 0, 0],
            [0, 0, sigma / s, 0],
            [cross, 0, 0, last],
        ]

    hole = Metric(Chart("Kerr", ("t", "r", "u", "phi")), kerr)
    exact_point = (Fraction(0), Fraction(5), Fraction(1, 3), Fraction(0))
    zero = set(hole.ricci.at(exact_point).components) == {0}

    def square(point: Any) -> Any:
        """Return the Kretschmann scalar."""
        low = hole.lowered(hole.riemann.at(point), 0)
        high = low
        for k in range(4):
            high = hole.raised(high, k)
        return sum(a * b for a, b in zip(low.components, high.components, strict=True))

    def closed(r: Any, u: Any) -> Any:
        """Return its closed form."""
        c = spin**2 * u * u
        return 48 * (r * r - c) * ((r * r + c) ** 2 - 16 * r * r * c) / (r * r + c) ** 6

    same = square(exact_point) == closed(exact_point[1], exact_point[2])
    for _ in range(5):
        r, u = rng.uniform(3.0, 9.0), rng.uniform(-0.9, 0.9)
        value = square((0.0, r, u, 0.0))
        found = abs(value - closed(r, u)) / (48 / r**6)
        errors["Kerr"] = max(errors.get("Kerr", 0.0), float(found))
        ricci = max(map(abs, hole.ricci.at((0.0, r, u, 0.0)).components))
        errors["Kerr, Ricci tensor"] = max(errors.get("Kerr, Ricci tensor", 0.0), ricci)
    broken = 0
    for n in (2, 3):
        parts = {
            (i, j): [Fraction(rng.randint(-3, 3), 8) for _ in range(2 * n)]
            for i in range(n)
            for j in range(i, n)
        }

        def bumpy(x: Any, n: int = n, parts: dict = parts) -> list[list[Any]]:
            """Return a metric with random quadratic entries."""
            rows = [[Fraction(0)] * n for _ in range(n)]
            for (i, j), c in parts.items():
                entry = 4 if i == j else Fraction(1, 5)
                for k in range(n):
                    entry = entry + c[k] * x[k] + c[n + k] * x[k] * x[k]
                rows[i][j] = rows[j][i] = entry
            return rows

        metric = Metric(Chart(f"q{n}", tuple("abc"[:n])), bumpy)
        point = tuple(Fraction(rng.randint(-2, 2), 7) for _ in range(n))
        low = metric.lowered(metric.riemann.at(point), 0)
        slope = metric.covariant_derivative(metric.field_lowered(metric.riemann, 0)).at(
            point
        )
        for i, j, k, m in itertools.product(range(n), repeat=4):
            broken += low[i, j, k, m] + low[i, k, m, j] + low[i, m, j, k] != 0
            for p in range(n):
                cyclic = (
                    slope[i, j, k, m, p] + slope[i, j, m, p, k] + slope[i, j, p, k, m]
                )
                broken += cyclic != 0
    top = max(errors.values())
    return top <= 1e-10 and zero and same and broken == 0, {
        "largest_relative_error": errors,
        "ricci_tensor_of_kerr_is_zero_in_fractions": zero,
        "kretschmann_scalar_equal_in_fractions": same,
        "broken_bianchi_identities_in_fractions": broken,
    }


CLASSES: dict[str, tuple[str, Callable[[float], Outcome]]] = {
    "truncation": ("Truncation", truncation),
    "operators": ("Operator algebra", operators),
    "honesty": ("Solvers: honesty", honesty),
    "accuracy": ("Solvers: accuracy", accuracy),
    "timing": ("Solvers: time", timing),
    "inverse": ("Inverse of Kronecker sums", inverse),
    "completion": ("Completion", completion),
    "low_rank_dynamics": ("Low-rank dynamics", low_rank_dynamics),
    "derivatives": ("Derivatives", derivatives),
    "densities": ("Densities", densities),
    "elliptic": ("Elliptic equations", elliptic),
    "fokker_planck": ("Fokker-Planck", fokker_planck),
    "feedback": ("Hamilton-Jacobi-Bellman", feedback),
    "calculus": ("Tensor calculus", calculus),
}


def plain(value: Any) -> Any:
    """Return numbers that JSON can hold."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(f"{float(value):.6g}")
    return value


def main(argv: list[str]) -> int:
    """Run the classes and write the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=sorted(CLASSES), default=None)
    parser.add_argument("--share", type=float, default=1.0, help="part of the cases")
    parser.add_argument("--json", type=Path, default=RESULTS)
    options = parser.parse_args(argv)
    if not 0.0 < options.share <= 1.0:
        parser.error("--share must be above 0 and at most 1")
    stored = {}
    if options.json.is_file():
        stored = json.loads(options.json.read_text(encoding="utf-8"))
    classes = dict(stored.get("classes", {}))
    for name in options.only or CLASSES:
        title, run = CLASSES[name]
        start = time.perf_counter()
        met, numbers = run(options.share)
        seconds = time.perf_counter() - start
        classes[name] = {
            "title": title,
            "met": bool(met),
            "share": options.share,
            "seconds": round(seconds, 1),
            "numbers": plain(numbers),
        }
        print(f"{title}: {'met' if met else 'MISSED'} ({seconds:.0f} s)", flush=True)
        result = {
            "schema": "uncertis-tensor-targets/1",
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "machine": platform.machine(),
                "cores": os.cpu_count(),
                "threads": os.environ.get("OPENBLAS_NUM_THREADS", "not set"),
            },
            "classes": {k: classes[k] for k in CLASSES if k in classes},
        }
        options.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, indent=1) + "\n"
        options.json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
