"""Integrated case B2: constrained design of a serial elastic bar.

Usage (from the repository root; standard library only)::

    python benchmarks/case_b2_elastic_bar.py --profile full   # writes the JSON
    python benchmarks/case_b2_elastic_bar.py --profile smoke  # reduced, no file
    python benchmarks/case_b2_elastic_bar.py --output PATH

A bar of ``n`` elements in series, element ``i`` of length ``h_i``, modulus
``E_i`` and cross-section ``a_i``, is fixed at one end and loaded by an axial
force ``F`` at the other. The design variables are the areas, the compliance
is ``C(a) = F^2 sum_i h_i / (E_i a_i)`` and the problem is

    min C(a)  subject to  a_i >= a_min,  sum_i h_i a_i <= V.

The study has four parts.

1. Deterministic design. The KKT solution is derived in ADR-0434 (free
   coordinates ``a_i`` proportional to ``1 / sqrt(E_i)``, the lower bound
   active on the stiffest elements) and computed here in exact rational
   arithmetic for moduli that are perfect squares of rationals. The primal-dual
   interior-point solver ``uncertis.numerics.optimize.minimize_interior_point``
   is compared with it: design, multipliers, active bounds, complementarity,
   feasibility. A quadratic-programming model of the problem at the solution,
   solved by ``solve_convex_qp``, returns the zero step and the same
   multipliers. The problem is convex (each ``1 / a_i`` is convex on ``a_i > 0``,
   the constraints are affine), so a KKT point is a global minimizer.
2. Assembly and derivatives. The compliance is computed from the sparse
   stiffness matrix (``assemble_bar_stiffness``, ``sparse_cholesky``) and
   compared with the direct formula; the gradient (adjoint) and Hessian-vector
   products (two solves) are compared with the exact formulas
   ``-F^2 h_i / (E_i a_i^2)`` and ``2 F^2 h_i / (E_i a_i^3)``, up to ``n = 10^4``.
3. Uncertain modulus. ``E_i`` is multiplied by an independent lognormal factor
   with mean one and spread ``sigma_i``. The deterministic design (nominal
   moduli), the sample-average design (closed form) and a conditional value-at-risk
   design (Rockafellar-Uryasev form solved by the interior-point method) are
   built on training scenarios and evaluated on a test sample drawn from an
   independent stream, over independent training replicates.
4. Report. The JSON file has the shared layout of the integrated cases.

All quantities are in one consistent unit system: with lengths in m, forces in
N and moduli in Pa the areas are in m^2, the volume in m^3 and the compliance in
J. The numbers are small round values, not data of a structure. The bar is a
generic one-dimensional example: nothing here validates a three-dimensional
finite-element model or a material model.

Nothing here is part of ``benchmarks/run.py``; timings describe one machine
and one run, and values drawn from the pseudo-random streams are reproducible
only up to the platform's mathematical library.

References:
    [EQ-LINALG-SPARSE-004], [EQ-OPT-NLP-001], [EQ-OPT-NLP-002],
    [EQ-OPT-QP-002], [EQ-RISK-CVAROPT-001], [REF-NOCEDAL-WRIGHT-2006],
    [REF-ROCKAFELLAR-URYASEV-2000].

"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uncertis.core import RandomStream  # noqa: E402
from uncertis.engineering.risk import cvar_representation  # noqa: E402
from uncertis.numerics.linalg import (  # noqa: E402
    assemble_bar_stiffness,
    sparse_cholesky,
)
from uncertis.numerics.optimize import (  # noqa: E402
    ConstraintBlock,
    NonlinearProblem,
    check_problem_derivatives,
    minimize_interior_point,
    solve_convex_qp,
)

SCHEMA_VERSION = 1
MODEL_VERSION = "b2-serial-bar-v1"
DUAL_BOUND_ITERATIONS = 2000
DEFAULT_OUTPUT = ROOT / "benchmarks" / "results" / "case_b2_elastic_bar.json"
COMMAND = (
    "python benchmarks/case_b2_elastic_bar.py --profile full "
    "--output benchmarks/results/case_b2_elastic_bar.json"
)
SMOKE_COMMAND = "python benchmarks/case_b2_elastic_bar.py --profile smoke"

ROOT_SEED = 20261205
IPM_TOLERANCE = 1e-9
IPM_MAX_ITERATIONS = 200

Number = Fraction | float


# ---------------------------------------------------------------------------
# Exact solution of the deterministic design (derived in ADR-0434)
# ---------------------------------------------------------------------------


def rational_sqrt(value: Fraction) -> Fraction:
    """Return the exact rational square root of ``value``.

    Args:
        value: A non-negative fraction that is a square of a fraction.

    Returns:
        ``r`` with ``r * r == value``.

    Raises:
        ValueError: If ``value`` is negative or not a rational square.

    References:
        No mathematical equation is evaluated beyond an exact integer square root.

    """
    if value < 0:
        raise ValueError("negative modulus")
    num, den = value.numerator, value.denominator
    rn, rd = math.isqrt(num), math.isqrt(den)
    if rn * rn != num or rd * rd != den:
        raise ValueError(f"{value} is not a square of a rational number")
    return Fraction(rn, rd)


def water_filling(
    h: Sequence[Number],
    modulus: Sequence[Number],
    force: Number,
    a_min: Number,
    volume: Number,
    sqrt: Callable[[Number], Number],
) -> dict[str, object]:
    """Return the KKT solution of the bar design (closed form, ADR-0434).

    With ``r_i = sqrt(E_i)`` the stationarity condition on a free coordinate
    gives ``a_i = s / r_i`` with ``s = F / sqrt(nu)``. The elements are sorted by
    ``r_i`` decreasing; the first ``k`` are held at ``a_min``, and the smallest
    ``k`` for which ``s = (V - a_min sum_bounded h) / sum_free h_i / r_i`` keeps
    every free ``a_i`` at or above ``a_min`` is the answer.

    Args:
        h: Element lengths (positive).
        modulus: Element moduli (positive).
        force: Axial force (nonzero).
        a_min: Lower bound of the areas (positive).
        volume: Volume bound ``V`` with ``a_min sum h <= V``.
        sqrt: Square root of the arithmetic in use (exact or float).

    Returns:
        A dictionary with ``a``, ``nu`` (volume multiplier), ``mu`` (multipliers
        of the lower bounds), ``bounded`` (indices at ``a_min``) and
        ``compliance``. When ``a_min sum h >= V`` in the arithmetic in use, or
        when rounding leaves no free element at ``k = n - 1`` (``V`` within
        rounding of ``a_min sum h``), every area is ``a_min``, the multipliers
        are not unique and ``nu`` is ``None``.

    Raises:
        ValueError: If ``a_min sum h > V`` (no feasible design).

    References:
        ADR-0434 section 1 (derived there); [REF-NOCEDAL-WRIGHT-2006] for the
        KKT conditions.

    """
    n = len(h)
    total = sum(h)
    if a_min * total > volume:
        raise ValueError("a_min * sum(h) exceeds the volume: infeasible")
    root = [sqrt(e) for e in modulus]
    order = sorted(range(n), key=lambda i: -root[i])
    f2 = force * force

    def saturated() -> dict[str, object]:
        """Return the one-point design ``a = a_min`` (no unique multipliers)."""
        return {
            "a": [a_min] * n,
            "nu": None,
            "mu": None,
            "bounded": tuple(range(n)),
            "compliance": f2 * sum(h[i] / (modulus[i] * a_min) for i in range(n)),
        }

    if a_min * total >= volume:
        return saturated()
    for k in range(n):
        bounded, free = order[:k], order[k:]
        s = (volume - a_min * sum(h[i] for i in bounded)) / sum(
            h[i] / root[i] for i in free
        )
        if s >= a_min * root[free[0]]:
            areas = [a_min] * n
            for i in free:
                areas[i] = s / root[i]
            nu = f2 / (s * s)
            mu = [nu - nu] * n
            for i in bounded:
                mu[i] = h[i] * (nu - f2 / (modulus[i] * a_min * a_min))
            compliance = f2 * sum(h[i] / (modulus[i] * areas[i]) for i in range(n))
            return {
                "a": areas,
                "nu": nu,
                "mu": mu,
                "bounded": tuple(sorted(bounded)),
                "compliance": compliance,
            }
    # In exact arithmetic k = n - 1 always qualifies when a_min sum h < V. Here
    # rounding made V - a_min sum h smaller than the rounding level of the
    # last free area: the volume is saturated to working precision, so the
    # design is the one-point design and the multipliers are not unique.
    return saturated()


def kkt_violations(
    h: Sequence[Number],
    modulus: Sequence[Number],
    force: Number,
    a_min: Number,
    volume: Number,
    areas: Sequence[Number],
    nu: Number,
    mu: Sequence[Number],
) -> dict[str, Number]:
    """Return the KKT violations of ``(a, nu, mu)`` (all zero for the solution).

    The Lagrangian is ``C(a) + nu (sum h a - V) + sum mu_i (a_min - a_i)``.

    Args:
        h: Element lengths.
        modulus: Element moduli.
        force: Axial force.
        a_min: Lower bound.
        volume: Volume bound.
        areas: Candidate design.
        nu: Candidate multiplier of the volume row.
        mu: Candidate multipliers of the lower bounds.

    Returns:
        Largest violation of stationarity, primal feasibility, dual sign and
        complementarity, in the arithmetic of the inputs.

    References:
        ADR-0434 section 1; [REF-NOCEDAL-WRIGHT-2006].

    """
    n = len(h)
    f2 = force * force
    used = sum(h[i] * areas[i] for i in range(n))
    zero = used - used
    stationarity = max(
        abs(-f2 * h[i] / (modulus[i] * areas[i] ** 2) + nu * h[i] - mu[i])
        for i in range(n)
    )
    primal = max(
        max(zero, used - volume),
        max(max(zero, a_min - areas[i]) for i in range(n)),
    )
    dual = max(max(zero, -nu), max(max(zero, -mu[i]) for i in range(n)))
    comp = max(
        abs(nu * (used - volume)),
        max(abs(mu[i] * (areas[i] - a_min)) for i in range(n)),
    )
    return {
        "stationarity": stationarity,
        "primal_feasibility": primal,
        "dual_sign": dual,
        "complementarity": comp,
    }


# ---------------------------------------------------------------------------
# Direct formulas and the sparse assembled route
# ---------------------------------------------------------------------------


def compliance_direct(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    areas: Sequence[float],
) -> float:
    """Return ``F^2 sum h_i / (E_i a_i)`` (the series-bar formula).

    References:
        ADR-0434 section 1 (series-bar formula, derived there).

    """
    return math.fsum(
        force * force * hi / (ei * ai)
        for hi, ei, ai in zip(h, modulus, areas, strict=True)
    )


def gradient_direct(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    areas: Sequence[float],
) -> list[float]:
    """Return ``-F^2 h_i / (E_i a_i^2)``.

    References:
        ADR-0434 section 2 (derived there).

    """
    return [
        -force * force * hi / (ei * ai * ai)
        for hi, ei, ai in zip(h, modulus, areas, strict=True)
    ]


def hessian_diagonal_direct(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    areas: Sequence[float],
) -> list[float]:
    """Return the diagonal ``2 F^2 h_i / (E_i a_i^3)`` of the Hessian.

    References:
        ADR-0434 section 2 (derived there).

    """
    return [
        2.0 * force * force * hi / (ei * ai**3)
        for hi, ei, ai in zip(h, modulus, areas, strict=True)
    ]


class AssembledBar:
    """Sparse stiffness model of the bar: state, gradient and Hessian products.

    The element stiffness is ``E_i a_i / h_i``; node 0 is fixed and the load
    ``F`` acts on the last node. ``C = F u_n`` with ``K u = f``. With
    ``K = sum_i a_i c_i b_i b_i'`` (``c_i = E_i / h_i``, ``b_i`` the element
    difference vector) the adjoint gradient is ``-c_i (b_i' u)^2`` and the
    Hessian-vector product ``2 (K_i u)' K^{-1} (sum_j v_j K_j u)`` needs one
    more solve with the factor of ``K``; neither uses the diagonal structure of
    the series bar.

    Args:
        h: Element lengths.
        modulus: Element moduli.
        force: End load.
        areas: Cross-sections.
        ordering: Ordering of ``sparse_cholesky``.

    Raises:
        ValueError: If the factorization is refused.

    References:
        [EQ-LINALG-SPARSE-004], ADR-0434 section 2.

    """

    def __init__(
        self,
        h: Sequence[float],
        modulus: Sequence[float],
        force: float,
        areas: Sequence[float],
        ordering: str = "rcm",
    ) -> None:
        """Assemble and factor the stiffness matrix.

        References:
            [EQ-LINALG-SPARSE-004], ADR-0434 section 2.

        """
        n = len(h)
        self.n = n
        self.h = tuple(h)
        self.modulus = tuple(modulus)
        self.force = force
        self.areas = tuple(areas)
        stiffness = [e * a / hi for e, a, hi in zip(modulus, areas, h, strict=True)]
        assembled = assemble_bar_stiffness(
            n + 1, [(e, e + 1) for e in range(n)], stiffness, fixed=(0,)
        )
        self.matrix = assembled.matrix
        self.factor = sparse_cholesky(self.matrix, ordering)
        if not self.factor.converged:
            raise ValueError(f"stiffness factorization refused: {self.factor.status}")
        load = [0.0] * n
        load[-1] = force
        self.load = load
        self.u = self.factor.solve(load)
        self.solves = 1

    def _jump(self, vector: Sequence[float], element: int) -> float:
        """Return ``b_e' v`` with the fixed node 0 carrying zero.

        References:
            [EQ-LINALG-SPARSE-004], ADR-0434 section 2.

        """
        left = vector[element - 1] if element >= 1 else 0.0
        return vector[element] - left

    def compliance(self) -> float:
        """Return ``f' u``.

        References:
            [EQ-LINALG-SPARSE-004], ADR-0434 section 2.

        """
        return math.fsum(f * x for f, x in zip(self.load, self.u, strict=True))

    def gradient(self) -> list[float]:
        """Return ``-(E_i / h_i) (b_i' u)^2`` (adjoint; no extra solve).

        References:
            [EQ-LINALG-SPARSE-004], ADR-0434 section 2.

        """
        return [
            -self.modulus[i] / self.h[i] * self._jump(self.u, i) ** 2
            for i in range(self.n)
        ]

    def hessian_vector(self, v: Sequence[float]) -> list[float]:
        """Return ``H v`` from one more solve with the factor of ``K``.

        References:
            [EQ-LINALG-SPARSE-004], ADR-0434 section 2.

        """
        n = self.n
        c = [self.modulus[i] / self.h[i] for i in range(n)]
        du = [self._jump(self.u, i) for i in range(n)]
        # r = sum_j v_j K_j u, with K_j u = c_j (b_j'u) b_j.
        rhs = [0.0] * n
        for j in range(n):
            weight = v[j] * c[j] * du[j]
            rhs[j] += weight
            if j >= 1:
                rhs[j - 1] -= weight
        w = self.factor.solve(rhs)
        self.solves += 1
        return [2.0 * c[i] * du[i] * self._jump(w, i) for i in range(n)]


# ---------------------------------------------------------------------------
# Deterministic design problem
# ---------------------------------------------------------------------------


def design_problem(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    a_min: float,
    volume: float,
) -> NonlinearProblem:
    """Return the design problem with an exact Hessian and affine volume row.

    References:
        [EQ-OPT-NLP-001], ADR-0434 section 1.

    """
    n = len(h)
    f2 = force * force

    def objective(a: Sequence[float]) -> float:
        """Return the objective value."""
        return math.fsum(f2 * h[i] / (modulus[i] * a[i]) for i in range(n))

    def gradient(a: Sequence[float]) -> list[float]:
        """Return the gradient."""
        return [-f2 * h[i] / (modulus[i] * a[i] ** 2) for i in range(n)]

    def hessian(a: Sequence[float]) -> list[list[float]]:
        """Return the Hessian (or the weighted constraint Hessian)."""
        return [
            [
                2.0 * f2 * h[i] / (modulus[i] * a[i] ** 3) if i == j else 0.0
                for j in range(n)
            ]
            for i in range(n)
        ]

    row = [float(v) for v in h]
    block = ConstraintBlock(
        "inequality",
        1,
        lambda a: [math.fsum(row[i] * a[i] for i in range(n)) - volume],
        jacobian=lambda a: [list(row)],
        hessian=lambda a, w: [[0.0] * n for _ in range(n)],
        scale=[volume],
        linear=True,
        name="volume",
    )
    return NonlinearProblem(
        dimension=n,
        objective=objective,
        gradient=gradient,
        hessian=hessian,
        inequality=block,
        lower=[a_min] * n,
        variable_scale=[volume / sum(h)] * n,
        name="bar-compliance",
    )


def _history(result: object) -> list[dict[str, float]]:
    """Return the compact iteration history of an ``NLPResult``.

    References:
        [EQ-OPT-NLP-002].

    """
    return [
        {
            "iteration": r.iteration,
            "mu": r.mu,
            "kkt_residual": r.kkt_residual,
            "objective": r.objective,
        }
        for r in result.history
    ]


def _kkt_record(result: object) -> dict[str, float | None]:
    """Return the unscaled and scaled KKT residuals of an ``NLPResult``.

    References:
        [EQ-OPT-NLP-001].

    """
    k = result.kkt
    if k is None:
        return {}
    return {
        "stationarity": k.stationarity,
        "equality_violation": k.equality_violation,
        "inequality_violation": k.inequality_violation,
        "dual_sign_violation": k.dual_sign_violation,
        "complementarity": k.complementarity,
        "max_scaled": k.max_scaled,
    }


def ipm_summary(result: object) -> dict[str, object]:
    """Return the solver record of one interior-point run.

    References:
        [EQ-OPT-NLP-002].

    """
    r = result
    diag = r.diagnostics
    return {
        "status": r.status,
        "stop_reason": r.stop_reason,
        "converged": r.converged,
        "iterations": r.iterations,
        "accepted_steps": r.accepted_steps,
        "rejected_steps": r.rejected_steps,
        "evaluations": r.evaluations,
        "failed_evaluations": r.counts.failures,
        "objective": r.value,
        "kkt": _kkt_record(r),
        "active_inequalities": list(diag.active_inequalities) if diag else [],
        "weakly_active": list(diag.weakly_active) if diag else [],
        "licq": diag.licq if diag else None,
        "regularization_events": diag.regularization_events if diag else None,
        "history": _history(r),
    }


def qp_model_check(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    a_min: float,
    volume: float,
    point: Sequence[float],
) -> dict[str, object]:
    """Solve the quadratic model of the design problem at ``point``.

    The constraints are affine, so the model ``min g'd + d'H d / 2`` with the
    exact constraints on ``a + d`` is the sequential-quadratic-programming
    subproblem. At a KKT point of a convex problem its solution is ``d = 0``
    with the multipliers of the problem.

    Args:
        h: Element lengths.
        modulus: Element moduli.
        force: End load.
        a_min: Lower bound.
        volume: Volume bound.
        point: Expansion point.

    Returns:
        Status, step size, volume multiplier and lower-bound multipliers.

    References:
        [EQ-OPT-QP-002], ADR-0434 section 3.

    """
    n = len(h)
    g = gradient_direct(h, modulus, force, point)
    hd = hessian_diagonal_direct(h, modulus, force, point)
    hessian = [[hd[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
    rows = [list(map(float, h))] + [
        [-1.0 if j == i else 0.0 for j in range(n)] for i in range(n)
    ]
    rhs = [volume - math.fsum(h[i] * point[i] for i in range(n))] + [
        point[i] - a_min for i in range(n)
    ]
    qp = solve_convex_qp(hessian, g, None, None, rows, rhs)
    if qp.x is None or qp.inequality_multipliers is None:
        return {"status": qp.status}
    return {
        "status": qp.status,
        "step_norm_max": max(abs(v) for v in qp.x),
        "volume_multiplier": qp.inequality_multipliers[0],
        "lower_multipliers": list(qp.inequality_multipliers[1:]),
        "iterations": qp.iterations,
    }


def _fraction_text(value: Fraction | None) -> str | None:
    """Return ``"p/q"`` (or ``"p"``) for a fraction, ``None`` otherwise.

    References:
        No mathematical equation is evaluated.

    """
    return None if value is None else str(value)


def deterministic_cases() -> list[dict[str, object]]:
    """Return the data of the deterministic design cases (all rational).

    References:
        ADR-0434 section 1 (named cases).

    """
    q = Fraction
    base_h = [q(1), q(1, 2), q(2), q(1)]
    return [
        {
            "name": "uniform",
            "note": "equal moduli, no active bound: the Jensen / Cauchy-Schwarz case",
            "h": [q(1), q(2), q(1, 2), q(3, 2)],
            "E": [q(4)] * 4,
            "F": q(1),
            "a_min": q(1, 10),
            "V": q(5),
        },
        {
            "name": "nonuniform",
            "note": "moduli 1, 4, 9, 16: a_i proportional to 1/sqrt(E_i), no bound",
            "h": base_h,
            "E": [q(1), q(4), q(9), q(16)],
            "F": q(1),
            "a_min": q(1, 10),
            "V": q(3),
        },
        {
            "name": "bounds_active",
            "note": "the two stiffest elements sit at a_min",
            "h": base_h,
            "E": [q(1), q(4), q(9), q(16)],
            "F": q(1),
            "a_min": q(1, 2),
            "V": q(3),
        },
        {
            "name": "weakly_active",
            "note": "a_min equals the free value of the stiffest element: "
            "bound active with a zero multiplier",
            "h": base_h,
            "E": [q(1), q(4), q(9), q(16)],
            "F": q(1),
            "a_min": q(9, 26),
            "V": q(3),
        },
        {
            "name": "no_slack",
            "note": "a_min sum h = V: the feasible set is one point and the "
            "multipliers are not unique",
            "h": base_h,
            "E": [q(1), q(4), q(9), q(16)],
            "F": q(1),
            "a_min": q(1, 2),
            "V": q(9, 4),
        },
        {
            "name": "infeasible",
            "note": "a_min sum h > V: no design exists",
            "h": base_h,
            "E": [q(1), q(4), q(9), q(16)],
            "F": q(1),
            "a_min": q(1),
            "V": q(2),
        },
    ]


def solve_deterministic_case(case: dict[str, object]) -> dict[str, object]:
    """Solve one deterministic case exactly and with the interior-point method.

    References:
        [EQ-OPT-NLP-002], [EQ-OPT-QP-002], ADR-0434.

    """
    h_q, e_q = case["h"], case["E"]
    f_q, amin_q, v_q = case["F"], case["a_min"], case["V"]
    h = [float(v) for v in h_q]
    e = [float(v) for v in e_q]
    force, a_min, volume = float(f_q), float(amin_q), float(v_q)
    out: dict[str, object] = {
        "name": case["name"],
        "note": case["note"],
        "data": {
            "h": [str(v) for v in h_q],
            "E": [str(v) for v in e_q],
            "F": str(f_q),
            "a_min": str(amin_q),
            "V": str(v_q),
        },
    }
    try:
        exact = water_filling(h_q, e_q, f_q, amin_q, v_q, rational_sqrt)
    except ValueError as error:
        exact = None
        out["exact"] = {"feasible": False, "reason": str(error)}
    start = [0.5 * volume / sum(h)] * len(h)
    problem = design_problem(h, e, force, a_min, volume)
    ipm = minimize_interior_point(
        problem, start, tolerance=IPM_TOLERANCE, max_iterations=IPM_MAX_ITERATIONS
    )
    record = ipm_summary(ipm)
    record["x"] = list(ipm.x)
    record["volume_multiplier"] = (
        ipm.inequality_multipliers[0] if ipm.inequality_multipliers else None
    )
    record["lower_multipliers"] = list(ipm.lower_multipliers)
    out["ipm"] = record
    if exact is None:
        out["certificate"] = {
            "kind": "linear infeasibility (a_min * sum(h) > V)",
            "margin": str(amin_q * sum(h_q) - v_q),
        }
        return out
    areas_q = exact["a"]
    nu_q, mu_q = exact["nu"], exact["mu"]
    exact_record: dict[str, object] = {
        "feasible": True,
        "a": [str(v) for v in areas_q],
        "a_float": [float(v) for v in areas_q],
        "bounded": list(exact["bounded"]),
        "compliance": str(exact["compliance"]),
        "compliance_float": float(exact["compliance"]),
        "nu": _fraction_text(nu_q),
        "mu": None if mu_q is None else [str(v) for v in mu_q],
    }
    if nu_q is not None:
        viol = kkt_violations(h_q, e_q, f_q, amin_q, v_q, areas_q, nu_q, mu_q)
        exact_record["kkt_violations"] = {k: str(v) for k, v in viol.items()}
        exact_record["kkt_exact"] = all(v == 0 for v in viol.values())
    cs_bound = (
        f_q
        * f_q
        * sum(hh / rational_sqrt(ee) for hh, ee in zip(h_q, e_q, strict=True)) ** 2
        / v_q
    )
    exact_record["cauchy_schwarz_bound"] = str(cs_bound)
    exact_record["bound_tight"] = cs_bound == exact["compliance"]
    out["exact"] = exact_record
    ax = [float(v) for v in areas_q]
    record["max_abs_error_x"] = max(abs(a - b) for a, b in zip(ipm.x, ax, strict=True))
    record["objective_gap"] = ipm.value - float(exact["compliance"])
    if nu_q is not None:
        record["volume_multiplier_error"] = abs(
            record["volume_multiplier"] - float(nu_q)
        )
        record["max_lower_multiplier_error"] = max(
            abs(a - float(b)) for a, b in zip(ipm.lower_multipliers, mu_q, strict=True)
        )
    out["qp_model"] = {
        "at_exact": qp_model_check(h, e, force, a_min, volume, ax),
        "at_ipm": qp_model_check(h, e, force, a_min, volume, ipm.x),
    }
    out["global_certificate"] = (
        "convex problem (sum of 1/a_i terms on a_i > 0) with affine "
        "constraints only, so the KKT conditions are necessary without a "
        "Slater point and sufficient by convexity: the exact KKT point is "
        "the global minimizer and it is unique (strictly convex)"
        if nu_q is not None
        else "feasible set is a single point: it is the minimizer"
    )
    return out


# ---------------------------------------------------------------------------
# Assembly and derivative verification
# ---------------------------------------------------------------------------


def _rel(a: float, b: float) -> float:
    """Return ``|a - b| / max(|b|, tiny)``.

    References:
        No mathematical equation is evaluated.

    """
    return abs(a - b) / max(abs(b), 1e-300)


def derivative_study(
    n: int, seed: RandomStream, *, ordering: str = "rcm"
) -> dict[str, object]:
    """Compare the assembled bar with the direct formulas for ``n`` elements.

    References:
        [EQ-LINALG-SPARSE-004], ADR-0434 section 2.

    """
    gen = seed.child("derivative", n).generator()
    h = [1.0 / n * (0.5 + gen.random()) for _ in range(n)]
    modulus = [float(gen.choice((1, 4, 9))) for _ in range(n)]
    areas = [0.5 + gen.random() for _ in range(n)]
    force = 1.0
    start = time.perf_counter()
    bar = AssembledBar(h, modulus, force, areas, ordering)
    assemble_seconds = time.perf_counter() - start
    direct = compliance_direct(h, modulus, force, areas)
    grad_direct = gradient_direct(h, modulus, force, areas)
    grad_adjoint = bar.gradient()
    hess = hessian_diagonal_direct(h, modulus, force, areas)
    v = [gen.uniform(-1.0, 1.0) for _ in range(n)]
    hv_assembled = bar.hessian_vector(v)
    hv_direct = [hd * vi for hd, vi in zip(hess, v, strict=True)]
    scale_g = max(abs(g) for g in grad_direct)
    scale_h = max(abs(x) for x in hv_direct)
    record: dict[str, object] = {
        "n": n,
        "ordering": ordering,
        "nnz_stiffness": bar.matrix.nnz,
        "nnz_factor": bar.factor.nnz,
        "fill_in": bar.factor.fill_in,
        "factor_flops": bar.factor.flops,
        "compliance_direct": direct,
        "compliance_assembled": bar.compliance(),
        "compliance_relative_error": _rel(bar.compliance(), direct),
        "gradient_max_relative_error": max(
            abs(a - b) for a, b in zip(grad_adjoint, grad_direct, strict=True)
        )
        / scale_g,
        "hvp_max_relative_error": max(
            abs(a - b) for a, b in zip(hv_assembled, hv_direct, strict=True)
        )
        / scale_h,
        "solves": bar.solves,
        "assemble_and_factor_seconds": assemble_seconds,
    }
    return record


def callback_check(seed: RandomStream) -> dict[str, object]:
    """Compare the problem callbacks with central differences at a random point.

    References:
        [EQ-OPT-NLP-001].

    """
    gen = seed.child("callbacks").generator()
    n = 5
    h = [0.5 + gen.random() for _ in range(n)]
    modulus = [float(gen.choice((1, 4, 9))) for _ in range(n)]
    problem = design_problem(h, modulus, 1.5, 0.1, 4.0)
    point = [0.5 + gen.random() for _ in range(n)]
    check = check_problem_derivatives(problem, point, (), (0.7,))
    return {
        "gradient_error": check.gradient_error,
        "inequality_error": check.inequality_error,
        "hessian_error": check.hessian_error,
        "hessian_asymmetry": check.hessian_asymmetry,
        "ok": check.ok,
        "note": "central differences at one random point: refutes a wrong "
        "callback, does not prove a right one",
    }


# ---------------------------------------------------------------------------
# Uncertain modulus: scenario study
# ---------------------------------------------------------------------------


def sample_flexibility(
    stream: RandomStream, count: int, sigma: Sequence[float]
) -> list[list[float]]:
    """Return ``count`` rows of ``phi_i = E_i0 / E_i = exp(-sigma z + sigma^2 / 2)``.

    The modulus factor is ``m_i = exp(sigma_i z_i - sigma_i^2 / 2)`` with
    ``z_i`` independent standard normal, so ``E[m_i] = 1`` and the flexibility
    factor ``1 / m_i`` has mean ``exp(sigma_i^2)`` above one.

    References:
        ADR-0434 section 4.

    """
    gen = stream.generator()
    return [
        [math.exp(-s * gen.gauss(0.0, 1.0) + s * s / 2.0) for s in sigma]
        for _ in range(count)
    ]


def scenario_losses(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    areas: Sequence[float],
    flex: Sequence[Sequence[float]],
) -> list[float]:
    """Return the compliance of ``areas`` in every scenario.

    References:
        ADR-0434 section 4.

    """
    base = [
        force * force * hi / (ei * ai)
        for hi, ei, ai in zip(h, modulus, areas, strict=True)
    ]
    return [math.fsum(b * f for b, f in zip(base, row, strict=True)) for row in flex]


def cvar_problem(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    a_min: float,
    volume: float,
    flex: Sequence[Sequence[float]],
    alpha: float,
) -> NonlinearProblem:
    """Return the Rockafellar-Uryasev design problem for the scenarios.

    Variables ``(a_1..a_n, eta, t_1..t_S)``; objective ``eta + sum t_s /
    ((1 - alpha) S)``; rows ``C_s(a) - eta - t_s <= 0`` and the volume row;
    bounds ``a >= a_min``, ``t >= 0``.

    References:
        [EQ-RISK-CVAROPT-001], [REF-ROCKAFELLAR-URYASEV-2000].

    """
    n, count = len(h), len(flex)
    dim = n + 1 + count
    f2 = force * force
    weight = 1.0 / ((1.0 - alpha) * count)
    # coefficient of 1/a_i in scenario s: F^2 h_i phi_is / E_i
    coef = [[f2 * h[i] * row[i] / modulus[i] for i in range(n)] for row in flex]

    def objective(x: Sequence[float]) -> float:
        """Return the objective value."""
        return x[n] + weight * math.fsum(x[n + 1 :])

    def gradient(x: Sequence[float]) -> list[float]:
        """Return the gradient."""
        return [0.0] * n + [1.0] + [weight] * count

    def zero_hessian(x: Sequence[float]) -> list[list[float]]:
        """Return the zero objective Hessian."""
        return [[0.0] * dim for _ in range(dim)]

    def value(x: Sequence[float]) -> list[float]:
        """Return the constraint values."""
        rows = [
            math.fsum(coef[s][i] / x[i] for i in range(n)) - x[n] - x[n + 1 + s]
            for s in range(count)
        ]
        rows.append(math.fsum(h[i] * x[i] for i in range(n)) - volume)
        return rows

    def jacobian(x: Sequence[float]) -> list[list[float]]:
        """Return the constraint Jacobian."""
        rows = []
        for s in range(count):
            row = [-coef[s][i] / x[i] ** 2 for i in range(n)] + [-1.0]
            tail = [0.0] * count
            tail[s] = -1.0
            rows.append(row + tail)
        rows.append([float(v) for v in h] + [0.0] * (1 + count))
        return rows

    def hessian(x: Sequence[float], w: Sequence[float]) -> list[list[float]]:
        """Return the Hessian (or the weighted constraint Hessian)."""
        out = [[0.0] * dim for _ in range(dim)]
        for i in range(n):
            out[i][i] = (
                2.0 * math.fsum(w[s] * coef[s][i] for s in range(count)) / x[i] ** 3
            )
        return out

    block = ConstraintBlock(
        "inequality",
        count + 1,
        value,
        jacobian=jacobian,
        hessian=hessian,
        scale=[1.0] * count + [volume],
        name="scenario-excess-and-volume",
    )
    return NonlinearProblem(
        dimension=dim,
        objective=objective,
        gradient=gradient,
        hessian=zero_hessian,
        inequality=block,
        lower=[a_min] * n + [-math.inf] + [0.0] * count,
        variable_scale=[volume / sum(h)] * n + [1.0] * (1 + count),
        name="bar-cvar",
    )


def design_cvar(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    a_min: float,
    volume: float,
    flex: Sequence[Sequence[float]],
    alpha: float,
) -> tuple[object, list[float]]:
    """Solve the CVaR design problem and return ``(result, areas)``.

    References:
        [EQ-RISK-CVAROPT-001], [EQ-OPT-NLP-002].

    """
    n = len(h)
    a0 = [volume / sum(h)] * n
    losses = scenario_losses(h, modulus, force, a0, flex)
    eta0 = max(losses)
    x0 = [*a0, eta0, *([0.1 * eta0] * len(flex))]
    problem = cvar_problem(h, modulus, force, a_min, volume, flex, alpha)
    result = minimize_interior_point(
        problem, x0, tolerance=1e-8, max_iterations=IPM_MAX_ITERATIONS
    )
    return result, list(result.x[:n])


def design_saa_mean(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    a_min: float,
    volume: float,
    flex: Sequence[Sequence[float]],
) -> list[float]:
    """Return the sample-average (mean-compliance) design in closed form.

    The scenario mean of ``C_s(a)`` is ``F^2 sum h_i m_i / (E_i a_i)`` with
    ``m_i`` the sample mean of the flexibility factor, so the mean design is the
    deterministic design with effective modulus ``E_i / m_i`` (ADR-0434).

    References:
        ADR-0434 section 4 (derived there).

    """
    count = len(flex)
    eff = [
        modulus[i] / (math.fsum(row[i] for row in flex) / count) for i in range(len(h))
    ]
    solution = water_filling(h, eff, force, a_min, volume, math.sqrt)
    return [float(v) for v in solution["a"]]


def cvar_influence(losses: Sequence[float], alpha: float) -> tuple[float, list[float]]:
    """Return the empirical CVaR and its influence values.

    The influence value of loss ``L_j`` is ``eta + (L_j - eta)^+ / (1 - alpha)``
    with ``eta`` the lower ``alpha`` quantile; the standard deviation of these
    values divided by ``sqrt(m)`` is the large-sample Monte Carlo error of the
    empirical CVaR of ``m`` independent losses (plug-in quantile).

    Args:
        losses: Independent scenario losses.
        alpha: Level in ``(0, 1)``.

    Returns:
        The CVaR value and the list of influence values.

    References:
        [EQ-RISK-CVAROPT-001], [REF-ROCKAFELLAR-URYASEV-2000].

    """
    rep = cvar_representation(losses, alpha)
    eta = rep.eta
    scale = 1.0 / (1.0 - alpha)
    return rep.value, [eta + max(v - eta, 0.0) * scale for v in losses]


def _mcse(values: Sequence[float]) -> float:
    """Return ``sd / sqrt(m)`` of independent values.

    References:
        No mathematical equation beyond a sample standard error.

    """
    return statistics.stdev(values) / math.sqrt(len(values))


def evaluate_design(
    areas: Sequence[float],
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    flex: Sequence[Sequence[float]],
    alpha: float,
    *,
    influence: dict[str, list[float]] | None = None,
) -> dict[str, float]:
    """Return mean, CVaR and worst compliance of ``areas`` on a sample.

    Args:
        areas: Design.
        h: Element lengths.
        modulus: Nominal moduli.
        force: End load.
        flex: Scenario flexibility factors.
        alpha: CVaR level.
        influence: If given, filled with the per-scenario values of ``mean``
            (the losses) and ``cvar`` (influence values) for Monte Carlo errors.

    Returns:
        ``mean``, ``cvar`` and ``worst`` of the scenario compliances.

    References:
        [EQ-RISK-CVAROPT-001].

    """
    losses = scenario_losses(h, modulus, force, areas, flex)
    value, psi = cvar_influence(losses, alpha)
    if influence is not None:
        influence["mean"] = losses
        influence["cvar"] = psi
    return {
        "mean": math.fsum(losses) / len(losses),
        "cvar": value,
        "worst": max(losses),
    }


def cvar_dual_bound(
    h: Sequence[float],
    modulus: Sequence[float],
    force: float,
    volume: float,
    flex: Sequence[Sequence[float]],
    alpha: float,
    iterations: int = DUAL_BOUND_ITERATIONS,
) -> dict[str, object]:
    """Return a certified lower bound of the sample CVaR design problem.

    Weak duality (derived in ADR-0434): ``CVaR_alpha(C(a)) = max_q sum_s q_s
    C_s(a)`` over ``q`` in the envelope ``{0 <= q_s <= 1 / ((1 - alpha) S),
    sum q = 1}``, so for every such ``q`` the minimum of the CVaR over the
    feasible designs is at least ``min_a sum_s q_s C_s(a)``. Dropping
    ``a >= a_min`` only lowers the right side. With ``g_i(q) = F^2 sum_s q_s
    phi_is / E_i`` the weighted objective is ``sum_i h_i g_i / a_i`` and the
    Cauchy-Schwarz inequality gives the minimum over ``sum h a <= V``,
    ``(sum_i h_i sqrt(g_i))^2 / V``. The bound is concave in ``q`` through
    ``f(q) = sum_i h_i sqrt(g_i)``; it is raised by Frank-Wolfe steps whose
    linear step puts the mass on the scenarios with the largest gradient. Every
    iterate is feasible, so every value is a valid bound and the best one is
    returned.

    Args:
        h: Element lengths.
        modulus: Nominal moduli.
        force: End load.
        volume: Volume bound ``V``.
        flex: Scenario flexibility factors (rows are scenarios).
        alpha: CVaR level.
        iterations: Frank-Wolfe steps.

    Returns:
        ``lower_bound``, the weights ``q`` and the number of steps.

    References:
        [EQ-RISK-CVAROPT-001], [REF-ROCKAFELLAR-URYASEV-2000], ADR-0434
        section 5.

    """
    count, n = len(flex), len(h)
    cap = 1.0 / ((1.0 - alpha) * count)
    unit = [[force * force * row[i] / modulus[i] for i in range(n)] for row in flex]

    def value(q: Sequence[float]) -> float:
        """Return ``f(q) = sum_i h_i sqrt(g_i(q))``."""
        return math.fsum(
            h[i] * math.sqrt(math.fsum(q[s] * unit[s][i] for s in range(count)))
            for i in range(n)
        )

    q = [1.0 / count] * count
    best_q, best = list(q), value(q)
    for t in range(iterations):
        g = [math.fsum(q[s] * unit[s][i] for s in range(count)) for i in range(n)]
        grad = [
            math.fsum(h[i] * unit[s][i] / (2.0 * math.sqrt(g[i])) for i in range(n))
            for s in range(count)
        ]
        target = [0.0] * count
        left = 1.0
        for s in sorted(range(count), key=lambda j: -grad[j]):
            take = min(cap, left)
            target[s] = take
            left -= take
            if left <= 1e-15:
                break
        step = 2.0 / (t + 2.0)
        q = [(1.0 - step) * a + step * b for a, b in zip(q, target, strict=True)]
        v = value(q)
        if v > best:
            best, best_q = v, list(q)
    return {
        "lower_bound": best * best / volume,
        "q": best_q,
        "iterations": iterations,
        "bound_note": "valid for the training-sample CVaR problem; a_min dropped",
    }


def _summary(values: Sequence[float]) -> dict[str, float]:
    """Return mean, standard deviation and standard error of ``values``.

    References:
        No mathematical equation beyond a sample mean and standard error.

    """
    mean = math.fsum(values) / len(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": mean, "sd": sd, "se": sd / math.sqrt(len(values))}


def uncertainty_study(
    config: dict[str, object], root: RandomStream
) -> dict[str, object]:
    """Run the scenario study of the deterministic, mean and CVaR designs.

    Args:
        config: Bar data, sample sizes and level (see ``full_config``).
        root: Root stream; ``train/<r>`` and ``test`` are independent children.

    Returns:
        A record with the per-replicate test losses, paired differences and the
        solver evidence of the first replicate.

    References:
        [EQ-RISK-CVAROPT-001], ADR-0434 section 4.

    """
    h = list(config["h"])
    modulus = list(config["E"])
    sigma = list(config["sigma"])
    force, a_min, volume = config["F"], config["a_min"], config["V"]
    alpha = config["alpha"]
    n_train, n_test, replicates = (
        config["n_train"],
        config["n_test"],
        config["replicates"],
    )
    test_flex = sample_flexibility(root.child("test"), n_test, sigma)
    nominal = water_filling(h, modulus, force, a_min, volume, math.sqrt)
    det_areas = [float(v) for v in nominal["a"]]
    det_inf: dict[str, list[float]] = {}
    det_test = evaluate_design(
        det_areas, h, modulus, force, test_flex, alpha, influence=det_inf
    )
    rows: list[dict[str, object]] = []
    excluded = 0
    first_evidence: dict[str, object] | None = None
    timing_cvar = 0.0
    for r in range(replicates):
        train = sample_flexibility(root.child("train", r), n_train, sigma)
        saa = design_saa_mean(h, modulus, force, a_min, volume, train)
        start = time.perf_counter()
        result, cvar_areas = design_cvar(h, modulus, force, a_min, volume, train, alpha)
        timing_cvar += time.perf_counter() - start
        converged = bool(result.converged)
        saa_inf: dict[str, list[float]] = {}
        cvar_inf: dict[str, list[float]] = {}
        test_saa = evaluate_design(
            saa, h, modulus, force, test_flex, alpha, influence=saa_inf
        )
        test_cvar = evaluate_design(
            cvar_areas, h, modulus, force, test_flex, alpha, influence=cvar_inf
        )
        infl = {"deterministic": det_inf, "saa_mean": saa_inf, "cvar": cvar_inf}
        mcse = {
            "single": {
                name: {k: _mcse(v[k]) for k in ("cvar", "mean")}
                for name, v in infl.items()
            },
            "paired": {
                f"{a}_minus_{b}": {
                    k: _mcse(
                        [x - y for x, y in zip(infl[a][k], infl[b][k], strict=True)]
                    )
                    for k in ("cvar", "mean")
                }
                for a, b in (
                    ("cvar", "deterministic"),
                    ("cvar", "saa_mean"),
                    ("saa_mean", "deterministic"),
                    ("saa_mean", "cvar"),
                )
            },
        }
        train_cvar = evaluate_design(cvar_areas, h, modulus, force, train, alpha)
        dual = cvar_dual_bound(h, modulus, force, volume, train, alpha)
        record: dict[str, object] = {
            "replicate": r,
            "cvar_ipm_status": result.status,
            "areas": {"deterministic": det_areas, "saa_mean": saa, "cvar": cvar_areas},
            "train": {
                "deterministic": evaluate_design(
                    det_areas, h, modulus, force, train, alpha
                ),
                "saa_mean": evaluate_design(saa, h, modulus, force, train, alpha),
                "cvar": evaluate_design(cvar_areas, h, modulus, force, train, alpha),
            },
            "test": {
                "deterministic": det_test,
                "saa_mean": test_saa,
                "cvar": test_cvar,
            },
            "test_sample_mcse": mcse,
            "dual_bound": {
                "lower_bound": dual["lower_bound"],
                "certified_gap": train_cvar["cvar"] - dual["lower_bound"],
                "relative_gap": (train_cvar["cvar"] - dual["lower_bound"])
                / train_cvar["cvar"],
                "iterations": dual["iterations"],
                "q": dual["q"],
            },
            "ipm_objective": result.value,
        }
        if not converged:
            excluded += 1
        rows.append(record)
        if first_evidence is None:
            rep = cvar_representation(
                scenario_losses(h, modulus, force, cvar_areas, train), alpha
            )
            ev = ipm_summary(result)
            ev["ru_objective"] = result.value
            ev["cvar_of_returned_design"] = rep.value
            ev["ru_gap"] = abs(result.value - rep.value)
            ev["volume_used"] = math.fsum(
                hi * ai for hi, ai in zip(h, cvar_areas, strict=True)
            )
            ev["active_lower_bounds"] = [
                i for i, a in enumerate(cvar_areas) if a <= a_min * (1 + 1e-6)
            ]
            first_evidence = ev
    good = [row for row in rows if row["cvar_ipm_status"] == "converged"]

    def paired(kind: str, left: str, right: str) -> dict[str, float]:
        """Return the paired summary with the test-sample error beside the se."""
        diffs = [row["test"][left][kind] - row["test"][right][kind] for row in good]
        out = _summary(diffs)
        out["replicates_left_lower"] = float(sum(1 for d in diffs if d < 0))
        key = f"{left}_minus_{right}"
        out["test_sample_mcse"] = math.fsum(
            row["test_sample_mcse"]["paired"][key][kind] for row in good
        ) / len(good)
        out["se_combined"] = math.hypot(out["se"], out["test_sample_mcse"])
        return out

    def level(name: str, kind: str) -> dict[str, float]:
        """Return a level summary with the test-sample error beside the se."""
        out = _summary([row["test"][name][kind] for row in good])
        out["test_sample_mcse"] = math.fsum(
            row["test_sample_mcse"]["single"][name][kind] for row in good
        ) / len(good)
        out["se_combined"] = math.hypot(out["se"], out["test_sample_mcse"])
        return out

    summary = {
        "se_note": "se: spread over training replicates, conditional on the "
        "one shared test sample; test_sample_mcse: Monte Carlo error of that "
        "sample (influence-function estimate, shared by all replicates, so it "
        "does not average out); se_combined: their root sum of squares",
        "test_cvar": {
            name: level(name, "cvar") for name in ("deterministic", "saa_mean", "cvar")
        },
        "test_mean": {
            name: level(name, "mean") for name in ("deterministic", "saa_mean", "cvar")
        },
        "dual_bound_certified_gap": {
            "max": max(row["dual_bound"]["certified_gap"] for row in good),
            "min": min(row["dual_bound"]["certified_gap"] for row in good),
            "max_relative": max(row["dual_bound"]["relative_gap"] for row in good),
        },
        "paired_test_cvar_cvar_minus_deterministic": paired(
            "cvar", "cvar", "deterministic"
        ),
        "paired_test_cvar_cvar_minus_saa_mean": paired("cvar", "cvar", "saa_mean"),
        "paired_test_cvar_saa_mean_minus_deterministic": paired(
            "cvar", "saa_mean", "deterministic"
        ),
        "paired_test_mean_saa_mean_minus_cvar": paired("mean", "saa_mean", "cvar"),
        "training_optimism_cvar_design": _summary(
            [row["test"]["cvar"]["cvar"] - row["train"]["cvar"]["cvar"] for row in good]
        ),
        "relative_gain_cvar_vs_deterministic": (
            -sum(
                row["test"]["cvar"]["cvar"] - row["test"]["deterministic"]["cvar"]
                for row in good
            )
            / sum(row["test"]["deterministic"]["cvar"] for row in good)
        ),
        "relative_gain_cvar_vs_saa_mean": (
            -sum(
                row["test"]["cvar"]["cvar"] - row["test"]["saa_mean"]["cvar"]
                for row in good
            )
            / sum(row["test"]["saa_mean"]["cvar"] for row in good)
        ),
    }
    return {
        "config": {k: v for k, v in config.items()},
        "converged_replicates": len(good),
        "excluded_replicates": excluded,
        "replicates": rows,
        "summary": summary,
        "first_replicate_solver_evidence": first_evidence,
        "cvar_design_seconds_total": timing_cvar,
    }


def study_config(*, smoke: bool) -> dict[str, object]:
    """Return the configuration of the uncertainty study.

    References:
        ADR-0434 section 4.

    """
    return {
        "h": [1.0] * 6,
        "E": [4.0] * 6,
        "sigma": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
        "F": 1.0,
        "a_min": 0.2,
        "V": 6.0,
        "alpha": 0.8,
        "n_train": 12 if smoke else 40,
        "n_test": 400 if smoke else 20000,
        "replicates": 2 if smoke else 20,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def build_report(*, smoke: bool = False) -> dict[str, object]:
    """Run every part of the study and return the report dictionary.

    References:
        ADR-0434 section 6.

    """
    root = RandomStream(ROOT_SEED)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    cases = [solve_deterministic_case(c) for c in deterministic_cases()]
    timings["deterministic_cases"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sizes = (10, 100, 1000) if smoke else (10, 100, 1000, 10000)
    derivative = [derivative_study(n, root) for n in sizes]
    timings["derivative_study"] = time.perf_counter() - t0
    callbacks = callback_check(root)
    t0 = time.perf_counter()
    config = study_config(smoke=smoke)
    study = uncertainty_study(config, root)
    timings["uncertainty_study"] = time.perf_counter() - t0
    command = SMOKE_COMMAND if smoke else COMMAND
    first = study["first_replicate_solver_evidence"]
    return {
        "schema_version": SCHEMA_VERSION,
        "case": "B2-elastic-bar",
        "profile": "smoke" if smoke else "full",
        "title": "Constrained design of a serial elastic bar",
        "command": command,
        "problem_definition": {
            "variables": "cross-sections a_i, i = 1..n",
            "objective": "compliance C(a) = F^2 sum_i h_i / (E_i a_i)",
            "constraints": "a_i >= a_min; sum_i h_i a_i <= V",
            "convexity": "convex in a on a > 0; all constraints affine, so the "
            "KKT conditions are necessary without a Slater point",
            "closed_form": "free a_i = s / sqrt(E_i), nu = F^2 / s^2, "
            "mu_i = h_i (nu - F^2 / (E_i a_min^2)) on the bounded set "
            "(ADR-0434)",
            "uncertain_modulus": "E_i multiplied by exp(sigma_i z - sigma_i^2 / 2)",
        },
        "units": {
            "length": "m",
            "force": "N",
            "modulus": "Pa",
            "area": "m^2",
            "volume": "m^3",
            "compliance": "J",
            "note": "round illustrative values, not a structure",
        },
        "assumptions": [
            "serial one-dimensional bar, fixed at node 0, point load at the tip",
            "linear elasticity, small displacements, areas constant per element",
            "moduli and loads are exact in the deterministic cases; in the "
            "scenario study only the moduli are random, independent across "
            "elements, lognormal with mean one",
            "no claim about three-dimensional finite elements or a material model",
        ],
        "derivative_provider": {
            "objective": "exact formulas (gradient, diagonal Hessian) as "
            "callbacks; verified against the sparse-assembled adjoint gradient "
            "and the assembled Hessian-vector product",
            "cvar_problem": "exact Jacobian and weighted Hessian callbacks",
            "finite_differences": "only in the one-point callback check",
        },
        "backend": {
            "implementation": "pure Python reference backend of uncertis",
            "python": platform.python_version(),
            "platform": platform.platform(),
            "optional_packages": "none used",
        },
        "optimizer_settings": {
            "solver": "uncertis.numerics.optimize.minimize_interior_point",
            "tolerance_deterministic": IPM_TOLERANCE,
            "tolerance_cvar": 1e-8,
            "max_iterations": IPM_MAX_ITERATIONS,
            "qp_model": "uncertis.numerics.optimize.solve_convex_qp defaults",
        },
        "linear_solver_settings": {
            "kkt_solves": "dense symmetric indefinite factorization of the "
            "interior-point solver (small problems)",
            "stiffness": "uncertis.numerics.linalg.sparse_cholesky, ordering rcm",
        },
        "model_and_mesh_version": {
            "model": "serial bar, element stiffness E a / h (EQ-LINALG-SPARSE-004)",
            "model_version": MODEL_VERSION,
            "mesh": "n elements of the data of each case; derivative study "
            f"n in {list(sizes)}",
        },
        "seed_lineage": {
            "root_seed": ROOT_SEED,
            "stream": "uncertis.core.RandomStream",
            "children": {
                "derivative": "child('derivative', n)",
                "callbacks": "child('callbacks')",
                "training_replicate_r": "child('train', r)",
                "test_sample": "child('test')",
            },
            "independence": "training replicates and the test sample are "
            "separate children of one root; the test sample is never used to "
            "build a design",
        },
        "budgets": {
            "ipm_max_iterations": IPM_MAX_ITERATIONS,
            "scenarios_per_design": config["n_train"],
            "replicates": config["replicates"],
            "test_sample": config["n_test"],
        },
        "failure_handling": {
            "ipm": "a status other than converged is recorded; a replicate "
            "whose CVaR solve did not converge is counted in "
            "excluded_replicates and left out of the summaries, never "
            "dropped silently",
            "infeasible_case": "reported with the affine certificate margin",
            "unknown_state": "never mapped to success",
        },
        "objective_history": {
            "meaning": "per-iteration records of the interior-point solver",
            "deterministic_cases": {c["name"]: c["ipm"]["history"] for c in cases},
            "cvar_design_first_replicate": first["history"],
        },
        "kkt_or_residual_evidence": {
            "meaning": "scaled and unscaled KKT residuals of the solver, exact "
            "rational KKT violations of the closed form, and the weak-duality "
            "gap of every stored CVaR design",
            "deterministic_cases": {
                c["name"]: {
                    "ipm_kkt": c["ipm"]["kkt"],
                    "exact_kkt_violations": c.get("exact", {}).get("kkt_violations"),
                }
                for c in cases
            },
            "cvar_design_first_replicate": first["kkt"],
            "cvar_dual_bound_certified_gap": study["summary"][
                "dual_bound_certified_gap"
            ],
        },
        "studies": {
            "deterministic_cases": cases,
            "derivative_verification": {
                "assembled_vs_formula": derivative,
                "callbacks_vs_central_differences": callbacks,
            },
            "uncertainty_study": study,
        },
        "validation_plan": {
            "verification": "exact rational KKT for perfect-square moduli; "
            "brute-force enumeration of active sets in the test; "
            "Cauchy-Schwarz lower bound; sparse assembly against the formula; "
            "weak-duality bound for the CVaR designs",
            "validation": "independent test sample for the scenario study; "
            "no physical validation, the data are synthetic",
            "next": "add the sequential quadratic programming route after it "
            "is merged and compare it with the interior-point result on the "
            "same cases",
        },
        "unresolved_findings": [
            "the SQP route is not included (not merged at the time of writing)",
            "the scenario study uses one distribution family and one level",
            "the training optimism of the CVaR design is not established by 20 "
            "replicates (mean 0.021, se 0.018)",
            "the dual bound certifies the training-sample CVaR problem, not "
            "the CVaR of the true distribution",
        ],
        "timing_seconds": timings,
    }


def main() -> None:
    """Command-line entry point.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--profile",
        choices=("full", "smoke"),
        default="full",
        help="smoke: reduced run, prints the summary and writes no file",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    smoke = args.profile == "smoke"
    report = build_report(smoke=smoke)
    if smoke:
        summary = report["studies"]["uncertainty_study"]["summary"]
        print(json.dumps(summary, indent=2))
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
