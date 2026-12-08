"""Tests of the discrete-flow expansion and of the Gaussian moments of a map.

Every expected value comes from a source that does not import the code under
test:

* exact ``fractions.Fraction`` polynomial arithmetic of the module
  ``structure_oracles``, driven by a short explicit Euler, Heun or classical
  Runge-Kutta stepper written in this file and run on oracle polynomials
  (and on plain rationals for the reference trajectory);
* closed forms: the one-step matrices of the three methods on a linear system,
  the flow ``x / (1 - t x)`` of ``y' = y^2``, the logistic flow, the
  Isserlis theorem (perfect matchings), the Gaussian moments of a square and
  of the Taylor polynomial of the exponential;
* the dense first- and second-order routes of the library (``jacobian``,
  ``hessian`` through ``integrate_fixed_step``), used for floating-point
  agreement only, and central finite differences of ``mpmath`` at 50 digits
  of a Runge-Kutta flow written here, for third-order derivatives;
* a seeded Monte Carlo run with a stated sampling error where nothing exact
  is available.

The polynomial identities are checked with ``==`` on rationals.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import structure_oracles as so

from uncertis.numerics import admath, hessian, integrate_fixed_step, jacobian
from uncertis.numerics.differential_algebra import (
    FLOW_METHOD_ORDERS,
    FLOW_METHODS,
    FlowExpansion,
    FlowRefinement,
    PolynomialMoments,
    SeriesSizeError,
    TaylorMap,
    flow_expansion,
    flow_step_halving,
    gaussian_moments_of_map,
    gaussian_monomial_moments,
    taylor_expand,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

F = Fraction

STAGES = {"euler": 1, "heun": 2, "rk4": 4}


# ---------------------------------------------------------------------------
# References and helpers
# ---------------------------------------------------------------------------


class OraclePoly:
    """A truncated oracle polynomial offering the operators of a number."""

    def __init__(self, dimension: int, order: int, poly: so.Poly) -> None:
        """Store the dimension, the truncation order and the polynomial."""
        self.dimension = dimension
        self.order = order
        self.poly = so.poly_clean(poly)

    def _coerce(self, other: Any) -> so.Poly:
        """Return the polynomial of an operand (a constant or another one)."""
        if isinstance(other, OraclePoly):
            return other.poly
        return so.poly_const(self.dimension, other)

    def _new(self, poly: so.Poly) -> OraclePoly:
        """Wrap a polynomial with the dimension and order of ``self``."""
        return OraclePoly(self.dimension, self.order, poly)

    def __add__(self, other: Any) -> OraclePoly:
        """Return the sum."""
        return self._new(so.poly_add(self.poly, self._coerce(other)))

    __radd__ = __add__

    def __sub__(self, other: Any) -> OraclePoly:
        """Return the difference."""
        return self._new(so.poly_sub(self.poly, self._coerce(other)))

    def __rsub__(self, other: Any) -> OraclePoly:
        """Return the reflected difference."""
        return self._new(so.poly_sub(self._coerce(other), self.poly))

    def __mul__(self, other: Any) -> OraclePoly:
        """Return the truncated product."""
        return self._new(so.poly_mul(self.poly, self._coerce(other), self.order))

    __rmul__ = __mul__

    def __neg__(self) -> OraclePoly:
        """Return the negation."""
        return self._new(so.poly_scale(self.poly, -1))


def oracle_variables(center: Sequence[Any], order: int) -> list[OraclePoly]:
    """Return the oracle polynomials ``center_i + dx_i`` truncated at ``order``."""
    d = len(center)
    return [
        OraclePoly(
            d,
            order,
            {k: v for k, v in so.poly_var(d, i, F(c)).items() if sum(k) <= order},
        )
        for i, c in enumerate(center)
    ]


def advance(
    rhs: Callable[..., Sequence[Any]],
    state: Sequence[Any],
    theta: Sequence[Any] | None,
    mesh: Sequence[Fraction],
    method: str,
) -> list[Any]:
    """Run explicit Euler, Heun or classical RK4 on ring elements.

    The elements may be rationals (a reference trajectory) or oracle
    polynomials (the Taylor expansion of the discrete flow). The formulas are
    the textbook ones: Euler ``y + h k1``; Heun ``y + h/2 (k1 + k2)`` with
    ``k2 = f(t + h, y + h k1)``; RK4 ``y + h/6 (k1 + 2 k2 + 2 k3 + k4)``.
    """

    def slope(t: Fraction, y: Sequence[Any]) -> list[Any]:
        """Return the right-hand side at ``(t, y)``."""
        if theta is None:
            return list(rhs(t, tuple(y)))
        return list(rhs(t, tuple(y), tuple(theta)))

    y = list(state)
    for left, right in zip(mesh, mesh[1:], strict=False):
        h = right - left
        k1 = slope(left, y)
        if method == "euler":
            y = [a + h * p for a, p in zip(y, k1, strict=True)]
        elif method == "heun":
            k2 = slope(right, [a + h * p for a, p in zip(y, k1, strict=True)])
            y = [a + (h / 2) * (p + q) for a, p, q in zip(y, k1, k2, strict=True)]
        else:
            mid = left + h / 2
            k2 = slope(mid, [a + (h / 2) * p for a, p in zip(y, k1, strict=True)])
            k3 = slope(mid, [a + (h / 2) * p for a, p in zip(y, k2, strict=True)])
            k4 = slope(right, [a + h * p for a, p in zip(y, k3, strict=True)])
            y = [
                a + (h / 6) * (p + 2 * q + 2 * r + s)
                for a, p, q, r, s in zip(y, k1, k2, k3, k4, strict=True)
            ]
    return y


def oracle_flow(
    rhs: Callable[..., Sequence[Any]],
    y0: Sequence[Any],
    theta0: Sequence[Any] | None,
    order: int,
    mesh: Sequence[Fraction],
    method: str,
) -> list[so.Poly]:
    """Return the oracle polynomials of the final state in ``(dy, dtheta)``."""
    centre = [*y0, *(theta0 or [])]
    variables = oracle_variables(centre, order)
    n = len(y0)
    theta = variables[n:] if theta0 is not None else None
    final = advance(rhs, variables[:n], theta, mesh, method)
    return [item.poly for item in final]


def plain_trajectory(
    rhs: Callable[..., Sequence[Any]],
    y0: Sequence[Any],
    theta0: Sequence[Any] | None,
    mesh: Sequence[Fraction],
    method: str,
) -> list[Fraction]:
    """Return the final state of the discrete flow from rational numbers."""
    theta = None if theta0 is None else [F(v) for v in theta0]
    return advance(rhs, [F(v) for v in y0], theta, mesh, method)


def uniform_mesh(t0: Fraction, h: Fraction, steps: int) -> tuple[Fraction, ...]:
    """Return ``t0 + i h`` for ``i = 0..steps`` as rationals."""
    return tuple(t0 + i * h for i in range(steps + 1))


def halved_mesh(mesh: Sequence[Fraction]) -> tuple[Fraction, ...]:
    """Return the mesh with the midpoint of every interval inserted."""
    out = [mesh[0]]
    for left, right in zip(mesh, mesh[1:], strict=False):
        out.extend([(left + right) / 2, right])
    return tuple(out)


def stored(series: Any) -> dict[tuple[int, ...], Fraction]:
    """Return the nonzero stored coefficients of an exact series."""
    return {k: v for k, v in series.coefficients().items() if v != 0}


def expansion_polys(expansion: FlowExpansion) -> list[dict[tuple[int, ...], Fraction]]:
    """Return the nonzero coefficients of every component of an expansion."""
    return [stored(part) for part in expansion.map.components]


def sq_rhs(t: Any, y: Sequence[Any]) -> tuple[Any, ...]:
    """Right-hand side ``y' = y^2``."""
    return (y[0] * y[0],)


def duffing_rhs(t: Any, y: Sequence[Any]) -> tuple[Any, ...]:
    """Right-hand side ``y0' = y1``, ``y1' = -y0 - y0^3``."""
    return (y[1], -y[0] - y[0] * y[0] * y[0])


def logistic_rhs(t: Any, y: Sequence[Any], th: Sequence[Any]) -> tuple[Any, ...]:
    """Right-hand side ``y' = theta y (1 - y)`` with one parameter."""
    return (th[0] * y[0] * (1 - y[0]),)


def timed_rhs(t: Any, y: Sequence[Any]) -> tuple[Any, ...]:
    """Right-hand side ``y' = t y + y^2``."""
    return (t * y[0] + y[0] * y[0],)


def coupled_rhs(t: Any, y: Sequence[Any], th: Sequence[Any]) -> tuple[Any, ...]:
    """Right-hand side with two states and two parameters, time dependent."""
    return (th[0] * y[1] - t * y[0], y[0] * y[0] - th[1] * y[1])


# Each case: name, rhs, y0, theta, order, meshes (name -> tuple of rationals).
EXACT_CASES: list[dict[str, Any]] = [
    {
        "name": "square",
        "rhs": sq_rhs,
        "y0": [F(1, 2)],
        "theta": None,
        "order": 4,
        "meshes": {
            "uniform": uniform_mesh(F(0), F(1, 10), 3),
            "backward": uniform_mesh(F(1, 2), F(-1, 10), 3),
        },
    },
    {
        "name": "duffing",
        "rhs": duffing_rhs,
        "y0": [F(1, 2), F(-1, 3)],
        "theta": None,
        "order": 3,
        "meshes": {
            "uniform": uniform_mesh(F(0), F(1, 5), 2),
            "nonuniform": (F(0), F(1, 10), F(3, 10), F(1, 2)),
            "backward": uniform_mesh(F(0), F(-1, 4), 2),
        },
    },
    {
        "name": "logistic",
        "rhs": logistic_rhs,
        "y0": [F(1, 4)],
        "theta": [F(3, 2)],
        "order": 3,
        "meshes": {
            "uniform": uniform_mesh(F(0), F(1, 8), 3),
            "nonuniform": (F(0), F(1, 10), F(1, 4), F(2, 5)),
            "backward": (F(1), F(7, 10), F(1, 2), F(0)),
        },
    },
    {
        "name": "timed",
        "rhs": timed_rhs,
        "y0": [F(1, 5)],
        "theta": None,
        "order": 4,
        "meshes": {
            "nonuniform": (F(0), F(1, 10), F(3, 10), F(1, 2)),
            "backward": (F(1), F(7, 10), F(1, 2), F(0)),
        },
    },
    {
        "name": "coupled",
        "rhs": coupled_rhs,
        "y0": [F(1, 3), F(-1, 2)],
        "theta": [F(1, 2), F(2, 3)],
        "order": 2,
        "meshes": {
            "nonuniform": (F(1, 10), F(1, 5), F(1, 2)),
            "uniform": uniform_mesh(F(0), F(1, 6), 2),
        },
    },
]


def run_exact(case: dict[str, Any], mesh: Sequence[Fraction], method: str) -> Any:
    """Return the exact flow expansion of a case on a mesh given by ``times``."""
    return flow_expansion(
        case["rhs"],
        case["y0"],
        order=case["order"],
        times=mesh,
        method=method,
        parameters=case["theta"],
        exact=True,
    )


def multiply_matrices(a: Sequence[Any], b: Sequence[Any]) -> list[list[Any]]:
    """Return the product of two rational matrices."""
    return so.matmul(a, b)


def identity(n: int) -> list[list[Fraction]]:
    """Return the ``n x n`` rational identity."""
    return [[F(int(i == j)) for j in range(n)] for i in range(n)]


def one_step_matrix(a: Sequence[Sequence[Fraction]], h: Fraction, method: str):
    """Return ``I + hA + ...`` truncated at the order of the method.

    Euler: ``I + hA``. Heun: ``I + hA + (hA)^2 / 2``. RK4: the exponential
    series of ``hA`` through the fourth power.
    """
    n = len(a)
    ha = [[h * a[i][j] for j in range(n)] for i in range(n)]
    result = identity(n)
    power = identity(n)
    for k in range(1, FLOW_METHOD_ORDERS[method] + 1):
        power = multiply_matrices(power, ha)
        factor = F(1, math.factorial(k))
        result = [
            [result[i][j] + factor * power[i][j] for j in range(n)] for i in range(n)
        ]
    return result


def linear_rhs(a: Sequence[Sequence[Fraction]]) -> Callable[..., tuple[Any, ...]]:
    """Return the right-hand side ``y' = A y``."""

    def rhs(t: Any, y: Sequence[Any]) -> tuple[Any, ...]:
        """Evaluate ``A y``."""
        out = []
        for row in a:
            total = row[0] * y[0]
            for j in range(1, len(row)):
                total = total + row[j] * y[j]
            out.append(total)
        return tuple(out)

    return rhs


LINEAR_A = [[F(1, 2), F(-1)], [F(1, 3), F(1, 4)]]


def close(a: float, b: float, rel: float, absolute: float = 0.0) -> bool:
    """Return whether two floats agree to a relative and an absolute bound."""
    return math.isclose(a, b, rel_tol=rel, abs_tol=absolute)


# ---------------------------------------------------------------------------
# Flow expansion
# ---------------------------------------------------------------------------


class FlowOracleEqualityTests(unittest.TestCase):
    """The exact expansion equals the polynomial the explicit stepper builds."""

    def test_equals_oracle_for_all_methods_and_meshes(self) -> None:
        """Coefficient dicts equal the oracle polynomials, Fractions with ``==``."""
        for case in EXACT_CASES:
            for mesh_name, mesh in case["meshes"].items():
                for method in FLOW_METHODS:
                    with self.subTest(case=case["name"], mesh=mesh_name, m=method):
                        expansion = run_exact(case, mesh, method)
                        expected = oracle_flow(
                            case["rhs"],
                            case["y0"],
                            case["theta"],
                            case["order"],
                            mesh,
                            method,
                        )
                        self.assertEqual(
                            expansion_polys(expansion),
                            [so.poly_clean(p) for p in expected],
                        )

    def test_step_and_steps_equal_explicit_times(self) -> None:
        """A constant step gives the map of the equivalent explicit mesh."""
        for sign in (1, -1):
            for method in FLOW_METHODS:
                with self.subTest(sign=sign, method=method):
                    h = F(sign, 10)
                    a = flow_expansion(
                        duffing_rhs,
                        [F(1, 2), F(-1, 3)],
                        order=3,
                        t0=F(1, 4),
                        step=h,
                        steps=3,
                        method=method,
                        exact=True,
                    )
                    mesh = uniform_mesh(F(1, 4), h, 3)
                    b = flow_expansion(
                        duffing_rhs,
                        [F(1, 2), F(-1, 3)],
                        order=3,
                        times=mesh,
                        method=method,
                        exact=True,
                    )
                    self.assertEqual(a.times, mesh)
                    self.assertEqual(expansion_polys(a), expansion_polys(b))

    def test_rhs_evaluations_equal_stages_times_steps(self) -> None:
        """One, two and four slopes per step for Euler, Heun and RK4."""
        for method in FLOW_METHODS:
            for steps in (1, 3):
                with self.subTest(method=method, steps=steps):
                    expansion = flow_expansion(
                        sq_rhs,
                        [F(1, 3)],
                        order=2,
                        step=F(1, 10),
                        steps=steps,
                        method=method,
                        exact=True,
                    )
                    self.assertEqual(expansion.rhs_evaluations, STAGES[method] * steps)

    def test_metadata_counts(self) -> None:
        """``steps``, ``times``, dimensions, order and coefficient count."""
        for case in EXACT_CASES:
            for mesh_name, mesh in case["meshes"].items():
                with self.subTest(case=case["name"], mesh=mesh_name):
                    expansion = run_exact(case, mesh, "heun")
                    n = len(case["y0"])
                    m = len(case["theta"] or [])
                    self.assertEqual(expansion.steps, len(mesh) - 1)
                    self.assertEqual(expansion.times, tuple(mesh))
                    self.assertEqual(expansion.method, "heun")
                    self.assertEqual(expansion.state_dimension, n)
                    self.assertEqual(expansion.parameter_dimension, m)
                    self.assertEqual(expansion.order, case["order"])
                    self.assertEqual(
                        expansion.coefficient_count,
                        math.comb(n + m + case["order"], case["order"]),
                    )
                    self.assertEqual(expansion.map.input_dimension, n + m)
                    self.assertEqual(expansion.map.output_dimension, n)
                    self.assertEqual(
                        expansion.map.center,
                        tuple([*case["y0"], *(case["theta"] or [])]),
                    )

    def test_final_state_equals_reference_trajectory(self) -> None:
        """``final_state`` is the rational trajectory of the same stepper."""
        for case in EXACT_CASES:
            for mesh_name, mesh in case["meshes"].items():
                for method in FLOW_METHODS:
                    with self.subTest(case=case["name"], mesh=mesh_name, m=method):
                        expansion = run_exact(case, mesh, method)
                        expected = plain_trajectory(
                            case["rhs"], case["y0"], case["theta"], mesh, method
                        )
                        self.assertEqual(list(expansion.final_state), expected)

    def test_float_expansion_agrees_with_exact(self) -> None:
        """The float map equals the exact map to rounding, coefficient-wise."""
        y0 = [0.5, -0.25]
        mesh = uniform_mesh(F(0), F(1, 8), 3)
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                floats = flow_expansion(
                    duffing_rhs, y0, order=3, step=0.125, steps=3, method=method
                )
                exact = flow_expansion(
                    duffing_rhs,
                    [F(v) for v in y0],
                    order=3,
                    times=mesh,
                    method=method,
                    exact=True,
                )
                self.assertFalse(floats.map.exact)
                for lo, ex in zip(
                    floats.map.components, exact.map.components, strict=True
                ):
                    reference = stored(ex)
                    scale = max(abs(float(v)) for v in reference.values())
                    approx = lo.coefficients()
                    for alpha in set(reference) | set(approx):
                        self.assertTrue(
                            close(
                                float(approx.get(alpha, 0.0)),
                                float(reference.get(alpha, F(0))),
                                1e-12,
                                1e-13 * scale,
                            ),
                            msg=f"{alpha}",
                        )

    def test_zero_steps_is_the_identity_map(self) -> None:
        """No step: final state ``y0``, Jacobian identity, no higher terms."""
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                expansion = flow_expansion(
                    duffing_rhs,
                    [F(1, 2), F(-1, 3)],
                    order=3,
                    t0=F(1, 5),
                    step=F(1, 10),
                    steps=0,
                    method=method,
                    exact=True,
                )
                self.assertEqual(expansion.steps, 0)
                self.assertEqual(expansion.times, (F(1, 5),))
                self.assertEqual(expansion.rhs_evaluations, 0)
                self.assertEqual(
                    expansion.state_transition_matrix(),
                    ((F(1), F(0)), (F(0), F(1))),
                )
                self.assertEqual(list(expansion.final_state), [F(1, 2), F(-1, 3)])
                self.assertEqual(
                    expansion_polys(expansion),
                    [
                        {(0, 0): F(1, 2), (1, 0): F(1)},
                        {(0, 0): F(-1, 3), (0, 1): F(1)},
                    ],
                )

    def test_single_node_mesh_is_zero_steps(self) -> None:
        """A mesh with only the initial time gives the identity as well."""
        expansion = flow_expansion(sq_rhs, [F(1, 2)], order=2, times=[F(0)], exact=True)
        self.assertEqual(expansion.steps, 0)
        self.assertEqual(expansion.state_transition_matrix(), ((F(1),),))

    def test_order_zero_gives_only_the_trajectory(self) -> None:
        """Truncation order 0 keeps the final state and no derivative."""
        mesh = uniform_mesh(F(0), F(1, 10), 3)
        expansion = flow_expansion(
            sq_rhs, [F(1, 2)], order=0, times=mesh, method="rk4", exact=True
        )
        self.assertEqual(expansion.coefficient_count, 1)
        self.assertEqual(
            list(expansion.final_state),
            plain_trajectory(sq_rhs, [F(1, 2)], None, mesh, "rk4"),
        )
        with self.assertRaises(ValueError):
            expansion.state_transition_matrix()
        with self.assertRaises(ValueError):
            expansion.parameter_sensitivity()

    def test_max_degrees_limits_the_exponents(self) -> None:
        """``max_degrees`` removes the monomials above the stated exponents."""
        mesh = uniform_mesh(F(0), F(1, 5), 2)
        full = run_exact(EXACT_CASES[1], mesh, "rk4")
        limited = flow_expansion(
            duffing_rhs,
            [F(1, 2), F(-1, 3)],
            order=3,
            times=mesh,
            method="rk4",
            exact=True,
            max_degrees=[1, 3],
        )
        for part_full, part_limited in zip(
            expansion_polys(full), expansion_polys(limited), strict=True
        ):
            self.assertEqual(
                part_limited,
                {a: v for a, v in part_full.items() if a[0] <= 1 and a[1] <= 3},
            )


class FlowLinearClosedFormTests(unittest.TestCase):
    """On ``y' = A y`` the discrete flow is a product of one-step matrices."""

    def _product(self, mesh: Sequence[Fraction], method: str) -> list[list[Fraction]]:
        """Return ``R_N ... R_1`` for the steps of a mesh."""
        total = identity(2)
        for left, right in zip(mesh, mesh[1:], strict=False):
            step = one_step_matrix(LINEAR_A, right - left, method)
            total = multiply_matrices(step, total)
        return total

    def test_state_transition_matrix_is_the_matrix_power(self) -> None:
        """Euler, Heun and RK4 matrices equal ``R^N`` exactly; tensors vanish."""
        for method in FLOW_METHODS:
            for label, mesh in (
                ("uniform", uniform_mesh(F(0), F(1, 10), 4)),
                ("nonuniform", (F(0), F(1, 10), F(1, 4), F(2, 5), F(1, 2))),
                ("backward", uniform_mesh(F(0), F(-1, 5), 3)),
            ):
                with self.subTest(method=method, mesh=label):
                    expansion = flow_expansion(
                        linear_rhs(LINEAR_A),
                        [F(1, 2), F(-2, 3)],
                        order=3,
                        times=mesh,
                        method=method,
                        exact=True,
                    )
                    product = self._product(mesh, method)
                    self.assertEqual(
                        [list(row) for row in expansion.state_transition_matrix()],
                        product,
                    )
                    for k in (2, 3):
                        self.assertEqual(expansion.state_transition_tensor(k), ({}, {}))

    def test_uniform_matrix_equals_power_of_one_step(self) -> None:
        """Constant step: the matrix is ``(I + hA + ...)^N``, built by powers."""
        h = F(1, 10)
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                expansion = flow_expansion(
                    linear_rhs(LINEAR_A),
                    [F(1), F(0)],
                    order=1,
                    step=h,
                    steps=5,
                    method=method,
                    exact=True,
                )
                step = one_step_matrix(LINEAR_A, h, method)
                power = identity(2)
                for _ in range(5):
                    power = multiply_matrices(power, step)
                self.assertEqual(
                    [list(r) for r in expansion.state_transition_matrix()], power
                )

    def test_final_state_and_propagate_are_linear(self) -> None:
        """``final_state = M y0`` and ``propagate(dy) = M (y0 + dy)`` exactly."""
        y0 = [F(1, 2), F(-2, 3)]
        dy = [F(1, 7), F(-3, 5)]
        mesh = uniform_mesh(F(0), F(1, 10), 4)
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                expansion = flow_expansion(
                    linear_rhs(LINEAR_A),
                    y0,
                    order=2,
                    times=mesh,
                    method=method,
                    exact=True,
                )
                product = self._product(mesh, method)
                point = [a + b for a, b in zip(y0, dy, strict=True)]
                for i in range(2):
                    self.assertEqual(
                        expansion.final_state[i],
                        sum(product[i][j] * y0[j] for j in range(2)),
                    )
                    self.assertEqual(
                        expansion.propagate(dy)[i],
                        sum(product[i][j] * point[j] for j in range(2)),
                    )

    def test_closed_form_matrix_converges_to_the_matrix_exponential(self) -> None:
        """RK4 matrix error falls by a factor above 10 when the step is halved."""
        with mpmath.workdps(40):
            matrix = mpmath.matrix([[mpmath.mpf(1) / 2, -1], [mpmath.mpf(1) / 3, 0.25]])
            exponential = mpmath.expm(matrix * mpmath.mpf(1) / 2)
        errors = []
        for steps in (4, 8):
            expansion = flow_expansion(
                linear_rhs(LINEAR_A),
                [F(1), F(0)],
                order=1,
                step=F(1, 2 * steps),
                steps=steps,
                method="rk4",
                exact=True,
            )
            stm = expansion.state_transition_matrix()
            errors.append(
                max(
                    abs(
                        mpmath.mpf(stm[i][j].numerator) / stm[i][j].denominator
                        - exponential[i, j]
                    )
                    for i in range(2)
                    for j in range(2)
                )
            )
        self.assertGreater(errors[0] / errors[1], 10)
        self.assertLess(errors[0] / errors[1], 40)


class FlowDerivativeReadoutTests(unittest.TestCase):
    """Matrix, sensitivity and tensors read the right partial derivatives."""

    def _case(self, name: str) -> dict[str, Any]:
        """Return the exact case of a given name."""
        return next(c for c in EXACT_CASES if c["name"] == name)

    def _expected_partial(
        self, poly: so.Poly, n: int, dim: int, indices: tuple[int, ...]
    ) -> Fraction:
        """Return the raw partial derivative of an oracle polynomial."""
        alpha = [0] * dim
        for index in indices:
            alpha[index] += 1
        return so.raw_partial(poly, alpha)

    def test_matrix_and_sensitivity_against_oracle_partials(self) -> None:
        """First derivatives equal ``alpha! * coefficient`` of the oracle poly."""
        for name, method in itertools.product(
            ("duffing", "logistic", "coupled"), FLOW_METHODS
        ):
            with self.subTest(case=name, method=method):
                case = self._case(name)
                mesh = case["meshes"]["uniform"]
                expansion = run_exact(case, mesh, method)
                polys = oracle_flow(
                    case["rhs"], case["y0"], case["theta"], case["order"], mesh, method
                )
                n = len(case["y0"])
                m = len(case["theta"] or [])
                dim = n + m
                stm = expansion.state_transition_matrix()
                sens = expansion.parameter_sensitivity()
                self.assertEqual(len(stm), n)
                self.assertEqual(len(sens), n)
                for i in range(n):
                    self.assertEqual(len(stm[i]), n)
                    self.assertEqual(len(sens[i]), m)
                    for j in range(n):
                        self.assertEqual(
                            stm[i][j], self._expected_partial(polys[i], n, dim, (j,))
                        )
                    for j in range(m):
                        self.assertEqual(
                            sens[i][j],
                            self._expected_partial(polys[i], n, dim, (n + j,)),
                        )

    def test_sensitivity_without_parameters_has_empty_rows(self) -> None:
        """No parameter was expanded: ``n`` empty rows."""
        expansion = run_exact(
            self._case("duffing"), self._case("duffing")["meshes"]["uniform"], "rk4"
        )
        self.assertEqual(expansion.parameter_sensitivity(), ((), ()))

    def test_tensors_against_oracle_partials_and_storage_convention(self) -> None:
        """Nondecreasing state-index keys, no zeros, no parameter indices."""
        for name in ("duffing", "logistic", "coupled"):
            for method in ("heun", "rk4"):
                with self.subTest(case=name, method=method):
                    case = self._case(name)
                    mesh = case["meshes"]["uniform"]
                    expansion = run_exact(case, mesh, method)
                    polys = oracle_flow(
                        case["rhs"],
                        case["y0"],
                        case["theta"],
                        case["order"],
                        mesh,
                        method,
                    )
                    n = len(case["y0"])
                    dim = n + len(case["theta"] or [])
                    for k in range(1, case["order"] + 1):
                        tensor = expansion.state_transition_tensor(k)
                        self.assertEqual(len(tensor), n)
                        for i in range(n):
                            expected = {}
                            for indices in itertools.combinations_with_replacement(
                                range(n), k
                            ):
                                value = self._expected_partial(
                                    polys[i], n, dim, indices
                                )
                                if value != 0:
                                    expected[indices] = value
                            self.assertEqual(tensor[i], expected)
                            for key in tensor[i]:
                                self.assertEqual(list(key), sorted(key))
                                self.assertTrue(all(j < n for j in key))
                                self.assertNotEqual(tensor[i][key], 0)

    def test_tensor_omits_parameter_derivatives(self) -> None:
        """Mixed state-parameter derivatives live in ``map.derivative_tensor``."""
        case = self._case("logistic")
        expansion = run_exact(case, case["meshes"]["uniform"], "rk4")
        full = expansion.map.derivative_tensor(2)[0]
        self.assertTrue(any(1 in key for key in full))
        reduced = expansion.state_transition_tensor(2)[0]
        self.assertEqual(reduced, {k: v for k, v in full.items() if max(k) < 1})
        self.assertEqual(set(reduced), {(0, 0)})

    def test_order_zero_and_above_truncation_are_refused(self) -> None:
        """Only orders 1..p are accepted; a bool or a float is a type error."""
        case = self._case("duffing")
        expansion = run_exact(case, case["meshes"]["uniform"], "euler")
        for bad in (0, case["order"] + 1, -1):
            with self.subTest(order=bad):
                with self.assertRaises(ValueError):
                    expansion.state_transition_tensor(bad)
        for bad_type in (True, False, 2.0, "2", None):
            with self.subTest(order=bad_type):
                with self.assertRaises(TypeError):
                    expansion.state_transition_tensor(bad_type)  # type: ignore[arg-type]


class FlowFloatReferenceTests(unittest.TestCase):
    """Float expansions against the dense routes and high-precision references."""

    H = 0.125
    N = 12
    Y0 = [0.3, 0.1]

    @staticmethod
    def pendulum(t: Any, y: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side ``y0' = y1``, ``y1' = -sin(y0)``."""
        return (y[1], -admath.sin(y[0]))

    def _dense_final(self, v: Sequence[Any], method: str) -> list[Any]:
        """Return the final state of the library's fixed-step integrator."""
        return list(
            integrate_fixed_step(
                self.pendulum, 0.0, list(v), step=self.H, steps=self.N, method=method
            ).final_state
        )

    def test_state_transition_matrix_against_dense_jacobian(self) -> None:
        """Matrix entries agree with ``jacobian`` of the discrete flow, 1e-11."""
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                expansion = flow_expansion(
                    self.pendulum,
                    self.Y0,
                    order=3,
                    step=self.H,
                    steps=self.N,
                    method=method,
                )
                dense = jacobian(lambda v, m=method: self._dense_final(v, m), self.Y0)
                stm = expansion.state_transition_matrix()
                for i in range(2):
                    for j in range(2):
                        self.assertTrue(
                            close(stm[i][j], dense[i][j], 1e-11, 1e-13),
                            msg=f"{i},{j}: {stm[i][j]} vs {dense[i][j]}",
                        )

    def test_final_state_against_dense_integrator(self) -> None:
        """The reference trajectory equals ``integrate_fixed_step`` to 1e-13."""
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                expansion = flow_expansion(
                    self.pendulum,
                    self.Y0,
                    order=1,
                    step=self.H,
                    steps=self.N,
                    method=method,
                )
                dense = self._dense_final(self.Y0, method)
                for a, b in zip(expansion.final_state, dense, strict=True):
                    self.assertTrue(close(a, b, 1e-13, 1e-14))

    def test_second_order_tensor_against_dense_hessian(self) -> None:
        """Second-order entries agree with ``hessian`` of each component, 1e-9."""
        for method in ("heun", "rk4"):
            with self.subTest(method=method):
                expansion = flow_expansion(
                    self.pendulum,
                    self.Y0,
                    order=2,
                    step=self.H,
                    steps=self.N,
                    method=method,
                )
                tensor = expansion.state_transition_tensor(2)
                for i in range(2):
                    dense = hessian(
                        lambda v, i=i, m=method: self._dense_final(v, m)[i], self.Y0
                    )
                    for j in range(2):
                        for k in range(j, 2):
                            value = tensor[i].get((j, k), 0.0)
                            self.assertTrue(
                                close(value, dense[j][k], 1e-9, 1e-12),
                                msg=f"{i},{j},{k}: {value} vs {dense[j][k]}",
                            )

    def test_third_order_tensor_against_high_precision_differences(self) -> None:
        """Third derivatives equal ``mpmath`` finite differences of an RK4 flow."""
        steps = 8
        expansion = flow_expansion(
            self.pendulum,
            self.Y0,
            order=3,
            step=self.H,
            steps=steps,
            method="rk4",
        )
        tensor = expansion.state_transition_tensor(3)

        def mp_flow(a: Any, b: Any, component: int) -> Any:
            """Return one component of a plain RK4 flow of the pendulum."""
            h = mpmath.mpf(self.H)

            def f(y: Sequence[Any]) -> list[Any]:
                """Return the pendulum slope."""
                return [y[1], -mpmath.sin(y[0])]

            def shifted(y: Sequence[Any], k: Sequence[Any], s: Any) -> list[Any]:
                """Return ``y + s k``."""
                return [y[i] + s * k[i] for i in range(2)]

            y = [a, b]
            for _ in range(steps):
                k1 = f(y)
                k2 = f(shifted(y, k1, h / 2))
                k3 = f(shifted(y, k2, h / 2))
                k4 = f(shifted(y, k3, h))
                y = [
                    y[i] + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
                    for i in range(2)
                ]
            return y[component]

        with mpmath.workdps(50):
            centre = (mpmath.mpf(self.Y0[0]), mpmath.mpf(self.Y0[1]))
            for component in (0, 1):
                for key, orders in (
                    ((0, 0, 0), (3, 0)),
                    ((0, 0, 1), (2, 1)),
                    ((0, 1, 1), (1, 2)),
                    ((1, 1, 1), (0, 3)),
                ):
                    with self.subTest(component=component, key=key):
                        reference = mpmath.diff(
                            lambda a, b, c=component: mp_flow(a, b, c), centre, orders
                        )
                        value = tensor[component].get(key, 0.0)
                        self.assertTrue(
                            close(value, float(reference), 1e-9, 1e-12),
                            msg=f"{value} vs {reference}",
                        )

    def test_parameter_sensitivity_against_dense_jacobian(self) -> None:
        """``d y / d theta`` agrees with ``jacobian`` in the parameter, 1e-11."""

        def rhs(t: Any, y: Sequence[Any], th: Sequence[Any]) -> tuple[Any, ...]:
            """Pendulum with a stiffness parameter."""
            return (y[1], -th[0] * admath.sin(y[0]))

        expansion = flow_expansion(
            rhs,
            self.Y0,
            order=2,
            step=self.H,
            steps=self.N,
            parameters=[1.25],
        )

        def final(v: Sequence[Any]) -> list[Any]:
            """Return the dense final state for a stiffness ``v[0]``."""
            return list(
                integrate_fixed_step(
                    lambda t, y: rhs(t, y, (v[0],)),
                    0.0,
                    list(self.Y0),
                    step=self.H,
                    steps=self.N,
                ).final_state
            )

        dense = jacobian(final, [1.25])
        sens = expansion.parameter_sensitivity()
        for i in range(2):
            self.assertTrue(close(sens[i][0], dense[i][0], 1e-11, 1e-13))


class FlowConvergenceTests(unittest.TestCase):
    """The coefficients converge to those of the continuous flow."""

    @staticmethod
    def square_coefficients(y0: Fraction, horizon: Fraction, order: int) -> list:
        """Return the Taylor coefficients of ``y0 -> y0 / (1 - T y0)``.

        With ``phi(x) = x / (1 - T x)``, ``phi^(k)(x) = k! T^(k-1) / (1 - T x)^(k+1)``
        for ``k >= 1``, so the coefficient of ``dy^k`` is
        ``T^(k-1) / (1 - T y0)^(k+1)``.
        """
        denominator = 1 - horizon * y0
        out = [y0 / denominator]
        out.extend(
            horizon ** (k - 1) / denominator ** (k + 1) for k in range(1, order + 1)
        )
        return out

    def _errors(self, method: str, steps: int, order: int = 3) -> list[Fraction]:
        """Return float-expansion errors against the closed form for a step count.

        The floats are converted to rationals exactly, so the error is exact.
        """
        y0 = F(1, 2)
        horizon = F(1, 2)
        expansion = flow_expansion(
            sq_rhs,
            [0.5],
            order=order,
            step=0.5 / steps,
            steps=steps,
            method=method,
        )
        truth = self.square_coefficients(y0, horizon, order)
        coeffs = expansion.map.components[0].coefficients()
        return [abs(F(coeffs.get((k,), 0.0)) - truth[k]) for k in range(order + 1)]

    def test_error_ratio_when_the_step_is_halved(self) -> None:
        """Error ratio e(h)/e(h/2) is near 2^q: above 10 (RK4), 3 (Heun), 1.7 (Euler).

        Each ratio must also stay below twice its nominal value, which keeps the
        check from passing on an accidental cancellation.
        """
        bands = {"rk4": (10, 32), "heun": (3, 8), "euler": (1.7, 4)}
        for method, (low, high) in bands.items():
            coarse = self._errors(method, 8)
            fine = self._errors(method, 16)
            for k in (0, 1, 2, 3):
                with self.subTest(method=method, degree=k):
                    ratio = float(coarse[k] / fine[k])
                    self.assertGreater(ratio, low)
                    self.assertLess(ratio, high)

    def test_logistic_derivatives_converge_to_the_closed_form(self) -> None:
        """Dependence on ``y0`` of the logistic flow, against ``mpmath`` derivatives."""
        theta = 1.5
        horizon = 1.0

        def exact_flow(x: Any) -> Any:
            """Return ``y(T)`` for ``y' = theta y (1 - y)``, ``y(0) = x``."""
            growth = mpmath.exp(theta * horizon)
            return x * growth / (1 - x + x * growth)

        with mpmath.workdps(40):
            first = float(mpmath.diff(exact_flow, mpmath.mpf("0.25"), 1))
            second = float(mpmath.diff(exact_flow, mpmath.mpf("0.25"), 2))
        errors = []
        for steps in (8, 16):
            expansion = flow_expansion(
                lambda t, y: (theta * y[0] * (1 - y[0]),),
                [0.25],
                order=2,
                step=horizon / steps,
                steps=steps,
                method="rk4",
            )
            d1 = expansion.state_transition_matrix()[0][0]
            d2 = expansion.state_transition_tensor(2)[0][(0, 0)]
            errors.append((abs(d1 - first), abs(d2 - second)))
        for index in (0, 1):
            with self.subTest(derivative=index + 1):
                self.assertGreater(errors[0][index] / errors[1][index], 10)
                self.assertLess(errors[0][index], 1e-4)


class FlowPropagateTests(unittest.TestCase):
    """``propagate`` evaluates the polynomial; truncation is real and visible."""

    def test_propagate_equals_oracle_polynomial(self) -> None:
        """Value of the oracle polynomial at the displacement, with parameters."""
        for case in EXACT_CASES:
            mesh = next(iter(case["meshes"].values()))
            n = len(case["y0"])
            m = len(case["theta"] or [])
            dy = [F(1, 20 + 3 * i) * (-1) ** i for i in range(n)]
            dth = [F(1, 30 + i) for i in range(m)]
            for method in FLOW_METHODS:
                with self.subTest(case=case["name"], method=method):
                    expansion = run_exact(case, mesh, method)
                    polys = oracle_flow(
                        case["rhs"],
                        case["y0"],
                        case["theta"],
                        case["order"],
                        mesh,
                        method,
                    )
                    expected = [so.poly_eval(p, [*dy, *dth]) for p in polys]
                    got = expansion.propagate(dy, dth if m else None)
                    self.assertEqual(list(got), expected)
                    if m:
                        zero = [so.poly_eval(p, [*dy, *([F(0)] * m)]) for p in polys]
                        self.assertEqual(list(expansion.propagate(dy)), zero)

    def test_propagate_is_exact_when_the_flow_has_low_degree(self) -> None:
        """Degree of the discrete flow at most ``p``: ``propagate`` is the flow.

        Euler with two steps on ``y' = y^2`` has degree 4 in ``y0``; Heun with
        one step has degree 4; Euler with one step on the Duffing system has
        degree 3. The displaced trajectory is run from rationals.
        """
        y0 = [F(1, 2)]
        dy = [F(1, 7)]
        cases = [
            ("euler", 2, sq_rhs, [F(1, 2)], [F(1, 7)], 4),
            ("heun", 1, sq_rhs, [F(1, 2)], [F(1, 7)], 4),
            ("euler", 1, duffing_rhs, [F(1, 2), F(-1, 3)], [F(1, 7), F(-1, 5)], 3),
        ]
        del y0, dy
        for method, steps, rhs, centre, shift, order in cases:
            with self.subTest(method=method, steps=steps, order=order):
                mesh = uniform_mesh(F(0), F(1, 2), steps)
                expansion = flow_expansion(
                    rhs, centre, order=order, times=mesh, method=method, exact=True
                )
                displaced = [a + b for a, b in zip(centre, shift, strict=True)]
                truth = plain_trajectory(rhs, displaced, None, mesh, method)
                self.assertEqual(list(expansion.propagate(shift)), truth)

    def test_propagate_differs_when_the_order_is_too_low(self) -> None:
        """One order below the flow degree: the difference is the missing term.

        Euler, two steps, ``y' = y^2``: the degree-4 term is dropped at ``p=3``,
        and the gap to the displaced trajectory equals that term evaluated at the
        displacement, read from the order-4 oracle polynomial.
        """
        mesh = uniform_mesh(F(0), F(1, 2), 2)
        dy = [F(1, 7)]
        truth = plain_trajectory(sq_rhs, [F(1, 2) + dy[0]], None, mesh, "euler")
        low = flow_expansion(
            sq_rhs, [F(1, 2)], order=3, times=mesh, method="euler", exact=True
        )
        gap = truth[0] - low.propagate(dy)[0]
        self.assertNotEqual(gap, 0)
        full = oracle_flow(sq_rhs, [F(1, 2)], None, 4, mesh, "euler")[0]
        missing = {a: v for a, v in full.items() if sum(a) == 4}
        self.assertEqual(gap, so.poly_eval(missing, dy))

    def test_propagate_truncation_error_shrinks_with_order(self) -> None:
        """For RK4 on the Duffing flow the gap to the true map falls with order."""
        mesh = uniform_mesh(F(0), F(1, 5), 2)
        centre = [F(1, 2), F(-1, 3)]
        shift = [F(1, 20), F(-1, 25)]
        displaced = [a + b for a, b in zip(centre, shift, strict=True)]
        truth = plain_trajectory(duffing_rhs, displaced, None, mesh, "rk4")
        gaps = []
        for order in (1, 2, 3, 4):
            expansion = flow_expansion(
                duffing_rhs, centre, order=order, times=mesh, method="rk4", exact=True
            )
            value = expansion.propagate(shift)
            gaps.append(max(abs(a - b) for a, b in zip(value, truth, strict=True)))
        self.assertTrue(all(g > 0 for g in gaps))
        for lower, higher in zip(gaps, gaps[1:], strict=False):
            self.assertGreater(lower, higher)

    def test_propagate_validation(self) -> None:
        """Wrong lengths are value errors, non-sequences type errors."""
        case = EXACT_CASES[2]
        expansion = run_exact(case, case["meshes"]["uniform"], "euler")
        with self.assertRaises(ValueError):
            expansion.propagate([F(0), F(0)])
        with self.assertRaises(ValueError):
            expansion.propagate([F(0)], [F(0), F(0)])
        with self.assertRaises(TypeError):
            expansion.propagate("0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            expansion.propagate(0.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            expansion.propagate([F(0)], "0")  # type: ignore[arg-type]
        floats = flow_expansion(lambda t, y: (y[0],), [1.0], order=2, step=0.1, steps=2)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                floats.propagate([bad])


class FlowStepHalvingTests(unittest.TestCase):
    """The comparison of a mesh with its halved mesh."""

    @staticmethod
    def meshes(method: str) -> dict[str, tuple[Fraction, ...]]:
        """Return coarse meshes small enough for exact arithmetic.

        The coefficients of an exact RK4 flow grow in size by a large factor
        per step, so RK4 gets one coarse step (two fine ones).
        """
        if method == "rk4":
            return {
                "uniform": uniform_mesh(F(0), F(1, 5), 1),
                "backward": uniform_mesh(F(1, 2), F(-1, 10), 1),
            }
        return {
            "uniform": uniform_mesh(F(0), F(1, 5), 2),
            "nonuniform": (F(0), F(1, 10), F(3, 10)),
            "backward": uniform_mesh(F(1, 2), F(-1, 10), 2),
        }

    def _refinement(self, method: str, mesh: Sequence[Fraction]) -> FlowRefinement:
        """Return the exact Duffing refinement on a mesh."""
        return flow_step_halving(
            duffing_rhs,
            [F(1, 2), F(-1, 3)],
            order=3,
            times=mesh,
            method=method,
            exact=True,
        )

    def test_fine_mesh_has_twice_the_steps_and_the_midpoints(self) -> None:
        """Mesh, step counts and slope evaluations of both expansions."""
        for method in FLOW_METHODS:
            for label, mesh in self.meshes(method).items():
                with self.subTest(mesh=label, method=method):
                    result = self._refinement(method, mesh)
                    self.assertIsInstance(result, FlowRefinement)
                    self.assertEqual(result.coarse.times, tuple(mesh))
                    self.assertEqual(result.fine.times, halved_mesh(mesh))
                    self.assertEqual(result.fine.steps, 2 * result.coarse.steps)
                    self.assertEqual(
                        result.fine.rhs_evaluations,
                        2 * result.coarse.rhs_evaluations,
                    )
                    self.assertEqual(result.method_order, FLOW_METHOD_ORDERS[method])
                    self.assertEqual(
                        len(result.difference_by_degree), result.coarse.order + 1
                    )

    def test_expansions_equal_oracle_flows(self) -> None:
        """Both expansions are the oracle flows on the mesh and the halved mesh."""
        for method in FLOW_METHODS:
            mesh = self.meshes(method)["nonuniform" if method != "rk4" else "uniform"]
            with self.subTest(method=method):
                result = self._refinement(method, mesh)
                for expansion, grid in (
                    (result.coarse, mesh),
                    (result.fine, halved_mesh(mesh)),
                ):
                    expected = oracle_flow(
                        duffing_rhs, [F(1, 2), F(-1, 3)], None, 3, grid, method
                    )
                    self.assertEqual(
                        expansion_polys(expansion), [so.poly_clean(p) for p in expected]
                    )

    def test_difference_and_estimate_by_degree(self) -> None:
        """Maximal coefficient change per degree, computed from two oracle maps."""
        for method in FLOW_METHODS:
            mesh = self.meshes(method)["uniform"]
            with self.subTest(method=method):
                result = self._refinement(method, mesh)
                coarse = oracle_flow(
                    duffing_rhs, [F(1, 2), F(-1, 3)], None, 3, mesh, method
                )
                fine = oracle_flow(
                    duffing_rhs,
                    [F(1, 2), F(-1, 3)],
                    None,
                    3,
                    halved_mesh(mesh),
                    method,
                )
                expected = [F(0)] * 4
                for left, right in zip(coarse, fine, strict=True):
                    for alpha in set(left) | set(right):
                        gap = abs(right.get(alpha, F(0)) - left.get(alpha, F(0)))
                        expected[sum(alpha)] = max(expected[sum(alpha)], gap)
                scale = 2 ** FLOW_METHOD_ORDERS[method] - 1
                for k in range(4):
                    self.assertTrue(
                        close(result.difference_by_degree[k], float(expected[k]), 1e-9),
                        msg=f"degree {k}",
                    )
                    self.assertTrue(
                        close(
                            result.estimate_by_degree[k],
                            float(expected[k]) / scale,
                            1e-9,
                        )
                    )
                    self.assertGreater(result.difference_by_degree[k], 0.0)

    def test_estimate_is_within_a_factor_two_of_the_true_error(self) -> None:
        """Richardson estimate versus the true error of the fine coefficients.

        For ``y' = y^2`` the continuous flow ``x / (1 - T x)`` has the exact
        coefficient ``T^(k-1) / (1 - T y0)^(k+1)`` at degree ``k``. The estimate
        is only an estimate; for a small step it must lie between half and twice
        the observed error of the fine expansion. Float arithmetic is used (an
        exact RK4 expansion has coefficients that grow too fast with the steps);
        the floats are converted to rationals exactly before the comparison.
        """
        y0 = F(1, 2)
        horizon = F(1, 2)
        denominator = 1 - horizon * y0
        truth = [y0 / denominator] + [
            horizon ** (k - 1) / denominator ** (k + 1) for k in range(1, 5)
        ]
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                result = flow_step_halving(
                    sq_rhs,
                    [0.5],
                    order=4,
                    step=0.0625,
                    steps=8,
                    method=method,
                )
                fine = result.fine.map.components[0].coefficients()
                for k in range(5):
                    true_error = float(abs(F(fine.get((k,), 0.0)) - truth[k]))
                    ratio = result.estimate_by_degree[k] / true_error
                    self.assertGreater(ratio, 0.5, msg=f"degree {k}")
                    self.assertLess(ratio, 2.0, msg=f"degree {k}")

    def test_constant_step_arguments_and_float_mode(self) -> None:
        """``step`` and ``steps`` build the coarse mesh; floats work as well."""
        result = flow_step_halving(
            sq_rhs, [0.5], order=2, step=0.0625, steps=4, method="heun"
        )
        self.assertEqual(result.coarse.steps, 4)
        self.assertEqual(result.fine.steps, 8)
        self.assertEqual(result.coarse.times[-1], 0.25)
        exact = flow_step_halving(
            sq_rhs,
            [F(1, 2)],
            order=2,
            step=F(1, 16),
            steps=4,
            method="heun",
            exact=True,
        )
        for a, b in zip(
            result.difference_by_degree, exact.difference_by_degree, strict=True
        ):
            self.assertTrue(close(a, b, 1e-8))

    def test_mesh_without_a_step_is_refused(self) -> None:
        """A single node or zero steps cannot be halved."""
        with self.assertRaises(ValueError):
            flow_step_halving(sq_rhs, [0.5], order=2, times=[0.0])
        with self.assertRaises(ValueError):
            flow_step_halving(sq_rhs, [0.5], order=2, step=0.1, steps=0)

    def test_float_midpoint_that_collapses_is_refused(self) -> None:
        """Adjacent floats have no midpoint of their own."""
        left = 1.0
        right = math.nextafter(left, 2.0)
        with self.assertRaises(ValueError):
            flow_step_halving(sq_rhs, [0.5], order=1, times=[left, right])


class FlowValidationTests(unittest.TestCase):
    """Refusals of malformed arguments and of misbehaving right-hand sides."""

    @staticmethod
    def _rhs(t: Any, y: Sequence[Any]) -> tuple[Any, ...]:
        """Return ``y' = y``."""
        return (y[0],)

    def _run(self, **overrides: Any) -> FlowExpansion:
        """Run a float expansion of ``y' = y`` with keyword overrides."""
        arguments: dict[str, Any] = {
            "rhs": self._rhs,
            "y0": [1.0],
            "order": 1,
            "step": 0.1,
            "steps": 2,
        }
        arguments.update(overrides)
        return flow_expansion(**arguments)

    def test_baseline_runs(self) -> None:
        """The unmodified call used below succeeds and is the exponential map."""
        expansion = self._run(method="rk4")
        self.assertTrue(
            close(expansion.state_transition_matrix()[0][0], math.exp(0.2), 1e-6)
        )

    def test_unknown_method(self) -> None:
        """A method outside ``FLOW_METHODS`` is a value error."""
        for method in ("rk5", "RK4", "", None):
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    self._run(method=method)

    def test_initial_state_validation(self) -> None:
        """Empty and non-sequence ``y0`` are refused."""
        with self.assertRaises(ValueError):
            self._run(y0=[])
        for bad in ("1", b"1", 1.0, None):
            with self.subTest(y0=bad):
                with self.assertRaises(TypeError):
                    self._run(y0=bad)

    def test_mesh_description_is_exclusive_and_complete(self) -> None:
        """``times`` excludes ``step``/``steps``; one of the two forms is needed."""
        with self.assertRaises(ValueError):
            self._run(times=[0.0, 0.1], step=0.1, steps=1)
        with self.assertRaises(ValueError):
            self._run(times=[0.0, 0.1], step=0.1, steps=None)
        with self.assertRaises(ValueError):
            self._run(times=[0.0, 0.1], step=None, steps=1)
        with self.assertRaises(ValueError):
            self._run(step=None, steps=None)
        with self.assertRaises(ValueError):
            self._run(step=0.1, steps=None)
        with self.assertRaises(ValueError):
            self._run(step=None, steps=2)

    def test_mesh_must_be_strictly_monotone(self) -> None:
        """Repeated, turning or empty meshes are value errors."""
        for times in (
            [0.0, 1.0, 0.5],
            [0.0, 1.0, 1.0],
            [0.0, -1.0, -0.5],
            [1.0, 1.0],
            [],
        ):
            with self.subTest(times=times):
                with self.assertRaises(ValueError):
                    self._run(times=times, step=None, steps=None)
        for times in ([0.0, 0.5, 1.0], [1.0, 0.5, 0.0]):
            with self.subTest(times=times):
                expansion = self._run(times=times, step=None, steps=None)
                self.assertEqual(expansion.times, tuple(times))

    def test_step_and_steps_validation(self) -> None:
        """Zero step, negative or non-integer ``steps`` are refused."""
        with self.assertRaises(ValueError):
            self._run(step=0.0)
        with self.assertRaises(ValueError):
            self._run(steps=-1)
        for bad in (True, 2.0, "2"):
            with self.subTest(steps=bad):
                with self.assertRaises(TypeError):
                    self._run(steps=bad)
        with self.assertRaises(ValueError):
            self._run(step=float("nan"))
        with self.assertRaises(ValueError):
            self._run(step=float("inf"))

    def test_times_must_be_a_sequence_of_numbers(self) -> None:
        """A string or a non-sequence mesh is a type error."""
        for bad in ("01", 0.5):
            with self.subTest(times=bad):
                with self.assertRaises(TypeError):
                    self._run(times=bad, step=None, steps=None)

    def test_parameters_validation(self) -> None:
        """A string of parameters is a type error."""
        with self.assertRaises(TypeError):
            self._run(parameters="1")

    def test_rhs_must_return_the_right_shape(self) -> None:
        """Wrong length, a string, a scalar or a bad entry is rejected."""
        with self.assertRaises(ValueError):
            self._run(rhs=lambda t, y: (y[0], y[0]))
        with self.assertRaises(ValueError):
            self._run(rhs=lambda t, y: ())
        with self.assertRaises(TypeError):
            self._run(rhs=lambda t, y: "a")
        with self.assertRaises(TypeError):
            self._run(rhs=lambda t, y: y[0])
        with self.assertRaises(TypeError):
            self._run(rhs=lambda t, y: ("a",))
        with self.assertRaises(TypeError):
            self._run(rhs=lambda t, y: (None,))

    def test_rhs_receives_the_parameters_only_when_given(self) -> None:
        """Two arguments without parameters, three with."""
        seen = []

        def rhs(t: Any, y: Sequence[Any], *rest: Any) -> tuple[Any, ...]:
            """Record the number of extra arguments."""
            seen.append(len(rest))
            return (y[0],)

        self._run(rhs=rhs)
        self.assertEqual(set(seen), {0})
        seen.clear()
        self._run(rhs=rhs, parameters=[2.0])
        self.assertEqual(set(seen), {1})

    def test_overflow_in_float_mode_raises_arithmetic_error(self) -> None:
        """A blow-up gives an error, not an infinite or undefined coefficient."""
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                with self.assertRaises(ArithmeticError):
                    flow_expansion(
                        sq_rhs,
                        [1e200],
                        order=2,
                        step=1.0,
                        steps=3,
                        method=method,
                    )

    def test_overflow_error_names_the_step(self) -> None:
        """The message of the overflow error says at which step it happened."""
        with self.assertRaises(ArithmeticError) as caught:
            flow_expansion(sq_rhs, [1e200], order=2, step=1.0, steps=3, method="euler")
        self.assertIn("step", str(caught.exception))

    def test_series_size_limit_is_checked_before_integrating(self) -> None:
        """Too many coefficients: ``SeriesSizeError`` and no call of ``rhs``."""
        calls = []

        def rhs(t: Any, y: Sequence[Any]) -> tuple[Any, ...]:
            """Record every call."""
            calls.append(t)
            return (y[0], y[1])

        with self.assertRaises(SeriesSizeError):
            flow_expansion(
                rhs,
                [1.0, 2.0],
                order=3,
                step=0.1,
                steps=2,
                max_coefficients=9,
            )
        self.assertEqual(calls, [])
        expansion = flow_expansion(
            rhs, [1.0, 2.0], order=3, step=0.1, steps=2, max_coefficients=10
        )
        self.assertEqual(expansion.coefficient_count, 10)
        with self.assertRaises(SeriesSizeError):
            flow_step_halving(
                rhs, [1.0, 2.0], order=3, step=0.1, steps=2, max_coefficients=9
            )

    def test_method_constants(self) -> None:
        """The methods and their orders."""
        self.assertEqual(FLOW_METHODS, ("euler", "heun", "rk4"))
        self.assertEqual(FLOW_METHOD_ORDERS, {"euler": 1, "heun": 2, "rk4": 4})


# ---------------------------------------------------------------------------
# Gaussian moments
# ---------------------------------------------------------------------------

COVARIANCES: dict[str, list[list[Fraction]]] = {
    "2d": [[F(2), F(1, 2)], [F(1, 2), F(3, 4)]],
    "2d-singular": [[F(1), F(2)], [F(2), F(4)]],
    "2d-zero-variance": [[F(0), F(0)], [F(0), F(3)]],
    "3d": [
        [F(2), F(1, 2), F(-1, 3)],
        [F(1, 2), F(1), F(1, 4)],
        [F(-1, 3), F(1, 4), F(3, 2)],
    ],
    "3d-singular": [
        [F(1), F(2), F(-1)],
        [F(2), F(4), F(-2)],
        [F(-1), F(-2), F(1)],
    ],
    "3d-zero-variance": [
        [F(2), F(0), F(1, 3)],
        [F(0), F(0), F(0)],
        [F(1, 3), F(0), F(1)],
    ],
}


def moment_program(x: Sequence[Any]) -> tuple[Any, ...]:
    """Two polynomial outputs of two variables, degree 3."""
    return (
        x[0] * x[0] * x[1] + 2 * x[0],
        3 + x[1] * x[1] * x[1] - x[0] * x[1],
    )


def moment_program_3d(x: Sequence[Any]) -> tuple[Any, ...]:
    """Two polynomial outputs of three variables, degree 2."""
    return (x[0] * x[1] + x[2], x[2] * x[2] - x[0] + 1)


class IsserlisMemo:
    """Gaussian monomial moments by the Isserlis theorem, with a cache."""

    def __init__(self, covariance: Sequence[Sequence[Fraction]]) -> None:
        """Store the covariance."""
        self.covariance = covariance
        self.cache: dict[tuple[int, ...], Fraction] = {}

    def __call__(self, alpha: tuple[int, ...]) -> Fraction:
        """Return ``E[x^alpha]``."""
        if alpha not in self.cache:
            self.cache[alpha] = so.isserlis_moment(alpha, self.covariance)
        return self.cache[alpha]


def oracle_mean_cov(
    polys: Sequence[so.Poly],
    covariance: Sequence[Sequence[Fraction]],
    degree_limit: int | None = None,
) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Return mean and covariance from the Isserlis sums over the terms.

    The mean is ``sum c_alpha E[x^alpha]`` and the covariance
    ``sum c_alpha c'_beta E[x^(alpha+beta)] - mean mean'``, with terms above
    ``degree_limit`` dropped.
    """
    moment = IsserlisMemo(covariance)
    terms = [
        [(a, c) for a, c in p.items() if degree_limit is None or sum(a) <= degree_limit]
        for p in polys
    ]
    means = [sum((c * moment(a) for a, c in t), F(0)) for t in terms]
    size = len(polys)
    cov = [[F(0)] * size for _ in range(size)]
    for i in range(size):
        for j in range(size):
            total = F(0)
            for a, ca in terms[i]:
                for b, cb in terms[j]:
                    total += (
                        ca
                        * cb
                        * moment(tuple(p + q for p, q in zip(a, b, strict=True)))
                    )
            cov[i][j] = total - means[i] * means[j]
    return means, cov


def as_rows(matrix: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """Return a matrix of tuples as a list of lists."""
    return [list(row) for row in matrix]


class GaussianMonomialMomentTests(unittest.TestCase):
    """Moments of Gaussian monomials against the Isserlis theorem."""

    def test_equals_isserlis_up_to_degree_six(self) -> None:
        """Every exponent of total degree at most 6, rational ``==``."""
        for name, covariance in COVARIANCES.items():
            dimension = len(covariance)
            with self.subTest(covariance=name):
                moments = gaussian_monomial_moments(covariance, 6, exact=True)
                self.assertEqual(set(moments), set(so.graded_exponents(dimension, 6)))
                for alpha, value in moments.items():
                    self.assertIsInstance(value, Fraction)
                    self.assertEqual(
                        value,
                        so.isserlis_moment(alpha, covariance),
                        msg=f"{alpha}",
                    )

    def test_odd_moments_are_exactly_zero(self) -> None:
        """Odd total degree gives an exact zero."""
        for name, covariance in COVARIANCES.items():
            with self.subTest(covariance=name):
                moments = gaussian_monomial_moments(covariance, 7, exact=True)
                odd = [v for a, v in moments.items() if sum(a) % 2]
                self.assertTrue(odd)
                self.assertTrue(all(v == 0 for v in odd))

    def test_univariate_double_factorial(self) -> None:
        """``E[x^(2k)] = (2k - 1)!! s^(2k)`` for a rational variance."""
        variance = F(3, 5)
        moments = gaussian_monomial_moments([[variance]], 10, exact=True)
        for k in range(6):
            double_factorial = math.prod(range(1, 2 * k, 2))
            self.assertEqual(moments[(2 * k,)], double_factorial * variance**k)

    def test_degree_zero_and_second_moments(self) -> None:
        """Degree 0 is ``{0: 1}``; degree-2 moments are the covariance."""
        covariance = COVARIANCES["3d"]
        self.assertEqual(
            gaussian_monomial_moments(covariance, 0, exact=True), {(0, 0, 0): F(1)}
        )
        moments = gaussian_monomial_moments(covariance, 2, exact=True)
        for i in range(3):
            for j in range(3):
                alpha = [0, 0, 0]
                alpha[i] += 1
                alpha[j] += 1
                self.assertEqual(moments[tuple(alpha)], covariance[i][j])

    def test_zero_variance_variable_is_a_constant(self) -> None:
        """Any moment with a positive exponent of a zero-variance variable is 0."""
        moments = gaussian_monomial_moments(
            COVARIANCES["3d-zero-variance"], 6, exact=True
        )
        for alpha, value in moments.items():
            if alpha[1] > 0:
                self.assertEqual(value, 0)

    def test_float_moments_agree_with_exact(self) -> None:
        """Float results match the exact ones to rounding; floats are floats."""
        covariance = [[2.0, 0.5], [0.5, 0.75]]
        exact = gaussian_monomial_moments(covariance, 6, exact=True)
        floats = gaussian_monomial_moments(covariance, 6)
        self.assertEqual(set(exact), set(floats))
        for alpha, value in floats.items():
            self.assertIsInstance(value, float)
            self.assertTrue(close(value, float(exact[alpha]), 1e-13), msg=f"{alpha}")

    def test_exact_mode_accepts_float_entries_as_stored(self) -> None:
        """A float entry is taken as the rational number it stores."""
        moments = gaussian_monomial_moments([[0.1]], 4, exact=True)
        self.assertEqual(moments[(4,)], 3 * F(0.1) ** 2)

    def test_validation(self) -> None:
        """Refusals of the covariance and of the degree."""
        good = [[F(1), F(0)], [F(0), F(1)]]
        with self.assertRaises(ValueError):
            gaussian_monomial_moments([[F(1), F(1, 2)], [F(1, 3), F(1)]], 2)
        with self.assertRaises(ValueError):
            gaussian_monomial_moments([[F(-1), F(0)], [F(0), F(1)]], 2)
        with self.assertRaises(ValueError):
            gaussian_monomial_moments([[F(1), F(2)], [F(2), F(1)]], 2, exact=True)
        with self.assertRaises(ValueError):
            gaussian_monomial_moments([[1.0, 2.0], [2.0, 1.0]], 2)
        with self.assertRaises(ValueError):
            gaussian_monomial_moments([[F(1), F(0)]], 2)
        with self.assertRaises(ValueError):
            gaussian_monomial_moments([[F(1)], [F(0)]], 2)
        with self.assertRaises(ValueError):
            gaussian_monomial_moments([], 2)
        with self.assertRaises(ValueError):
            gaussian_monomial_moments(good, -1)
        with self.assertRaises(ValueError):
            gaussian_monomial_moments([[float("nan")]], 2)
        for bad in (True, 2.0, "2", None):
            with self.subTest(degree=bad):
                with self.assertRaises(TypeError):
                    gaussian_monomial_moments(good, bad)  # type: ignore[arg-type]
        for bad_cov in ("ab", 1.0, None, [1.0, 2.0]):
            with self.subTest(covariance=bad_cov):
                with self.assertRaises(TypeError):
                    gaussian_monomial_moments(bad_cov, 2)  # type: ignore[arg-type]

    def test_boundary_covariances_are_accepted(self) -> None:
        """Perfect correlation and a singular matrix are admissible."""
        moments = gaussian_monomial_moments([[1.0, 1.0], [1.0, 1.0]], 4)
        self.assertEqual(moments[(2, 2)], 3.0)
        self.assertEqual(moments[(1, 3)], 3.0)

    def test_moment_count_limit(self) -> None:
        """More moments than ``max_moments`` raise ``SeriesSizeError``."""
        covariance = COVARIANCES["2d"]
        count = math.comb(2 + 6, 6)
        with self.assertRaises(SeriesSizeError):
            gaussian_monomial_moments(covariance, 6, max_moments=count - 1)
        self.assertEqual(
            len(gaussian_monomial_moments(covariance, 6, max_moments=count)), count
        )


class GaussianMomentsOfMapTests(unittest.TestCase):
    """Mean and covariance of a Taylor map of a Gaussian displacement."""

    CASES = (
        ("2d-order3", moment_program, [F(1, 2), F(-1, 3)], 3, "2d"),
        ("2d-order2-truncated", moment_program, [F(1, 2), F(-1, 3)], 2, "2d"),
        ("2d-singular", moment_program, [F(-1), F(1, 4)], 3, "2d-singular"),
        ("2d-zero-variance", moment_program, [F(1, 3), F(1, 2)], 3, "2d-zero-variance"),
        ("3d-order2", moment_program_3d, [F(1), F(2), F(-1)], 2, "3d"),
        ("3d-singular", moment_program_3d, [F(1, 2), F(0), F(1, 5)], 2, "3d-singular"),
    )

    def _oracle_polys(
        self, program: Callable[..., Any], centre: Sequence[Fraction], order: int
    ) -> list[so.Poly]:
        """Run the program on oracle variables and return the polynomials."""
        return [p.poly for p in program(oracle_variables(centre, order))]

    def test_mean_and_covariance_equal_isserlis_sums(self) -> None:
        """Exact moments of the map equal the oracle sums, ``==`` on rationals."""
        for name, program, centre, order, cov_name in self.CASES:
            with self.subTest(case=name):
                covariance = COVARIANCES[cov_name]
                taylor = taylor_expand(program, centre, order, exact=True)
                result = gaussian_moments_of_map(taylor, covariance)
                polys = self._oracle_polys(program, centre, order)
                means, cov = oracle_mean_cov(polys, covariance)
                self.assertIsInstance(result, PolynomialMoments)
                self.assertEqual(list(result.mean), means)
                self.assertEqual(as_rows(result.covariance), cov)
                self.assertTrue(result.exact)
                self.assertEqual(result.order, order)
                self.assertEqual(result.moment_degree, 2 * order)

    def test_by_order_entries_are_moments_of_truncations(self) -> None:
        """Entry ``k`` equals the oracle moments of the degree-``k`` truncation."""
        for name, program, centre, order, cov_name in self.CASES:
            with self.subTest(case=name):
                covariance = COVARIANCES[cov_name]
                taylor = taylor_expand(program, centre, order, exact=True)
                result = gaussian_moments_of_map(taylor, covariance)
                polys = self._oracle_polys(program, centre, order)
                self.assertEqual(len(result.mean_by_order), order + 1)
                self.assertEqual(len(result.covariance_by_order), order + 1)
                for k in range(order + 1):
                    means, cov = oracle_mean_cov(polys, covariance, k)
                    self.assertEqual(list(result.mean_by_order[k]), means)
                    self.assertEqual(as_rows(result.covariance_by_order[k]), cov)
                self.assertEqual(result.mean_by_order[-1], result.mean)
                self.assertEqual(result.covariance_by_order[-1], result.covariance)

    def test_by_order_matches_truncated_map(self) -> None:
        """The moments of ``map.truncate(k)`` equal entry ``k`` (same code, order k)."""
        name, program, centre, order, cov_name = self.CASES[0]
        covariance = COVARIANCES[cov_name]
        taylor = taylor_expand(program, centre, order, exact=True)
        result = gaussian_moments_of_map(taylor, covariance)
        for k in range(order + 1):
            with self.subTest(order=k):
                lower = gaussian_moments_of_map(taylor.truncate(k), covariance)
                self.assertEqual(lower.mean, result.mean_by_order[k])
                self.assertEqual(lower.covariance, result.covariance_by_order[k])

    def test_covariance_is_symmetric_with_nonnegative_variances(self) -> None:
        """Exact covariance is symmetric and has nonnegative diagonal."""
        for name, program, centre, order, cov_name in self.CASES:
            with self.subTest(case=name):
                taylor = taylor_expand(program, centre, order, exact=True)
                result = gaussian_moments_of_map(taylor, COVARIANCES[cov_name])
                size = len(result.mean)
                for matrix in (result.covariance, *result.covariance_by_order):
                    for i in range(size):
                        self.assertGreaterEqual(matrix[i][i], 0)
                        for j in range(size):
                            self.assertEqual(matrix[i][j], matrix[j][i])

    def test_float_moments_agree_with_exact(self) -> None:
        """A float map and covariance give the exact result to 1e-12."""
        centre = [0.5, -0.25]
        covariance = [[2.0, 0.5], [0.5, 0.75]]
        exact_map = taylor_expand(moment_program, [F(v) for v in centre], 3, exact=True)
        exact = gaussian_moments_of_map(
            exact_map, [[F(v) for v in row] for row in covariance]
        )
        floats = gaussian_moments_of_map(
            taylor_expand(moment_program, centre, 3), covariance
        )
        self.assertFalse(floats.exact)
        for i in range(2):
            self.assertTrue(close(floats.mean[i], float(exact.mean[i]), 1e-12))
            for j in range(2):
                self.assertTrue(
                    close(
                        floats.covariance[i][j],
                        float(exact.covariance[i][j]),
                        1e-11,
                        1e-12,
                    )
                )
                self.assertEqual(floats.covariance[i][j], floats.covariance[j][i])
        for k in range(4):
            for i in range(2):
                self.assertTrue(
                    close(
                        floats.mean_by_order[k][i],
                        float(exact.mean_by_order[k][i]),
                        1e-12,
                        1e-14,
                    )
                )

    def test_linear_map_gives_mean_and_a_p_at(self) -> None:
        """For ``g = A x + b``: mean ``A c + b`` and covariance ``A P A'``."""
        a = [[F(2), F(-1, 2)], [F(1, 3), F(1)], [F(0), F(5, 4)]]
        b = [F(1, 7), F(-2), F(3, 5)]
        centre = [F(1, 2), F(-1, 3)]
        covariance = COVARIANCES["2d"]

        def program(x: Sequence[Any]) -> tuple[Any, ...]:
            """Return ``A x + b``."""
            return tuple(
                row[0] * x[0] + row[1] * x[1] + b[i] for i, row in enumerate(a)
            )

        for order in (1, 2):
            with self.subTest(order=order):
                result = gaussian_moments_of_map(
                    taylor_expand(program, centre, order, exact=True), covariance
                )
                expected_mean = [
                    row[0] * centre[0] + row[1] * centre[1] + b[i]
                    for i, row in enumerate(a)
                ]
                transpose = [list(col) for col in zip(*a, strict=True)]
                expected_cov = multiply_matrices(
                    multiply_matrices(a, covariance), transpose
                )
                self.assertEqual(list(result.mean), expected_mean)
                self.assertEqual(as_rows(result.covariance), expected_cov)

    def test_square_has_mean_s2_and_variance_two_s2_squared(self) -> None:
        """``g = dx^2`` with variance ``s2``: mean ``s2``, variance ``2 s2^2``."""
        for variance in (F(1), F(3, 7), F(9, 4)):
            with self.subTest(variance=variance):
                taylor = taylor_expand(lambda x: x[0] * x[0], [F(0)], 2, exact=True)
                result = gaussian_moments_of_map(taylor, [[variance]])
                self.assertEqual(result.mean, (variance,))
                self.assertEqual(result.covariance, ((2 * variance**2,),))
                self.assertEqual(result.mean_by_order[1], (F(0),))
                self.assertEqual(result.covariance_by_order[1], ((F(0),),))

    def test_exponential_polynomial_mean_converges_to_lognormal(self) -> None:
        """Taylor polynomial of ``exp`` has mean ``sum_{k<=p/2} s^(2k) / (2^k k!)``.

        With variance ``s = 1/2`` the exact lognormal mean is ``exp(s / 2)``; the
        polynomial mean must approach it, with an error below ``1e-6`` at ``p=10``.
        """
        variance = F(1, 2)

        def program(x: Sequence[Any]) -> tuple[Any, ...]:
            """Return the Taylor polynomial of the exponential at 0, order 10."""
            total = 1 + x[0]
            power = x[0]
            for k in range(2, 11):
                power = power * x[0]
                total = total + F(1, math.factorial(k)) * power
            return (total,)

        taylor = taylor_expand(program, [F(0)], 10, exact=True)
        result = gaussian_moments_of_map(taylor, [[variance]])
        for k in range(11):
            expected = sum(
                (variance**j / (2**j * math.factorial(j)) for j in range(k // 2 + 1)),
                F(0),
            )
            self.assertEqual(result.mean_by_order[k], (expected,), msg=f"{k}")
        with mpmath.workdps(40):
            target = mpmath.exp(mpmath.mpf(1) / 4)
            mean = result.mean[0]
            error = abs(mpmath.mpf(mean.numerator) / mean.denominator - target)
        self.assertLess(float(error), 1e-6)
        self.assertGreater(float(error), 0.0)
        # The mean of the truncation never decreases with the order.
        values = [m[0] for m in result.mean_by_order]
        self.assertEqual(values, sorted(values))

    def test_monte_carlo_cross_check(self) -> None:
        """Seeded sample of a float map: mean and covariance within 5 standard errors.

        The sample mean of ``g_i`` has standard error ``sd / sqrt(N)``. For the
        covariance entries the average of ``(g_i - m_i)(g_j - m_j)``, with the
        exact means ``m``, has standard error ``sd(product) / sqrt(N)``.
        """
        centre = [0.5, -0.25]
        covariance = [[2.0, 0.5], [0.5, 0.75]]
        result = gaussian_moments_of_map(
            taylor_expand(moment_program, centre, 3), covariance
        )
        rng = random.Random(20260213)
        s0 = math.sqrt(covariance[0][0])
        rho_term = covariance[0][1] / s0
        s1 = math.sqrt(covariance[1][1] - rho_term**2)
        count = 100_000
        outputs = []
        for _ in range(count):
            z0, z1 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
            dx0 = s0 * z0
            dx1 = rho_term * z0 + s1 * z1
            outputs.append(moment_program((centre[0] + dx0, centre[1] + dx1)))
        for i in range(2):
            sample = [o[i] for o in outputs]
            average = sum(sample) / count
            deviation = math.sqrt(sum((v - average) ** 2 for v in sample) / (count - 1))
            self.assertLess(
                abs(average - result.mean[i]), 5 * deviation / math.sqrt(count)
            )
        for i in range(2):
            for j in range(i + 1):
                products = [
                    (o[i] - result.mean[i]) * (o[j] - result.mean[j]) for o in outputs
                ]
                average = sum(products) / count
                deviation = math.sqrt(
                    sum((v - average) ** 2 for v in products) / (count - 1)
                )
                self.assertLess(
                    abs(average - result.covariance[i][j]),
                    5 * deviation / math.sqrt(count),
                    msg=f"{i},{j}",
                )

    def test_validation_of_the_covariance_and_the_map(self) -> None:
        """Shape, symmetry, diagonal and Cauchy-Schwarz refusals; non-map input."""
        taylor = taylor_expand(moment_program, [F(1), F(1)], 2, exact=True)
        with self.assertRaises(ValueError):
            gaussian_moments_of_map(taylor, [[F(1), F(1, 2)], [F(1, 3), F(1)]])
        with self.assertRaises(ValueError):
            gaussian_moments_of_map(taylor, [[F(-1), F(0)], [F(0), F(1)]])
        with self.assertRaises(ValueError):
            gaussian_moments_of_map(taylor, [[F(1), F(2)], [F(2), F(1)]])
        with self.assertRaises(ValueError):
            gaussian_moments_of_map(taylor, [[F(1)]])
        with self.assertRaises(ValueError):
            gaussian_moments_of_map(taylor, [[F(1), F(0), F(0)]] * 2)
        with self.assertRaises(ValueError):
            gaussian_moments_of_map(taylor, [[F(1), F(0)]])
        with self.assertRaises(TypeError):
            gaussian_moments_of_map(taylor, "ab")  # type: ignore[arg-type]
        for bad in (None, [1.0], "map", 3):
            with self.subTest(map=bad):
                with self.assertRaises(TypeError):
                    gaussian_moments_of_map(bad, [[1.0]])  # type: ignore[arg-type]
        self.assertIsInstance(taylor, TaylorMap)

    def test_moment_limit(self) -> None:
        """``C(d + 2p, 2p)`` above ``max_moments`` is a ``SeriesSizeError``."""
        taylor = taylor_expand(moment_program, [F(1), F(1)], 3, exact=True)
        needed = math.comb(2 + 6, 6)
        covariance = COVARIANCES["2d"]
        with self.assertRaises(SeriesSizeError):
            gaussian_moments_of_map(taylor, covariance, max_moments=needed - 1)
        result = gaussian_moments_of_map(taylor, covariance, max_moments=needed)
        self.assertEqual(result.moment_degree, 6)


class FlowMomentsEndToEndTests(unittest.TestCase):
    """Moments of a flow expansion against the oracle polynomial."""

    def test_duffing_final_state_moments_equal_the_oracle(self) -> None:
        """Mean and covariance of the final Duffing state, exactly."""
        covariance = [[F(1, 100), F(1, 200)], [F(1, 200), F(1, 50)]]
        mesh = uniform_mesh(F(0), F(1, 10), 2)
        for method in ("euler", "heun", "rk4"):
            with self.subTest(method=method):
                expansion = flow_expansion(
                    duffing_rhs,
                    [F(1, 2), F(-1, 3)],
                    order=3,
                    times=mesh,
                    method=method,
                    exact=True,
                )
                result = gaussian_moments_of_map(expansion.map, covariance)
                polys = oracle_flow(
                    duffing_rhs, [F(1, 2), F(-1, 3)], None, 3, mesh, method
                )
                means, cov = oracle_mean_cov(polys, covariance)
                self.assertEqual(list(result.mean), means)
                self.assertEqual(as_rows(result.covariance), cov)

    def test_state_and_parameter_covariance(self) -> None:
        """Parameters follow the state in the covariance of a logistic flow."""
        covariance = [[F(1, 50), F(1, 100)], [F(1, 100), F(1, 40)]]
        case = EXACT_CASES[2]
        mesh = case["meshes"]["uniform"]
        expansion = run_exact(case, mesh, "rk4")
        result = gaussian_moments_of_map(expansion.map, covariance)
        polys = oracle_flow(
            case["rhs"], case["y0"], case["theta"], case["order"], mesh, "rk4"
        )
        means, cov = oracle_mean_cov(polys, covariance)
        self.assertEqual(list(result.mean), means)
        self.assertEqual(as_rows(result.covariance), cov)

    def test_zero_covariance_returns_the_reference_state(self) -> None:
        """No uncertainty: mean is the final state and the covariance vanishes."""
        mesh = uniform_mesh(F(0), F(1, 10), 2)
        expansion = flow_expansion(
            duffing_rhs,
            [F(1, 2), F(-1, 3)],
            order=2,
            times=mesh,
            method="heun",
            exact=True,
        )
        zero = [[F(0), F(0)], [F(0), F(0)]]
        result = gaussian_moments_of_map(expansion.map, zero)
        self.assertEqual(result.mean, expansion.final_state)
        self.assertEqual(as_rows(result.covariance), zero)

    def test_linear_flow_covariance_is_m_p_mt(self) -> None:
        """For a linear system the final covariance is ``M P M'`` exactly."""
        mesh = uniform_mesh(F(0), F(1, 10), 3)
        covariance = [[F(1, 10), F(1, 40)], [F(1, 40), F(1, 5)]]
        for method in FLOW_METHODS:
            with self.subTest(method=method):
                expansion = flow_expansion(
                    linear_rhs(LINEAR_A),
                    [F(1, 2), F(-2, 3)],
                    order=2,
                    times=mesh,
                    method=method,
                    exact=True,
                )
                result = gaussian_moments_of_map(expansion.map, covariance)
                matrix = identity(2)
                for left, right in zip(mesh, mesh[1:], strict=False):
                    matrix = multiply_matrices(
                        one_step_matrix(LINEAR_A, right - left, method), matrix
                    )
                transpose = [list(col) for col in zip(*matrix, strict=True)]
                self.assertEqual(
                    as_rows(result.covariance),
                    multiply_matrices(multiply_matrices(matrix, covariance), transpose),
                )
                self.assertEqual(result.mean, expansion.final_state)


if __name__ == "__main__":
    unittest.main()
