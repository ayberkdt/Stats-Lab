"""Tests for the reverse sweep through the fixed-step RK4 flow.

Expected values come from routes that do not use the code under test:

- the closed form of the discrete map for ``x' = -theta x``: one RK4 step
  multiplies ``x`` by ``R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24`` with
  ``z = -theta h``, so ``x_k = x_0 R^k`` and the discrete objective and its
  exact derivative follow in ``fractions.Fraction`` arithmetic;
- the forward tangent of the same discrete map,
  :func:`uncertis.numerics.rk4_state_sensitivity`, combined with the cost by
  the chain rule written in the test;
- central differences of the very same discrete objective, built from
  :func:`uncertis.numerics.integrate_fixed_step`, with the order read from a
  least-squares slope of log error against log step;
- the dot-product identity ``<J v, w> = <v, J' w>`` and the checkpoint
  bookkeeping ``ceil(N / c)`` written out by hand.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from uncertis.numerics import (
    AdjointGradient,
    AutodiffUnsupportedError,
    admath,
    integrate_fixed_step,
    rk4_adjoint_gradient,
    rk4_state_sensitivity,
)


def decay_rhs(t: float, x: Sequence[float], theta: Sequence[float]) -> list[float]:
    """Return ``-theta x`` (exponential decay).

    References:
        [EQ-NUM-ODE-007].

    """
    return [-theta[0] * x[0]]


def lotka_volterra(t: float, x: Sequence[float], theta: Sequence[float]) -> list[float]:
    """Return the Lotka-Volterra slopes with four parameters.

    References:
        [EQ-NUM-ODE-007].

    """
    return [
        theta[0] * x[0] - theta[1] * x[0] * x[1],
        -theta[2] * x[1] + theta[3] * x[0] * x[1],
    ]


def oscillator(t: float, x: Sequence[float], theta: Sequence[float]) -> list[float]:
    """Return a damped oscillator ``x'' = -k x - c v`` with ``theta = (k, c)``.

    References:
        [EQ-NUM-ODE-007].

    """
    return [x[1], -theta[0] * x[0] - theta[1] * x[1]]


def decay_vjp_y(
    t: float, x: Sequence[float], theta: Sequence[float], w: Sequence[float]
) -> list[float]:
    """Return ``w' f_x = -theta w`` for decay.

    References:
        [EQ-NUM-ODE-007].

    """
    return [-theta[0] * w[0]]


def decay_vjp_theta(
    t: float, x: Sequence[float], theta: Sequence[float], w: Sequence[float]
) -> list[float]:
    """Return ``w' f_theta = -x w`` for decay.

    References:
        [EQ-NUM-ODE-007].

    """
    return [-x[0] * w[0]]


def rank_matrix_rhs(
    size: int,
) -> tuple[
    Callable[..., list[float]], Callable[..., list[float]], Callable[..., list[float]]
]:
    """Return ``f = A x`` with ``A`` the row-major reshape of ``theta``.

    References:
        [EQ-NUM-ODE-007].

    """

    def rhs(t: float, x: Sequence[float], theta: Sequence[float]) -> list[float]:
        """Return ``A x``.

        References:
            [EQ-NUM-ODE-007].

        """
        return [
            sum(theta[size * i + j] * x[j] for j in range(size)) for i in range(size)
        ]

    def vjp_y(
        t: float, x: Sequence[float], theta: Sequence[float], w: Sequence[float]
    ) -> list[float]:
        """Return ``A' w``.

        References:
            [EQ-NUM-ODE-007].

        """
        return [
            sum(theta[size * i + j] * w[i] for i in range(size)) for j in range(size)
        ]

    def vjp_theta(
        t: float, x: Sequence[float], theta: Sequence[float], w: Sequence[float]
    ) -> list[float]:
        """Return ``w x'`` flattened row-major.

        References:
            [EQ-NUM-ODE-007].

        """
        return [w[i] * x[j] for i in range(size) for j in range(size)]

    return rhs, vjp_y, vjp_theta


def stability_polynomial(z: Fraction) -> Fraction:
    """Return ``R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24`` exactly.

    References:
        [EQ-NUM-ODE-004].

    """
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


def stability_derivative(z: Fraction) -> Fraction:
    """Return ``R'(z) = 1 + z + z^2/2 + z^3/6`` exactly.

    References:
        [EQ-NUM-ODE-004].

    """
    return 1 + z + z**2 / 2 + z**3 / 6


def slope_of(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Return the least-squares slope of ``log ys`` against ``log xs``.

    References:
        [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

    """
    lx = [math.log(v) for v in xs]
    ly = [math.log(v) for v in ys]
    mx = math.fsum(lx) / len(lx)
    my = math.fsum(ly) / len(ly)
    num = math.fsum((a - mx) * (b - my) for a, b in zip(lx, ly, strict=True))
    den = math.fsum((a - mx) ** 2 for a in lx)
    return num / den


class ExactDecayTests(unittest.TestCase):
    """Closed-form discrete objective of the linear decay flow."""

    theta = Fraction(3, 2)
    h = Fraction(1, 8)
    x0 = Fraction(2)
    steps = 6

    def exact(
        self, observed: dict[int, Fraction], weight: Fraction, theta_start: bool
    ) -> tuple[Fraction, Fraction]:
        """Return ``Q`` and ``dQ/dtheta`` with ``Q = x_N^2/2 + sum w (x_k-d)^2/2``.

        With ``theta_start`` the initial state is ``x_0 = a theta`` (``a`` is
        ``self.x0``) and depends on the parameter.

        References:
            [EQ-NUM-ODE-007].

        """
        z = -self.theta * self.h
        r, dr = stability_polynomial(z), stability_derivative(z) * (-self.h)
        start = self.x0 * self.theta if theta_start else self.x0
        dstart = self.x0 if theta_start else Fraction(0)

        def state(k: int) -> tuple[Fraction, Fraction]:
            """Return ``x_k`` and ``dx_k/dtheta``.

            References:
                [EQ-NUM-ODE-004].

            """
            value = start * r**k
            slope = dstart * r**k + (start * k * r ** (k - 1) * dr if k else 0)
            return value, Fraction(slope)

        xn, dxn = state(self.steps)
        q = xn * xn / 2
        dq = xn * dxn
        for k, d in observed.items():
            xk, dxk = state(k)
            q += weight * (xk - d) ** 2 / 2
            dq += weight * (xk - d) * dxk
        return q, dq

    def solve(self, theta_start: bool = False, **kwargs: object) -> AdjointGradient:
        """Return the adjoint result for the decay problem with observations.

        References:
            [EQ-NUM-ODE-007].

        """
        start = float(self.x0 * self.theta) if theta_start else float(self.x0)
        sens = [[float(self.x0)]] if theta_start else None
        return rk4_adjoint_gradient(
            decay_rhs,
            [float(self.theta)],
            [start],
            step=float(self.h),
            steps=self.steps,
            terminal_cost=lambda x, th: 0.5 * x[0] * x[0],
            observations={2: [0.7], 5: [-0.1]},
            observation_weights=[2.0],
            initial_sensitivity=sens,
            **kwargs,  # type: ignore[arg-type]
        )

    def test_gradient_matches_exact_fractions(self) -> None:
        """The objective and gradient equal the exact rational values."""
        q, dq = self.exact(
            {2: Fraction(7, 10), 5: Fraction(-1, 10)}, Fraction(2), False
        )
        result = self.solve()
        self.assertAlmostEqual(result.objective / float(q), 1.0, delta=1e-13)
        self.assertAlmostEqual(result.gradient[0] / float(dq), 1.0, delta=1e-13)

    def test_initial_state_depending_on_theta(self) -> None:
        """``x_0 = a theta`` adds the term ``x_(0,theta)' lambda_0``."""
        q, dq = self.exact({2: Fraction(7, 10), 5: Fraction(-1, 10)}, Fraction(2), True)
        result = self.solve(theta_start=True)
        without = self.solve(theta_start=False)
        self.assertAlmostEqual(result.objective / float(q), 1.0, delta=1e-13)
        self.assertAlmostEqual(result.gradient[0] / float(dq), 1.0, delta=1e-13)
        self.assertNotAlmostEqual(result.gradient[0], without.gradient[0], delta=1e-3)

    def test_user_vjp_agrees_with_tape(self) -> None:
        """User products for the right-hand side give the same gradient."""
        tape = self.solve()
        user = self.solve(vjp_y=decay_vjp_y, vjp_theta=decay_vjp_theta)
        self.assertAlmostEqual(user.gradient[0] / tape.gradient[0], 1.0, delta=1e-14)
        self.assertEqual(user.vjp_evaluations, tape.vjp_evaluations)

    def test_initial_adjoint(self) -> None:
        """``lambda_0 = dQ/dx_0`` equals the exact derivative in ``x_0``."""
        z = -self.theta * self.h
        r = stability_polynomial(z)
        x0 = self.x0
        # dQ/dx_0 = sum over the cost points of (x_k - target) * r^k.
        dq = (x0 * r**6) * r**6
        for k, d in {2: Fraction(7, 10), 5: Fraction(-1, 10)}.items():
            dq += 2 * (x0 * r**k - d) * r**k
        result = self.solve()
        self.assertAlmostEqual(result.initial_adjoint[0] / float(dq), 1.0, delta=1e-13)


class NonlinearAgreementTests(unittest.TestCase):
    """Adjoint against the forward tangent and against finite differences."""

    theta = [1.1, 0.4, 0.4, 0.1]
    y0 = [10.0, 5.0]
    step = 0.1
    steps = 12
    observed = {3: [10.4, 4.0], 7: [12.0, 3.0], 12: [9.0, 6.0]}
    weights = [1.0, 4.0]

    def objective(self, theta: Sequence[float]) -> float:
        """Return the discrete objective from ``integrate_fixed_step`` alone.

        References:
            [EQ-NUM-ODE-007].

        """
        traj = integrate_fixed_step(
            lambda t, y: lotka_volterra(t, y, theta),
            0.0,
            self.y0,
            step=self.step,
            steps=self.steps,
        )
        total = 0.5 * traj.states[-1][0] ** 2
        for k, data in self.observed.items():
            for w, a, d in zip(self.weights, traj.states[k], data, strict=True):
                total += 0.5 * w * (a - d) ** 2
        return total

    def adjoint(self, **kwargs: object) -> AdjointGradient:
        """Return the adjoint result for this problem.

        References:
            [EQ-NUM-ODE-007].

        """
        return rk4_adjoint_gradient(
            lotka_volterra,
            self.theta,
            self.y0,
            step=self.step,
            steps=self.steps,
            terminal_cost=lambda x, th: 0.5 * x[0] ** 2,
            observations=self.observed,
            observation_weights=self.weights,
            **kwargs,  # type: ignore[arg-type]
        )

    def test_objective_equals_independent_evaluation(self) -> None:
        """The objective is the one built from ``integrate_fixed_step``."""
        self.assertAlmostEqual(
            self.adjoint().objective / self.objective(self.theta), 1.0, delta=1e-13
        )

    def test_final_state_is_bitwise_that_of_integrate_fixed_step(self) -> None:
        """The forward sweep reproduces the library integrator exactly."""
        traj = integrate_fixed_step(
            lambda t, y: lotka_volterra(t, y, self.theta),
            0.0,
            self.y0,
            step=self.step,
            steps=self.steps,
        )
        self.assertEqual(self.adjoint().final_state, traj.states[-1])

    def test_matches_forward_tangent(self) -> None:
        """The gradient equals ``sum w (x_k - d)' S_k`` from the forward tangent."""
        forward = rk4_state_sensitivity(
            lotka_volterra, self.theta, self.y0, step=self.step, steps=self.steps
        )
        expected = [0.0] * 4
        last = forward.states[-1]
        for j in range(4):
            expected[j] += last[0] * forward.sensitivities[-1][0][j]
        for k, data in self.observed.items():
            for i in range(2):
                residual = forward.states[k][i] - data[i]
                for j in range(4):
                    expected[j] += (
                        self.weights[i] * residual * forward.sensitivities[k][i][j]
                    )
        got = self.adjoint().gradient
        scale = max(abs(v) for v in expected)
        for a, b in zip(got, expected, strict=True):
            self.assertAlmostEqual(a / scale, b / scale, delta=1e-12)

    def test_central_difference_slope_is_two(self) -> None:
        """A central difference of the same objective converges at order 2."""
        gradient = self.adjoint().gradient
        direction = [0.3, -0.2, 0.5, 0.1]
        exact = math.fsum(g * v for g, v in zip(gradient, direction, strict=True))
        epsilons = [0.04, 0.02, 0.01, 0.005]
        errors = []
        for eps in epsilons:
            up = [a + eps * v for a, v in zip(self.theta, direction, strict=True)]
            down = [a - eps * v for a, v in zip(self.theta, direction, strict=True)]
            fd = (self.objective(up) - self.objective(down)) / (2 * eps)
            errors.append(abs(fd - exact))
        slope = slope_of(epsilons, errors)
        self.assertGreater(slope, 1.8)
        self.assertLess(slope, 2.2)
        self.assertLess(errors[-1], 1e-4 * abs(exact))

    def test_oscillator_with_two_parameters(self) -> None:
        """A damped oscillator agrees with the forward tangent and differences."""
        theta = [4.0, 0.3]
        y0 = [1.0, 0.0]
        result = rk4_adjoint_gradient(
            oscillator,
            theta,
            y0,
            step=0.05,
            steps=40,
            running_cost=lambda k, t, x, th: 0.5 * (x[0] * x[0] + 0.1 * x[1] * x[1]),
        )
        forward = rk4_state_sensitivity(oscillator, theta, y0, step=0.05, steps=40)
        expected = [
            math.fsum(
                forward.states[k][0] * forward.sensitivities[k][0][j]
                + 0.1 * forward.states[k][1] * forward.sensitivities[k][1][j]
                for k in range(41)
            )
            for j in range(2)
        ]
        for a, b in zip(result.gradient, expected, strict=True):
            self.assertAlmostEqual(a / b, 1.0, delta=1e-12)

    def test_dot_product_identity(self) -> None:
        """``<J v, w> = <v, J' w>`` between the forward tangent and the adjoint."""
        forward = rk4_state_sensitivity(
            lotka_volterra, self.theta, self.y0, step=self.step, steps=self.steps
        )
        jac = forward.final_sensitivity
        v = [0.7, -1.3, 0.2, 2.1]
        w = [1.9, -0.6]
        jv = [math.fsum(jac[i][j] * v[j] for j in range(4)) for i in range(2)]
        left = math.fsum(a * b for a, b in zip(jv, w, strict=True))
        result = rk4_adjoint_gradient(
            lotka_volterra,
            self.theta,
            self.y0,
            step=self.step,
            steps=self.steps,
            terminal_cost=lambda x, th: w[0] * x[0] + w[1] * x[1],
        )
        right = math.fsum(a * b for a, b in zip(v, result.gradient, strict=True))
        self.assertAlmostEqual(left / right, 1.0, delta=1e-12)

    def test_wrong_transpose_fails_the_dot_test(self) -> None:
        """A user product that forgets the transpose is caught by the identity."""
        a = [[0.0, 1.0], [-2.0, -0.5]]

        def rhs(t: float, x: Sequence[float], th: Sequence[float]) -> list[float]:
            """Return ``A x + th0 x``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [
                a[0][0] * x[0] + a[0][1] * x[1] + th[0] * x[0],
                a[1][0] * x[0] + a[1][1] * x[1] + th[0] * x[1],
            ]

        def vjp_theta(
            t: float, x: Sequence[float], th: Sequence[float], w: Sequence[float]
        ) -> list[float]:
            """Return ``w' f_theta``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [w[0] * x[0] + w[1] * x[1]]

        def good(
            t: float, x: Sequence[float], th: Sequence[float], w: Sequence[float]
        ) -> list[float]:
            """Return ``(A + th0 I)' w``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [
                (a[0][0] + th[0]) * w[0] + a[1][0] * w[1],
                a[0][1] * w[0] + (a[1][1] + th[0]) * w[1],
            ]

        def bad(
            t: float, x: Sequence[float], th: Sequence[float], w: Sequence[float]
        ) -> list[float]:
            """Return ``(A + th0 I) w`` (the transpose is forgotten).

            References:
                [EQ-NUM-ODE-007].

            """
            return [
                (a[0][0] + th[0]) * w[0] + a[0][1] * w[1],
                a[1][0] * w[0] + (a[1][1] + th[0]) * w[1],
            ]

        common = dict(step=0.1, steps=10, terminal_cost=lambda x, th: x[0] + 2.0 * x[1])
        reference = rk4_adjoint_gradient(rhs, [0.3], [1.0, -1.0], **common)  # type: ignore[arg-type]
        right = rk4_adjoint_gradient(
            rhs,
            [0.3],
            [1.0, -1.0],
            vjp_y=good,
            vjp_theta=vjp_theta,
            **common,  # type: ignore[arg-type]
        )
        wrong = rk4_adjoint_gradient(
            rhs,
            [0.3],
            [1.0, -1.0],
            vjp_y=bad,
            vjp_theta=vjp_theta,
            **common,  # type: ignore[arg-type]
        )
        self.assertAlmostEqual(
            right.gradient[0] / reference.gradient[0], 1.0, delta=1e-13
        )
        self.assertGreater(
            abs(wrong.gradient[0] - reference.gradient[0]),
            1e-3 * abs(reference.gradient[0]),
        )

    def test_initial_state_depending_on_parameters(self) -> None:
        """``x_0 = (a theta_0, 2)`` is differentiated against a difference."""

        def initial(theta: Sequence[float]) -> list[float]:
            """Return ``x_0(theta)``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [3.0 * theta[0], 2.0 + theta[3] * theta[3]]

        def value(theta: Sequence[float]) -> float:
            """Return the discrete objective for ``x_0(theta)``.

            References:
                [EQ-NUM-ODE-007].

            """
            traj = integrate_fixed_step(
                lambda t, y: lotka_volterra(t, y, theta),
                0.0,
                initial(theta),
                step=self.step,
                steps=8,
            )
            return 0.5 * traj.states[-1][0] ** 2 + traj.states[-1][1]

        theta = list(self.theta)
        sens = [[3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0 * theta[3]]]
        result = rk4_adjoint_gradient(
            lotka_volterra,
            theta,
            initial(theta),
            step=self.step,
            steps=8,
            terminal_cost=lambda x, th: 0.5 * x[0] ** 2 + x[1],
            initial_sensitivity=sens,
        )
        self.assertAlmostEqual(result.objective, value(theta), delta=1e-12)
        eps = 1e-5
        for j in range(4):
            up = list(theta)
            down = list(theta)
            up[j] += eps
            down[j] -= eps
            fd = (value(up) - value(down)) / (2 * eps)
            self.assertAlmostEqual(result.gradient[j] / fd, 1.0, delta=1e-6)


class ExactDual:
    """Value and derivative in exact rational arithmetic (forward mode).

    References:
        [EQ-NUM-ODE-004].

    """

    def __init__(self, value: Fraction, deriv: Fraction = Fraction(0)) -> None:
        """Store the value and its derivative with respect to ``theta``.

        References:
            [EQ-NUM-ODE-004].

        """
        self.value = Fraction(value)
        self.deriv = Fraction(deriv)

    @staticmethod
    def lift(other: object) -> ExactDual:
        """Return ``other`` as a constant dual when it is a number.

        References:
            [EQ-NUM-ODE-004].

        """
        if isinstance(other, ExactDual):
            return other
        return ExactDual(Fraction(other))  # type: ignore[arg-type]

    def __add__(self, other: object) -> ExactDual:
        """Return the sum.

        References:
            [EQ-NUM-ODE-004].

        """
        o = ExactDual.lift(other)
        return ExactDual(self.value + o.value, self.deriv + o.deriv)

    __radd__ = __add__

    def __sub__(self, other: object) -> ExactDual:
        """Return the difference.

        References:
            [EQ-NUM-ODE-004].

        """
        o = ExactDual.lift(other)
        return ExactDual(self.value - o.value, self.deriv - o.deriv)

    def __mul__(self, other: object) -> ExactDual:
        """Return the product (product rule).

        References:
            [EQ-NUM-ODE-004].

        """
        o = ExactDual.lift(other)
        return ExactDual(
            self.value * o.value, self.deriv * o.value + self.value * o.deriv
        )

    __rmul__ = __mul__


def exact_rk4_states(
    rhs: Callable[[Fraction, ExactDual, ExactDual], ExactDual],
    theta: Fraction,
    x0: Fraction,
    t0: Fraction,
    h: Fraction,
    steps: int,
) -> list[ExactDual]:
    """Return the RK4 states of a scalar flow with exact derivatives in ``theta``.

    The step is the classical four-stage formula written out here, applied to
    :class:`ExactDual` numbers, so each state carries ``dx_k/dtheta``.

    References:
        [EQ-NUM-ODE-001].

    """
    th = ExactDual(theta, Fraction(1))
    x = ExactDual(x0)
    states = [x]
    for k in range(steps):
        t = t0 + k * h
        k1 = rhs(t, x, th)
        k2 = rhs(t + h / 2, x + (h / 2) * k1, th)
        k3 = rhs(t + h / 2, x + (h / 2) * k2, th)
        k4 = rhs(t + h, x + h * k3, th)
        x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        states.append(x)
    return states


class ExactDualReferenceTests(unittest.TestCase):
    """Time-dependent flows and parameter-dependent costs, exact references."""

    def test_time_dependent_rhs_with_nonzero_start(self) -> None:
        """``x' = theta t^3 x`` from ``t0 = 1/2``: stage times matter."""
        theta, x0, t0, h, n = (
            Fraction(3, 4),
            Fraction(1),
            Fraction(1, 2),
            Fraction(1, 4),
            3,
        )
        states = exact_rk4_states(lambda t, x, th: th * (t**3) * x, theta, x0, t0, h, n)
        # Q = x_N^2 / 2 + (x_1 - 9/10)^2 (weight 2).
        last = states[n]
        miss = states[1] - Fraction(9, 10)
        q = 0.5 * (last * last) + miss * miss
        result = rk4_adjoint_gradient(
            lambda t, x, th: [th[0] * t**3 * x[0]],
            [0.75],
            [1.0],
            step=0.25,
            steps=n,
            t0=0.5,
            terminal_cost=lambda x, th: 0.5 * x[0] * x[0],
            observations={1: [0.9]},
            observation_weights=[2.0],
        )
        self.assertAlmostEqual(result.objective / float(q.value), 1.0, delta=1e-13)
        self.assertAlmostEqual(result.gradient[0] / float(q.deriv), 1.0, delta=1e-13)
        reference = integrate_fixed_step(
            lambda t, y: [0.75 * t**3 * y[0]], 0.5, [1.0], step=0.25, steps=n
        )
        self.assertEqual(result.final_state, reference.states[-1])

    def test_costs_depending_on_theta_and_observation_at_zero(self) -> None:
        """Terminal and running costs and the observation map depend on theta."""
        theta, x0, h, n = Fraction(3, 2), Fraction(2), Fraction(1, 8), 4
        states = exact_rk4_states(
            lambda t, x, th: (-1) * th * x, theta, x0, Fraction(0), h, n
        )
        th = ExactDual(theta, Fraction(1))
        q = Fraction(1, 2) * th * states[n] * states[n] + th * th  # psi
        for k, x in enumerate(states):  # running cost 3/10 theta x_k + k theta
            q = q + Fraction(3, 10) * th * x + k * th
        data = {0: (Fraction(1, 2), Fraction(1)), 2: (Fraction(1), Fraction(2))}
        weights = (Fraction(2), Fraction(3))
        for k, (d1, d2) in data.items():
            x = states[k]
            r1, r2 = th * x - d1, x * x - d2
            q = q + Fraction(1, 2) * weights[0] * r1 * r1
            q = q + Fraction(1, 2) * weights[1] * r2 * r2
        arguments = dict(
            step=0.125,
            steps=n,
            terminal_cost=lambda x, th: 0.5 * th[0] * x[0] * x[0] + th[0] * th[0],
            running_cost=lambda k, t, x, th: 0.3 * th[0] * x[0] + k * th[0],
            observations={0: [0.5, 1.0], 2: [1.0, 2.0]},
            observation_map=lambda t, x, th: [th[0] * x[0], x[0] * x[0]],
            observation_weights=[2.0, 3.0],
        )
        result = rk4_adjoint_gradient(decay_rhs, [1.5], [2.0], **arguments)  # type: ignore[arg-type]
        self.assertAlmostEqual(result.objective / float(q.value), 1.0, delta=1e-13)
        self.assertAlmostEqual(result.gradient[0] / float(q.deriv), 1.0, delta=1e-13)
        other = rk4_adjoint_gradient(
            decay_rhs,
            [1.5],
            [2.0],
            checkpoint_interval=3,
            **arguments,  # type: ignore[arg-type]
        )
        self.assertEqual(other.gradient, result.gradient)


class CheckpointTests(unittest.TestCase):
    """Every checkpoint interval gives the same bits and the stated work."""

    def run_with(self, interval: int) -> AdjointGradient:
        """Return the adjoint result of a 12-step Lotka-Volterra problem.

        References:
            [EQ-NUM-ODE-008].

        """
        return rk4_adjoint_gradient(
            lotka_volterra,
            [1.1, 0.4, 0.4, 0.1],
            [10.0, 5.0],
            step=0.1,
            steps=12,
            terminal_cost=lambda x, th: x[0] ** 2,
            observations={3: [10.4, 4.0], 7: [12.0, 3.0], 12: [9.0, 6.0]},
            checkpoint_interval=interval,
        )

    def test_gradient_is_bit_identical(self) -> None:
        """Intervals 1, 2, 3, N, one not dividing N and one above N agree."""
        base = self.run_with(1)
        for interval in (2, 3, 12, 5, 7, 50):
            other = self.run_with(interval)
            self.assertEqual(other.gradient, base.gradient, interval)
            self.assertEqual(other.objective, base.objective, interval)
            self.assertEqual(other.initial_adjoint, base.initial_adjoint, interval)
            self.assertEqual(other.final_state, base.final_state, interval)

    def test_work_and_storage_formulas(self) -> None:
        """Counts follow ``ceil(N/c)`` checkpoints and ``N - ceil(N/c)`` repeats."""
        n = 12
        for interval in (1, 2, 3, 12, 5, 7, 50):
            result = self.run_with(interval)
            stored = -(-n // interval)
            repeated = n - stored
            effective = min(interval, n)
            self.assertEqual(result.checkpoints_stored, stored, interval)
            self.assertEqual(result.recomputed_steps, repeated, interval)
            self.assertEqual(result.forward_steps, n)
            self.assertEqual(
                result.peak_states_stored, stored + effective - 1, interval
            )
            # 4 slopes per forward step, 3 per backward step, 4 per repeated step.
            self.assertEqual(
                result.rhs_evaluations, 4 * n + 3 * n + 4 * repeated, interval
            )
            self.assertEqual(result.vjp_evaluations, 4 * n)
            # three observation nodes plus the terminal cost
            self.assertEqual(result.cost_evaluations, 4)
            self.assertEqual(result.cost_gradient_evaluations, 4)

    def test_interval_one_stores_every_state(self) -> None:
        """With ``c = 1`` every step start is stored and nothing is repeated."""
        result = self.run_with(1)
        self.assertEqual(result.checkpoints_stored, 12)
        self.assertEqual(result.recomputed_steps, 0)

    def test_repeated_calls_are_deterministic(self) -> None:
        """The same call returns the same result (no hidden draws)."""
        self.assertEqual(self.run_with(5), self.run_with(5))


class ManyParametersTests(unittest.TestCase):
    """A 10 x 10 parameter matrix: 100 parameters, one scalar objective."""

    size = 10
    steps = 6
    step = 0.05

    def problem(self) -> tuple[list[float], list[float]]:
        """Return a reproducible matrix ``theta`` and initial state.

        References:
            [EQ-NUM-ODE-007].

        """
        theta = [
            0.3 * math.sin(1.0 + 0.37 * k) - (0.5 if k % 11 == 0 else 0.0)
            for k in range(self.size * self.size)
        ]
        state = [1.0 + 0.1 * i for i in range(self.size)]
        return theta, state

    def test_hundred_parameters_match_forward_tangent(self) -> None:
        """Adjoint, user-product adjoint and forward tangent agree."""
        rhs, vjp_y, vjp_theta = rank_matrix_rhs(self.size)
        theta, state = self.problem()

        def cost(x: Sequence[float], th: Sequence[float]) -> float:
            """Return ``|x|^2 / 2``.

            References:
                [EQ-NUM-ODE-007].

            """
            return 0.5 * sum(v * v for v in x)

        tape = rk4_adjoint_gradient(
            rhs,
            theta,
            state,
            step=self.step,
            steps=self.steps,
            terminal_cost=cost,
            checkpoint_interval=2,
        )
        user = rk4_adjoint_gradient(
            rhs,
            theta,
            state,
            step=self.step,
            steps=self.steps,
            terminal_cost=cost,
            vjp_y=vjp_y,
            vjp_theta=vjp_theta,
            checkpoint_interval=2,
        )
        forward = rk4_state_sensitivity(
            rhs, theta, state, step=self.step, steps=self.steps
        )
        final = forward.final_state
        jac = forward.final_sensitivity
        expected = [
            math.fsum(final[i] * jac[i][j] for i in range(self.size))
            for j in range(100)
        ]
        scale = max(abs(v) for v in expected)
        self.assertEqual(len(tape.gradient), 100)
        for a, b, c in zip(tape.gradient, user.gradient, expected, strict=True):
            self.assertAlmostEqual(a / scale, c / scale, delta=1e-12)
            self.assertAlmostEqual(b / scale, c / scale, delta=1e-12)
        # The work of the adjoint does not depend on the number of parameters.
        self.assertEqual(tape.vjp_evaluations, 4 * self.steps)
        self.assertEqual(user.vjp_evaluations, 4 * self.steps)
        self.assertEqual(forward.rhs_evaluations, 4 * self.steps)

    def test_evaluation_counts_do_not_grow_with_parameters(self) -> None:
        """Two sizes of the matrix give the same counts for the same horizon."""
        counts = []
        for size in (3, 10):
            rhs, vjp_y, vjp_theta = rank_matrix_rhs(size)
            theta = [0.1 * ((k % 5) - 2) for k in range(size * size)]
            result = rk4_adjoint_gradient(
                rhs,
                theta,
                [1.0] * size,
                step=0.05,
                steps=6,
                terminal_cost=lambda x, th: x[0],
                vjp_y=vjp_y,
                vjp_theta=vjp_theta,
            )
            counts.append((result.rhs_evaluations, result.vjp_evaluations))
        self.assertEqual(counts[0], counts[1])


class RefusalTests(unittest.TestCase):
    """Bad inputs are refused with a clear error."""

    def call(self, **overrides: object) -> AdjointGradient:
        """Call the adjoint on a valid decay problem with overrides.

        References:
            [EQ-NUM-ODE-007].

        """
        arguments: dict[str, object] = {
            "rhs": decay_rhs,
            "theta": [1.0],
            "y0": [1.0],
            "step": 0.1,
            "steps": 4,
            "terminal_cost": lambda x, th: x[0],
        }
        arguments.update(overrides)
        return rk4_adjoint_gradient(**arguments)  # type: ignore[arg-type]

    def test_valid_baseline(self) -> None:
        """The baseline call works."""
        self.assertEqual(len(self.call().gradient), 1)

    def test_bad_step(self) -> None:
        """A non-positive or non-finite step is refused."""
        for step in (0.0, -0.1, math.nan, math.inf):
            with self.assertRaises(ValueError, msg=str(step)):
                self.call(step=step)

    def test_bad_steps(self) -> None:
        """Fewer than one step, or a non-integer count, is refused."""
        for steps in (0, -1, 2.5, True):
            with self.assertRaises(ValueError, msg=str(steps)):
                self.call(steps=steps)

    def test_bad_checkpoint_interval(self) -> None:
        """An interval below one or a non-integer is refused."""
        for interval in (0, -2, 1.5, True):
            with self.assertRaises(ValueError, msg=str(interval)):
                self.call(checkpoint_interval=interval)

    def test_wrong_dimensions(self) -> None:
        """Empty vectors, wrong shapes and wrong lengths are refused."""
        with self.assertRaises(ValueError):
            self.call(y0=[])
        with self.assertRaises(ValueError):
            self.call(theta=[])
        with self.assertRaises(ValueError):
            self.call(initial_sensitivity=[[1.0, 2.0]])
        with self.assertRaises(ValueError):
            self.call(initial_sensitivity=[[1.0], [2.0]])
        with self.assertRaises(ValueError):
            self.call(rhs=lambda t, x, th: [x[0], x[0]])
        with self.assertRaises(ValueError):
            self.call(observations={1: [1.0, 2.0]})
        with self.assertRaises(ValueError):
            self.call(observations={1: [1.0]}, observation_weights=[1.0, 2.0])
        with self.assertRaises(ValueError):
            self.call(vjp_y=decay_vjp_y, vjp_theta=lambda t, x, th, w: [1.0, 2.0])
        with self.assertRaises(ValueError):
            self.call(vjp_y=lambda t, x, th, w: [1.0, 2.0], vjp_theta=decay_vjp_theta)

    def test_observation_index_and_weights(self) -> None:
        """An index outside the grid and non-positive weights are refused."""
        for index in (-1, 5, 1.5, True):
            with self.assertRaises(ValueError, msg=str(index)):
                self.call(observations={index: [1.0]})
        with self.assertRaises(ValueError):
            self.call(observations={1: [1.0]}, observation_weights=[0.0])

    def test_non_finite_values(self) -> None:
        """Non-finite inputs and a blow-up are refused."""
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.call(y0=[bad])
            with self.assertRaises(ValueError):
                self.call(theta=[bad])
            with self.assertRaises(ValueError):
                self.call(t0=bad)
            with self.assertRaises(ValueError):
                self.call(observations={1: [bad]})
        with self.assertRaises(ValueError):
            self.call(initial_sensitivity=[[math.nan]])
        with self.assertRaises(ValueError):
            self.call(rhs=lambda t, x, th: [math.inf])
        with self.assertRaises(ValueError):
            self.call(theta=[-1.0e3], step=10.0, steps=40)
        with self.assertRaises(ValueError):
            self.call(terminal_cost=lambda x, th: math.nan)

    def test_weights_without_observations(self) -> None:
        """Weights with nothing to weight are refused."""
        with self.assertRaises(ValueError):
            self.call(observation_weights=[1.0])

    def test_overflowing_initial_adjoint(self) -> None:
        """A non-finite ``lambda_0`` is refused even if the gradient is finite."""
        with self.assertRaises(ValueError):
            rk4_adjoint_gradient(
                lambda t, x, th: [th[0] * x[0]],
                [1.0],
                [1e-3],
                step=0.5,
                steps=1,
                terminal_cost=lambda x, th: 1.7e308 * x[0],
            )

    def test_untraceable_cost(self) -> None:
        """``math.exp`` in a cost names the remedy."""
        with self.assertRaises(AutodiffUnsupportedError) as caught:
            self.call(terminal_cost=lambda x, th: math.exp(x[0]))
        self.assertIn("admath", str(caught.exception))
        with self.assertRaises(AutodiffUnsupportedError):
            self.call(running_cost=lambda k, t, x, th: math.exp(x[0]))

    def test_needs_a_cost(self) -> None:
        """An objective with no term is refused."""
        with self.assertRaises(ValueError):
            self.call(terminal_cost=None)

    def test_only_one_vjp(self) -> None:
        """Both products or neither."""
        with self.assertRaises(ValueError):
            self.call(vjp_y=decay_vjp_y)
        with self.assertRaises(ValueError):
            self.call(vjp_theta=decay_vjp_theta)

    def test_untraceable_right_hand_side(self) -> None:
        """``math.exp`` on a tape variable is refused; user products still work."""

        def rhs(t: float, x: Sequence[float], th: Sequence[float]) -> list[float]:
            """Return ``-th0 exp(x0)`` using ``math`` (not traceable).

            References:
                [EQ-NUM-ODE-007].

            """
            return [-th[0] * math.exp(x[0])]

        with self.assertRaises(AutodiffUnsupportedError) as caught:
            self.call(rhs=rhs, y0=[0.1])
        self.assertIn("reverse mode", str(caught.exception))

        def vjp_y(
            t: float, x: Sequence[float], th: Sequence[float], w: Sequence[float]
        ) -> list[float]:
            """Return ``-th0 exp(x0) w``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [-th[0] * math.exp(x[0]) * w[0]]

        def vjp_theta(
            t: float, x: Sequence[float], th: Sequence[float], w: Sequence[float]
        ) -> list[float]:
            """Return ``-exp(x0) w``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [-math.exp(x[0]) * w[0]]

        result = self.call(rhs=rhs, y0=[0.1], vjp_y=vjp_y, vjp_theta=vjp_theta)
        self.assertEqual(len(result.gradient), 1)

    def test_admath_right_hand_side_is_traceable(self) -> None:
        """A right-hand side with ``admath`` functions is accepted."""

        def rhs(t: float, x: Sequence[float], th: Sequence[float]) -> list[float]:
            """Return ``-th0 exp(x0)`` with ``admath``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [-th[0] * admath.exp(x[0])]

        self.assertEqual(len(self.call(rhs=rhs, y0=[0.1]).gradient), 1)


if __name__ == "__main__":
    unittest.main()
