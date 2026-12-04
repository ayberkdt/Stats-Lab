"""Tests for the exact score of the extended Kalman filter objective.

The routine under test is ``ExtendedKalmanObjective`` (ADR-0379): forward-mode
dual numbers through the whole extended Kalman filter recursion. The
independent references are written here and share no code with it:

- ``exact_scalar_score``: a scalar-reading, two-state polynomial model run in
  exact rational arithmetic; a value-and-derivative pair of fractions
  (``ExactDual``) carries the derivative through every operation of the
  recursion, so the score is exact and has no step size;
- central differences of the float objective, with a Richardson step
  halving, computed from ``extended_kalman_filter`` (the existing filter, a
  different code path) on a pendulum model and a range-bearing model;
- the linear score of ``StateSpaceObservationModel`` (ADR-0356), which the
  extended route must reproduce to rounding on a linear model;
- the refusals.

References:
    [EQ-FILT-EKF-001], [EQ-FILT-EKF-002], [EQ-FILT-KF-006], [EQ-MEAS-DES-092].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from probstat.filtering import (
    ExtendedKalmanObjective,
    StateSpaceObservationModel,
    dual_matrix_derivatives,
    dual_vector_derivatives,
    extended_kalman_filter,
)
from probstat.numerics import AutodiffUnsupportedError, admath

DT = 0.1


def pendulum(rate_noise: bool = True) -> ExtendedKalmanObjective:
    """Return a damped-free pendulum with one angle reading.

    Parameters: gravity-like ``g``, the process-noise intensity and the
    measurement variance.

    References:
        [EQ-FILT-EKF-002]. A test model.

    """

    def f(x: Sequence[float], th: Sequence[float]) -> Sequence[float]:
        """Return the Euler step of the pendulum.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return (x[0] + DT * x[1], x[1] - DT * th[0] * admath.sin(x[0]))

    def fx(x: Sequence[float], th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the Jacobian of ``f``.

        References:
            [EQ-FILT-EKF-001]. A test model.

        """
        return ((1.0, DT), (-DT * th[0] * admath.cos(x[0]), 1.0))

    def h(x: Sequence[float], th: Sequence[float]) -> Sequence[float]:
        """Return the reading ``sin(angle)``.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return (admath.sin(x[0]),)

    def hx(x: Sequence[float], th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the Jacobian of ``h``.

        References:
            [EQ-FILT-EKF-001]. A test model.

        """
        return ((admath.cos(x[0]), 0.0),)

    def q(th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the white-acceleration covariance.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return (
            (th[1] * DT**3 / 3, th[1] * DT**2 / 2),
            (th[1] * DT**2 / 2, th[1] * DT),
        )

    def r(th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the measurement variance.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return ((th[2],),)

    return ExtendedKalmanObjective(
        f,
        h,
        fx,
        hx,
        q,
        r,
        (1.0, 0.0),
        ((0.1, 0.0), (0.0, 0.1)),
        n_parameters=3,
        state_dimension=2,
        observation_dimension=1,
    )


PENDULUM_THETA = (9.0, 0.2, 0.05)
PENDULUM_DATA: list[Sequence[float] | None] = [
    (0.8,),
    (0.6,),
    None,
    (0.1,),
    (-0.3,),
    (-0.6,),
]


def range_bearing() -> ExtendedKalmanObjective:
    """Return a rotating point seen as range and bearing from the origin.

    Parameters: the angular rate, the two measurement variances and the
    process-noise intensity; the prior mean also depends on the first.

    References:
        [EQ-FILT-EKF-002]. A test model.

    """

    def f(x: Sequence[float], th: Sequence[float]) -> Sequence[float]:
        """Return a rotation step by the angle ``th[0] DT`` (small-angle map).

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return (x[0] - DT * th[0] * x[1], x[1] + DT * th[0] * x[0])

    def fx(x: Sequence[float], th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the Jacobian of ``f``.

        References:
            [EQ-FILT-EKF-001]. A test model.

        """
        return ((1.0, -DT * th[0]), (DT * th[0], 1.0))

    def h(x: Sequence[float], th: Sequence[float]) -> Sequence[float]:
        """Return range and bearing.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return (admath.sqrt(x[0] * x[0] + x[1] * x[1]), admath.atan2(x[1], x[0]))

    def hx(x: Sequence[float], th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the Jacobian of range and bearing.

        References:
            [EQ-FILT-EKF-001]. A test model.

        """
        rho2 = x[0] * x[0] + x[1] * x[1]
        rho = admath.sqrt(rho2)
        return ((x[0] / rho, x[1] / rho), (-x[1] / rho2, x[0] / rho2))

    def q(th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return an isotropic process covariance.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return ((th[3], 0.0), (0.0, th[3]))

    def r(th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the diagonal measurement covariance.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return ((th[1], 0.0), (0.0, th[2]))

    def m0(th: Sequence[float]) -> Sequence[float]:
        """Return a prior mean that depends on the first parameter.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return (2.0 + 0.1 * th[0], 1.0)

    return ExtendedKalmanObjective(
        f,
        h,
        fx,
        hx,
        q,
        r,
        m0,
        ((0.2, 0.05), (0.05, 0.3)),
        n_parameters=4,
        state_dimension=2,
        observation_dimension=2,
    )


RB_THETA = (1.1, 0.04, 0.01, 0.003)
RB_DATA: list[Sequence[float] | None] = [
    (2.3, 0.55),
    (2.4, 0.66),
    (2.25, 0.8),
    None,
    (2.5, 1.02),
    (2.31, 1.15),
]


def central(
    objective: ExtendedKalmanObjective,
    theta: Sequence[float],
    data: Sequence[Sequence[float] | None],
) -> list[float]:
    """Return Richardson central differences of the existing filter's value.

    The value is read from ``extended_kalman_filter`` on ``objective.at``, so
    the reference does not use the code under test for the recursion.

    References:
        [EQ-OPT-FD-001], [EQ-FILT-EKF-001]. Fourth-order central difference.

    """

    def value(point: Sequence[float]) -> float:
        """Return the existing filter's log-likelihood.

        References:
            [EQ-FILT-EKF-001]. A test oracle.

        """
        return extended_kalman_filter(objective.at(point), data).log_likelihood

    out: list[float] = []
    for i, t in enumerate(theta):
        h = 1e-3 * abs(t)

        def diff(step: float, i: int = i) -> float:
            """Return one central difference.

            References:
                [EQ-OPT-FD-001]. A test oracle.

            """
            up = list(theta)
            down = list(theta)
            up[i] += step
            down[i] -= step
            return (value(up) - value(down)) / (2.0 * step)

        out.append((4.0 * diff(h / 2.0) - diff(h)) / 3.0)
    return out


class ExactDual:
    """A rational value with its exact derivatives (the oracle's number).

    References:
        [EQ-FILT-KF-006]. The sum, product and quotient rules.

    """

    def __init__(self, v: object, d: Sequence[object]) -> None:
        """Store fractions.

        References:
            [EQ-FILT-KF-006]. No mathematical equation is evaluated.

        """
        self.v = Fraction(v)  # type: ignore[arg-type]
        self.d = tuple(Fraction(x) for x in d)  # type: ignore[arg-type]

    def _lift(self, other: object) -> ExactDual:
        """Return ``other`` as an ``ExactDual`` with zero derivative.

        References:
            [EQ-FILT-KF-006]. No mathematical equation is evaluated.

        """
        if isinstance(other, ExactDual):
            return other
        return ExactDual(other, (0,) * len(self.d))

    def __add__(self, other: object) -> ExactDual:
        """Sum rule.

        References:
            [EQ-FILT-KF-006]. The sum rule.

        """
        o = self._lift(other)
        return ExactDual(
            self.v + o.v, [a + b for a, b in zip(self.d, o.d, strict=True)]
        )

    __radd__ = __add__

    def __neg__(self) -> ExactDual:
        """Negation.

        References:
            [EQ-FILT-KF-006]. The sum rule.

        """
        return ExactDual(-self.v, [-a for a in self.d])

    def __sub__(self, other: object) -> ExactDual:
        """Difference.

        References:
            [EQ-FILT-KF-006]. The sum rule.

        """
        return self + (-self._lift(other))

    def __rsub__(self, other: object) -> ExactDual:
        """Reflected difference.

        References:
            [EQ-FILT-KF-006]. The sum rule.

        """
        return self._lift(other) - self

    def __mul__(self, other: object) -> ExactDual:
        """Product rule.

        References:
            [EQ-FILT-KF-006]. The product rule.

        """
        o = self._lift(other)
        return ExactDual(
            self.v * o.v,
            [self.v * b + o.v * a for a, b in zip(self.d, o.d, strict=True)],
        )

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> ExactDual:
        """Quotient rule.

        References:
            [EQ-FILT-KF-006]. The quotient rule.

        """
        o = self._lift(other)
        return ExactDual(
            self.v / o.v,
            [
                (a * o.v - self.v * b) / (o.v * o.v)
                for a, b in zip(self.d, o.d, strict=True)
            ],
        )


def exact_scalar_score(
    theta: Sequence[float], data: Sequence[float | None]
) -> tuple[float, list[float]]:
    """Run the extended filter of a polynomial model in exact arithmetic.

    The model has two states and a scalar reading:
    ``f(x) = (x1 + dt x2, x2 - dt th0 x1 + dt th1 x1^2)``,
    ``h(x) = x1 + th2 x1^2``, ``Q = th3 I``, ``R = 1/4 + th2^2``,
    ``m_0 = (1/2, 1/4)`` and ``P_0 = diag(1/10, 1/10)``. Every number is a
    fraction; ``log`` enters only through the value, and its derivative is
    ``dS / S``.

    Returns:
        The objective (float) and its exact score.

    References:
        [EQ-FILT-EKF-001], [EQ-FILT-EKF-002]. Written out here from the
        recursion; the derivative is carried by ``ExactDual``.

    """
    dt = Fraction(1, 10)
    count = len(theta)
    th = [
        ExactDual(t, [1 if j == i else 0 for j in range(count)])
        for i, t in enumerate(theta)
    ]
    zero = ExactDual(0, (0,) * count)
    m = [
        ExactDual(Fraction(1, 2), (0,) * count),
        ExactDual(Fraction(1, 4), (0,) * count),
    ]
    p = [
        [ExactDual(Fraction(1, 10), (0,) * count), zero],
        [zero, ExactDual(Fraction(1, 10), (0,) * count)],
    ]
    q = [[th[3], zero], [zero, th[3]]]
    r = th[2] * th[2] + Fraction(1, 4)
    value = 0.0
    score = [Fraction(0)] * count
    for y in data:
        jac = [
            [ExactDual(1, (0,) * count), zero + dt],
            [-dt * th[0] + 2 * dt * th[1] * m[0], ExactDual(1, (0,) * count)],
        ]
        m = [
            m[0] + dt * m[1],
            m[1] - dt * th[0] * m[0] + dt * th[1] * m[0] * m[0],
        ]
        tmp = [
            [sum((jac[i][k] * p[k][j] for k in range(2)), zero) for j in range(2)]
            for i in range(2)
        ]
        p = [
            [
                sum((tmp[i][k] * jac[j][k] for k in range(2)), zero) + q[i][j]
                for j in range(2)
            ]
            for i in range(2)
        ]
        if y is None:
            continue
        hj = [1 + 2 * th[2] * m[0], zero]
        s = (
            hj[0] * (p[0][0] * hj[0] + p[0][1] * hj[1])
            + hj[1] * (p[1][0] * hj[0] + p[1][1] * hj[1])
            + r
        )
        nu = Fraction(y) - (m[0] + th[2] * m[0] * m[0])
        cross = [p[i][0] * hj[0] + p[i][1] * hj[1] for i in range(2)]
        gain = [cross[i] / s for i in range(2)]
        quad = nu * nu / s
        value += -0.5 * (math.log(2.0 * math.pi) + math.log(float(s.v)) + float(quad.v))
        for i in range(count):
            score[i] += -(s.d[i] / s.v + quad.d[i]) / 2
        m = [m[i] + gain[i] * nu for i in range(2)]
        res = [
            [(1 if i == j else 0) - gain[i] * hj[j] for j in range(2)] for i in range(2)
        ]
        tmp = [
            [sum((res[i][k] * p[k][j] for k in range(2)), zero) for j in range(2)]
            for i in range(2)
        ]
        p = [
            [
                sum((tmp[i][k] * res[j][k] for k in range(2)), zero)
                + gain[i] * gain[j] * r
                for j in range(2)
            ]
            for i in range(2)
        ]
    return value, [float(x) for x in score]


def polynomial_objective() -> ExtendedKalmanObjective:
    """Return the library model of the polynomial case of the oracle.

    References:
        [EQ-FILT-EKF-002]. A test model written with arithmetic only.

    """
    dt = 0.1

    def f(x: Sequence[float], th: Sequence[float]) -> Sequence[float]:
        """Return ``f``.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return (x[0] + dt * x[1], x[1] - dt * th[0] * x[0] + dt * th[1] * x[0] * x[0])

    def fx(x: Sequence[float], th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the Jacobian of ``f``.

        References:
            [EQ-FILT-EKF-001]. A test model.

        """
        return ((1.0, dt), (-dt * th[0] + 2.0 * dt * th[1] * x[0], 1.0))

    def h(x: Sequence[float], th: Sequence[float]) -> Sequence[float]:
        """Return ``h``.

        References:
            [EQ-FILT-SSM-002]. A test model.

        """
        return (x[0] + th[2] * x[0] * x[0],)

    def hx(x: Sequence[float], th: Sequence[float]) -> Sequence[Sequence[float]]:
        """Return the Jacobian of ``h``.

        References:
            [EQ-FILT-EKF-001]. A test model.

        """
        return ((1.0 + 2.0 * th[2] * x[0], 0.0),)

    return ExtendedKalmanObjective(
        f,
        h,
        fx,
        hx,
        lambda th: ((th[3], 0.0), (0.0, th[3])),
        lambda th: ((0.25 + th[2] * th[2],),),
        (0.5, 0.25),
        ((0.1, 0.0), (0.0, 0.1)),
        n_parameters=4,
        state_dimension=2,
        observation_dimension=1,
    )


POLY_THETA = (0.5, 0.25, 0.125, 0.0625)
POLY_DATA: list[float | None] = [0.75, 0.5, None, 0.25, 0.375, 0.125]


def relative(a: float, b: float) -> float:
    """Return ``|a - b| / max(1, |a|, |b|)``.

    References:
        [EQ-OPT-FD-001]. A comparison helper.

    """
    return abs(a - b) / max(1.0, abs(a), abs(b))


class LinearCase(unittest.TestCase):
    """A linear model through the extended route against ADR-0356."""

    def build(self) -> tuple[ExtendedKalmanObjective, StateSpaceObservationModel]:
        """Return the same linear model in both routes.

        ``F = [[1, th0], [0, th1]]``, ``Q = th2 I``, ``H = [[1, th3]]``,
        ``R = [[th4]]``, ``m_0 = (th5, 1/2)`` and a constant ``P_0``.

        References:
            [EQ-MEAS-DES-092], [EQ-FILT-EKF-002]. A test model.

        """

        def fmat(th: Sequence[float]) -> list[list[float]]:
            """Return ``F``.

            References:
                [EQ-FILT-SSM-001]. A test model.

            """
            return [[1.0, th[0]], [0.0, th[1]]]

        def qmat(th: Sequence[float]) -> list[list[float]]:
            """Return ``Q``.

            References:
                [EQ-FILT-SSM-001]. A test model.

            """
            return [[th[2], 0.0], [0.0, th[2]]]

        def hmat(th: Sequence[float]) -> list[list[float]]:
            """Return ``H``.

            References:
                [EQ-FILT-SSM-001]. A test model.

            """
            return [[1.0, th[3]]]

        def rmat(th: Sequence[float]) -> list[list[float]]:
            """Return ``R``.

            References:
                [EQ-FILT-SSM-001]. A test model.

            """
            return [[th[4]]]

        def mean0(th: Sequence[float]) -> list[float]:
            """Return ``m_0``.

            References:
                [EQ-FILT-SSM-001]. A test model.

            """
            return [th[5], 0.5]

        prior = [[0.5, 0.1], [0.1, 0.4]]

        def mv(a: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
            """Return ``A x``.

            References:
                [EQ-FILT-SSM-001]. A test helper.

            """
            return [sum(c * v for c, v in zip(row, x, strict=True)) for row in a]

        extended = ExtendedKalmanObjective(
            lambda x, th: mv(fmat(th), x),
            lambda x, th: mv(hmat(th), x),
            lambda x, th: fmat(th),
            lambda x, th: hmat(th),
            qmat,
            rmat,
            mean0,
            prior,
            n_parameters=6,
            state_dimension=2,
            observation_dimension=1,
        )
        linear = StateSpaceObservationModel(
            fmat,
            qmat,
            rmat,
            hmat,
            mean0,
            prior,
            6,
            transition_derivatives=dual_matrix_derivatives(fmat, 6),
            process_covariance_derivatives=dual_matrix_derivatives(qmat, 6),
            observation_covariance_derivatives=dual_matrix_derivatives(rmat, 6),
            observation_matrix_derivatives=dual_matrix_derivatives(hmat, 6),
            initial_mean_derivatives=dual_vector_derivatives(mean0, 6),
        )
        return extended, linear

    def test_score_and_value_match_the_linear_route(self) -> None:
        """Score and log-likelihood agree with ADR-0356 to rounding.

        References:
            [EQ-MEAS-DES-092], [EQ-FILT-EKF-002].

        """
        extended, linear = self.build()
        theta = (0.9, 0.8, 0.07, 0.6, 0.2, 0.3)
        data: list[Sequence[float] | None] = [
            (0.4,),
            (0.1,),
            None,
            (-0.2,),
            (0.35,),
            (0.0,),
            (0.5,),
        ]
        got = extended.evaluate(theta, data)
        want = linear.score(theta, data)
        self.assertLess(
            relative(got.log_likelihood, linear.log_likelihood(theta, data)), 1e-12
        )
        for a, b in zip(got.score, want, strict=True):
            self.assertLess(relative(a, b), 1e-10)

    def test_linear_value_equals_the_existing_filter(self) -> None:
        """The objective is the existing filter's log-likelihood.

        References:
            [EQ-FILT-EKF-001].

        """
        extended, _ = self.build()
        theta = (0.9, 0.8, 0.07, 0.6, 0.2, 0.3)
        data: list[Sequence[float] | None] = [(0.4,), (0.1,), (-0.2,)]
        want = extended_kalman_filter(extended.at(theta), data).log_likelihood
        self.assertLess(relative(extended.log_likelihood(theta, data), want), 1e-13)


class NonlinearCases(unittest.TestCase):
    """The score of a nonlinear model against independent routes."""

    def test_value_equals_the_existing_filter(self) -> None:
        """Both models: the objective equals ``extended_kalman_filter``.

        References:
            [EQ-FILT-EKF-001], [EQ-FILT-EKF-002].

        """
        for model, theta, data in (
            (pendulum(), PENDULUM_THETA, PENDULUM_DATA),
            (range_bearing(), RB_THETA, RB_DATA),
        ):
            result = extended_kalman_filter(model.at(theta), data)
            ours = model.evaluate(theta, data)
            self.assertLess(relative(ours.log_likelihood, result.log_likelihood), 1e-13)
            self.assertLess(
                relative(model.log_likelihood(theta, data), result.log_likelihood),
                1e-13,
            )
            for a, b in zip(ours.filtered_means, result.filtered, strict=True):
                for u, v in zip(a, b.mean, strict=True):
                    self.assertLess(relative(u, v), 1e-12)

    def test_score_against_central_differences(self) -> None:
        """Both models: the score matches Richardson central differences.

        The step is ``1e-3 |theta_i|`` halved once (the parameters differ by
        three orders of magnitude, so a relative step); the truncation error of
        the fourth-order formula is far below ``1e-6`` and the rounding error
        of the filter values divided by the step is near ``1e-10``.

        References:
            [EQ-FILT-EKF-002], [EQ-OPT-FD-001].

        """
        for model, theta, data in (
            (pendulum(), PENDULUM_THETA, PENDULUM_DATA),
            (range_bearing(), RB_THETA, RB_DATA),
        ):
            score = model.score(theta, data)
            reference = central(model, theta, data)
            self.assertEqual(len(score), len(reference))
            for a, b in zip(score, reference, strict=True):
                self.assertLess(relative(a, b), 1e-6)

    def test_score_against_exact_rational_arithmetic(self) -> None:
        """The polynomial model: score and value against exact fractions.

        References:
            [EQ-FILT-EKF-002], [EQ-FILT-KF-006].

        """
        model = polynomial_objective()
        value, score = exact_scalar_score(POLY_THETA, POLY_DATA)
        data = [None if y is None else (y,) for y in POLY_DATA]
        result = model.evaluate(POLY_THETA, data)
        self.assertLess(relative(result.log_likelihood, value), 1e-12)
        for a, b in zip(result.score, score, strict=True):
            self.assertLess(relative(a, b), 1e-10)

    def test_step_terms_sum_to_the_totals(self) -> None:
        """Step scores sum to the score; a missing reading contributes zero.

        References:
            [EQ-FILT-EKF-002].

        """
        model = pendulum()
        result = model.evaluate(PENDULUM_THETA, PENDULUM_DATA)
        self.assertEqual(len(result.step_scores), len(PENDULUM_DATA))
        self.assertEqual(result.step_log_likelihoods[2], 0.0)
        self.assertEqual(result.step_scores[2], (0.0, 0.0, 0.0))
        self.assertEqual(len(result.filtered_means), len(PENDULUM_DATA) + 1)
        self.assertLess(
            relative(math.fsum(result.step_log_likelihoods), result.log_likelihood),
            1e-14,
        )
        for i in range(3):
            self.assertLess(
                relative(
                    math.fsum(step[i] for step in result.step_scores), result.score[i]
                ),
                1e-13,
            )
        self.assertEqual(result.method, "dual-forward")

    def test_constants_have_zero_derivative(self) -> None:
        """A constant covariance gives the same score as the same function.

        References:
            [EQ-FILT-EKF-002].

        """
        base = pendulum()
        const_r = ExtendedKalmanObjective(
            base.transition,
            base.observation,
            base.transition_jacobian,
            base.observation_jacobian,
            base.process_covariance,
            ((0.05,),),
            base.initial_mean,
            base.initial_covariance,
            n_parameters=3,
            state_dimension=2,
            observation_dimension=1,
        )
        full = base.score(PENDULUM_THETA, PENDULUM_DATA)
        part = const_r.score(PENDULUM_THETA, PENDULUM_DATA)
        self.assertEqual(part[2], 0.0)
        self.assertLess(relative(part[0], full[0]), 1e-12)
        self.assertLess(relative(part[1], full[1]), 1e-12)


class Refusals(unittest.TestCase):
    """Shape, definiteness and dual-number refusals."""

    def scalar_model(
        self,
        r: float = 0.5,
        jacobian: Callable[..., object] | None = None,
    ) -> ExtendedKalmanObjective:
        """Return a scalar random walk with a parameter in the variances.

        References:
            [EQ-FILT-EKF-002]. A test model.

        """
        return ExtendedKalmanObjective(
            lambda x, th: (x[0],),
            lambda x, th: (x[0],),
            lambda x, th: ((1.0,),),
            jacobian or (lambda x, th: ((1.0,),)),
            lambda th: ((th[0] * 0.0,),),
            lambda th: ((r + th[0] * 0.0,),),
            (0.0,),
            ((1.0,),),
            n_parameters=1,
            state_dimension=1,
            observation_dimension=1,
        )

    def test_indefinite_innovation_covariance_names_the_step(self) -> None:
        """A negative measurement variance fails at step 2, not at step 1.

        With ``P = 1``, ``R = -0.1`` and no process noise the first
        innovation variance is ``0.9`` and the Joseph update leaves
        ``P = -1/9``, so the second one is ``-1/9 - 0.1 < 0``.

        References:
            [EQ-FILT-EKF-002].

        """
        model = self.scalar_model(r=-0.1)
        data = [(0.3,), (0.2,), (0.1,)]
        with self.assertRaisesRegex(ValueError, "not positive definite at step 2"):
            model.score((1.0,), data)
        with self.assertRaisesRegex(ValueError, "not positive definite at step 2"):
            model.log_likelihood((1.0,), data)
        with self.assertRaisesRegex(ValueError, "at step 1"):
            self.scalar_model(r=-1.5).score((1.0,), data)

    def test_function_that_rejects_dual_numbers_is_named(self) -> None:
        """``math.cos`` on a dual in a Jacobian raises with the function name.

        The float route still works, which shows the model itself is valid.

        References:
            [EQ-FILT-EKF-002], [EQ-FILT-KF-006].

        """

        def bad_hx(
            x: Sequence[float], th: Sequence[float]
        ) -> Sequence[Sequence[float]]:
            """Return a Jacobian that calls ``math.cos`` on a possible dual.

            References:
                [EQ-FILT-EKF-001]. A test model.

            """
            return ((math.cos(x[0]) * 0.0 + 1.0,),)

        model = ExtendedKalmanObjective(
            lambda x, th: (x[0] + th[0],),
            lambda x, th: (x[0],),
            lambda x, th: ((1.0,),),
            bad_hx,
            ((0.1,),),
            ((0.5,),),
            (0.0,),
            ((1.0,),),
            n_parameters=1,
            state_dimension=1,
            observation_dimension=1,
        )
        data = [(0.3,), (0.2,)]
        self.assertTrue(math.isfinite(model.log_likelihood((0.1,), data)))
        with self.assertRaises(AutodiffUnsupportedError) as caught:
            model.score((0.1,), data)
        text = str(caught.exception)
        self.assertIn("observation_jacobian", text)
        self.assertIn("math", text)

    def test_shape_and_value_errors(self) -> None:
        """Wrong lengths, shapes, asymmetry and non-finite values are refused.

        References:
            [EQ-FILT-EKF-002].

        """
        model = self.scalar_model()
        data = [(0.3,)]
        with self.assertRaisesRegex(ValueError, "theta must have length 1"):
            model.score((1.0, 2.0), data)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            model.score((1.0,), [])
        with self.assertRaisesRegex(ValueError, "observation must have length 1"):
            model.score((1.0,), [(0.3, 0.4)])
        with self.assertRaises(ValueError):
            model.score((math.nan,), data)
        with self.assertRaisesRegex(ValueError, "observation_jacobian must return"):
            self.scalar_model(jacobian=lambda x, th: ((1.0, 0.0),)).score((1.0,), data)
        with self.assertRaisesRegex(ValueError, "transition must return"):
            ExtendedKalmanObjective(
                lambda x, th: (x[0], x[0]),
                lambda x, th: (x[0],),
                lambda x, th: ((1.0,),),
                lambda x, th: ((1.0,),),
                ((0.1,),),
                ((0.5,),),
                (0.0,),
                ((1.0,),),
                n_parameters=1,
                state_dimension=1,
                observation_dimension=1,
            ).score((1.0,), data)
        with self.assertRaisesRegex(ValueError, "returned a non-finite"):
            ExtendedKalmanObjective(
                lambda x, th: (x[0],),
                lambda x, th: (x[0],),
                lambda x, th: ((1.0,),),
                lambda x, th: ((1.0,),),
                ((0.1,),),
                ((0.5,),),
                (math.inf,),
                ((1.0,),),
                n_parameters=1,
                state_dimension=1,
                observation_dimension=1,
            ).score((1.0,), data)
        with self.assertRaisesRegex(ValueError, "must be symmetric"):
            ExtendedKalmanObjective(
                lambda x, th: (x[0], x[1]),
                lambda x, th: (x[0],),
                lambda x, th: ((1.0, 0.0), (0.0, 1.0)),
                lambda x, th: ((1.0, 0.0),),
                ((0.1, 0.5), (0.0, 0.1)),
                ((0.5,),),
                (0.0, 0.0),
                ((1.0, 0.0), (0.0, 1.0)),
                n_parameters=1,
                state_dimension=2,
                observation_dimension=1,
            ).score((1.0,), data)

    def test_constructor_refusals(self) -> None:
        """Bad dimensions and non-callable maps are refused at construction.

        References:
            [EQ-FILT-EKF-002].

        """
        ok = self.scalar_model()
        kwargs = dict(
            transition=ok.transition,
            observation=ok.observation,
            transition_jacobian=ok.transition_jacobian,
            observation_jacobian=ok.observation_jacobian,
            process_covariance=ok.process_covariance,
            observation_covariance=ok.observation_covariance,
            initial_mean=ok.initial_mean,
            initial_covariance=ok.initial_covariance,
            n_parameters=1,
            state_dimension=1,
            observation_dimension=1,
        )
        for name, bad in (
            ("n_parameters", 0),
            ("state_dimension", True),
            ("observation_dimension", 1.5),
            ("transition", None),
            ("observation_jacobian", 3),
        ):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    ExtendedKalmanObjective(**{**kwargs, name: bad})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
