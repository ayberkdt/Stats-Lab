"""Tests for the information of parameters in the observation matrix and prior.

Package wp18h of the measurement roadmap: parameters in the observation
matrix ``H``, the prior mean ``m_0`` and the prior covariance ``P_0`` of a
linear Gaussian state-space model, together with the transition and the
covariances (ADR-0278, derived here, no novelty claim). No roadmap fixture
covers this package, so no identifier of the form ``FX-NN-...`` is used. The
oracles are named here:

- ``dense_stacked``: the stacked readings have mean ``H F^t m_0`` and
  covariance ``H [F^t P_0 F'^s + sum_u F^(t-u) Q F'^(s-u)] H' + R delta``;
  their derivatives are built by the product rule on a value-and-derivative
  pair for every factor, without the Kalman recursion, and the information is
  the dense Gaussian one of ``design.gaussian_fisher_information``;
- ``hand_scalar``: one reading of a scalar model, mean ``h a m_0`` and
  variance ``S = h^2 (a^2 p_0 + q) + r``, with the information
  ``mu_i mu_j / S + S_i S_j / (2 S^2)`` written out by hand for six
  parameters;
- ``reparametrization``: when ``H = theta_0 theta_1`` the information of the
  pair is ``J' I_h J`` with ``J = (theta_1, theta_0)`` and ``I_h`` the
  information of the scalar gain ``h``;
- ``existing_module``: with constant ``H``, ``m_0`` and ``P_0`` the result
  equals that of ``filtering.state_space_information``;
- ``finite_difference`` and ``score_simulation``: the score against central
  differences of the log-likelihood, and its mean and covariance over seeded
  records.

References:
    [EQ-MEAS-DES-090], [EQ-MEAS-DES-091], [EQ-MEAS-DES-092],
    [EQ-MEAS-DES-002].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence

from uncertis.inverse.filtering import (
    StateSpaceObservationModel,
    StateSpaceParameterModel,
)
from uncertis.measurement.design import gaussian_fisher_information

REL = 1e-10

Rows = list[list[float]]


class Dual:
    """A matrix with its derivatives with respect to every parameter.

    Attributes:
        v: The value.
        d: One derivative matrix per parameter.

    References:
        [EQ-MEAS-DES-091]. The product rule.

    """

    def __init__(self, value: Rows, derivatives: list[Rows]) -> None:
        """Store the value and the derivatives.

        Args:
            value: Matrix.
            derivatives: One matrix per parameter.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        self.v = value
        self.d = derivatives


def mm(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Rows:
    """Return ``A B``.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [EQ-MEAS-DES-091]. The matrix product.

    """
    cols = list(zip(*b, strict=True))
    return [[sum(x * y for x, y in zip(r, c, strict=True)) for c in cols] for r in a]


def tr(a: Sequence[Sequence[float]]) -> Rows:
    """Return the transpose.

    Args:
        a: Matrix.

    Returns:
        The transpose.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """
    return [list(c) for c in zip(*a, strict=True)]


def add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Rows:
    """Return ``A + B``.

    Args:
        a: Matrix.
        b: Matrix of the same shape.

    Returns:
        The sum.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """
    return [
        [x + y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def dmul(a: Dual, b: Dual) -> Dual:
    """Return the product of two pairs by the product rule.

    Args:
        a: Left pair.
        b: Right pair.

    Returns:
        ``A B`` with ``d(A B) = dA B + A dB``.

    References:
        [EQ-MEAS-DES-091]. The product rule.

    """
    return Dual(
        mm(a.v, b.v),
        [add(mm(da, b.v), mm(a.v, db)) for da, db in zip(a.d, b.d, strict=True)],
    )


def dadd(a: Dual, b: Dual) -> Dual:
    """Return the sum of two pairs.

    Args:
        a: Left pair.
        b: Right pair.

    Returns:
        ``A + B`` with derivative ``dA + dB``.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """
    return Dual(add(a.v, b.v), [add(x, y) for x, y in zip(a.d, b.d, strict=True)])


def dtr(a: Dual) -> Dual:
    """Return the transpose of a pair.

    Args:
        a: Pair.

    Returns:
        ``A'`` with derivative ``dA'``.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """
    return Dual(tr(a.v), [tr(x) for x in a.d])


def eye(n: int) -> Rows:
    """Return the identity.

    Args:
        n: Size.

    Returns:
        The identity matrix.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def zeros(n: int, m: int) -> Rows:
    """Return a zero matrix.

    Args:
        n: Rows.
        m: Columns.

    Returns:
        The zero matrix.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """
    return [[0.0] * m for _ in range(n)]


class Case:
    """A parametrized model with exact derivatives and its dense oracle.

    The six functions each return the value, and the derivative functions the
    list of ``p`` derivative matrices (vectors for the prior mean).

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """

    def __init__(
        self,
        p: int,
        f: Callable,  # type: ignore[type-arg]
        q: Callable,  # type: ignore[type-arg]
        r: Callable,  # type: ignore[type-arg]
        h: Callable,  # type: ignore[type-arg]
        m0: Callable,  # type: ignore[type-arg]
        p0: Callable,  # type: ignore[type-arg]
    ) -> None:
        """Store the functions, each returning ``(value, derivatives)``.

        Args:
            p: Number of parameters.
            f: Transition, ``theta -> (F, [dF_i])``.
            q: Process covariance.
            r: Noise covariance.
            h: Observation matrix.
            m0: Prior mean, ``theta -> (m_0, [dm_0_i])``.
            p0: Prior covariance.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        self.p, self.f, self.q, self.r = p, f, q, r
        self.h, self.m0, self.p0 = h, m0, p0

    def model(self, exact: bool = True) -> StateSpaceObservationModel:
        """Return the model, with exact or central-difference derivatives.

        Args:
            exact: Pass the exact derivatives when true.

        Returns:
            The :class:`StateSpaceObservationModel`.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """

        def value(function: Callable) -> Callable:  # type: ignore[type-arg]
            """Return the value part of a function.

            Args:
                function: ``theta -> (value, derivatives)``.

            Returns:
                ``theta -> value``.

            References:
                [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

            """
            return lambda t: function(t)[0]

        def deriv(function: Callable) -> Callable | None:  # type: ignore[type-arg]
            """Return the derivative part of a function when exact.

            Args:
                function: ``theta -> (value, derivatives)``.

            Returns:
                ``theta -> derivatives``, or ``None`` for central differences.

            References:
                [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

            """
            return (lambda t: function(t)[1]) if exact else None

        return StateSpaceObservationModel(
            value(self.f),
            value(self.q),
            value(self.r),
            value(self.h),
            value(self.m0),
            value(self.p0),
            self.p,
            transition_derivatives=deriv(self.f),
            process_covariance_derivatives=deriv(self.q),
            observation_covariance_derivatives=deriv(self.r),
            observation_matrix_derivatives=deriv(self.h),
            initial_mean_derivatives=deriv(self.m0),
            initial_covariance_derivatives=deriv(self.p0),
        )

    def dense(
        self,
        theta: Sequence[float],
        steps: int,
        observed: Sequence[int] | None = None,
    ) -> list[list[float]]:
        """Return the dense stacked information by the product rule.

        Args:
            theta: Parameter vector.
            steps: Number of transitions.
            observed: One-based reading times, or all.

        Returns:
            The dense Gaussian information (EQ-MEAS-DES-002).

        References:
            [EQ-MEAS-DES-002], [EQ-MEAS-DES-091].

        """
        f, df = self.f(theta)
        q, dq = self.q(theta)
        r, dr = self.r(theta)
        h, dh = self.h(theta)
        m0, dm0 = self.m0(theta)
        p0, dp0 = self.p0(theta)
        n = len(m0)
        m = len(h)
        p = self.p
        fd = Dual(f, df)
        qd = Dual(q, dq)
        hd = Dual(h, dh)
        p0d = Dual(p0, dp0)
        m0d = Dual([[x] for x in m0], [[[x] for x in d] for d in dm0])
        powers = [Dual(eye(n), [zeros(n, n) for _ in range(p)])]
        for _ in range(steps):
            powers.append(dmul(fd, powers[-1]))
        times = list(range(1, steps + 1)) if observed is None else list(observed)
        size = len(times) * m
        cov = zeros(size, size)
        dcov = [zeros(size, size) for _ in range(p)]
        mean_d = [[0.0] * size for _ in range(p)]
        for a, t in enumerate(times):
            mean = dmul(dmul(hd, powers[t]), m0d)
            for i in range(p):
                for k in range(m):
                    mean_d[i][a * m + k] = mean.d[i][k][0]
            for b, s in enumerate(times):
                state = dmul(dmul(powers[t], p0d), dtr(powers[s]))
                for u in range(1, min(t, s) + 1):
                    state = dadd(
                        state,
                        dmul(dmul(powers[t - u], qd), dtr(powers[s - u])),
                    )
                block = dmul(dmul(hd, state), dtr(hd))
                if t == s:
                    block = dadd(block, Dual(r, dr))
                for i in range(m):
                    for j in range(m):
                        cov[a * m + i][b * m + j] = block.v[i][j]
                        for k in range(p):
                            dcov[k][a * m + i][b * m + j] = block.d[k][i][j]
        return gaussian_fisher_information(mean_d, cov, dcov).total


def scalar_case() -> Case:
    """Return a scalar model with ``theta = (a, q, r, h, m0, p0)``.

    Returns:
        The case with ``F = a``, ``Q = q``, ``R = r``, ``H = h``,
        ``m_0 = m0`` and ``P_0 = p0``.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """

    def unit(i: int) -> list[list[list[float]]]:
        """Return the derivatives of the ``i``-th parameter as a 1 by 1 matrix.

        Args:
            i: Index of the parameter.

        Returns:
            Six derivative matrices, one in the ``i``-th place.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        return [[[1.0 if k == i else 0.0]] for k in range(6)]

    return Case(
        6,
        lambda t: ([[t[0]]], unit(0)),
        lambda t: ([[t[1]]], unit(1)),
        lambda t: ([[t[2]]], unit(2)),
        lambda t: ([[t[3]]], unit(3)),
        lambda t: ([t[4]], [[1.0 if k == 4 else 0.0] for k in range(6)]),
        lambda t: ([[t[5]]], unit(5)),
    )


def plant_case() -> Case:
    """Return a two-state model with two readings and eight parameters.

    The parameters are ``theta = (a, b, q, r, c, d, mu, s)`` with
    ``F = [[a, 0.3], [0.1, b]]``, ``Q = diag(q, 0.5 q)``,
    ``R = r [[1, 0.2], [0.2, 2]]``, ``H = [[1, c], [0, d]]``,
    ``m_0 = (mu, -0.4 mu)`` and ``P_0 = s [[1, 0.1], [0.1, 0.5]]``.

    Returns:
        The case.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """
    z = [[0.0, 0.0], [0.0, 0.0]]

    def sparse(index: int, block: Rows) -> list[Rows]:
        """Return derivative matrices that are ``block`` for one parameter.

        Args:
            index: Parameter that carries the block.
            block: The derivative matrix.

        Returns:
            Eight matrices.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        return [block if k == index else z for k in range(8)]

    def f(t: Sequence[float]) -> tuple[Rows, list[Rows]]:
        """Return ``F`` and its derivatives.

        Args:
            t: Parameter vector.

        Returns:
            The pair.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        d = sparse(0, [[1.0, 0.0], [0.0, 0.0]])
        d[1] = [[0.0, 0.0], [0.0, 1.0]]
        return [[t[0], 0.3], [0.1, t[1]]], d

    def h(t: Sequence[float]) -> tuple[Rows, list[Rows]]:
        """Return ``H`` and its derivatives.

        Args:
            t: Parameter vector.

        Returns:
            The pair.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        d = sparse(4, [[0.0, 1.0], [0.0, 0.0]])
        d[5] = [[0.0, 0.0], [0.0, 1.0]]
        return [[1.0, t[4]], [0.0, t[5]]], d

    def m0(t: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        """Return ``m_0`` and its derivatives.

        Args:
            t: Parameter vector.

        Returns:
            The pair.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        d = [[0.0, 0.0] for _ in range(8)]
        d[6] = [1.0, -0.4]
        return [t[6], -0.4 * t[6]], d

    return Case(
        8,
        f,
        lambda t: (
            [[t[2], 0.0], [0.0, 0.5 * t[2]]],
            sparse(2, [[1.0, 0.0], [0.0, 0.5]]),
        ),
        lambda t: (
            [[t[3], 0.2 * t[3]], [0.2 * t[3], 2.0 * t[3]]],
            sparse(3, [[1.0, 0.2], [0.2, 2.0]]),
        ),
        h,
        m0,
        lambda t: (
            [[t[7], 0.1 * t[7]], [0.1 * t[7], 0.5 * t[7]]],
            sparse(7, [[1.0, 0.1], [0.1, 0.5]]),
        ),
    )


def relative_gap(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Return the largest entrywise gap scaled by the largest entry.

    Args:
        a: Matrix.
        b: Matrix.

    Returns:
        ``max |a - b| / max |b|``.

    References:
        [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

    """
    top = max(abs(x) for row in b for x in row)
    return (
        max(
            abs(x - y)
            for r, s in zip(a, b, strict=True)
            for x, y in zip(r, s, strict=True)
        )
        / top
    )


SCALAR_THETA = (0.8, 0.5, 0.3, 1.3, 0.6, 1.1)
PLANT_THETA = (0.7, 0.6, 0.4, 0.3, 0.5, 1.2, 0.8, 0.9)


class DenseInformationTests(unittest.TestCase):
    """The exact information against the dense Gaussian information."""

    def test_dense_scalar_all_readings(self) -> None:
        """Dense stacked information, six scalar parameters, five readings."""
        case = scalar_case()
        got = case.model().information(SCALAR_THETA, 5)
        self.assertLess(relative_gap(got, case.dense(SCALAR_THETA, 5)), REL)

    def test_dense_scalar_schedule(self) -> None:
        """Dense stacked information, scalar model, readings at 2, 3, 6."""
        case = scalar_case()
        got = case.model().information(SCALAR_THETA, 6, (2, 3, 6))
        self.assertLess(relative_gap(got, case.dense(SCALAR_THETA, 6, (2, 3, 6))), REL)

    def test_dense_plant_two_readings(self) -> None:
        """Dense stacked information, two states, eight parameters."""
        case = plant_case()
        got = case.model().information(PLANT_THETA, 4)
        self.assertLess(relative_gap(got, case.dense(PLANT_THETA, 4)), REL)

    def test_dense_plant_schedule(self) -> None:
        """Dense stacked information, two states, readings at 1 and 3 of 4."""
        case = plant_case()
        got = case.model().information(PLANT_THETA, 4, (1, 3))
        self.assertLess(relative_gap(got, case.dense(PLANT_THETA, 4, (1, 3))), REL)

    def test_central_difference_derivatives(self) -> None:
        """Central-difference derivatives agree with exact ones (1e-6)."""
        case = plant_case()
        exact = case.model().information(PLANT_THETA, 4)
        approx = case.model(exact=False).information(PLANT_THETA, 4)
        self.assertLess(relative_gap(approx, exact), 1e-6)

    def test_symmetric_and_positive_definite(self) -> None:
        """The matrix is symmetric (1e-12) and its leading minors are positive."""
        info = plant_case().model().information(PLANT_THETA, 5)
        for i in range(8):
            for j in range(8):
                self.assertAlmostEqual(info[i][j], info[j][i], delta=1e-12)
        self.assertGreater(info[0][0], 0.0)
        self.assertGreater(info[0][0] * info[1][1] - info[0][1] ** 2, 0.0)


class HandScalarTests(unittest.TestCase):
    """One reading of the scalar model written out by hand."""

    def test_hand_scalar_single_reading(self) -> None:
        """One reading: ``I_ij = mu_i mu_j / S + S_i S_j / (2 S^2)`` (1e-12)."""
        a, q, r, h, m0, p0 = SCALAR_THETA
        s = h * h * (a * a * p0 + q) + r
        mean_d = (h * m0, 0.0, 0.0, a * m0, h * a, 0.0)
        var_d = (
            2.0 * h * h * a * p0,
            h * h,
            1.0,
            2.0 * h * (a * a * p0 + q),
            0.0,
            h * h * a * a,
        )
        got = scalar_case().model().information(SCALAR_THETA, 1)
        for i in range(6):
            for j in range(6):
                expected = mean_d[i] * mean_d[j] / s + var_d[i] * var_d[j] / (
                    2.0 * s * s
                )
                self.assertAlmostEqual(
                    got[i][j], expected, delta=1e-12 * (1 + abs(expected))
                )

    def test_unobserved_prior_parameter_has_no_information(self) -> None:
        """A second state that no reading sees carries no information."""

        def model_for(unseen: bool) -> StateSpaceObservationModel:
            """Return a two-state model whose prior mean has one parameter.

            Args:
                unseen: If true the state is never read nor fed into the other.

            Returns:
                The model with ``theta = (mu_1, mu_2)``.

            References:
                [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

            """
            coupling = 0.0 if unseen else 0.4
            return StateSpaceObservationModel(
                [[0.9, coupling], [0.0, 0.7]],
                [[0.2, 0.0], [0.0, 0.1]],
                [[0.3]],
                [[1.0, 0.0]],
                lambda t: (t[0], t[1]),
                [[1.0, 0.0], [0.0, 1.0]],
                2,
                initial_mean_derivatives=lambda t: ((1.0, 0.0), (0.0, 1.0)),
            )

        info = model_for(True).information((0.4, -0.7), 4)
        self.assertEqual(info[1][1], 0.0)
        self.assertEqual(info[0][1], 0.0)
        self.assertGreater(info[0][0], 0.0)
        coupled = model_for(False).information((0.4, -0.7), 4)
        self.assertGreater(coupled[1][1], 0.0)


class ReparametrizationTests(unittest.TestCase):
    """Reparametrization and the existing module."""

    def test_gain_product_reparametrization(self) -> None:
        """``H = theta_0 theta_1``: ``I = J' I_h J``, rank one (1e-12)."""
        base = {
            "transition": [[0.8]],
            "process_covariance": [[0.5]],
            "observation_covariance": [[0.3]],
            "initial_mean": [0.6],
            "initial_covariance": [[1.1]],
        }
        product = StateSpaceObservationModel(
            observation_matrix=lambda t: [[t[0] * t[1]]],
            n_parameters=2,
            observation_matrix_derivatives=lambda t: ([[t[1]]], [[t[0]]]),
            **base,  # type: ignore[arg-type]
        )
        gain = StateSpaceObservationModel(
            observation_matrix=lambda t: [[t[0]]],
            n_parameters=1,
            observation_matrix_derivatives=lambda t: ([[1.0]],),
            **base,  # type: ignore[arg-type]
        )
        theta = (1.4, 0.9)
        info = product.information(theta, 4)
        i_h = gain.information((theta[0] * theta[1],), 4)[0][0]
        jac = (theta[1], theta[0])
        for i in range(2):
            for j in range(2):
                expected = jac[i] * jac[j] * i_h
                self.assertAlmostEqual(info[i][j], expected, delta=1e-12 * expected)
        determinant = info[0][0] * info[1][1] - info[0][1] * info[1][0]
        self.assertLess(abs(determinant), 1e-12 * info[0][0] * info[1][1])

    def test_equals_existing_module_for_constant_observation_and_prior(self) -> None:
        """Constant ``H``, ``m_0`` and ``P_0``: information and score agree."""
        theta = (0.7, 0.6, 0.4, 0.3)

        def f(t: Sequence[float]) -> Rows:
            """Return ``F`` of the two-state example.

            Args:
                t: Parameter vector.

            Returns:
                The transition.

            References:
                [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

            """
            return [[t[0], 0.3], [0.1, t[1]]]

        def q(t: Sequence[float]) -> Rows:
            """Return ``Q`` of the two-state example.

            Args:
                t: Parameter vector.

            Returns:
                The process covariance.

            References:
                [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

            """
            return [[t[2], 0.0], [0.0, 0.5 * t[2]]]

        def r(t: Sequence[float]) -> Rows:
            """Return ``R`` of the two-state example.

            Args:
                t: Parameter vector.

            Returns:
                The noise covariance.

            References:
                [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

            """
            return [[t[3], 0.2 * t[3]], [0.2 * t[3], 2.0 * t[3]]]

        h = ((1.0, 0.5), (0.0, 1.0))
        m0 = (0.5, -0.2)
        p0 = ((1.0, 0.0), (0.0, 0.5))
        old = StateSpaceParameterModel(f, q, r, h, m0, p0, 4)
        new = StateSpaceObservationModel(f, q, r, h, m0, p0, 4)
        schedule = (1, 2, 4, 5)
        self.assertLess(
            relative_gap(
                new.information(theta, 5, schedule), old.information(theta, 5, schedule)
            ),
            1e-12,
        )
        record = old.simulate(theta, 5, schedule, seed=11)
        for a, b in zip(
            new.score(theta, record), old.score(theta, record), strict=True
        ):
            self.assertAlmostEqual(a, b, delta=1e-12 * (1 + abs(b)))
        derivatives = new.derivatives(theta)
        self.assertEqual(derivatives.initial_mean[0], (0.0, 0.0))
        self.assertEqual(derivatives.observation_matrix[3], ((0.0, 0.0), (0.0, 0.0)))

    def test_validation(self) -> None:
        """Bad schedules, parameter vectors and arguments are rejected."""
        model = scalar_case().model()
        with self.assertRaises(ValueError):
            model.information((0.8, 0.5, 0.3), 3)
        with self.assertRaises(ValueError):
            model.information(SCALAR_THETA, 3, (2, 2))
        with self.assertRaises(ValueError):
            model.information(SCALAR_THETA, 3, (4,))
        with self.assertRaises(ValueError):
            model.information(SCALAR_THETA, 0)
        with self.assertRaises(ValueError):
            StateSpaceObservationModel(
                [[1.0]], [[1.0]], [[1.0]], [[1.0]], [0.0], [[1.0]], 0
            )
        with self.assertRaises(ValueError):
            StateSpaceObservationModel(
                [[1.0]], [[1.0]], [[1.0]], [[1.0]], [0.0], [[1.0]], 1, step=0.0
            )


class ScoreTests(unittest.TestCase):
    """The score against finite differences and by simulation."""

    def test_finite_difference_log_likelihood(self) -> None:
        """Score equals central differences of the log-likelihood (1e-6)."""
        model = plant_case().model()
        record = model.simulate(PLANT_THETA, 5, (1, 2, 4, 5), seed=11)
        self.assertIsNone(record[2])
        score = model.score(PLANT_THETA, record)
        for i in range(8):
            h = 1e-5
            up = list(PLANT_THETA)
            down = list(PLANT_THETA)
            up[i] += h
            down[i] -= h
            fd = (
                model.log_likelihood(up, record) - model.log_likelihood(down, record)
            ) / (2.0 * h)
            self.assertAlmostEqual(score[i], fd, delta=1e-6 * (1.0 + abs(fd)))

    def test_score_simulation_mean_and_covariance(self) -> None:
        """Seeded score: mean 0 and covariance I within four standard errors."""
        model = scalar_case().model()
        schedule = (1, 2, 4, 5)
        info = model.information(SCALAR_THETA, 5, schedule)
        n_rep = 1500
        draws = [
            model.score(
                SCALAR_THETA, model.simulate(SCALAR_THETA, 5, schedule, seed=3000 + k)
            )
            for k in range(n_rep)
        ]
        for i in range(6):
            values = [d[i] for d in draws]
            mean = sum(values) / n_rep
            se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n_rep - 1) / n_rep)
            self.assertLess(abs(mean), 4.0 * se)
            for j in range(i, 6):
                prod = [d[i] * d[j] for d in draws]
                est = sum(prod) / n_rep
                se_ij = math.sqrt(
                    sum((v - est) ** 2 for v in prod) / (n_rep - 1) / n_rep
                )
                self.assertLess(abs(est - info[i][j]), 4.0 * se_ij)


if __name__ == "__main__":
    unittest.main()
