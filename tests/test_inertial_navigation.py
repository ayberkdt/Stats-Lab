"""Tests of the steps of inertial navigation and of combined increments."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.inverse.filtering import (
    INERTIAL_STATE,
    GroupSensor,
    InertialIncrement,
    group_kalman_filter,
    inertial_model,
    inertial_step,
    nees_test,
)
from uncertis.numerics import Dual
from uncertis.numerics.lie import SE3, SE23, SO3, GroupElement, Translations
from uncertis.numerics.linalg import (
    Matrix,
    identity,
    matmul,
    matvec,
    scale_matrix,
    transpose,
)
from uncertis.stats.directional import GroupNormal

GRAVITY = (0.3, -0.2, -9.7)


def vector(rng: random.Random, size: float, count: int = 3) -> tuple[float, ...]:
    """Return a normal vector."""
    return tuple(rng.gauss(0.0, size) for _ in range(count))


def runge_kutta(
    start: Sequence[float], rate: Sequence[float], force: Sequence[float], time: float
) -> list[float]:
    """Integrate attitude, velocity and position without any formula of the groups."""

    def slope(y: Sequence[float]) -> list[float]:
        """Return the derivative of quaternion, velocity and position."""
        w, a, b, c = y[:4]
        p, q, r = rate
        fx, fy, fz = force
        return [
            0.5 * (-a * p - b * q - c * r),
            0.5 * (w * p + b * r - c * q),
            0.5 * (w * q + c * p - a * r),
            0.5 * (w * r + a * q - b * p),
            (1 - 2 * (b * b + c * c)) * fx
            + 2 * (a * b - w * c) * fy
            + 2 * (a * c + w * b) * fz
            + GRAVITY[0],
            2 * (a * b + w * c) * fx
            + (1 - 2 * (a * a + c * c)) * fy
            + 2 * (b * c - w * a) * fz
            + GRAVITY[1],
            2 * (a * c - w * b) * fx
            + 2 * (b * c + w * a) * fy
            + (1 - 2 * (a * a + b * b)) * fz
            + GRAVITY[2],
            *y[4:7],
        ]

    y = list(start)
    count = 2000
    h = time / count
    for _ in range(count):
        k1 = slope(y)
        k2 = slope([a + 0.5 * h * b for a, b in zip(y, k1, strict=True)])
        k3 = slope([a + 0.5 * h * b for a, b in zip(y, k2, strict=True)])
        k4 = slope([a + h * b for a, b in zip(y, k3, strict=True)])
        y = [
            a + h / 6.0 * (b + 2.0 * c + 2.0 * d + e)
            for a, b, c, d, e in zip(y, k1, k2, k3, k4, strict=True)
        ]
    return y


class StepTests(unittest.TestCase):
    """Exact steps."""

    def test_against_an_integration(self) -> None:
        """Attitude, velocity and position for slow and fast turns."""
        rng = random.Random(1)
        for size in (0.0, 1e-9, 0.1, 2.0, 5.0):
            x = SE23.random(rng.getrandbits(30))
            rate, force = vector(rng, size), vector(rng, 5.0)
            found = inertial_step(x, rate, force, 0.5, GRAVITY)
            truth = runge_kutta(x.data, rate, force, 0.5)
            sign = math.copysign(1.0, truth[0] * found.data[0])
            for k, (a, b) in enumerate(zip(found.data, truth, strict=True)):
                self.assertAlmostEqual(a, sign * b if k < 4 else b, delta=1e-10)

    def test_error_obeys_a_linear_equation(self) -> None:
        """Errors of any size, any state and any reading: always the same matrix."""
        rng = random.Random(2)

        def error(
            e: Sequence[Any], rate: Any, force: Any, x: GroupElement
        ) -> list[Any]:
            """Return the error in the base frame after a step."""
            first = inertial_step(SE23.exp(e) @ x, rate, force, 0.3, GRAVITY)
            second = inertial_step(x, rate, force, 0.3, GRAVITY)
            return list((first @ second.inverse()).log())

        units = identity(9)
        x = SE23.random(1)
        rate, force = vector(rng, 1.0), vector(rng, 5.0)
        dual = error([Dual(0.0, row) for row in units], rate, force, x)
        matrix = tuple(tuple(v.tangent) for v in dual)
        # The matrix has gravity in it, but neither the state nor the readings.
        for i in range(3):
            self.assertAlmostEqual(matrix[6 + i][3 + i], 0.3, delta=1e-15)
        for number in range(200):
            x = SE23.random(number)
            rate, force = vector(rng, 2.0), vector(rng, 10.0)
            e = vector(rng, 0.7, 9)
            if math.hypot(*e[:3]) > 3.0:
                continue
            found = error(e, rate, force, x)
            for a, b in zip(found, matvec(matrix, e), strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12)

    def test_wrong_input_is_refused(self) -> None:
        """Other groups and vectors of another length."""
        x = SE23.identity()
        zero = (0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            inertial_step(SE3.identity(), zero, zero, 1.0, zero)
        with self.assertRaises(ValueError):
            inertial_step(x, zero, zero, 1.0, (0.0, 1.0))
        with self.assertRaises(ValueError):
            inertial_step(x, (0.0,), zero, 1.0, zero)


class IncrementTests(unittest.TestCase):
    """Combined readings."""

    def setUp(self) -> None:
        """Make 30 readings with their noise."""
        rng = random.Random(3)
        self.rate_bias, self.force_bias = (0.01, 0.02, -0.01), (0.1, -0.2, 0.1)
        self.readings = [
            (vector(rng, 1.0), vector(rng, 5.0), 0.01 + 0.02 * rng.random())
            for _ in range(30)
        ]
        self.noises: tuple[Matrix, Matrix] = (
            ((1e-4, 2e-5, 0.0), (2e-5, 2e-4, 0.0), (0.0, 0.0, 1e-4)),
            ((1e-2, 0.0, 0.0), (0.0, 3e-2, 1e-3), (0.0, 1e-3, 1e-2)),
        )

    def _combined(
        self, rate_bias: Sequence[float], force_bias: Sequence[float]
    ) -> InertialIncrement:
        """Return all readings in one increment."""
        found = InertialIncrement.start(rate_bias, force_bias)
        for rate, force, time in self.readings:
            found = found.with_reading(rate, force, time, *self.noises)
        return found

    def test_same_as_many_steps(self) -> None:
        """One increment equals 30 steps, for every state and every gravity."""
        found = self._combined(self.rate_bias, self.force_bias)
        self.assertAlmostEqual(
            found.duration, math.fsum(r[2] for r in self.readings), delta=1e-14
        )
        for number in range(5):
            x = y = SE23.random(number)
            for rate, force, time in self.readings:
                y = inertial_step(
                    y,
                    [a - b for a, b in zip(rate, self.rate_bias, strict=True)],
                    [a - b for a, b in zip(force, self.force_bias, strict=True)],
                    time,
                    GRAVITY,
                )
            gap = found.applied(x, GRAVITY).minus(y)
            self.assertLess(max(map(abs, gap)), 1e-12)

    def test_covariance_and_slope_against_all_noises_at_once(self) -> None:
        """Derivatives with respect to every single reading."""
        found = self._combined(self.rate_bias, self.force_bias)
        size = 6 * len(self.readings)
        units = identity(size)
        x = SE23.identity()
        for k, (rate, force, time) in enumerate(self.readings):
            rates = [
                Dual(a - b, units[6 * k + i])
                for i, (a, b) in enumerate(zip(rate, self.rate_bias, strict=True))
            ]
            forces = [
                Dual(a - b, units[6 * k + 3 + i])
                for i, (a, b) in enumerate(zip(force, self.force_bias, strict=True))
            ]
            x = inertial_step(x, rates, forces, time, (0.0, 0.0, 0.0))
        slope = tuple(tuple(v.tangent) for v in found.element.between(x).log())
        for i in range(9):
            for j in range(6):
                # A larger bias is a smaller reading everywhere.
                total = -math.fsum(slope[i][j::6])
                self.assertAlmostEqual(found.bias_slope[i][j], total, delta=1e-12)
        noise = [[0.0] * size for _ in range(size)]
        for k in range(len(self.readings)):
            for i in range(3):
                for j in range(3):
                    noise[6 * k + i][6 * k + j] = self.noises[0][i][j]
                    noise[6 * k + 3 + i][6 * k + 3 + j] = self.noises[1][i][j]
        whole = matmul(matmul(slope, tuple(map(tuple, noise))), transpose(slope))
        for row, other in zip(found.covariance, whole, strict=True):
            for a, b in zip(row, other, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-14)

    def test_other_biases(self) -> None:
        """The first order is right: the error falls with the square of the change."""
        found = self._combined(self.rate_bias, self.force_bias)
        errors = []
        for size in (1e-2, 1e-3):
            rate = tuple(
                b + size * c for b, c in zip(self.rate_bias, (1, -2, 1), strict=True)
            )
            force = tuple(
                b + size * c for b, c in zip(self.force_bias, (3, 1, 2), strict=True)
            )
            exact = self._combined(rate, force).element
            errors.append(max(map(abs, exact.minus(found.for_biases(rate, force)))))
        self.assertAlmostEqual(math.log10(errors[0] / errors[1]), 2.0, delta=0.05)

    def test_wrong_input_is_refused(self) -> None:
        """Times, noises and biases."""
        start = InertialIncrement.start()
        zero = (0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            InertialIncrement.start((0.0,), zero)
        with self.assertRaises(ValueError):
            start.with_reading(zero, zero, 0.0, *self.noises)
        with self.assertRaises(ValueError):
            start.with_reading(zero, zero, 1.0, ((1.0,),), self.noises[1])
        with self.assertRaises(ValueError):
            start.applied(SO3.identity(), GRAVITY)


class NavigationTests(unittest.TestCase):
    """A filter with inertial readings and positions."""

    step = 0.05
    count = 10

    def _run(self, seed: int, steps: int) -> tuple[Any, ...]:
        """Return model, observations, controls and the true states."""
        rng = random.Random(seed)
        spread = (
            *(math.radians(3.0),) * 3,
            *(0.3,) * 3,
            *(1.0,) * 3,
            *(math.radians(0.1),) * 3,
            *(0.03,) * 3,
        )
        prior = GroupNormal(
            INERTIAL_STATE.combine(
                SE23.exp((0.0, 0.0, 0.5, 3.0, *(0.0,) * 5)), Translations(6).identity()
            ),
            tuple(
                tuple(s * s if i == j else 0.0 for j in range(15))
                for i, s in enumerate(spread)
            ),
        )
        sensors = {
            "position": GroupSensor(
                lambda x: x.data[7:10], scale_matrix(identity(3), 0.25), "body"
            )
        }
        model = inertial_model(prior, sensors, GRAVITY, rate_walk=1e-4, force_walk=1e-3)
        pose, bias = INERTIAL_STATE.split(prior.sample(1, seed)[0])
        noises = scale_matrix(identity(3), 1e-4), scale_matrix(identity(3), 2.5e-3)
        seen, controls, truth = [], [], []
        for k in range(steps):
            sum_up = InertialIncrement.start()
            for j in range(self.count):
                t = (k * self.count + j) * self.step
                rate = (0.1 * math.sin(t), 0.1 * math.cos(0.7 * t), 0.3)
                push = (0.5 * math.cos(t), 0.8 * math.sin(0.3 * t), 0.2 * math.sin(t))
                turn = SE23.rotation(pose)
                force = matvec(
                    transpose(turn),
                    tuple(a - g for a, g in zip(push, GRAVITY, strict=True)),
                )
                sum_up = sum_up.with_reading(
                    [
                        a + b + rng.gauss(0, 0.01)
                        for a, b in zip(rate, bias.data[:3], strict=True)
                    ],
                    [
                        a + b + rng.gauss(0, 0.05)
                        for a, b in zip(force, bias.data[3:], strict=True)
                    ],
                    self.step,
                    *noises,
                )
                pose = inertial_step(pose, rate, force, self.step, GRAVITY)
            root = math.sqrt(self.step * self.count)
            bias = bias.plus((*vector(rng, 1e-4 * root), *vector(rng, 1e-3 * root)))
            truth.append(INERTIAL_STATE.combine(pose, bias))
            controls.append(sum_up)
            seen.append({"position": [p + rng.gauss(0, 0.5) for p in pose.data[7:10]]})
        return model, seen, controls, truth

    def test_normalized_errors(self) -> None:
        """Forty flights of twelve steps with biases."""
        runs = []
        for seed in range(40):
            model, seen, controls, truth = self._run(seed, 12)
            found = group_kalman_filter(model, seen, controls)
            runs.append(found.normalized_errors(truth))
        verdict = nees_test(runs, dimension=15, confidence=0.99)
        self.assertEqual(verdict.verdict, "consistent")

    def test_model_without_biases(self) -> None:
        """An extended pose alone; other groups are refused."""
        prior = GroupNormal(SE23.identity(), scale_matrix(identity(9), 0.01))
        model = inertial_model(prior, {}, GRAVITY)
        noises = scale_matrix(identity(3), 1e-4), scale_matrix(identity(3), 1e-2)
        control = InertialIncrement.start().with_reading(
            (0.1, 0.2, 0.3), (0.0, 0.0, 9.8), 0.1, *noises
        )
        found = group_kalman_filter(model, [{}], [control])
        mean = found.filtered[-1].mean
        direct = control.applied(prior.mean, GRAVITY)
        self.assertLess(max(map(abs, mean.minus(direct))), 1e-15)
        with self.assertRaises(ValueError):
            inertial_model(GroupNormal(SO3.identity(), identity(3)), {}, GRAVITY)
        with self.assertRaises(ValueError):
            inertial_model(prior, {}, (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
