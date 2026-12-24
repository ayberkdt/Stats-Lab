"""Diffusion equations with noise in space and time against closed forms."""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.dynamics.stochastic import (
    FieldNoise,
    StochasticField,
    simulate_reaction,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover - depends on the environment
    np = None  # type: ignore[assignment]


def rod(noise: FieldNoise | None = None, **changes: object) -> StochasticField:
    """Return a rod of the length two."""
    return StochasticField(
        (2.0,),
        0.7,
        noise or FieldNoise(0.3),
        **changes,  # type: ignore[arg-type]
    )


class LawTests(unittest.TestCase):
    """Covariances and the bound of what is left out."""

    def test_covariance_of_a_rod(self) -> None:
        """After a long time the law is that of a Brownian bridge."""
        field = rod()
        for x, y in ((0.4, 0.4), (0.4, 1.5), (1.0, 1.0)):
            exact = 0.3**2 / 1.4 * min(x, y) * (2.0 - max(x, y)) / 2.0
            for modes in (4, 32, 256):
                found = field.covariance((x,), (y,), modes=modes)
                self.assertLessEqual(abs(found.value - exact), found.neglected)
            self.assertLess(found.neglected, 2e-4)

    def test_growth_from_rest(self) -> None:
        """Each function is a process of Ornstein and Uhlenbeck."""
        field = rod(FieldNoise(0.4, 0.5, 2.0), decay=0.3)
        total = 0.0
        for k in range(1, 400):
            m = (0.5 * math.pi * k) ** 2
            rate, noise = 0.7 * m + 0.3, 0.16 / (1.0 + 0.25 * m) ** 2
            shape = math.sin(0.5 * math.pi * k * 0.6)
            total += (
                noise
                * -math.expm1(-2.0 * rate * 0.2)
                / (2.0 * rate)
                * math.exp(-rate * 0.1)
                * shape
                * math.sin(0.5 * math.pi * k * 1.3)
            )
        found = field.covariance((0.6,), (1.3,), lag=0.1, time=0.2, modes=40)
        self.assertAlmostEqual(found.value, total, delta=found.neglected + 1e-12)

    def test_bound_of_the_omitted_functions(self) -> None:
        """The bound is above long sums, and of their size."""
        cases = (
            ((1.3,), 0.0),
            ((1.3,), 1.5),
            ((1.0, 2.0), 0.5),
            ((1.0, 1.5, 0.8), 1.0),
        )
        for boundary, (lengths, smoothness) in itertools.product(
            ("zero", "insulated", "periodic"), cases
        ):
            field = StochasticField(
                lengths, 0.7, FieldNoise(0.3, 0.4, smoothness), 0.5, boundary
            )
            few = field.mean_square(modes=5)
            many = field.mean_square(modes={1: 1501, 2: 101, 3: 31}[len(lengths)])
            with self.subTest(boundary=boundary, lengths=lengths):
                rest = many.value - few.value
                self.assertGreater(few.neglected, rest)
                self.assertLess(few.neglected - many.neglected, 4.0 * rest)

    def test_functions_are_orthonormal(self) -> None:
        """The mean square is the integral of the variance over the box."""
        for boundary in ("zero", "insulated", "periodic"):
            field = rod(decay=0.2, boundary=boundary)
            points = [2.0 * (k + 0.5) / 400 for k in range(400)]
            mean = math.fsum(
                field.covariance((x,), (x,), modes=7).value * 2.0 / 400 for x in points
            )
            self.assertAlmostEqual(mean, field.mean_square(modes=7).value, delta=1e-12)

    def test_fields_without_values(self) -> None:
        """White noise in the plane has no variance at a point."""
        plane = StochasticField((1.0, 1.0), 1.0, FieldNoise(1.0))
        self.assertFalse(plane.is_function)
        with self.assertRaisesRegex(ValueError, "infinite"):
            plane.covariance((0.5, 0.5), (0.5, 0.5))
        smoother = StochasticField((1.0, 1.0), 1.0, FieldNoise(1.0, 1.0, 0.5))
        self.assertEqual(smoother.regularity, (0.5, 0.25))
        self.assertEqual(rod().regularity, (0.5, 0.25))
        self.assertEqual(rod(FieldNoise(1.0, 1.0, 3.0)).regularity, (1.0, 0.5))

    def test_refusals(self) -> None:
        """Fields without a law after a long time, and wrong arguments."""
        with self.assertRaisesRegex(ValueError, "wanders"):
            rod(boundary="insulated").covariance((1.0,), (1.0,))
        rod(boundary="insulated").covariance((1.0,), (1.0,), time=1.0)
        for arguments in (
            ((1.0,) * 4, 1.0, FieldNoise(1.0)),
            ((1.0,), 0.0, FieldNoise(1.0)),
            ((1.0,), 1.0, FieldNoise(1.0), -1.0),
            ((1.0,), 1.0, FieldNoise(1.0), 0.0, "open"),
        ):
            with self.assertRaises(ValueError):
                StochasticField(*arguments)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FieldNoise(1.0, 1.0, -0.5)
        with self.assertRaises(ValueError):
            rod().covariance((3.0,), (1.0,))
        with self.assertRaises(ValueError):
            rod(boundary="periodic", decay=1.0).covariance((1.0,), (1.0,), modes=8)


PLACES = [(0.3,), (0.9,), (1.6,)]
TIMES = [0.0, 0.1, 0.5, 0.6]


def joint_density(
    field: StochasticField, values: list[float], deviation: float
) -> float:
    """Return the logarithm of the density of all readings from their covariance."""
    cover = [
        [
            field.covariance(p, q, lag=abs(s - t), modes=200).value
            + (deviation**2 if (p, s) == (q, t) else 0.0)
            for t in TIMES
            for q in PLACES
        ]
        for s in TIMES
        for p in PLACES
    ]
    # Every pivot of the elimination is the variance of a forecast.
    rows = [[*row, v] for row, v in zip(cover, values, strict=True)]
    total = 0.0
    for i, row in enumerate(rows):
        total += math.log(2.0 * math.pi * row[i]) + row[-1] ** 2 / row[i]
        for j in range(i + 1, len(rows)):
            share = rows[j][i] / row[i]
            rows[j] = [a - share * b for a, b in zip(rows[j], row, strict=True)]
    return -0.5 * total


class LikelihoodTests(unittest.TestCase):
    """Readings of sensors."""

    def test_against_the_joint_law_of_all_readings(self) -> None:
        """The filter gives the density of one large normal law."""
        rng = random.Random(3)
        field = StochasticField((2.0,), 0.3, FieldNoise(0.4, 0.3, 2.0), 0.2)
        values = [rng.gauss(0.0, 0.2) for _ in range(12)]
        exact = joint_density(field, values, 0.1)
        places, times = PLACES, TIMES
        table = [values[3 * k : 3 * k + 3] for k in range(len(times))]
        found = field.log_likelihood(places, times, table, 0.1, modes=30)
        self.assertLess(found.unresolved, 1e-4)
        self.assertAlmostEqual(found.value, exact, delta=1e-4)
        self.assertEqual(len(found.scores), 12)
        table[1][2] = None  # type: ignore[call-overload]
        fewer = field.log_likelihood(places, times, table, 0.1, modes=30)
        self.assertEqual(len(fewer.scores), 11)

    def test_omitted_functions_count_as_errors(self) -> None:
        """With few functions and white noise the density is still nearly right."""
        rng = random.Random(6)
        field = StochasticField((2.0,), 0.3, FieldNoise(0.4))
        values = [rng.gauss(0.0, 0.2) for _ in range(12)]
        exact = joint_density(field, values, 0.01)
        table = [values[3 * k : 3 * k + 3] for k in range(len(TIMES))]
        found = field.log_likelihood(PLACES, TIMES, table, 0.01, modes=6)
        self.assertGreater(found.unresolved, 2.0)
        # Without this variance the difference would be 3.7.
        self.assertAlmostEqual(found.value, exact, delta=1.0)

    def test_right_conductivity_is_the_most_likely(self) -> None:
        """Data of a process in few functions are explained best by its own numbers."""
        field = StochasticField((1.0,), 0.05, FieldNoise(0.3, 0.2, 2.0))
        rng = random.Random(5)
        spectrum = [(0.05 * m, field.noise.rate(m)) for m in _squares(12)]
        state = [rng.gauss(0.0, math.sqrt(q / (2.0 * a))) for a, q in spectrum]
        places, table, times = [(0.2,), (0.5,), (0.7,)], [], []
        for k in range(150):
            times.append(0.2 * k)
            table.append(
                [
                    math.fsum(
                        c * math.sqrt(2.0) * math.sin(math.pi * (j + 1) * x)
                        for j, c in enumerate(state)
                    )
                    + rng.gauss(0.0, 0.01)
                    for (x,) in places
                ]
            )
            state = [
                math.exp(-0.2 * a) * c
                + math.sqrt(q * -math.expm1(-0.4 * a) / (2.0 * a)) * rng.gauss(0.0, 1.0)
                for (a, q), c in zip(spectrum, state, strict=True)
            ]
        chances = {}
        for conductivity in (0.025, 0.05, 0.1):
            other = StochasticField((1.0,), conductivity, field.noise)
            found = other.log_likelihood(places, times, table, 0.01, modes=12)
            chances[conductivity] = found.value
            if conductivity == 0.05:
                scores = found.scores
        self.assertEqual(max(chances, key=lambda k: chances[k]), 0.05)
        mean = math.fsum(v * v for v in scores) / len(scores)
        self.assertLess(abs(mean - 1.0), 4.0 * math.sqrt(2.0 / len(scores)))
        with self.assertRaises(ValueError):
            field.log_likelihood(places, [0.0, 0.0], table[:2], 0.1)


def _squares(count: int) -> list[float]:
    """Return the first eigenvalues on an interval of the length one."""
    return [(math.pi * (k + 1)) ** 2 for k in range(count)]


@unittest.skipIf(np is None, "needs NumPy")
class PathTests(unittest.TestCase):
    """Simulated paths."""

    def test_paths_have_the_law(self) -> None:
        """Covariances of 4,000 paths in space and in time."""
        field = rod()
        found = field.simulate([0.1, 0.5, 2.0], modes=32, paths=4000, seed=1)
        values = found.at([(0.4,), (1.5,)])
        self.assertEqual(values.shape, (4000, 3, 2))
        for i, moment in enumerate(found.times):
            for (p, x), (q, y) in itertools.product(enumerate((0.4, 1.5)), repeat=2):
                exact = field.covariance((x,), (y,), time=moment, modes=32).value
                a = field.covariance((x,), (x,), time=moment, modes=32).value
                b = field.covariance((y,), (y,), time=moment, modes=32).value
                spread = math.sqrt((a * b + exact**2) / 4000)
                seen = float(np.mean(values[:, i, p] * values[:, i, q]))
                self.assertLess(abs(seen - exact), 4.0 * spread)

    def test_start_decays(self) -> None:
        """The mean of all paths follows the equation without noise."""
        field = rod(FieldNoise(1e-6))
        found = field.simulate(
            [0.3], modes=8, initial=lambda x: math.sin(0.5 * math.pi * x[0]), seed=2
        )
        exact = math.exp(-0.7 * (0.5 * math.pi) ** 2 * 0.3)
        self.assertAlmostEqual(float(found.at([(1.0,)])[0, 0, 0]), exact, delta=1e-4)

    def test_order_of_the_time_step(self) -> None:
        """One for noise that does not depend on the field."""
        field = StochasticField((1.0,), 0.1, FieldNoise(0.5))
        errors = [
            simulate_reaction(
                field, lambda u: u - u**3, 1.0, steps=n, modes=24, paths=300, seed=3
            ).step_error
            for n in (16, 32, 64)
        ]
        for a, b in itertools.pairwise(errors):
            self.assertAlmostEqual(math.log2(a / b), 1.0, delta=0.2)

    def test_reaction_without_noise(self) -> None:
        """An insulated field that is the same everywhere obeys one equation."""
        field = StochasticField((1.0,), 0.3, FieldNoise(1e-9), 0.0, "insulated")
        found = simulate_reaction(
            field,
            lambda u: u - u**3,
            2.0,
            steps=2000,
            modes=4,
            paths=1,
            initial=lambda x: 0.1,
            seed=1,
        )
        exact = 1.0 / math.sqrt(1.0 + 99.0 * math.exp(-4.0))
        fine, coarse = (float(v[0, 0]) for v in found.at([(0.4,)]))
        self.assertAlmostEqual(fine, exact, delta=1e-3)
        self.assertAlmostEqual(2.0 * fine - coarse, exact, delta=1e-6)

    def test_constant_source_has_no_error_in_time(self) -> None:
        """Two steps are enough for a field that is heated evenly."""
        field = StochasticField((1.0,), 0.3, FieldNoise(1e-9))
        found = simulate_reaction(
            field, lambda u: 0.0 * u + 1.0, 50.0, steps=2, modes=81, paths=1, seed=1
        )
        fine, coarse = found.at([(0.3,)])
        exact = 0.3 * 0.7 / (2.0 * 0.3)
        self.assertAlmostEqual(float(fine[0, 0]), exact, delta=2e-5)
        self.assertAlmostEqual(float(coarse[0, 0]), exact, delta=2e-5)

    def test_noise_in_proportion_to_the_field(self) -> None:
        """A factor that is the same everywhere gives a geometric Brownian motion."""
        noise = FieldNoise(0.6, 1e3, 4.0)
        field = StochasticField((1.0,), 0.05, noise, 0.0, "insulated")
        found = simulate_reaction(
            field,
            lambda u: 0.0 * u,
            1.0,
            steps=64,
            modes=6,
            paths=8000,
            initial=lambda x: 1.0 + math.cos(math.pi * x[0]),
            intensity=lambda u: u,
            seed=5,
        )
        values, _ = found.at([(0.2,)])
        mean = 1.0 + math.exp(-0.05 * math.pi**2) * math.cos(0.2 * math.pi)
        spread = mean * math.sqrt(math.expm1(0.36) / 8000)
        self.assertLess(abs(float(values.mean()) - mean), 4.0 * spread)
        square = float((values**2).mean()) / mean**2
        self.assertAlmostEqual(square, math.exp(0.36), delta=0.08)

    def test_refusals(self) -> None:
        """Wrong steps, and paths that explode."""
        field = StochasticField((1.0,), 0.1, FieldNoise(0.5))
        with self.assertRaises(ValueError):
            simulate_reaction(field, lambda u: u, 1.0, steps=3)
        with self.assertRaises(ArithmeticError), np.errstate(all="ignore"):
            simulate_reaction(
                field, lambda u: 50.0 * u**3 + 100.0, 1.0, steps=40, modes=4, paths=2
            )
        with self.assertRaises(ValueError):
            field.simulate([0.2, 0.1])


if __name__ == "__main__":
    unittest.main()
