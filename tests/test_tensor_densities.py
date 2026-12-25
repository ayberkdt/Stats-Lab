"""Densities from squares of trains against quadrature and closed forms."""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import unittest
from statistics import NormalDist

from test_tensor_operators import random_train

from uncertis.inverse import tensor_posterior
from uncertis.numerics.linalg import inverse_spd, use_backend
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule
from uncertis.numerics.tensor import (
    LayeredDensity,
    PiecewiseGrid,
    PiecewiseLaw,
    ProductLaw,
    TensorDensity,
    approximate_density,
    interpolate_tensor,
)
from uncertis.stats.distributions import Normal
from uncertis.uq.modeling import (
    JointInput,
    RandomInput,
    TensorCopula,
    joint_input_from_density,
)

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def fine_rule(grid: PiecewiseGrid) -> list[tuple[float, float]]:
    """Return points and weights that are exact for the densities times squares."""
    pairs = []
    for low, high in itertools.pairwise(grid.breaks):
        nodes, weights = uniform_gauss_rule(grid.order + 2, low, high)
        pairs.extend((x, w * (high - low)) for x, w in zip(nodes, weights, strict=True))
    return pairs


def random_density(rng: random.Random, dimension: int, floor: float) -> TensorDensity:
    """Return the square of a random train on random grids."""
    grids = []
    for _ in range(dimension):
        breaks = [rng.uniform(-2.0, 2.0)]
        for _ in range(rng.randint(1, 2)):
            breaks.append(breaks[-1] + rng.uniform(0.3, 2.0))
        grids.append(PiecewiseGrid(breaks, rng.randint(1, 3)))
    root = random_train(rng, [len(g.nodes) for g in grids], 2)
    return TensorDensity(root, grids, floor=floor)


class PiecewiseTests(unittest.TestCase):
    """Laws with polynomial densities."""

    def test_against_a_closed_form(self) -> None:
        """Density, distribution function, quantile and moments of a square."""
        grid = PiecewiseGrid([0.0, 1.0, 1.5, 3.0], 4)
        fine = uniform_gauss_rule(7)[0]

        def square(x: float) -> float:
            return (1.0 + x**3 - 0.5 * x) ** 2

        def area(x: float) -> float:
            terms = (x, x**7 / 7, x**3 / 12, x**4 / 2, -(x**2) / 2, -(x**5) / 5)
            return math.fsum(terms)

        law = PiecewiseLaw(
            grid,
            [[square(grid.point(part, t)) for t in fine] for part in range(3)],
        )
        for x in (0.0, 0.2, 1.0, 1.3, 2.9, 3.0):
            self.assertAlmostEqual(law.pdf(x), square(x) / area(3.0), delta=1e-13)
            self.assertAlmostEqual(law.cdf(x), area(x) / area(3.0), delta=1e-14)
            self.assertAlmostEqual(law.quantile(law.cdf(x)), x, delta=1e-13)
        nodes, weights = uniform_gauss_rule(12, 0.0, 3.0)
        mean = math.fsum(
            3.0 * w * x * square(x) / area(3.0)
            for x, w in zip(nodes, weights, strict=True)
        )
        self.assertAlmostEqual(law.mean, mean, delta=1e-13)
        self.assertEqual((law.cdf(-1.0), law.cdf(4.0), law.pdf(4.0)), (0.0, 1.0, 0.0))
        for wrong in ([0.0], [1.0, 1.0], [0.0, math.inf]):
            with self.assertRaises(ValueError):
                PiecewiseGrid(wrong, 3)
        with self.assertRaises(ValueError):
            law.quantile(1.5)


class ExactOperationTests(unittest.TestCase):
    """Everything that is exact for a given density."""

    def test_margins_moments_and_conditional_laws(self) -> None:
        """Sums over a fine grid give the same numbers."""
        rng = random.Random(91)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial in range(6):
                    size = 1 + trial % 3
                    density = random_density(rng, size, (0.0, 0.2)[trial % 2])
                    rules = [fine_rule(g) for g in density.grids]
                    table = {}
                    for pairs in itertools.product(*rules):
                        x = tuple(p[0] for p in pairs)
                        table[x] = density.density(x), math.prod(p[1] for p in pairs)
                    self.assertAlmostEqual(
                        math.fsum(p * w for p, w in table.values()), 1.0, delta=1e-13
                    )
                    mean = [
                        math.fsum(p * w * x[k] for x, (p, w) in table.items())
                        for k in range(size)
                    ]
                    covariance = density.covariance()
                    for i in range(size):
                        self.assertAlmostEqual(density.mean[i], mean[i], delta=1e-12)
                        for j in range(size):
                            value = math.fsum(
                                p * w * (x[i] - mean[i]) * (x[j] - mean[j])
                                for x, (p, w) in table.items()
                            )
                            self.assertAlmostEqual(covariance[i][j], value, delta=1e-12)
                    self._subsets(rng, density, rules, table)

    def _subsets(self, rng, density, rules, table) -> None:
        """Compare the margins of all subsets and what is left behind them."""
        size = density.dimension
        for count in range(1, size + 1):
            for kept in itertools.combinations(range(size), count):
                chosen = tuple(rng.choice(rule) for rule in rules)
                x = tuple(p[0] for p in chosen)
                part = density.marginal(kept)
                total = math.fsum(
                    p * w / math.prod(dict(rules[k])[y[k]] for k in kept)
                    for y, (p, w) in table.items()
                    if all(y[k] == x[k] for k in kept)
                )
                value = part.density([x[k] for k in kept])
                self.assertAlmostEqual(value / total, 1.0, delta=1e-11)
                if count == 1:
                    law = density.margin(kept[0])
                    self.assertAlmostEqual(law.pdf(x[kept[0]]), total, delta=1e-11)
                if count < size:
                    rest = density.conditioned({k: x[k] for k in kept})
                    free = [x[k] for k in range(size) if k not in kept]
                    self.assertAlmostEqual(
                        rest.density(free) * total / density.density(x),
                        1.0,
                        delta=1e-10,
                    )

    def test_the_map_to_uniform_numbers(self) -> None:
        """Both directions, many points at once, and the ends of the box."""
        rng = random.Random(92)
        density = random_density(rng, 3, 0.05)
        units = [[rng.random() for _ in range(3)] for _ in range(15)]
        results = []
        for backend in BACKENDS:
            with use_backend(backend):
                points, logs = density.mapped(units)
                results.append((points, logs))
                for u, x, value in zip(units, points, logs, strict=True):
                    self.assertAlmostEqual(value, density.log_density(x), delta=1e-12)
                    for a, b in zip(density.to_unit(x), u, strict=True):
                        self.assertAlmostEqual(a, b, delta=1e-12)
        for a, b in zip(results[0][0], results[-1][0], strict=True):
            self.assertLess(math.dist(a, b), 1e-12)
        low = density.from_unit([0.0, 0.0, 0.0])
        for value, (a, _) in zip(low, density.ranges, strict=True):
            self.assertAlmostEqual(value, a, delta=1e-12)
        self.assertEqual(density.log_density([99.0, 0.0, 0.0]), -math.inf)
        # A change of variables: the density is the determinant of the map.
        x, step = list(points[0]), 1e-6
        rows = []
        for k in range(3):
            up, down = list(x), list(x)
            up[k] += step
            down[k] -= step
            a, b = density.to_unit(up), density.to_unit(down)
            rows.append([(p - q) / (2 * step) for p, q in zip(a, b, strict=True)])
        determinant = rows[0][0] * rows[1][1] * rows[2][2]
        self.assertAlmostEqual(determinant / density.density(x), 1.0, delta=1e-6)

    def test_wrong_arguments(self) -> None:
        """Shapes, shares, positions and values out of range."""
        density = random_density(random.Random(93), 2, 0.0)
        calls = (
            lambda: density.marginal([]),
            lambda: density.marginal([1, 0]),
            lambda: density.marginal([0, 5]),
            lambda: density.conditioned({0: 0.0, 1: 0.0}),
            lambda: density.conditioned({7: 0.0}),
            lambda: density.margin(2),
            lambda: density.from_unit([0.5]),
            lambda: density.from_unit([0.5, 1.5]),
            lambda: density.sample(0),
            lambda: LayeredDensity(ProductLaw([Normal(0.0, 1.0)] * 2), density),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()


class ApproximationTests(unittest.TestCase):
    """Densities that are known up to a factor."""

    def test_a_correlated_normal_law(self) -> None:
        """Evidence, covariance, quantiles, entropy and the reported distance."""
        size, rho = 3, 0.7
        covariance = [[rho ** abs(i - j) for j in range(size)] for i in range(size)]
        inverse = inverse_spd(tuple(map(tuple, covariance)))

        def log_target(x) -> float:
            return 5.0 - 0.5 * math.fsum(
                a * b * inverse[i][j] for i, a in enumerate(x) for j, b in enumerate(x)
            )

        exact = 5.0 + 1.5 * math.log(2 * math.pi) + math.log(1 - rho**2)
        for backend in BACKENDS:
            with use_backend(backend):
                found = approximate_density(
                    log_target, [(-6.0, 6.0)] * size, tolerance=0.01
                )
                self.assertTrue(found.converged, found.reason)
                self.assertLess(found.distance, 0.01)
                self.assertGreater(found.effective_share, 0.99)
                self.assertAlmostEqual(
                    found.log_evidence, exact, delta=5.0 * found.evidence_error + 1e-5
                )
                self.assertAlmostEqual(found.log_evidence, exact, delta=2e-3)
                for i, row in enumerate(found.density.covariance()):
                    for j, value in enumerate(row):
                        self.assertAlmostEqual(value, covariance[i][j], delta=2e-3)
                for p in (0.01, 0.4, 0.95):
                    self.assertAlmostEqual(
                        found.density.margin(1).quantile(p),
                        NormalDist().inv_cdf(p),
                        delta=2e-3,
                    )
        entropy, error = found.density.entropy(1500, seed=3)
        true = exact - 5.0 + 1.5
        self.assertLess(abs(entropy - true), 4.0 * error + 0.01)

    def test_peaks_must_not_be_missed(self) -> None:
        """Two peaks far from each other; a wrong start is reported."""

        def log_target(x) -> float:
            parts = [
                -0.5 * math.fsum((v - c) ** 2 for v in x) / 0.09 for c in (3.0, -3.0)
            ]
            top = max(parts)
            return top + math.log(math.fsum(math.exp(p - top) for p in parts))

        box, peaks = [(-5.0, 5.0)] * 5, [[3.0] * 5, [-3.0] * 5]
        found = approximate_density(log_target, box, starts=peaks, seed=1)
        self.assertTrue(found.converged, found.reason)
        exact = math.log(2.0) + 5 * math.log(0.3 * math.sqrt(2 * math.pi))
        self.assertAlmostEqual(found.log_evidence, exact, delta=0.02)
        first = found.density.margin(0)
        self.assertAlmostEqual(first.cdf(0.0), 0.5, delta=0.01)
        limited = approximate_density(
            log_target, box, starts=peaks, max_rank=1, refinements=0
        )
        self.assertFalse(limited.converged)
        self.assertTrue(limited.reason)
        with self.assertRaises(ValueError):
            approximate_density(lambda x: -math.inf, box)
        with self.assertRaises(ValueError):
            approximate_density(lambda x: math.nan, box)
        with self.assertRaises(ValueError):
            approximate_density(log_target)

    def test_starts_and_lines_of_the_interpolation(self) -> None:
        """A single high entry is found from its position; lines are computed once."""
        peak = (3, 17, 5, 11)

        def entry(index) -> float:
            distance = sum(abs(a - b) for a, b in zip(index, peak, strict=True))
            return 10.0**-distance

        seen: list[tuple[int, ...]] = []

        def many(indices):
            seen.extend(indices)
            return [entry(index) for index in indices]

        found = interpolate_tensor(
            entry, (20, 20, 20, 20), starts=[peak], batch=many, tolerance=1e-10
        )
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.train[peak], 1.0, delta=1e-12)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(seen), found.evaluations)
        with self.assertRaises(ValueError):
            interpolate_tensor(entry, (20, 20), starts=[(0, 20)])


class JointInputTests(unittest.TestCase):
    """The bridge to the models with uncertain inputs."""

    def test_margins_and_copula_of_a_density(self) -> None:
        """Density, normal space, Kendall's tau and tail dependence."""
        rho = 0.6

        def log_target(x) -> float:
            a, b = x
            return -0.5 * (a * a - 2 * rho * a * b + b * b) / (1 - rho**2)

        found = approximate_density(log_target, [(-6.0, 6.0)] * 2, tolerance=0.01)
        law = joint_input_from_density(found.density, ["load", "strength"])
        x = (0.4, -1.1)
        self.assertAlmostEqual(law.log_pdf(x), found.density.log_density(x), delta=1e-9)
        back = law.from_standard_normal(law.to_standard_normal(x))
        self.assertLess(math.dist(back, x), 1e-10)
        copula = law.dependence
        self.assertIsInstance(copula, TensorCopula)
        self.assertAlmostEqual(
            copula.kendall_tau(0, 1), 2 / math.pi * math.asin(rho), delta=1e-3
        )
        self.assertEqual(copula.tail_dependence(0, 1), (0.0, 0.0))
        self.assertAlmostEqual(law.standard_deviations()[0], 1.0, delta=2e-3)
        single = joint_input_from_density(found.density.marginal([0]), ["load"])
        self.assertAlmostEqual(single.means()[0], 0.0, delta=1e-3)
        with self.assertRaises(ValueError):
            joint_input_from_density(found.density, ["load"])


class PosteriorTests(unittest.TestCase):
    """Bayesian inversion against the closed form of linear problems."""

    def test_layers_weights_chain_and_new_data(self) -> None:
        """Evidence, moments, quantiles and an update for a narrow posterior."""
        rows, deviation = ((1.0, 0.5), (-0.3, 1.2), (0.8, 0.1)), 0.3
        data = (0.7, -0.4, 0.9)
        prior = JointInput(
            (RandomInput("a", Normal(0.0, 1.0)), RandomInput("b", Normal(0.0, 1.0)))
        )

        def log_likelihood(x, rows=rows, data=data) -> float:
            constant = -math.log(deviation * math.sqrt(2 * math.pi))
            return math.fsum(
                constant - 0.5 * ((r[0] * x[0] + r[1] * x[1] - y) / deviation) ** 2
                for r, y in zip(rows, data, strict=True)
            )

        precision = [
            [
                float(i == j) + math.fsum(r[i] * r[j] for r in rows) / deviation**2
                for j in range(2)
            ]
            for i in range(2)
        ]
        covariance = inverse_spd(tuple(map(tuple, precision)))
        shift = [
            math.fsum(r[i] * y for r, y in zip(rows, data, strict=True)) / deviation**2
            for i in range(2)
        ]
        mean = [
            math.fsum(a * b for a, b in zip(row, shift, strict=True))
            for row in covariance
        ]
        determinant = precision[0][0] * precision[1][1] - precision[0][1] ** 2
        evidence = (
            log_likelihood(mean)
            - 0.5 * math.fsum(m * m for m in mean)
            - 0.5 * math.log(determinant)
        )
        options = {"parts": 4, "order": 4, "samples": 150}
        full = tensor_posterior(log_likelihood, prior, seed=2, **options)
        first = tensor_posterior(
            lambda x: log_likelihood(x, rows[:1], data[:1]), prior, seed=3, **options
        )
        second = first.updated(
            lambda x: log_likelihood(x, rows[1:], data[1:]), **options
        )
        for posterior in (full, second):
            self.assertTrue(posterior.converged, posterior.layers[-1].reason)
            sample = posterior.sample(1200, seed=4)
            self.assertGreater(sample.effective_size, 1000)
            self.assertLess(
                abs(sample.log_evidence - evidence), 5.0 * sample.evidence_error + 1e-4
            )
            for k in range(2):
                scale = math.sqrt(covariance[k][k])
                found = sample.expectation(lambda x, k=k: x[k])
                self.assertLess(
                    abs(found.estimate - mean[k]), 4.5 * found.standard_error
                )
                value, low, high = sample.quantile(lambda x, k=k: x[k], 0.9)
                self.assertLess(low, value)
                self.assertLess(value, high)
                exact = NormalDist(mean[k], scale).inv_cdf(0.9)
                self.assertLess(abs(value - exact), 0.2 * scale)
                self.assertAlmostEqual(
                    sample.covariance()[k][k] / covariance[k][k], 1.0, delta=0.2
                )
            chain = posterior.chain(400, seed=5)
            self.assertGreater(chain.acceptance, 0.9)
            self.assertGreater(chain.effective_size, 150)
        self.assertGreater(len(full.powers), 1)
        with self.assertRaises(ValueError):
            tensor_posterior(log_likelihood, prior, powers=(0.5, 0.9))

    def test_the_weights_repair_a_poor_approximation(self) -> None:
        """A crude approximation is reported, and its estimates still hold."""
        prior = ProductLaw([Normal(0.0, 1.0)])
        posterior = tensor_posterior(
            lambda x: -0.5 * ((x[0] - 0.5) / 0.4) ** 2,
            prior,
            parts=2,
            order=1,
            powers=(1.0,),
            tolerance=0.02,
        )
        self.assertFalse(posterior.converged)
        self.assertGreater(posterior.distance, 0.02)
        sample = posterior.sample(4000, seed=7)
        variance = 1.0 / (1.0 + 1.0 / 0.16)
        found = sample.expectation(lambda x: x[0])
        self.assertLess(
            abs(found.estimate - variance * 0.5 / 0.16), 4.5 * found.standard_error
        )
        share = sample.probability(lambda x: x[0] > 0.5).estimate
        exact = 1.0 - NormalDist(variance * 0.5 / 0.16, math.sqrt(variance)).cdf(0.5)
        self.assertAlmostEqual(share, exact, delta=0.05)
        chain = posterior.chain(4000, seed=8)
        self.assertGreater(chain.acceptance, 0.8)
        self.assertLess(chain.acceptance, 1.0 - 0.1 * posterior.distance)
        middle = math.fsum(x[0] for x in chain.points) / 4000
        self.assertLess(
            abs(middle - variance * 0.5 / 0.16),
            4.5 * math.sqrt(variance / chain.effective_size),
        )


if __name__ == "__main__":
    unittest.main()
