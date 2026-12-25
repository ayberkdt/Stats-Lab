"""Laws of directions, rotations and poses against closed forms and exact series."""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.numerics import gaussian_moments_of_map, taylor_expand
from uncertis.numerics.lie import (
    SE2,
    SE3,
    SE23,
    SO3,
    DirectProduct,
    RotationFunction,
    Translations,
)
from uncertis.numerics.linalg import inverse_spd, quadratic_form
from uncertis.stats.directional import (
    Bingham,
    DiffusedRotation,
    GroupNormal,
    MatrixFisher,
    VonMisesFisher,
    fuse,
)
from uncertis.stats.directional._bessel import gap, log_mean_exponential, ratio

# Order, argument, log of the mean of exp(x u), quotient, one minus the quotient, from
# mpmath 1.3 with 30 digits.
BESSEL = (
    (0.0, 0.001, 2.49999984375001747e-7, 0.000499999937500010427, 0.99950000006249999),
    (0.0, 2.5, 1.19083867119602802, 0.764996747588809917, 0.235003252411190083),
    (0.0, 700.0, 695.805699998443449, 0.999285458818426093, 0.000714541181573906727),
    (0.5, 33.0, 28.8103452579735745, 0.969696969696969697, 0.030303030303030303),
    (1.0, 39.0, 33.2691246580685686, 0.961791554284150121, 0.0382084457158498788),
    (1.0, 41.0, 35.1945902066027246, 0.963643338537799844, 0.0363566614622001561),
    (1.5, 1e4, 9981.98468435915547, 0.9998000100010001, 0.00019998999899989999),
    (9.5, 60.0, 37.9084138996827805, 0.845964501593572151, 0.154035498406427849),
    (30.0, 25.0, 4.70707480124579351, 0.353956681499482681, 0.646043318500517319),
    (60.0, 400.0, 262.3175771256002, 0.859964253057507841, 0.140035746942492159),
)
HAAR = 8.0 * math.pi**2


def largest_gap(a, b):
    """Return the largest difference of two matrices."""
    return max(
        abs(x - y) for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True)
    )


def random_covariance(rng, size, scale):
    """Return a covariance matrix with entries of the size ``scale^2``."""
    a = [[rng.gauss(0, 1) for _ in range(size)] for _ in range(size)]
    return tuple(
        tuple(
            scale**2
            * (sum(p * q for p, q in zip(r, s, strict=True)) / size + 0.3 * (i == j))
            for j, s in enumerate(a)
        )
        for i, r in enumerate(a)
    )


def unit(rng, size):
    """Return a random unit vector."""
    v = [rng.gauss(0, 1) for _ in range(size)]
    length = math.hypot(*v)
    return tuple(x / length for x in v)


class BesselTests(unittest.TestCase):
    """The functions behind the constants."""

    def test_values_with_30_digits(self) -> None:
        """Values with 30 digits."""
        for order, x, mean, quotient, rest in BESSEL:
            with self.subTest(order=order, x=x):
                found = log_mean_exponential(order, x)
                self.assertLess(abs(found - mean), 1e-14 * max(1.0, abs(mean)))
                self.assertLess(abs(ratio(order, x) / quotient - 1.0), 4e-14)
                self.assertLess(abs(gap(order, x) / rest - 1.0), 2e-13)

    def test_three_dimensions_have_a_closed_form(self) -> None:
        """Three dimensions have a closed form."""
        rng = random.Random(1)
        for _ in range(300):
            k = 10.0 ** rng.uniform(-3, 6)
            wanted = k + math.log(-math.expm1(-2.0 * k) / (2.0 * k))
            self.assertLess(
                abs(log_mean_exponential(0.5, k) - wanted), 1e-13 * max(1.0, wanted)
            )
            if k > 1.0:
                rest = 1.0 / k - 2.0 / math.expm1(2.0 * k) if k < 300 else 1.0 / k
                self.assertLess(abs(gap(0.5, k) / rest - 1.0), 1e-12)


class DirectionTests(unittest.TestCase):
    """Von Mises-Fisher and Bingham."""

    def test_density_and_moments(self) -> None:
        """Density and moments."""
        law = VonMisesFisher((0.6, 0.0, 0.8), 3.0)
        x = unit(random.Random(2), 3)
        inner = 0.6 * x[0] + 0.8 * x[2]
        wanted = 3.0 * inner - math.log(math.sinh(3.0) / 3.0)
        self.assertAlmostEqual(law.log_density(x), wanted, delta=1e-14)
        length = 1.0 / math.tanh(3.0) - 1.0 / 3.0
        self.assertAlmostEqual(law.mean_length, length, delta=1e-15)
        moment = law.second_moment()
        self.assertAlmostEqual(sum(moment[i][i] for i in range(3)), 1.0, delta=1e-15)
        along = 0.36 * moment[0][0] + 0.64 * moment[2][2] + 0.96 * moment[0][2]
        self.assertAlmostEqual(along, 1.0 - 2.0 * length / 3.0, delta=1e-15)
        uniform = VonMisesFisher((1.0, 0.0, 0.0), 0.0)
        self.assertEqual(uniform.log_density(x), 0.0)
        self.assertAlmostEqual(uniform.second_moment()[1][1], 1.0 / 3.0)

    def test_samples_and_fit(self) -> None:
        """Samples and fit."""
        for size, k in ((2, 4.0), (3, 0.0), (3, 25.0), (3, 1e5), (7, 12.0)):
            mean = unit(random.Random(size), size)
            law = VonMisesFisher(mean, k)
            data = law.sample(4000, 17)
            total = [sum(x[i] for x in data) / len(data) for i in range(size)]
            for a, m in zip(total, mean, strict=True):
                deviation = math.sqrt(max(1.0 / size, 1.0 / (1.0 + k)) / len(data))
                self.assertLess(abs(a - law.mean_length * m), 5.0 * deviation)
            if k:
                found = VonMisesFisher.fit(data)
                self.assertLess(abs(math.log(found.concentration / k)), 0.12)
                # The likelihood is stationary.
                self.assertAlmostEqual(
                    found.mean_length, math.hypot(*total), delta=1e-12
                )

    def test_fusion_and_divergence(self) -> None:
        """Fusion and divergence."""
        rng = random.Random(3)
        a = VonMisesFisher(unit(rng, 3), 7.0)
        b = VonMisesFisher(unit(rng, 3), 3.0)
        law, evidence = a.fused(b)
        x = unit(rng, 3)
        self.assertAlmostEqual(
            a.log_density(x) + b.log_density(x), law.log_density(x) + evidence, 12
        )
        # The divergence is the mean of the difference of the log-densities.
        inner = sum(p * q for p, q in zip(a.mean, b.mean, strict=True))
        wanted = (
            7.0 * a.mean_length - a.log_constant - 3.0 * a.mean_length * inner
        ) + b.log_constant
        self.assertAlmostEqual(a.divergence(b), wanted, delta=1e-13)
        self.assertEqual(a.divergence(a), 0.0)
        near = VonMisesFisher((1.0, 0.0, 0.0), 1e6)
        far = VonMisesFisher((1.0, 0.0, 0.0), 2e6)
        # For large concentrations: normal laws in the plane.
        self.assertAlmostEqual(
            near.divergence(far), 2.0 - 1.0 - math.log(2.0), delta=1e-5
        )

    def test_constants_of_bingham(self) -> None:
        """Constants of bingham."""
        rng = random.Random(4)
        for _ in range(200):
            g = 10.0 ** rng.uniform(-3, 6)
            four = Bingham(
                tuple(
                    tuple(-g if i == j and i > 1 else 0.0 for j in range(4))
                    for i in range(4)
                )
            )
            wanted = math.log(-math.expm1(-g) / g)
            self.assertAlmostEqual(four.log_constant, wanted, delta=1e-12)
            three = Bingham(((0.0,) * 3, (0.0,) * 3, (0.0, 0.0, -g)))
            root = math.sqrt(g)
            wanted = math.log(0.5 * math.sqrt(math.pi) * math.erf(root) / root)
            self.assertAlmostEqual(three.log_constant, wanted, delta=1e-12)
            two = Bingham(((0.0, 0.0), (0.0, -g)))
            wanted = -0.5 * g + log_mean_exponential(0.0, 0.5 * g)
            self.assertAlmostEqual(two.log_constant, wanted, delta=1e-10)

    def test_moments_of_bingham(self) -> None:
        """Moments of bingham."""
        rng = random.Random(5)
        a = [[rng.gauss(0, 4) for _ in range(5)] for _ in range(5)]
        matrix = tuple(tuple(a[i][j] + a[j][i] for j in range(5)) for i in range(5))
        law = Bingham(matrix)
        moment = law.second_moment()
        self.assertAlmostEqual(sum(moment[i][i] for i in range(5)), 1.0, delta=1e-13)
        # The derivative of log c in a direction B is trace(B E x x').
        b = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(5)]
        h = 1e-5
        change = []
        for sign in (1.0, -1.0):
            moved = tuple(
                tuple(
                    matrix[i][j] + sign * h * 0.5 * (b[i][j] + b[j][i])
                    for j in range(5)
                )
                for i in range(5)
            )
            change.append(Bingham(moved).log_constant)
        slope = sum(b[i][j] * moment[i][j] for i in range(5) for j in range(5))
        self.assertAlmostEqual((change[0] - change[1]) / (2 * h), slope, delta=1e-8)
        again = Bingham.from_second_moment(moment)
        self.assertLess(largest_gap(again.second_moment(), moment), 1e-13)
        x = unit(rng, 5)
        self.assertAlmostEqual(again.log_density(x), law.log_density(x), delta=1e-9)

    def test_concentrated_bingham(self) -> None:
        """Concentrated bingham."""
        shares = (1.0 - 2.1e-6 - 3e-9, 2e-6, 1e-7, 3e-9)
        law = Bingham.from_second_moment(
            [[shares[i] * (i == j) for j in range(4)] for i in range(4)]
        )
        for i in range(1, 4):
            precision = 2.0 * (law.matrix[0][0] - law.matrix[i][i])
            self.assertAlmostEqual(precision * shares[i], 1.0, delta=1e-5)

    def test_samples_of_bingham(self) -> None:
        """Samples of bingham."""
        law = Bingham(((3.0, 1.0, 0.0), (1.0, -20.0, 2.0), (0.0, 2.0, 1.0)))
        data = law.sample(6000, 5)
        moment = law.second_moment()
        for i, j in itertools.combinations_with_replacement(range(3), 2):
            values = [x[i] * x[j] for x in data]
            mean = math.fsum(values) / len(values)
            spread = math.sqrt(math.fsum((v - mean) ** 2 for v in values)) / len(values)
            self.assertLess(abs(mean - moment[i][j]), 5.0 * spread + 1e-12)
        found = Bingham.fit(data)
        self.assertLess(found.divergence(law), 5e-3)
        self.assertLess(law.divergence(law), 1e-14)
        both, evidence = law.fused(found)
        x = data[0]
        self.assertAlmostEqual(
            law.log_density(x) + found.log_density(x),
            both.log_density(x) + evidence,
            delta=1e-10,
        )

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        north = (0.0, 0.0, 1.0)
        law = VonMisesFisher(north, 1.0)
        for call in (
            lambda: VonMisesFisher((0.0, 0.0, 1.1), 1.0),
            lambda: VonMisesFisher(north, -1.0),
            lambda: VonMisesFisher((1.0,), 1.0),
            lambda: law.log_density((1.0, 0.0)),
            lambda: law.sample(0, 1),
            lambda: law.fused(VonMisesFisher((1.0, 0.0), 1.0)),
            lambda: law.divergence(VonMisesFisher((1.0, 0.0), 1.0)),
            lambda: VonMisesFisher.fit([]),
            lambda: VonMisesFisher.fit([north, north]),
            lambda: VonMisesFisher.fit([north, (0.0, 0.0, -1.0)]),
            lambda: VonMisesFisher.fit([north], [-1.0]),
            lambda: VonMisesFisher.fit([north, (1.0, 0.0)]),
            lambda: Bingham(((1.0, 2.0), (0.0, 1.0))),
            lambda: Bingham(((1.0,),)),
            lambda: Bingham.fit([north, (1.0, 0.0, 0.0)]),
            lambda: Bingham.from_second_moment(((1.0, 0.0), (0.0, 1.0))),
            lambda: Bingham(((1.0, 0.0), (0.0, 1.0))).log_density(north),
        ):
            with self.assertRaises(ValueError):
                call()


class RotationTests(unittest.TestCase):
    """Laws of rotations against Fourier series."""

    def test_matrix_fisher(self) -> None:
        """Matrix fisher."""
        rng = random.Random(6)
        f = tuple(tuple(rng.gauss(0, 1.2) for _ in range(3)) for _ in range(3))
        law = MatrixFisher(f)
        series = RotationFunction.from_function(
            lambda g: math.exp(law.log_density(g)), 12
        )
        self.assertAlmostEqual(series.integral, 1.0, delta=1e-10)
        self.assertLess(largest_gap(series.mean_matrix(), law.mean_matrix()), 1e-10)
        g = SO3.random(3)
        r = g.matrix()
        inner = sum(f[i][j] * r[i][j] for i in range(3) for j in range(3))
        self.assertAlmostEqual(law.log_density(g), inner - law.log_constant, 12)
        self.assertGreaterEqual(law.log_density(law.mode), law.log_density(g))
        again = MatrixFisher.from_mean_matrix(law.mean_matrix())
        self.assertLess(largest_gap(again.matrix, f), 1e-11)

    def test_measured_direction(self) -> None:
        """Measured direction."""
        rng = random.Random(7)
        prior = MatrixFisher(
            tuple(tuple(rng.gauss(0, 1) for _ in range(3)) for _ in range(3))
        )
        body, reference = unit(rng, 3), unit(rng, 3)
        law, evidence = prior.with_direction(body, reference, 5.0)
        g = SO3.random(4)
        seen = VonMisesFisher(g.inverse().act(reference), 5.0).log_density(body)
        self.assertAlmostEqual(
            prior.log_density(g) + seen, law.log_density(g) + evidence, delta=1e-12
        )
        both, more = law.fused(prior)
        self.assertAlmostEqual(
            law.log_density(g) + prior.log_density(g), both.log_density(g) + more, 11
        )

    def test_many_directions_find_the_attitude(self) -> None:
        """Many directions find the attitude."""
        rng = random.Random(8)
        truth = SO3.random(9)
        law = MatrixFisher.uniform()
        with self.assertRaisesRegex(ValueError, "free"):
            law.with_direction((1, 0, 0), (0, 1, 0), 1e6)[0].small_angle_covariance()
        for k in range(12):
            star = unit(rng, 3)
            seen = VonMisesFisher(truth.inverse().act(star), 1e4).sample(1, k)[0]
            law, _ = law.with_direction(seen, star, 1e4)
        step = truth.minus(law.mode)
        covariance = law.small_angle_covariance()
        self.assertLess(math.hypot(*step), 5.0 * math.sqrt(covariance[0][0] * 3))
        # The mean matrix belongs to the same covariance, up to its square.
        turned = law.mode.matrix()
        mean = law.mean_matrix()
        loss = 3.0 - sum(turned[i][j] * mean[i][j] for i in range(3) for j in range(3))
        trace = sum(covariance[i][i] for i in range(3))
        self.assertAlmostEqual(loss / trace, 1.0, delta=1e-3)

    def test_samples_and_fit(self) -> None:
        """Samples and fit."""
        law = MatrixFisher(((9.0, 1.0, 0.0), (0.0, 5.0, 0.0), (1.0, 0.0, 3.0)))
        data = law.sample(4000, 6)
        found = MatrixFisher.fit(data)
        self.assertLess(found.quaternion_law.divergence(law.quaternion_law), 6e-3)
        with self.assertRaises(ValueError):
            MatrixFisher.fit(data[:3])

    def test_diffused_rotation(self) -> None:
        """Diffused rotation."""
        g = SO3.random(1)
        for variance in (0.04, 0.5, 0.99, 1.01, 3.0):
            law = DiffusedRotation(g, variance)
            series = RotationFunction.heat_kernel(
                variance, min(96, int(9 / math.sqrt(variance)) + 3)
            ).moved(g)
            top = series.at(g)
            for angle in (0.0, 1e-9, 1e-5, 0.1, 0.2, 1.0, 3.0, math.pi):
                h = g.plus((0.0, 0.6 * angle, 0.8 * angle))
                self.assertLess(abs(law.density(h) - series.at(h)), 1e-13 * top)
            self.assertAlmostEqual(
                law.angle_probability(law.angle_quantile(0.3)), 0.3, delta=1e-13
            )
            self.assertEqual(law.angle_probability(-1.0), 0.0)
            self.assertEqual(law.angle_probability(4.0), 1.0)
        both = DiffusedRotation(g, 0.2).composed(DiffusedRotation(g, 0.3))
        self.assertAlmostEqual(both.variance, 0.5)
        self.assertAlmostEqual(both.mean_factor, math.exp(-0.5))

    def test_samples_of_diffused_rotations(self) -> None:
        """Samples of diffused rotations."""
        g = SO3.random(2)
        for variance in (0.01, 0.8, 1.5):
            law = DiffusedRotation(g, variance)
            angles = sorted(SO3.angle(g, x) for x in law.sample(1500, 8))
            largest = max(
                abs((i + 0.5) / len(angles) - law.angle_probability(a))
                for i, a in enumerate(angles)
                if i % 15 == 0
            )
            self.assertLess(largest * math.sqrt(len(angles)), 1.95)

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        for call in (
            lambda: MatrixFisher(((1.0, 0.0), (0.0, 1.0))),
            lambda: MatrixFisher.uniform().with_direction((1, 0, 0), (1, 1, 0), 1.0),
            lambda: MatrixFisher.uniform().with_direction((1, 0, 0), (0, 1, 0), -1.0),
            lambda: MatrixFisher.from_mean_matrix(((1.0, 0.0), (0.0, 1.0))),
            lambda: DiffusedRotation(SE3.identity(), 1.0),
            lambda: DiffusedRotation(SO3.identity(), 0.0),
            lambda: DiffusedRotation(SO3.identity(), 1.0).angle_quantile(1.0),
            lambda: DiffusedRotation(SO3.identity(), 1.0).sample(0, 1),
        ):
            with self.assertRaises(ValueError):
                call()


class NormalTests(unittest.TestCase):
    """Normal laws on groups."""

    def test_density_integrates_to_one(self) -> None:
        """Density integrates to one."""
        law = GroupNormal(SO3.random(3), random_covariance(random.Random(9), 3, 0.35))
        series = RotationFunction.from_function(
            lambda g: HAAR * math.exp(law.log_density(g)), 4, points=26
        )
        self.assertAlmostEqual(series.integral, 1.0, delta=1e-8)

    def test_inverse_and_fixed_factors_are_exact(self) -> None:
        """Inverse and fixed factors are exact."""
        rng = random.Random(10)
        for group in (SE2, SE3, SE23, DirectProduct(SO3, Translations(2))):
            n = group.dimension
            m, a, b, x = (
                group.exp([rng.gauss(0, 1) for _ in range(n)]) for _ in range(4)
            )
            law = GroupNormal(m, random_covariance(rng, n, 0.5))
            x = m.plus([0.4 * rng.gauss(0, 1) for _ in range(n)])
            wanted = law.log_density(x)
            self.assertAlmostEqual(law.inverse().log_density(x.inverse()), wanted, 9)
            self.assertAlmostEqual(law.moved(a, b).log_density(a @ x @ b), wanted, 9)
            u = [0.1 * rng.gauss(0, 1) for _ in range(n)]
            left = group.exp(u) @ m
            right = m.plus(
                [
                    sum(p * q for p, q in zip(r, u, strict=True))
                    for r in m.inverse().adjoint()
                ]
            )
            self.assertLess(max(map(abs, left.minus(right))), 1e-13)

    def test_products_against_exact_convolutions(self) -> None:
        """Products against exact convolutions."""
        errors = {2: [], 4: []}
        for scale in (0.4, 0.28):
            rng = random.Random(5)
            one, two = (random_covariance(rng, 3, scale) for _ in range(2))
            x = GroupNormal(SO3.exp((0.3, 0.2, -0.4)), one)
            y = GroupNormal(SO3.exp((0.1, -1.0, 0.5)), two)
            series = [
                RotationFunction.from_function(
                    lambda g, law=law: HAAR * math.exp(law.log_density(g)), 20
                )
                for law in (x, y)
            ]
            exact = series[0].convolve(series[1])
            for order, found in errors.items():
                law = x.product(y, order=order)

                def moments(g, mean=law.mean):
                    """Return the vector from the mean and its products."""
                    v = mean.between(g).logs(0)[0]
                    return [*v, *(p * q for p in v for q in v)]

                values = exact.expectation(moments, points=24)
                shift = values[:3]
                second = [values[3 + 3 * i : 6 + 3 * i] for i in range(3)]
                gap_found = max(
                    abs(second[i][j] - shift[i] * shift[j] - law.covariance[i][j])
                    for i in range(3)
                    for j in range(3)
                )
                found.append((gap_found, math.hypot(*shift)))
        step = math.log(0.4 / 0.28)
        for order, power in ((2, 4), (4, 6)):
            rough, fine = errors[order][0][0], errors[order][1][0]
            self.assertGreater(math.log(rough / fine) / step, power - 0.5)
        self.assertLess(errors[4][1][1], 0.2 * errors[2][1][1])
        self.assertLess(errors[4][1][0], 0.15 * errors[2][1][0])

    def test_fourth_order_in_other_groups(self) -> None:
        """Fourth order in other groups."""
        # The moments of the Taylor polynomial of the logarithm of a product.
        rng = random.Random(11)
        for group in (SE2, SO3):
            n = group.dimension
            one, two = (random_covariance(rng, n, 0.02) for _ in range(2))
            polynomial = taylor_expand(
                lambda v, group=group, n=n: (group.exp(v[:n]) @ group.exp(v[n:])).log(),
                (0.0,) * (2 * n),
                4,
            )
            blocks = tuple(
                tuple(
                    one[i][j]
                    if i < n and j < n
                    else two[i - n][j - n]
                    if i >= n and j >= n
                    else 0.0
                    for j in range(2 * n)
                )
                for i in range(2 * n)
            )
            exact = gaussian_moments_of_map(polynomial, blocks)
            origin = group.identity()
            law = GroupNormal(origin, one).product(GroupNormal(origin, two))
            plain = GroupNormal(origin, one).product(GroupNormal(origin, two), order=2)
            gain = largest_gap(law.covariance, plain.covariance)
            self.assertLess(largest_gap(law.covariance, exact.covariance), 5e-3 * gain)
            shift = law.mean.log()
            size = math.hypot(*map(float, exact.mean))
            self.assertLess(math.dist(shift, exact.mean), 1e-2 * size)

    def test_relative_law(self) -> None:
        """Relative law."""
        rng = random.Random(12)
        x = GroupNormal(SE3.random(1), random_covariance(rng, 6, 0.1))
        y = GroupNormal(SE3.random(2), random_covariance(rng, 6, 0.1))
        found = x.relative(y, order=2)
        self.assertLess(max(map(abs, found.mean.minus(x.mean.between(y.mean)))), 1e-13)
        self.assertLess(
            largest_gap(found.covariance, x.inverse().product(y, order=2).covariance),
            1e-15,
        )

    def test_image_of_a_point(self) -> None:
        """Image of a point."""
        for scale, allowed in ((0.1, 2e-9), (0.2, 6e-7)):
            c = tuple(tuple(scale**2 * (i == j) for j in range(3)) for i in range(3))
            mean, covariance = GroupNormal(SO3.identity(), c).image((1, 0, 0), order=6)
            turn = (1.0 - scale**2) * math.exp(-0.5 * scale**2)
            self.assertAlmostEqual(mean[0], (1.0 + 2.0 * turn) / 3.0, delta=allowed)
            # The second moments sum to one.
            total = sum(covariance[i][i] for i in range(3)) + sum(v * v for v in mean)
            self.assertAlmostEqual(total, 1.0, delta=100 * allowed)

    def test_samples_and_fit(self) -> None:
        """Samples and fit."""
        rng = random.Random(13)
        law = GroupNormal(SE3.random(5), random_covariance(rng, 6, 0.3))
        data = law.sample(3000, 14)
        found = GroupNormal.fit(data)
        size = max(max(map(abs, row)) for row in law.covariance)
        self.assertLess(largest_gap(found.covariance, law.covariance), 0.12 * size)
        self.assertLess(max(map(abs, found.mean.minus(law.mean))), 0.05)

    def test_fusion(self) -> None:
        """Fusion."""
        line = Translations(2)
        a = GroupNormal(line.exp((0.0, 1.0)), ((1.0, 0.0), (0.0, 4.0)))
        b = GroupNormal(line.exp((3.0, 2.0)), ((2.0, 0.0), (0.0, 4.0)))
        found = fuse([a, b])
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.law.mean.data[0], 1.0, delta=1e-14)
        self.assertAlmostEqual(found.law.mean.data[1], 1.5, delta=1e-14)
        self.assertAlmostEqual(found.law.covariance[0][0], 2.0 / 3.0, delta=1e-14)
        self.assertAlmostEqual(found.statistic, 3.0 + 0.125, delta=1e-14)
        self.assertEqual(found.degrees_of_freedom, 2)
        self.assertAlmostEqual(found.p_value, math.exp(-0.5 * 3.125), delta=1e-12)

    def test_fusion_of_poses(self) -> None:
        """Fusion of poses."""
        rng = random.Random(15)
        total = 0.0
        for number in range(60):
            truth = SE3.random(number)
            estimates = []
            for k in range(3):
                c = random_covariance(rng, 6, 0.15)
                error = GroupNormal(truth, c).sample(1, 100 * number + k)[0]
                estimates.append(GroupNormal(error, c))
            found = fuse(estimates)
            self.assertTrue(found.converged)
            total += found.statistic
            if number < 5:
                a, b = SE3.random(7 + number), SE3.random(9 + number)
                moved = fuse([e.moved(a, b) for e in estimates])
                gap_found = moved.law.mean.minus(a @ found.law.mean @ b)
                self.assertLess(max(map(abs, gap_found)), 1e-8)
                self.assertAlmostEqual(moved.statistic, found.statistic, delta=1e-8)
        # 12 degrees of freedom: mean 12, standard deviation (24/60)^(1/2).
        self.assertLess(abs(total / 60 - 12.0), 4.0 * math.sqrt(24 / 60) + 0.3)
        wrong = [
            *estimates,
            GroupNormal(truth.plus((1.0,) * 6), estimates[0].covariance),
        ]
        self.assertLess(fuse(wrong).p_value, 1e-4)

    def test_the_fused_pose_has_the_smallest_sum_of_squares(self) -> None:
        """The slope of the sum of squares vanishes also for estimates far apart."""
        rng = random.Random(16)
        for number in range(4):
            middle = SE3.random(number)
            estimates = [
                GroupNormal(
                    middle.plus([rng.gauss(0.0, 0.5) for _ in range(6)]),
                    random_covariance(rng, 6, 0.3),
                )
                for _ in range(3)
            ]
            weights = [inverse_spd(e.covariance) for e in estimates]
            found = fuse(estimates, max_iterations=200)
            self.assertTrue(found.converged)

            def total(move: tuple[float, ...]) -> float:
                """Return the sum of the squared distances near the fused pose."""
                place = found.law.mean.plus(move)  # noqa: B023
                return math.fsum(
                    quadratic_form(w, tuple(place.minus(e.mean)))
                    for w, e in zip(weights, estimates, strict=True)  # noqa: B023
                )

            self.assertAlmostEqual(total((0.0,) * 6), found.statistic, delta=1e-9)
            for i in range(6):
                step = tuple(1e-5 if j == i else 0.0 for j in range(6))
                slope = (total(step) - total(tuple(-v for v in step))) / 2e-5
                scale = math.sqrt(weights[0][i][i])
                self.assertLess(abs(slope) / scale, 1e-4)

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        c = random_covariance(random.Random(16), 3, 0.1)
        law = GroupNormal(SO3.identity(), c)
        flat = GroupNormal(SO3.identity(), ((0.0,) * 3,) * 3)
        for call in (
            lambda: GroupNormal(SE3.identity(), c),
            lambda: GroupNormal(SO3.identity(), ((1, 0, 0), (0, 1, 0), (0, 0, -1))),
            lambda: law.product(law, order=3),
            lambda: law.product(GroupNormal(SE2.identity(), c)),
            lambda: law.sample(0, 1),
            lambda: flat.log_density(SO3.identity()),
            lambda: fuse([]),
            lambda: fuse([law, GroupNormal(SE2.identity(), c)]),
            lambda: fuse([law, flat]),
        ):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
