"""Rotations, poses, curves and means against 50 digits and against invariances."""

from __future__ import annotations

import math
import random
import unittest
from decimal import Decimal, localcontext

from uncertis.numerics import Dual, gradient, series_variables
from uncertis.numerics.lie import (
    SE2,
    SE3,
    SE23,
    SO2,
    SO3,
    CutLocusError,
    DirectProduct,
    GroupElement,
    GroupSpline,
    HermiteSpline,
    PlanarMotions,
    SpatialMotions,
    Translations,
    interpolate,
    interpolating_spline,
    intrinsic_mean,
    intrinsic_median,
)
from uncertis.numerics.lie._angles import cosine_family, half_cotangent

GROUPS = (SO2, SE2, SO3, SE3, SE23, DirectProduct(SE3, SO2, Translations(2)))
DIGITS = 50


def precise(matrix):
    """Return a matrix of decimals with the exact values of the floats."""
    return [[Decimal(v) for v in row] for row in matrix]


def times(a, b):
    """Return the product of two matrices."""
    columns = list(zip(*b, strict=True))
    return [
        [sum(x * y for x, y in zip(row, c, strict=True)) for c in columns] for row in a
    ]


def series(matrix, shift):
    """Return ``sum_n matrix^n / (n + shift)!`` with 50 digits; ``shift`` is 0 or 1.

    For ``shift = 1`` the exponential of ``[[M, I], [0, 0]]`` has the sum as its upper
    right block.
    """
    n = len(matrix)
    if shift:
        big = [
            [*row, *(Decimal(int(i == j)) for j in range(n))]
            for i, row in enumerate(matrix)
        ]
        big += [[Decimal(0)] * (2 * n) for _ in range(n)]
        return [row[n:] for row in series(big, 0)[:n]]
    size = max(sum(abs(v) for v in row) for row in matrix)
    halvings = 0
    while size > Decimal("0.1"):
        size /= 2
        halvings += 1
    scaled = [[v / 2**halvings for v in row] for row in matrix]
    term = [[Decimal(int(i == j)) for j in range(n)] for i in range(n)]
    total = [row[:] for row in term]
    for k in range(1, 36):
        term = [[v / k for v in row] for row in times(term, scaled)]
        total = [
            [a + b for a, b in zip(r, s, strict=True)]
            for r, s in zip(total, term, strict=True)
        ]
    for _ in range(halvings):
        total = times(total, total)
    return total


def error(found, wanted):
    """Return the largest difference relative to the largest entry."""
    size = max(abs(v) for row in wanted for v in row)
    gap = max(
        abs(Decimal(a) - b)
        for r, s in zip(found, wanted, strict=True)
        for a, b in zip(r, s, strict=True)
    )
    return float(gap / size)


def angles_of(group):
    """Return how many coordinates of a vector belong to rotations."""
    return 1 if isinstance(group, PlanarMotions) else 3


def random_vector(group, rng):
    """Return a vector with a difficult angle and vectors of various sizes."""
    if isinstance(group, DirectProduct):
        return tuple(v for p in group.parts for v in random_vector(p, rng))
    if isinstance(group, Translations):
        return tuple(rng.gauss(0, 10) for _ in range(group.dimension))
    kind = rng.random()
    if kind < 0.3:
        angle = 10.0 ** rng.uniform(-300, -1)
    elif kind < 0.5:
        angle = math.pi - 10.0 ** rng.uniform(-9, -1)
    else:
        angle = rng.uniform(0.0, math.pi)
    turns = angles_of(group)
    direction = [rng.gauss(0, 1) for _ in range(turns)]
    length = math.hypot(*direction)
    size = 10.0 ** rng.uniform(-3, 3)
    return (
        *(angle * v / length for v in direction),
        *(size * rng.gauss(0, 1) for _ in range(group.dimension - turns)),
    )


class ClosedFormTests(unittest.TestCase):
    """All maps of the groups against series with 50 digits."""

    def test_maps_with_difficult_angles(self) -> None:
        """Maps with difficult angles."""
        rng = random.Random(1)
        for group in GROUPS:
            for _ in range(12 if group.dimension > 6 else 25):
                v = random_vector(group, rng)
                with self.subTest(group=group.name, vector=v), localcontext() as c:
                    c.prec = DIGITS
                    element = group.exp(v)
                    self.assertLess(
                        error(element.matrix(), series(precise(group.hat(v)), 0)),
                        1e-14,
                    )
                    small = precise(group.small_adjoint(v))
                    self.assertLess(error(element.adjoint(), series(small, 0)), 1e-14)
                    jacobian = series(small, 1)
                    self.assertLess(error(group.left_jacobian(v), jacobian), 1e-14)
                    unit = times(precise(group.inverse_left_jacobian(v)), jacobian)
                    size = max(abs(x) for row in jacobian for x in row)
                    for i, row in enumerate(unit):
                        for j, x in enumerate(row):
                            self.assertLess(abs(x - (i == j)), Decimal("2e-14") * size)
                    back = element.log()
                    size = max(map(abs, v))
                    self.assertLess(
                        max(abs(a - b) for a, b in zip(back, v, strict=True)),
                        1e-14 * size,
                    )

    def test_group_laws(self) -> None:
        """Group laws."""
        rng = random.Random(2)
        for group in GROUPS:
            a, b, c = (group.exp(random_vector(group, rng)) for _ in range(3))
            size = 1.0 + max(abs(v) for x in (a, b, c) for v in x.data)
            for one, other in (
                ((a @ b) @ c, a @ (b @ c)),
                (a @ a.inverse(), group.identity()),
                ((a @ b).inverse(), b.inverse() @ a.inverse()),
            ):
                gap = max(
                    abs(p - q)
                    for r, s in zip(one.matrix(), other.matrix(), strict=True)
                    for p, q in zip(r, s, strict=True)
                )
                self.assertLess(gap, 1e-13 * size)

    def test_brackets_of_the_exact_algebra(self) -> None:
        """Brackets of the exact algebra."""
        rng = random.Random(3)
        for group in (*GROUPS, SpatialMotions(3), PlanarMotions(3)):
            x, y = (
                [float(rng.randint(-4, 4)) for _ in range(group.dimension)]
                for _ in range(2)
            )
            self.assertEqual(group.bracket(x, y), group.algebra.bracket(x, y))

    def test_adjoint_moves_the_frame(self) -> None:
        """Adjoint moves the frame."""
        rng = random.Random(4)
        for group in GROUPS:
            a = group.exp(random_vector(group, rng))
            v = [0.3 * rng.gauss(0, 1) for _ in range(group.dimension)]
            turned = [
                sum(p * q for p, q in zip(row, v, strict=True)) for row in a.adjoint()
            ]
            left = (a @ group.exp(v) @ a.inverse()).matrix()
            right = group.exp(turned).matrix()
            size = 1.0 + max(abs(x) for row in right for x in row)
            for r, s in zip(left, right, strict=True):
                for p, q in zip(r, s, strict=True):
                    self.assertAlmostEqual(p / size, q / size, delta=1e-12)

    def test_action(self) -> None:
        """Action."""
        pose = SE3.exp((0.0, 0.0, 0.5 * math.pi, 0.0, 0.0, 0.0)) @ SE3.exp(
            (0.0, 0.0, 0.0, 1.0, 2.0, 3.0)
        )
        for found, wanted in zip(pose.act((1.0, 0.0, 0.0)), (-2, 2, 3), strict=True):
            self.assertAlmostEqual(found, wanted, delta=1e-15)
        flat = SE2.exp((0.5 * math.pi, 0.0, 0.0)).act((1.0, 0.0))
        self.assertAlmostEqual(flat[1], 1.0, delta=1e-15)
        with self.assertRaises(ValueError):
            pose.act((1.0, 2.0))

    def test_functions_of_the_angle(self) -> None:
        """Functions of the angle."""
        with localcontext() as context:
            context.prec = 60
            for angle in (0.0, 1e-9, 0.3, 0.999, 1.001, 2.0, 3.16, 3.17, 6.0, 40.0):
                square = Decimal(angle * angle)
                for k, value in enumerate(cosine_family(angle * angle, 8)):
                    term = Decimal(1) / math.factorial(k)
                    total, j = Decimal(0), 0
                    while j < 5 or abs(term) > Decimal("1e-50"):
                        total += term
                        j += 1
                        term *= -square / ((2 * j + k) * (2 * j + k - 1))
                    scale = max(1.0, angle) ** min(k, 2)
                    self.assertLess(abs(Decimal(value) - total) * Decimal(scale), 1e-15)
        self.assertAlmostEqual(half_cotangent(cosine_family(0.0, 5)), 1 / 12)

    def test_length_of_the_quaternion_after_many_products(self) -> None:
        """Length of the quaternion after many products."""
        step = SO3.exp((0.3, -0.2, 0.1))
        element = SO3.identity()
        for _ in range(20_000):
            element = element @ step
        self.assertAlmostEqual(math.hypot(*element.data), 1.0, delta=4e-16)


class CutLocusTests(unittest.TestCase):
    """Half turns, signs and matrices."""

    def test_half_turns_are_reported(self) -> None:
        """Half turns are reported."""
        rng = random.Random(5)
        for _ in range(200):
            axis = [rng.gauss(0, 1) for _ in range(3)]
            length = math.hypot(*axis)
            v = [math.pi * x / length for x in axis]
            with self.assertRaises(CutLocusError) as caught:
                SO3.exp(v).log()
            pair = caught.exception.first, caught.exception.second
            for a, b in zip(*pair, strict=True):
                self.assertAlmostEqual(a, -b, delta=1e-12)
            self.assertLess(min(math.dist(v, w) for w in pair), 1e-12)
        with self.assertRaises(CutLocusError) as caught:
            SE2.exp((math.pi, 1.0, 2.0)).log()
        for v in (caught.exception.first, caught.exception.second):
            again = SE2.exp(v).data
            for a, b in zip(again, SE2.exp((math.pi, 1.0, 2.0)).data, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-14)
        product = DirectProduct(SE3, SO2)
        with self.assertRaises(CutLocusError) as caught:
            product.exp((0.1, 0, 0, 1, 2, 3, math.pi)).log()
        self.assertAlmostEqual(caught.exception.first[6], math.pi)
        self.assertAlmostEqual(caught.exception.second[6], -math.pi)
        self.assertAlmostEqual(caught.exception.second[0], 0.1)

    def test_both_signs_are_the_same_rotation(self) -> None:
        """Both signs are the same rotation."""
        rng = random.Random(6)
        for _ in range(200):
            a = SO3.random(rng.getrandbits(32))
            b = GroupElement(SO3, tuple(-v for v in a.data))
            self.assertEqual(a.log(), b.log())
            self.assertEqual(a.matrix(), b.matrix())
            self.assertLess(SO3.angle(a, b), 1e-15)
            other = SO3.random(rng.getrandbits(32))
            self.assertEqual(SO3.angle(a, other), SO3.angle(b, other))

    def test_angles_up_to_a_half_turn(self) -> None:
        """Angles up to a half turn."""
        one = SO3.identity()
        for angle in (0.0, 1e-200, 1e-8, 1.0, math.pi - 1e-12, math.pi):
            other = SO3.exp((0.0, angle, 0.0))
            self.assertAlmostEqual(SO3.angle(one, other), angle, delta=1e-15)

    def test_matrices(self) -> None:
        """Matrices."""
        for v in ((0.1, 0.2, 0.3), (3.0, 0.1, 0.1), (0.1, 3.0, 0.2), (0.1, 0.1, -3.1)):
            pose = SE3.exp((*v, 1.0, 2.0, 3.0))
            again = SE3.from_matrix(SE3.rotation(pose), pose.data[4:])
            self.assertLess(
                SO3.angle(*(SO3.element(p.data[:4]) for p in (pose, again))), 1e-15
            )
            self.assertEqual(again.data[4:], pose.data[4:])
        with self.assertRaisesRegex(ValueError, "reflection"):
            SO3.from_matrix([[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
        with self.assertRaisesRegex(ValueError, "not a rotation"):
            SO3.from_matrix([[1, 0.1, 0], [0, 1, 0], [0, 0, 1]])
        with self.assertRaises(ValueError):
            SE3.from_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        with self.assertRaisesRegex(ValueError, "different groups"):
            SO3.identity() @ SE3.identity()
        with self.assertRaisesRegex(ValueError, "unit quaternion"):
            SO3.element((1.0, 0.1, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "cosine"):
            SO2.element((1.0, 0.1))
        with self.assertRaisesRegex(ValueError, "stores"):
            SE3.element((1.0, 0.0))
        with self.assertRaisesRegex(ValueError, "6 numbers"):
            SE3.exp((1.0,) * 5)
        with self.assertRaisesRegex(ValueError, "full turn"):
            SO3.inverse_left_jacobian((2 * math.pi, 0.0, 0.0))
        with self.assertRaises(TypeError):
            SO3.identity() @ 3  # type: ignore[operator]
        for make in (SpatialMotions, PlanarMotions):
            with self.assertRaises(ValueError):
                make(-1)
        with self.assertRaises(ValueError):
            Translations(0)
        with self.assertRaises(ValueError):
            DirectProduct()

    def test_parts_of_a_product(self) -> None:
        """Parts of a product."""
        both = DirectProduct(SE3, Translations(3))
        pose, bias = SE3.random(1), Translations(3).exp((1.0, 2.0, 3.0))
        element = both.combine(pose, bias)
        self.assertEqual(both.split(element), (pose, bias))
        self.assertEqual(both.element(element.data).data[7:], (1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            both.combine(bias, pose)
        with self.assertRaises(ValueError):
            element.act((0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            both.split(pose)


class DerivativeTests(unittest.TestCase):
    """Programs with rotations are differentiated exactly."""

    def test_derivative_of_the_exponential_at_zero(self) -> None:
        """Derivative of the exponential at zero."""
        for start in ((0.0, 0.0, 0.0), (0.4, -1.0, 0.2), (2.0, 2.0, 1.0)):
            for i in range(3):
                v = [Dual(x, (float(i == j),)) for j, x in enumerate(start)]
                moved = SO3.exp(start).between(SO3.exp(v)).log()
                column = [row[i] for row in SO3.right_jacobian(start)]
                for found, wanted in zip(moved, column, strict=True):
                    self.assertAlmostEqual(found.tangent[0], wanted, delta=1e-14)

    def test_gradient_of_a_program(self) -> None:
        """Gradient of a program."""
        goal = SE3.exp((0.3, 0.2, -0.5, 1.0, -2.0, 0.5))

        def cost(v):
            """Return the squared length of the step to the goal."""
            step = goal.minus(SE3.exp(v))
            return sum(x * x for x in step)

        start = (0.1, 0.4, 0.2, 0.3, 0.1, -0.4)
        slope = gradient(cost, start)
        for i in range(6):
            up, down = list(start), list(start)
            up[i] += 1e-6
            down[i] -= 1e-6
            difference = (cost(up) - cost(down)) / 2e-6
            self.assertAlmostEqual(slope[i], difference, delta=1e-7)

    def test_power_series_through_the_identity(self) -> None:
        """Power series through the identity."""
        # The angle of a rotation about one axis is a linear function of time.
        (t,) = series_variables([0.0], 6)
        found = SO3.exp((0.7 * t, 0.0 * t, 0.0 * t)).log()[0]
        self.assertAlmostEqual(found.coefficients()[1,], 0.7, delta=1e-15)
        rest = {k: v for k, v in found.coefficients().items() if k != (1,)}
        self.assertLess(max(map(abs, rest.values()), default=0.0), 1e-15)


class CurveTests(unittest.TestCase):
    """Splines on groups."""

    @staticmethod
    def path(group, rng, count, size):
        """Return times and elements of a random walk."""
        element, time = (
            group.exp([rng.gauss(0, 1) for _ in range(group.dimension)]),
            0.0,
        )
        times_, elements = [time], [element]
        for _ in range(count - 1):
            element = element.plus([rng.gauss(0, size) for _ in range(group.dimension)])
            time += rng.uniform(0.5, 1.5)
            times_.append(time)
            elements.append(element)
        return times_, elements

    def test_spline_through_elements(self) -> None:
        """Spline through elements."""
        rng = random.Random(7)
        for group in (SO3, SE2, SE3, SE23):
            moments, elements = self.path(group, rng, 12, 0.6)
            spline = interpolating_spline(moments, elements)
            for t, e in zip(moments, elements, strict=True):
                self.assertLess(max(map(abs, e.minus(spline(t)))), 1e-11)
            for _ in range(10):
                t = rng.uniform(moments[0] + 0.01, moments[-1] - 0.01)
                point = spline.at(t)
                before, after = spline.at(t - 1e-5), spline.at(t + 1e-5)
                for found, step in zip(
                    point.velocity, after.element.minus(before.element), strict=True
                ):
                    self.assertAlmostEqual(found, step / 2e-5, delta=1e-7)
                for found, a, b in zip(
                    point.acceleration, after.velocity, before.velocity, strict=True
                ):
                    self.assertAlmostEqual(found, (a - b) / 2e-5, delta=1e-7)
            for t in moments[1:-1]:
                jump = math.dist(
                    spline.at(t - 1e-10).acceleration, spline.at(t + 1e-10).acceleration
                )
                self.assertLess(jump, 1e-7)

    def test_spline_moves_with_the_frame(self) -> None:
        """Spline moves with the frame."""
        rng = random.Random(8)
        moments, elements = self.path(SE3, rng, 6, 0.4)
        frame = SE3.random(5, 3.0)
        plain = interpolating_spline(moments, elements).at(2.0)
        moved = interpolating_spline(moments, [frame @ e for e in elements]).at(2.0)
        self.assertLess(
            max(map(abs, moved.element.minus(frame @ plain.element))), 1e-10
        )
        self.assertLess(math.dist(moved.velocity, plain.velocity), 1e-10)

    def test_spline_of_translations_is_the_usual_one(self) -> None:
        """Spline of translations is the usual one."""
        line = Translations(1)
        moments = [0.0, 1.0, 2.5, 3.0, 4.0]
        cubic = [t**3 - 2 * t for t in moments]
        spline = interpolating_spline(
            moments,
            [line.exp((y,)) for y in cubic],
            start_velocity=(-2.0,),
            end_velocity=(46.0,),
        )
        for t in (0.2, 1.7, 3.9):
            point = spline.at(t)
            self.assertAlmostEqual(point.element.data[0], t**3 - 2 * t, delta=1e-12)
            self.assertAlmostEqual(point.velocity[0], 3 * t**2 - 2, delta=1e-12)
            self.assertAlmostEqual(point.acceleration[0], 6 * t, delta=1e-11)

    def test_ends_of_the_spline(self) -> None:
        """Ends of the spline."""
        rng = random.Random(9)
        moments, elements = self.path(SE3, rng, 5, 0.5)
        free = interpolating_spline(moments, elements)
        for t in (moments[0], moments[-1]):
            self.assertLess(math.hypot(*free.at(t).acceleration), 1e-10)
        given = (0.1, 0.2, -0.3, 1.0, 0.0, 2.0)
        held = interpolating_spline(moments, elements, end_velocity=given)
        self.assertLess(math.dist(held.at(moments[-1]).velocity, given), 1e-12)
        self.assertLess(math.hypot(*held.at(moments[0]).acceleration), 1e-10)

    def test_error_falls_with_the_fourth_power_of_the_step(self) -> None:
        """Error falls with the fourth power of the step."""

        def motion(t):
            """Return a smooth motion that is no spline."""
            turn = (math.sin(t), 0.5 * math.cos(2 * t), 0.3 * t)
            return SE3.exp((*turn, t, t * t, math.exp(-t)))

        def velocity(t):
            """Return the body velocity from differences."""
            step = motion(t + 1e-5).minus(motion(t - 1e-5))
            return [v / 2e-5 for v in step]

        errors = []
        for count in (9, 17, 33):
            moments = [2.0 * k / (count - 1) for k in range(count)]
            curve = interpolating_spline(
                moments,
                [motion(t) for t in moments],
                start_velocity=velocity(0.0),
                end_velocity=velocity(2.0),
            )
            grid = [2.0 * (k + 0.5) / 150 for k in range(150)]
            errors.append(max(max(map(abs, motion(t).minus(curve(t)))) for t in grid))
        for rough, fine in zip(errors, errors[1:], strict=False):
            self.assertGreater(math.log2(rough / fine), 3.6)

    def test_constant_motion(self) -> None:
        """Constant motion."""
        a, b = SE3.random(1), SE3.random(2)
        self.assertLess(max(map(abs, interpolate(a, b, 1.0).minus(b))), 1e-14)
        half = interpolate(a, b, 0.5)
        self.assertLess(math.dist(half.minus(a), b.minus(half)), 1e-13)
        line = GroupSpline((0, 0, 1, 1), (a, b), 1)
        self.assertLess(max(map(abs, line(0.5).minus(half))), 1e-14)
        self.assertLess(math.hypot(*line.at(0.3).acceleration), 1e-15)

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        x = [SO3.exp((0.1 * k, 0, 0)) for k in range(5)]
        knots = (0, 0, 0, 0, 1, 2, 2, 2, 2)
        GroupSpline(knots, tuple(x))
        for bad_knots, controls, degree in (
            (knots[:-1], x, 3),
            ((0, 0, 0, 0, 1, 0.5, 2, 2, 2), x, 3),
            ((0,) * 9, x, 3),
            (knots, x[:3], 5),
            (knots, x, 0),
            (knots, [*x[:4], SE3.identity()], 3),
            ((0, 0, 0, 0, math.nan, 2, 2, 2, 2), x, 3),
        ):
            with self.assertRaises(ValueError):
                GroupSpline(bad_knots, tuple(controls), degree)
        with self.assertRaises(ValueError):
            GroupSpline(knots, tuple(x)).at(2.1)
        for moments, elements in (
            ([0], x[:1]),
            ([0, 1], x[:3]),
            ([0, 1, 1, 2, 3], x),
            ([0, 1], [x[0], SE3.identity()]),
        ):
            with self.assertRaises(ValueError):
                interpolating_spline(moments, elements)
        with self.assertRaises(ValueError):
            interpolating_spline([0, 1], x[:2], start_velocity=(1.0,))
        with self.assertRaises(ValueError):
            HermiteSpline((0, 1), tuple(x[:2]), ((0.0,) * 3,))
        with self.assertRaises(ValueError):
            interpolating_spline(range(5), x)(4.5)
        with self.assertRaises(CutLocusError):
            interpolating_spline([0, 1], [x[0], SO3.exp((math.pi, 0.0, 0.0))])


class MeanTests(unittest.TestCase):
    """Means and medians."""

    @staticmethod
    def cloud(group, rng, count, size):
        """Return elements around a random center."""
        center = group.exp([rng.gauss(0, 1) for _ in range(group.dimension)])
        return center, [
            center.plus([rng.gauss(0, size) for _ in range(group.dimension)])
            for _ in range(count)
        ]

    def test_mean_moves_with_the_data(self) -> None:
        """Mean moves with the data."""
        rng = random.Random(9)
        for group in (SE2, SO3, SE3, SE23, DirectProduct(SE3, Translations(3))):
            _, data = self.cloud(group, rng, 15, 0.3)
            weights = [rng.random() for _ in data]
            a, b = (
                group.exp([rng.gauss(0, 1) for _ in range(group.dimension)])
                for _ in range(2)
            )
            mean = intrinsic_mean(data, weights)
            moved = intrinsic_mean([a @ x @ b for x in data], weights)
            self.assertTrue(mean.converged and mean.unique)
            gap = moved.element.minus(a @ mean.element @ b)
            self.assertLess(max(map(abs, gap)), 1e-11)
            back = intrinsic_mean([x.inverse() for x in data], weights).element
            self.assertLess(max(map(abs, back.inverse().minus(mean.element))), 1e-11)

    def test_mean_of_two_is_the_middle(self) -> None:
        """Mean of two is the middle."""
        a, b = SO3.random(3), SO3.random(4)
        mean = intrinsic_mean([a, b])
        self.assertLess(SO3.angle(mean.element, interpolate(a, b, 0.5)), 1e-14)
        step = 0.5 * SO3.angle(a, b)
        trace = sum(mean.covariance[i][i] for i in range(3))
        self.assertAlmostEqual(trace, step * step, delta=1e-13)

    def test_uniqueness_against_other_starts(self) -> None:
        """Uniqueness against other starts."""
        rng = random.Random(10)
        certain = 0
        for number in range(40):
            _, data = self.cloud(SO3, rng, 6, rng.choice((0.2, 0.5, 0.9)))
            mean = intrinsic_mean(data)
            if not mean.unique:
                continue
            certain += 1
            for k in range(20):
                other = intrinsic_mean(data, start=SO3.random(100 * number + k))
                if other.converged and other.residual < 1e-10:
                    value = sum(SO3.angle(other.element, x) ** 2 for x in data)
                    best = sum(SO3.angle(mean.element, x) ** 2 for x in data)
                    self.assertGreaterEqual(value, best * (1 - 1e-12))
        self.assertGreater(certain, 10)

    def test_search_finds_the_best_mean(self) -> None:
        """Search finds the best mean."""
        rng = random.Random(11)
        improved = 0
        for number in range(12):
            _, data = self.cloud(SO3, rng, 7, 1.4)

            def total(m, data=data):
                """Return the sum of the squared angles."""
                return sum(SO3.angle(m, x) ** 2 for x in data)

            plain = intrinsic_mean(data)
            best = intrinsic_mean(data, search=True)
            self.assertTrue(best.unique)
            improved += total(best.element) < total(plain.element) - 1e-9
            for k in range(20):
                try:
                    other = intrinsic_mean(data, start=SO3.random(50 * number + k))
                except CutLocusError:
                    continue
                self.assertGreaterEqual(
                    total(other.element), total(best.element) * (1 - 1e-10)
                )
        self.assertGreater(improved, 2)

    def test_data_without_a_single_mean(self) -> None:
        """Data without a single mean."""
        # The identity and the half turns about three axes: symmetric, so four means.
        turns = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
        data = [SO3.element(q) for q in turns]
        found = intrinsic_mean(data, start=SO3.exp((0.3, 0.2, 0.1)), search=True)
        self.assertIs(found.unique, False)
        self.assertIsNone(intrinsic_mean(data, start=SO3.exp((0.3, 0.2, 0.1))).unique)
        short = intrinsic_mean(
            data, start=SO3.exp((0.3, 0.2, 0.1)), search=True, max_cells=3
        )
        self.assertIsNone(short.unique)
        # Three equal steps on a circle.
        circle = [SO2.exp((2 * math.pi * k / 3,)) for k in range(3)]
        self.assertIsNone(intrinsic_mean(circle).unique)

    def test_median_ignores_wrong_elements(self) -> None:
        """Median ignores wrong elements."""
        rng = random.Random(12)
        center, data = self.cloud(SO3, rng, 40, 0.05)
        data += [center.plus((2.5, 0.0, 0.0))] * 8
        median = intrinsic_median(data)
        self.assertTrue(median.converged)
        clean = intrinsic_median(data[:40]).element
        self.assertLess(SO3.angle(median.element, clean), 0.03)
        moved = intrinsic_mean(data).element
        self.assertGreater(SO3.angle(moved, intrinsic_mean(data[:40]).element), 0.3)

    def test_median_at_a_data_point(self) -> None:
        """Median at a data point."""
        data = [SO3.exp((0, 0, a)) for a in (0.0, 0.1, 0.2, 1.0, 1.5)]
        found = intrinsic_median(data)
        self.assertLess(SO3.angle(found.element, data[2]), 1e-8)
        same = intrinsic_median([data[1]] * 3)
        self.assertTrue(same.converged)
        self.assertEqual(same.element, data[1])

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        x = [SO3.identity(), SO3.exp((0.1, 0, 0))]
        for data, weights in (
            ([], None),
            ([SO3.identity(), SE3.identity()], None),
            (x, [1.0]),
            (x, [1.0, -1.0]),
            (x, [0.0, 0.0]),
            (x, [math.inf, 1.0]),
        ):
            with self.assertRaises(ValueError):
                intrinsic_mean(data, weights)
        with self.assertRaisesRegex(ValueError, "search"):
            intrinsic_mean([SE3.identity()], search=True)


if __name__ == "__main__":
    unittest.main()
