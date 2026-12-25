"""Tensors, fields and forms against exact identities and closed forms."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.numerics import admath
from uncertis.numerics.geometry import (
    Chart,
    CoordinateMap,
    DifferentialForm,
    TensorField,
    cartesian,
    cylindrical_map,
    lie_bracket,
    lie_derivative,
    polar_map,
    pullback,
    scalar_field,
    spherical_map,
    tensor,
    vector_field,
)


def random_polynomial(rng, n, degree=2):
    """Return a polynomial with rational coefficients as a function."""
    terms = [
        (Fraction(rng.randint(-3, 3), 4), powers)
        for powers in itertools.product(range(degree + 1), repeat=n)
        if sum(powers) <= degree
    ]

    def value(x):
        found = 0
        for factor, powers in terms:
            part = factor
            for v, power in zip(x, powers, strict=True):
                if power:
                    part = part * v**power
            found = found + part
        return found

    return value


def random_form(rng, chart, degree) -> DifferentialForm:
    """Return a form with polynomial components."""
    parts = [
        random_polynomial(rng, chart.dimension)
        for _ in itertools.combinations(range(chart.dimension), degree)
    ]
    return DifferentialForm(chart, degree, lambda x: [p(x) for p in parts])


def random_vector(rng, chart) -> TensorField:
    """Return a vector field with polynomial components."""
    parts = [random_polynomial(rng, chart.dimension) for _ in range(chart.dimension)]
    return vector_field(chart, lambda x: [p(x) for p in parts])


def random_point(rng, n) -> tuple:
    """Return a rational point."""
    return tuple(Fraction(rng.randint(1, 9), 7) for _ in range(n))


class TensorTests(unittest.TestCase):
    """Components at a point."""

    def setUp(self) -> None:
        """Make a chart and two tensors with whole components."""
        self.chart = Chart("q", ("a", "b"))
        self.point = (Fraction(1, 2), Fraction(3))
        self.t = tensor(self.chart, self.point, "ud", [[1, 2], [3, 5]])
        self.s = tensor(self.chart, self.point, "dd", [[0, 1], [4, 2]])

    def test_products_and_contractions(self) -> None:
        """Against sums that are written out."""
        t, s = self.t, self.s
        whole = t.outer(s)
        self.assertEqual(whole.indices, "uddd")
        self.assertEqual(whole[1, 0, 1, 0], 3 * 4)
        self.assertEqual(t.contracted(0, 1).components, (6,))
        mixed = whole.contracted(0, 2)
        self.assertEqual(mixed.indices, "dd")
        for i, j in itertools.product(range(2), repeat=2):
            self.assertEqual(mixed[i, j], sum(t[k, i] * s[k, j] for k in range(2)))
        self.assertEqual((2 * t - t).components, t.components)
        self.assertEqual((-t / 2)[1, 1], Fraction(-5, 2))
        self.assertEqual(s.permuted((1, 0)).nested(), ((0, 4), (1, 2)))
        self.assertEqual(s.largest, 4.0)

    def test_symmetric_and_antisymmetric_parts(self) -> None:
        """Both parts add to the tensor; a tensor with three indices has three."""
        s = self.s
        even, odd = s.symmetric_part(), s.antisymmetric_part()
        self.assertEqual((even + odd).components, s.components)
        self.assertEqual(even[0, 1], Fraction(5, 2))
        self.assertEqual(odd.nested(), ((0, Fraction(-3, 2)), (Fraction(3, 2), 0)))
        cube = tensor(
            self.chart, self.point, "udd", [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
        )
        part = cube.antisymmetric_part((1, 2))
        self.assertEqual(part[0, 0, 1], Fraction(-1, 2))
        self.assertEqual(part[1, 1, 0], Fraction(1, 2))
        with self.assertRaises(ValueError):
            cube.antisymmetric_part()

    def test_values_on_vectors(self) -> None:
        """A tensor as a function of vectors and covectors does not see the chart."""
        t = self.t
        v = tensor(self.chart, self.point, "u", [2, -1])
        w = tensor(self.chart, self.point, "d", [1, 3])
        self.assertEqual(
            t(w, v), sum(t[i, j] * w[i] * v[j] for i in range(2) for j in range(2))
        )
        change = CoordinateMap(
            self.chart,
            Chart("p", ("c", "d")),
            lambda x: (x[0] * x[1], x[0] + x[1] ** 2),
        )
        moved = t.transformed(change)
        self.assertEqual(moved(w.transformed(change), v.transformed(change)), t(w, v))
        self.assertEqual(moved.contracted(0, 1).components, (6,))
        self.assertEqual(moved.point, (Fraction(3, 2), Fraction(19, 2)))
        # The matrix of derivatives is (b, a; 1, 2 b).
        self.assertEqual(
            v.transformed(change).components, (2 * 3 - Fraction(1, 2), 2 - 6)
        )

    def test_operations_without_a_meaning_are_refused(self) -> None:
        """Kinds, points and charts are checked."""
        t, s = self.t, self.s
        other = tensor(self.chart, (Fraction(1), Fraction(3)), "ud", [[1, 2], [3, 5]])
        foreign = tensor(Chart("r", ("a", "b")), self.point, "ud", [[1, 2], [3, 5]])
        for action in (
            lambda: t + s,
            lambda: t + other,
            lambda: t.outer(foreign),
            lambda: s.contracted(0, 1),
            lambda: t.contracted(0, 0),
            lambda: t.permuted((0, 0)),
            lambda: t(self.s, self.s),
            lambda: tensor(self.chart, self.point, "ux", [[1, 2], [3, 5]]),
            lambda: tensor(self.chart, self.point, "u", [1, 2, 3]),
            lambda: tensor(self.chart, (1.0, math.nan), "u", [1, 2]),
            lambda: Chart("bad", ("a", "a")),
        ):
            with self.assertRaises(ValueError):
                action()
        with self.assertRaises(IndexError):
            _ = t[0]
        with self.assertRaises(TypeError):
            tensor(self.chart, self.point, "u", ["1", 2])
        with self.assertRaises(TypeError):
            _ = t + 1

    def test_points_that_agree_up_to_rounding(self) -> None:
        """Two calculations that end at the same place can be compared."""
        chart = cartesian(1)
        a = tensor(chart, (1.0,), "u", [2.0])
        b = tensor(chart, (1.0 + 4e-16,), "u", [3.0])
        self.assertEqual((a + b).components, (5.0,))
        with self.assertRaises(ValueError):
            _ = a + tensor(chart, (1.0 + 1e-9,), "u", [3.0])


class FormTests(unittest.TestCase):
    """The calculus of forms, exactly."""

    def zero(self, form, point) -> None:
        """Check that all components vanish exactly."""
        self.assertTrue(all(v == 0 for v in form.components(point).values()))

    def test_identities_of_random_forms(self) -> None:
        """The rules for the wedge product, the derivative and the Lie derivative."""
        rng = random.Random(1)
        for n in (2, 3, 4):
            chart = Chart("q", tuple("abcd"[:n]))
            point = random_point(rng, n)
            x = random_vector(rng, chart)
            for k in range(n + 1):
                a = random_form(rng, chart, k)
                with self.subTest(n=n, k=k):
                    self.zero(a.derivative().derivative(), point)
                    if k:
                        # Cartan: L_X = d i_X + i_X d.
                        found = a.contracted_with(x).derivative()
                        found = found + a.derivative().contracted_with(x)
                        other = lie_derivative(x, a.field()).at(point)
                        self.assertEqual((found.at(point) - other).largest, 0.0)
                    for j in range(n + 1 - k):
                        b = random_form(rng, chart, j)
                        self.zero((a ^ b) - (-1) ** (k * j) * (b ^ a), point)
                        rule = (a.derivative() ^ b) + (-1) ** k * (a ^ b.derivative())
                        self.zero((a ^ b).derivative() - rule, point)

    def test_pullbacks_commute_with_everything(self) -> None:
        """A map from a surface into space."""
        rng = random.Random(2)
        source, target = Chart("s", ("u", "v")), cartesian(3)
        parts = [random_polynomial(rng, 2) for _ in range(3)]
        change = CoordinateMap(source, target, lambda x: [p(x) for p in parts])
        point = random_point(rng, 2)
        for k in (0, 1, 2):
            a, b = random_form(rng, target, k), random_form(rng, target, 1)
            with self.subTest(k=k):
                moved = a.pullback(change)
                self.zero(moved.derivative() - a.derivative().pullback(change), point)
                self.zero(
                    (a ^ b).pullback(change) - (moved ^ b.pullback(change)), point
                )
                field = pullback(change, a.field()).at(point)
                self.assertEqual((moved.at(point) - field).largest, 0.0)

    def test_values_on_vectors(self) -> None:
        """``(a ^ b)(u, v) = a(u) b(v) - a(v) b(u)``, without a factorial."""
        chart = cartesian(3)
        a = DifferentialForm(chart, 1, lambda x: [x[1], 1, 0])
        b = DifferentialForm(chart, 1, lambda x: {(2,): x[0]})
        point = (Fraction(2), Fraction(5), Fraction(0))
        u = tensor(chart, point, "u", [1, 0, 2])
        v = tensor(chart, point, "u", [0, 3, 1])
        found = (a ^ b).at(point)(u, v)
        self.assertEqual(found, 5 * (1 * 2) - 3 * (2 * 2))
        # The antisymmetric part of a tensor product is half of it.
        half = DifferentialForm.from_field(a.field().outer(b.field()))
        self.zero(2 * half - (a ^ b), point)
        self.zero(DifferentialForm.from_field((a ^ b).field()) - (a ^ b), point)

    def test_the_theorem_of_stokes(self) -> None:
        """A surface integral against the integral over its four edges."""
        space = cartesian(3)
        surface = CoordinateMap(
            Chart("parameters", ("u", "v")),
            space,
            lambda x: [
                x[0] * admath.cos(x[1]),
                x[0] * admath.sin(x[1]),
                admath.exp(-x[0] * x[0]) + x[0] * x[1],
            ],
        )
        form = DifferentialForm(
            space,
            1,
            lambda x: [x[1] * x[2], admath.sin(x[0]) * x[2], x[0] * x[1] ** 2],
        )
        inside = form.derivative().integral(surface, [(0.25, 1.0), (0.0, 2.0)])
        self.assertLess(inside.error, 1e-7)
        self.assertGreater(abs(inside.value), 0.1)
        line = Chart("line", ("s",))
        around = 0.0
        for function, a, b, sign in (
            (lambda s: [s[0], 0 * s[0]], 0.25, 1.0, 1),
            (lambda s: [1 + 0 * s[0], s[0]], 0.0, 2.0, 1),
            (lambda s: [s[0], 2 + 0 * s[0]], 0.25, 1.0, -1),
            (lambda s: [0.25 + 0 * s[0], s[0]], 0.0, 2.0, -1),
        ):
            edge = CoordinateMap(line, surface.source, function).then(surface)
            around += sign * form.integral(edge, [(a, b)], points=20).value
        self.assertAlmostEqual(inside.value, around, delta=1e-10 + inside.error)

    def test_wrong_forms_are_refused(self) -> None:
        """Degrees, components and charts."""
        chart = cartesian(2)
        form = DifferentialForm(chart, 1, lambda x: [x[0], x[1]])
        other = DifferentialForm(Chart("r", ("a", "b")), 1, lambda x: [x[0], x[1]])
        for action in (
            lambda: DifferentialForm(chart, -1, lambda x: 0),
            lambda: DifferentialForm(chart, 1, lambda x: [1]).components((0.0, 1.0)),
            lambda: DifferentialForm(chart, 2, lambda x: {(1, 0): 1}).components(
                (0.0, 1.0)
            ),
            lambda: form + (form ^ form),
            lambda: form ^ other,
            lambda: form.pullback(polar_map().inverted()),
            lambda: form.integral(polar_map(), [(0.0, 1.0), (0.0, 1.0)]),
            lambda: DifferentialForm.from_field(vector_field(chart, lambda x: x)),
        ):
            with self.assertRaises(ValueError):
                action()


class FieldTests(unittest.TestCase):
    """Fields and derivatives without a metric."""

    def test_brackets_and_lie_derivatives(self) -> None:
        """The identity of Jacobi and the commutator of two derivatives, exactly."""
        rng = random.Random(3)
        chart = cartesian(3)
        point = random_point(rng, 3)
        x, y, z = (random_vector(rng, chart) for _ in range(3))
        cycle = (
            lie_bracket(x, lie_bracket(y, z))
            + lie_bracket(y, lie_bracket(z, x))
            + lie_bracket(z, lie_bracket(x, y))
        )
        self.assertEqual(cycle.at(point).largest, 0.0)
        field = x.outer(random_form(rng, chart, 1).field())
        gap = (
            lie_derivative(x, lie_derivative(y, field))
            - lie_derivative(y, lie_derivative(x, field))
            - lie_derivative(lie_bracket(x, y), field)
        )
        self.assertEqual(gap.at(point).largest, 0.0)
        # The rotation and the translation along x: [R, d_x] = -d_y.
        rotation = vector_field(chart, lambda q: [-q[1], q[0], 0])
        shift = vector_field(chart, lambda q: [1, 0, 0])
        self.assertEqual(lie_bracket(rotation, shift).at(point).components, (0, -1, 0))

    def test_fields_in_other_coordinates(self) -> None:
        """A field that is written in both charts, and there and back."""
        change = polar_map()
        # The rotation field is (-y, x) and d_phi.
        rotation = vector_field(change.target, lambda x: [-x[1], x[0]])
        moved = rotation.transformed(change.inverted())
        point = (1.5, 0.7)
        for value, exact in zip(moved.at(point).components, (0.0, 1.0), strict=True):
            self.assertAlmostEqual(value, exact, 14)
        # d_x = cos phi d_r - sin phi / r d_phi.
        along = vector_field(change.target, lambda x: [1, 0])
        found = along.transformed(change.inverted()).at(point).components
        self.assertAlmostEqual(found[0], math.cos(0.7), 14)
        self.assertAlmostEqual(found[1], -math.sin(0.7) / 1.5, 14)
        field = TensorField(
            change.target, "ud", lambda x: [[x[0], x[1] ** 2], [1, x[0] * x[1]]]
        )
        back = field.transformed(change.inverted()).transformed(change)
        place = change(point)
        self.assertLess((back.at(place) - field.at(place)).largest, 1e-14)
        # At a point a field and its tensor change in the same way.
        one = field.at(place).transformed(change.inverted())
        two = field.transformed(change.inverted()).at(point)
        self.assertLess((one - two).largest, 1e-14)

    def test_the_usual_coordinates(self) -> None:
        """The maps are inverses of each other where they are defined."""
        for change, point in (
            (polar_map(), (2.0, -1.0)),
            (cylindrical_map(), (2.0, 2.5, -1.0)),
            (spherical_map(), (2.0, 2.5, -1.0)),
        ):
            back = change.inverted()(change(point))
            for a, b in zip(back, point, strict=True):
                self.assertAlmostEqual(a, b, 14)
            rows = change.jacobian(point)
            self.assertEqual(len(rows), change.target.dimension)
        with self.assertRaises(ValueError):
            spherical_map()((1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            polar_map()((-1.0, 0.0))

    def test_algebra_of_fields(self) -> None:
        """Sums, products with scalar fields and contractions at a rational point."""
        chart = cartesian(2)
        point = (Fraction(1, 3), Fraction(2))
        v = vector_field(chart, lambda x: [x[0], x[1] ** 2])
        w = TensorField(chart, "d", lambda x: [x[1], 1])
        f = scalar_field(chart, lambda x: x[0] * x[1])
        self.assertEqual((v + 2 * v).at(point).components, (1, 12))
        self.assertEqual((f * v).at(point).components, (Fraction(2, 9), Fraction(8, 3)))
        product = v.outer(w)
        self.assertEqual(product.indices, "ud")
        self.assertEqual(product.contracted(0, 1)(point), Fraction(2, 3) + 4)
        self.assertEqual(product.permuted((1, 0)).at(point)[1, 0], Fraction(1, 3))
        for action in (
            lambda: v + w,
            lambda: v * w,
            lambda: product.outer(w).contracted(1, 2),
            lambda: v.transformed(CoordinateMap(chart, chart, lambda x: x)),
            lambda: pullback(polar_map(), v),
            lambda: lie_derivative(w, v),
            lambda: TensorField(chart, "q", lambda x: x),
        ):
            with self.assertRaises(ValueError):
                action()

    def test_exact_points_need_exact_functions(self) -> None:
        """A sine of a fraction is refused, not rounded silently."""
        field = scalar_field(cartesian(1), lambda x: admath.sin(x[0]))
        point = (Fraction(1, 2),)
        for wrong in (field, lie_derivative(vector_field(cartesian(1), list), field)):
            with self.assertRaises(TypeError):
                wrong.at(point)
        self.assertAlmostEqual(field((0.5,)), math.sin(0.5))


if __name__ == "__main__":
    unittest.main()
