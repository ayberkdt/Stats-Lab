"""A derivative taken inside a differentiated function.

Every expected value is worked out by hand. Before ADR-0617 the two levels
shared one perturbation: ``d/dx [x d/dy (x + y)]`` gave two instead of one.

References:
    [REF-GRIEWANK-WALTHER-2008, Chapter 3].

"""

from __future__ import annotations

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from uncertis.numerics import (
    AutodiffUnsupportedError,
    Dual,
    admath,
    derivative,
    gradient,
    hessian,
    hessian_vector_product,
    jacobian,
    jacobian_vector_product,
    reverse_gradient,
    value_and_gradient,
)
from uncertis.stats.generative.flow_matching import _autodiff_divergence


class NestedForwardTests(unittest.TestCase):
    """Forward mode inside forward mode."""

    def test_the_inner_level_does_not_see_the_outer_variable(self) -> None:
        """``d/dx [x d/dy (x + y)] = 1`` and ``d/dx [x d/dy (x y)] = 2 x``."""
        self.assertEqual(
            derivative(lambda x: x * derivative(lambda y: x + y, 1.0), 1.0), 1.0
        )
        self.assertEqual(
            derivative(lambda x: x * derivative(lambda y: x * y, 5.0), 3.0), 6.0
        )

    def test_the_inner_point_may_be_the_outer_variable(self) -> None:
        """Three levels of ``x^4`` give ``24 x``; of ``sin`` give ``-cos``."""
        self.assertEqual(
            derivative(
                lambda x: derivative(lambda y: derivative(lambda z: z**4, y), x), 2.0
            ),
            48.0,
        )
        third = derivative(
            lambda x: derivative(lambda y: derivative(admath.sin, y), x), 0.3
        )
        self.assertAlmostEqual(third, -admath.cos(0.3), delta=1e-15)

    def test_gradients_and_jacobians(self) -> None:
        """``g = x0 d/dy (x0 x1 y) = x0^2 x1`` and the map ``(x0 x1, x1^2)``."""

        def inner(x: tuple[Dual, ...]) -> Dual:
            return x[0] * gradient(lambda y: x[0] * x[1] * y[0], (2.0,))[0]

        self.assertEqual(gradient(inner, (2.0, 3.0)), (12.0, 4.0))
        self.assertEqual(value_and_gradient(inner, (2.0, 3.0))[0], 12.0)
        self.assertEqual(
            jacobian(
                lambda x: gradient(
                    lambda y: x[1] * (x[0] * y[0] + x[1] * y[1]), (1.0,) * 2
                ),
                (2.0, 3.0),
            ),
            ((3.0, 2.0), (0.0, 6.0)),
        )

    def test_hessian_inside_and_outside(self) -> None:
        """``d/dx d2/dy2 (x^2 y^2) = 4 x`` and ``d2/dx2 d/dy (x^3 y) = 6 x``."""
        self.assertEqual(
            derivative(
                lambda x: hessian(lambda y: x**2 * y[0] ** 2, (1.0,))[0][0], 3.0
            ),
            12.0,
        )
        self.assertEqual(
            hessian(lambda x: derivative(lambda y: x[0] ** 3 * y, 1.0), (2.0,)),
            ((12.0,),),
        )

    def test_newton_iteration_inside_a_derivative(self) -> None:
        """The root of ``y^3 + y = x`` has slope ``1 / (3 y^2 + 1)``."""

        def root(x: Dual) -> Dual:
            y: Dual = x * 0.5
            for _ in range(60):
                slope = derivative(lambda v: v**3 + v, y)
                y = y - (y**3 + y - x) / slope
            return y

        self.assertAlmostEqual(derivative(root, 10.0), 1.0 / 13.0, delta=1e-15)

    def test_an_inner_result_without_the_inner_variable_is_constant(self) -> None:
        """``d/dy x^2 = 0`` at every level; the value stays the outer dual."""
        self.assertEqual(
            derivative(lambda x: derivative(lambda y: x * x, 1.0), 3.0), 0.0
        )
        self.assertEqual(
            derivative(lambda x: value_and_gradient(lambda y: x * x, (1.0,))[0], 3.0),
            6.0,
        )

    def test_a_power_with_exponent_zero_is_constant(self) -> None:
        """``x^0 y`` has the gradient ``(0, 1)``."""
        self.assertEqual(gradient(lambda p: p[0] ** 0 * p[1], (2.0, 3.0)), (0.0, 1.0))

    def test_threads_do_not_share_levels(self) -> None:
        """Nested derivatives in parallel threads give the serial answer."""
        results: list[float] = []

        def work() -> None:
            for _ in range(200):
                results.append(
                    derivative(lambda x: x * derivative(lambda y: x + y, 1.0), 1.0)
                )

        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(results, [1.0] * 800)

    def test_reverse_mode_is_refused_and_not_confused(self) -> None:
        """Mixing a tape with an enclosing level raises instead of answering."""
        with self.assertRaises(TypeError):
            derivative(lambda x: reverse_gradient(lambda y: x * y[0], (1.0,))[0], 3.0)
        with self.assertRaises(TypeError):
            reverse_gradient(
                lambda x: x[0] * derivative(lambda y: x[0] * y, 1.0), (3.0,)
            )
        with self.assertRaises(TypeError):
            derivative(
                lambda x: hessian_vector_product(
                    lambda y: x * y[0] ** 2, (1.0,), (1.0,)
                )[0],
                3.0,
            )


def cube(x: Dual | float) -> Dual | float:
    """``x^3`` with its derivative supplied by hand and no level given."""
    if isinstance(x, Dual):
        slope = 3.0 * x.value * x.value
        return Dual(x.value * x.value * x.value, [slope * t for t in x.tangent])
    return x**3


def leveled(x: Dual | float) -> Dual | float:
    """``x^3`` as a primitive that states the level of its argument."""
    if isinstance(x, Dual):
        slope = 3.0 * x.value * x.value
        return Dual(
            x.value * x.value * x.value,
            [slope * t for t in x.tangent],
            order=x.order,
        )
    return x**3


class PrimitivesWrittenByHand(unittest.TestCase):
    """A dual that the differentiated function builds itself keeps its slope."""

    def test_every_driver_reads_a_primitive_without_a_level(self) -> None:
        """``x^3`` at 2 has the slope 12 and the curvature 12."""
        self.assertEqual(derivative(cube, 2.0), 12.0)
        self.assertEqual(
            value_and_gradient(lambda x: cube(x[0]), (2.0,)), (8.0, (12.0,))
        )
        self.assertEqual(
            jacobian(lambda x: (cube(x[0]), x[0]), (2.0,)), ((12.0,), (1.0,))
        )
        self.assertEqual(hessian(lambda x: cube(x[0]), (2.0,)), ((12.0,),))
        self.assertEqual(
            jacobian_vector_product(lambda x: (cube(x[0]),), (2.0,), (0.5,)).product,
            (6.0,),
        )

    def test_inside_a_nested_derivative_the_level_has_to_be_stated(self) -> None:
        """Guessing would drop a slope, so the constructor refuses."""
        with self.assertRaisesRegex(AutodiffUnsupportedError, "order=x.order"):
            derivative(lambda x: x * derivative(cube, 2.0), 1.0)
        self.assertEqual(derivative(lambda x: x * derivative(leveled, 2.0), 1.0), 12.0)
        self.assertEqual(derivative(lambda x: derivative(leveled, x), 2.0), 12.0)
        self.assertEqual(
            derivative(lambda x: x * derivative(lambda y: y * leveled(x), 1.0), 2.0),
            32.0,
        )

    def test_an_unambiguous_level_is_found_in_a_nested_derivative(self) -> None:
        """The value of ``y`` is a dual of the outer call, which leaves one level."""
        self.assertEqual(derivative(lambda x: derivative(cube, x), 2.0), 12.0)

    def test_a_primitive_in_a_thread_is_refused_and_not_lost(self) -> None:
        """A thread does not know the running call; the result is not zero."""

        def in_a_thread(x: Dual) -> Dual:
            with ThreadPoolExecutor(1) as pool:
                return pool.submit(cube, x).result()  # type: ignore[arg-type,return-value]

        with self.assertRaisesRegex(TypeError, "unexpected order"):
            derivative(in_a_thread, 2.0)

    def test_the_level_has_to_be_above_the_parts(self) -> None:
        """An order at or below that of the value or a tangent is refused."""
        inner = Dual(1.0, (1.0,))
        self.assertEqual(Dual(inner, (1.0,), order=5).order, 5)
        self.assertEqual(Dual(1.0, (inner,), order=2).order, 2)
        for value, tangent in ((inner, 1.0), (1.0, inner)):
            with self.assertRaisesRegex(ValueError, "above the orders"):
                Dual(value, (tangent,), order=1)
        for order in (True, 1.5, "1"):
            with self.assertRaisesRegex(TypeError, "order must be an integer"):
                Dual(1.0, (1.0,), order=order)  # type: ignore[arg-type]

    def test_a_failed_function_does_not_leave_its_level_behind(self) -> None:
        """After an exception a new dual has order one again."""
        with self.assertRaises(ZeroDivisionError):
            derivative(lambda x: x / 0.0, 1.0)
        self.assertEqual(Dual(1.0, (1.0,)).order, 1)

    def test_a_library_driver_inside_a_derivative(self) -> None:
        """The divergence of ``(x^2, c x y)`` at (1, 1) is ``2 + c``."""
        divergence = _autodiff_divergence(
            lambda t, z: [z[0] * z[0], 3.0 * derivative(lambda c: c * z[0] * z[1], t)]
        )
        self.assertEqual(divergence(0.5, [1.0, 1.0]), 5.0)


if __name__ == "__main__":
    unittest.main()
