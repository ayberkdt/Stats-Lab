"""Tensor mathematics laboratory: from an equation to bounds of a probability.

A wall conducts heat, and its conductivity has four uncertain parts. The equation is
solved for all values of the parameters at once, with a solution in tensor train form.
The bound of its error comes from the equation. It is then carried on, part by part, to
a statement about the probability that the wall becomes too hot. A formula with ten
inputs goes the same way, there with an error that is proved at every point.

Definitions:
    ``-(a(x, y) u')' = 1`` for ``0 < x < 1`` with ``u = 0`` at both ends: the equation
        of the wall, with ``a = 1 + sum_m c_m p_m(x) y_m`` and ``y_m`` uniform on
        (-1, 1).
    ``Q(y)``: the mean temperature of the wall.
    ``d``: bound of the error of ``Q`` in the mean square over the parameters.
    ``e``: bound of the error of a train at every point.

Assumptions:
    - The conductivity stays above the number ``smallest``, which is checked by hand.
    - The parameters are independent. The bounds cover the calculation with the equation
      and the laws, not their agreement with a real wall. Rounding errors of the
      equation enter with an allowance, so that these bounds are called ``bounded``.

Equations:
    EQ-PDE-SEP-001: the Galerkin system for all parameters at once.
    EQ-PDE-SEP-002: the bound of the error from what is left of the equation.
    EQ-PDE-SEP-003: linear quantities of the solution.
    EQ-CERT-TEN-001: bounds of mean values, deviations and sensitivity indices.
    EQ-CERT-TEN-002: bounds of a probability from moments of the values.
    EQ-CERT-TEN-003: what an error in the mean square proves for a probability.
    EQ-CERT-TEN-004: the parts of an error and their kinds.

Diagnostics:
    - Mean value and deviation from direct integration of 200,000 walls lie inside of
      the bounds, up to the sampling error.
    - The sampled distribution lies inside of the band at every temperature.
    - The mean value of the formula with ten inputs from integrals over single inputs
      lies inside of its bounds.

Cost and error:
    - The solution takes a few seconds with NumPy, the band and the sample about twenty.
    - The band is wide: it uses the first sixteen moments of ``Q`` only. Its width
      is not an error of the solution.
    - A sample of 200,000 walls has a standard error of ``3e-5`` for the mean.

References:
    REF-REPIN-2008: bounds of errors from the equation.
    REF-BERTSIMAS-POPESCU-2005: probabilities from moments.
    REF-RAJYAGURU-ETAL-2017: Chebyshev models.

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from operator import mul
from pathlib import Path
from typing import Any

from uncertis.numerics import admath, uniform_gauss_rule
from uncertis.numerics.linalg import use_backend
from uncertis.numerics.pde import BoxProblem, solve_box_problem
from uncertis.stats.distributions import Uniform
from uncertis.uq.propagation import (
    CertifiedResponse,
    CertifiedValue,
    ErrorPart,
    certify_response,
    response_from_coefficients,
)
from uncertis.visualization import save_figure
from uncertis.visualization.theme import (
    active_palette,
    axis_labels,
    band,
    line,
    new_axes,
    themed,
    title_block,
)

# Root seed of every sampled comparison.
SEED = 2026
# The parts of the conductivity: a size and a polynomial of the place.
PARTS: tuple[tuple[float, Callable[[float], float]], ...] = (
    (0.25, lambda x: 1.0),
    (0.15, lambda x: 2.0 * x - 1.0),
    (0.20, lambda x: 4.0 * x * (1.0 - x)),
    (0.10, lambda x: (2.0 * x - 1.0) ** 2),
)


def wall_response() -> CertifiedResponse:
    """Solve the equation for all parameters and return the mean temperature.

    References:
        [EQ-PDE-SEP-001], [EQ-PDE-SEP-002], [EQ-PDE-SEP-003], [REF-REPIN-2008].

    """
    count = len(PARTS)
    coefficient: list[list[Any]] = [[1.0] * (1 + count)]
    for m, (size, shape) in enumerate(PARTS):
        row: list[Any] = [1.0] * (1 + count)
        row[0] = lambda x, size=size, shape=shape: size * shape(x)
        row[1 + m] = lambda y: y
        coefficient.append(row)
    problem = BoxProblem(
        box=[(0.0, 1.0)],
        parameters=[(-1.0, 1.0)] * count,
        source=[[1.0] * (1 + count)],
        coefficient=coefficient,
        # No sum of the parts can be larger than 0.70.
        smallest=0.3,
        data_degree=2,
    )
    solution = solve_box_problem(problem, tolerance=1e-5, max_degree=24)
    quantity = solution.quantity([[1.0]])
    print(
        f"equation: converged {solution.converged}, bounded {quantity.bounded}, "
        f"error of Q in the mean square at most {quantity.error:.1e}"
    )
    return response_from_coefficients(
        quantity.coefficients,
        mean_square_error=ErrorPart("equation", quantity.error, "bounded"),
    )


def sampled_walls(count: int) -> list[float]:
    """Return mean temperatures of random walls from integrals over the wall.

    With the flux ``q(x) = c - x`` the solution is an integral of ``q / a``, and the
    constant follows from the condition at the other end.

    References:
        [EQ-PDE-SEP-001]. The exact solution in one dimension with Gauss points.

    """
    places, weights = uniform_gauss_rule(16, 0.0, 1.0)
    table = [[size * shape(x) for x in places] for size, shape in PARTS]
    squares = [x * x for x in places]
    stream = random.Random(SEED)
    found = []
    for _ in range(count):
        y = [stream.uniform(-1.0, 1.0) for _ in PARTS]
        inverse = [
            w / (1.0 + sum(map(mul, y, column)))
            for w, column in zip(weights, zip(*table, strict=True), strict=True)
        ]
        first = sum(map(mul, inverse, places))
        second = sum(map(mul, inverse, squares))
        found.append(second - first * first / sum(inverse))
    return found


def shown(name: str, value: CertifiedValue) -> None:
    """Print bounds with their kind and the largest part of the error.

    References:
        [EQ-CERT-TEN-004].

    """
    part = max(value.budget.parts, key=lambda p: p.size)
    print(
        f"  {name}: {value.lower:.7f} to {value.upper:.7f}, {value.kind}; "
        f"largest part: {part.name}, {part.size:.1e}"
    )


@themed
def band_figure(output: Path, response: CertifiedResponse, sample: list[float]) -> None:
    """Draw bounds of the whole distribution and a sampled one.

    References:
        [EQ-CERT-TEN-002], [EQ-CERT-TEN-003], [REF-MATPLOTLIB].

    """
    low, high = min(sample), max(sample)
    levels = [low + (high - low) * k / 24 for k in range(25)]
    bounds = [response.probability_above(level, count=8) for level in levels]
    ordered = sorted(sample)
    share = [sum(v > level for v in ordered) / len(ordered) for level in levels]
    noise = 4.0 * math.sqrt(0.25 / len(ordered))
    inside = all(
        b.lower - noise <= s <= b.upper + noise
        for b, s in zip(bounds, share, strict=True)
    )
    print(f"sampled distribution inside of the band: {inside}")
    axes = new_axes(figsize=(7.2, 4.4))
    palette = active_palette()
    lower, upper = [b.lower for b in bounds], [b.upper for b in bounds]
    band(axes, levels, lower, upper, color=palette.series[0])
    line(axes, levels, lower, color=palette.series[0])
    line(axes, levels, upper, color=palette.series[0], label="bounds")
    line(axes, levels, share, color=palette.muted, label="200,000 sampled walls")
    axis_labels(axes, "Mean temperature", "Probability of a higher one")
    title_block(
        axes,
        "One solution of the equation bounds the whole distribution",
        "Wall with four uncertain parts of the conductivity; sixteen moments are used",
    )
    axes.legend(loc="upper right", frameon=False)
    save_figure(axes.figure, output / "tensor-certified-band.png")
    axes.figure.clear()


def spring_rate(x: Sequence[Any]) -> Any:
    """Return the rate of a stack of ten springs in pairs, a formula with ten inputs.

    References:
        [EQ-CERT-TEN-001]; a teaching example.

    """
    return admath.fsum(
        1.0 / (1.0 / a + 1.0 / b) for a, b in zip(x[::2], x[1::2], strict=True)
    )


def main() -> None:
    """Solve, certify, compare with samples and draw the band.

    References:
        [EQ-CERT-TEN-001], [EQ-CERT-TEN-002], [REF-BERTSIMAS-POPESCU-2005],
        [REF-RAJYAGURU-ETAL-2017].

    """
    output = Path(__file__).parent / "generated"
    with use_backend("numpy"):
        response = wall_response()
        shown("mean", response.mean())
        shown("standard deviation", response.standard_deviation())
        first = response.sensitivity_indices()[0][0]
        print(f"  index of the constant part: {first.lower:.5f} to {first.upper:.5f}")
        sample = sampled_walls(200_000)
        centre = math.fsum(sample) / len(sample)
        spread = math.sqrt(math.fsum((v - centre) ** 2 for v in sample) / len(sample))
        error = spread / math.sqrt(len(sample))
        print(f"  sampled: {centre:.5f} +- {error:.0e}, {spread:.5f}")
        band_figure(output, response, sample)

        springs = certify_response(spring_rate, [Uniform(1.0, 2.0)] * 10)
        print(f"ten springs: converged {springs.converged}")
        shown("mean", springs.mean())
        nodes, weights = uniform_gauss_rule(20, 1.0, 2.0)
        exact = 5.0 * math.fsum(
            p * q / (1.0 / a + 1.0 / b)
            for a, p in zip(nodes, weights, strict=True)
            for b, q in zip(nodes, weights, strict=True)
        )
        print(f"  exact mean {exact:.7f}, inside: {exact in springs.mean()}")


if __name__ == "__main__":
    main()
