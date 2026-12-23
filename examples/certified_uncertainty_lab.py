"""Certified uncertainty laboratory: statements about probabilities that are proved.

Three questions are answered twice, once by sampling and once by enclosure. How does
the width of the statement fall with the effort? What happens when an input has no
distribution at all? What is the probability that an orbit with uncertain burn errors
arrives close to its target?

Definitions:
    ``g(X) <= t``: the event. ``X`` has independent components with known laws, or
        components that are only known to lie in an interval.
    ``[lower, upper]``: two numbers with the probability of the event between them.
    ``box``: a product of intervals of the inputs on which the model is a polynomial
        plus a proved interval.
    ``open``: the part of the width that more boxes would remove.

Assumptions:
    - The equations and the laws are taken as given. The proof covers the calculation
      with them, not their agreement with the world.
    - The orbit is planar, with one attracting body and an impulsive burn.

Equations:
    EQ-CERT-PROB-001: bounds of a probability from a division of the input space.
    EQ-CERT-PROB-002: the part of a box below a plane, computed with integers.
    EQ-CERT-MEAN-001: bounds of the mean from moments of the laws.
    EQ-VER-ODE-005: the final state of the orbit as polynomials in the burn errors.
    EQ-REL-FORM-002: first-order probability that the bounds are compared with.

Diagnostics:
    - The closed form of the first event lies between all bounds.
    - The first-order probability of the small event lies outside of its bounds, which
      proves its error.
    - For the interval input three sampled distributions lie inside the bounds.
    - A sample of integrated orbits agrees with the certified arrival probability.

Cost and error:
    - The bounds contain all rounding and truncation errors. With two inputs their
      width falls like the inverse square of the number of boxes.
    - The width of a 95 % interval from ``n`` runs falls like ``n^(-1/2)``, and in one
      of twenty studies such an interval misses the value.
    - The orbit needs about ten verified integrations of one to two seconds each.

References:
    REF-ENSZER-ETAL-2011: probability bounds with Taylor models.
    REF-MAKINO-BERZ-1999: Taylor models.
    REF-HASOFER-LIND-1974: reliability index.

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from uncertis.engineering.reliability import ModelLimitState, form_hlrf
from uncertis.numerics.verified import verified_flow_map
from uncertis.stats.distributions import Normal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.propagation import certify_mean, certify_probability
from uncertis.visualization import save_figure
from uncertis.visualization.theme import (
    active_palette,
    axis_labels,
    band,
    direct_labels,
    line,
    new_axes,
    themed,
    title_block,
)

# Root seed of every sampled comparison.
SEED = 2026
STANDARD = [Normal(0.0, 1.0), Normal(0.0, 1.0)]


def small_event(u: Sequence[Any]) -> Any:
    """Return a safety margin with a curved boundary.

    References:
        [EQ-CERT-PROB-001]; a teaching example.

    """
    return 4.0 - (u[0] + u[1]) / math.sqrt(2.0) + 0.1 * (u[0] - u[1]) ** 2


def gravity(time: Any, state: Sequence[Any]) -> list[Any]:
    """Return the slopes of a planar orbit around one body.

    References:
        [EQ-VER-ODE-005]. Units with one radius and one radian per time.

    """
    x, y, u, v = state
    pull = (x * x + y * y) ** -1.5
    return [u, v, -x * pull, -y * pull]


def squared_miss(error: Sequence[Any]) -> Any:
    """Return the squared distance from the target after half a revolution.

    References:
        [EQ-VER-ODE-005]. The burn errors are Taylor models.

    """
    start = [1.0, 0.0, error[0], 1.0 + error[1]]
    x, y, _, _ = verified_flow_map(gravity, start, math.pi, tolerance=1e-9).models
    return (x + 1.0) ** 2 + y**2


def sampled_miss(error: Sequence[float], steps: int = 60) -> float:
    """Return the squared distance from an ordinary integration.

    References:
        [EQ-VER-ODE-005]. The classical method of order four.

    """
    state = [1.0, 0.0, error[0], 1.0 + error[1]]
    h = math.pi / steps
    for _ in range(steps):
        a = gravity(0.0, state)
        b = gravity(0.0, [s + 0.5 * h * k for s, k in zip(state, a, strict=True)])
        c = gravity(0.0, [s + 0.5 * h * k for s, k in zip(state, b, strict=True)])
        d = gravity(0.0, [s + h * k for s, k in zip(state, c, strict=True)])
        state = [
            s + h * (p + 2.0 * q + 2.0 * r + w) / 6.0
            for s, p, q, r, w in zip(state, a, b, c, d, strict=True)
        ]
    return float((state[0] + 1.0) ** 2 + state[1] ** 2)


@themed
def effort_figure(output: Path) -> None:
    """Compare the width of both kinds of statement for an event with a closed form.

    References:
        [EQ-CERT-PROB-001], [EQ-CERT-PROB-002], [REF-MATPLOTLIB].

    """
    exact = 1.0 - math.exp(-1.0)
    boxes, widths = [], []
    for tolerance in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5):
        found = certify_probability(
            lambda x: x[0] ** 2 + x[1] ** 2, STANDARD, 2.0, tolerance=tolerance
        )
        assert found.lower <= exact <= found.upper
        boxes.append(float(found.boxes))
        widths.append(found.width)
    print(f"closed form {exact:.6f}, last bounds of the width {widths[-1]:.1e}")
    runs = [10.0**k for k in (2, 3, 4, 5, 6)]
    sampled = [2.0 * 1.96 * math.sqrt(exact * (1.0 - exact) / n) for n in runs]
    axes = new_axes(figsize=(7.2, 4.4))
    palette = active_palette()
    line(axes, runs, sampled, color=palette.series[1])
    line(axes, boxes, widths, color=palette.series[0])
    axes.plot(boxes, widths, "o", color=palette.series[0], markersize=5)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axis_labels(axes, "Model runs, or boxes", "Width of the statement")
    title_block(
        axes,
        "A proof gains two digits where sampling gains half a digit",
        "Probability of a sum of two squares; gain for ten times the effort",
    )
    direct_labels(
        axes,
        [
            (runs[-1], sampled[-1], "95 % interval", palette.series[1]),
            (boxes[-1], widths[-1], "proved bounds", palette.series[0]),
        ],
    )
    save_figure(axes.figure, output / "certified-effort.png")
    axes.figure.clear()


@themed
def interval_figure(output: Path) -> None:
    """Bound a distribution function when a parameter has no distribution.

    References:
        [EQ-CERT-PROB-001], [REF-MATPLOTLIB].

    """

    def response(x: Sequence[Any]) -> Any:
        """Return a response with an unknown gain.

        References:
            [EQ-CERT-PROB-001]; a teaching example.

        """
        return x[2] * (x[0] + 0.3 * x[1] ** 2)

    gain = (0.8, 1.2)
    levels = [-2.0 + 0.25 * k for k in range(21)]
    lower, upper = [], []
    for level in levels:
        found = certify_probability(response, [*STANDARD, gain], level, tolerance=5e-3)
        lower.append(found.lower)
        upper.append(found.upper)
    stream = random.Random(SEED)
    sample = [(stream.gauss(0.0, 1.0), stream.gauss(0.0, 1.0)) for _ in range(20_000)]
    axes = new_axes(figsize=(7.2, 4.4))
    palette = active_palette()
    band(axes, levels, lower, upper, color=palette.series[0])
    line(axes, levels, lower, color=palette.series[0])
    line(axes, levels, upper, color=palette.series[0], label="proved bounds")
    for index, value in enumerate((0.8, 1.0, 1.2)):
        share = [
            sum(response((a, b, value)) <= level for a, b in sample) / len(sample)
            for level in levels
        ]
        inside = all(
            low - 0.01 <= s <= high + 0.01
            for low, s, high in zip(lower, share, upper, strict=True)
        )
        print(f"gain {value}: sampled distribution inside the bounds: {inside}")
        line(
            axes,
            levels,
            share,
            color=palette.muted,
            width=1.0,
            label="sampled, three fixed gains" if index == 0 else None,
        )
    axis_labels(axes, "Response", "Probability of a smaller response")
    title_block(
        axes,
        "An unknown gain gives a band, not a curve",
        "The gain lies between 0.8 and 1.2 and may change from case to case",
    )
    axes.legend(loc="lower right", frameon=False)
    save_figure(axes.figure, output / "certified-interval-input.png")
    axes.figure.clear()


def main() -> None:
    """Run the three comparisons and write the figures.

    References:
        [EQ-CERT-PROB-001], [EQ-CERT-MEAN-001], [EQ-REL-FORM-002],
        [REF-ENSZER-ETAL-2011], [REF-HASOFER-LIND-1974].

    """
    output = Path(__file__).parent / "generated"
    effort_figure(output)

    small = certify_probability(small_event, STANDARD, tolerance=1e-7)
    model = ProbabilisticModel(
        JointInput.independent(
            RandomInput("u1", STANDARD[0]), RandomInput("u2", STANDARD[1])
        ),
        lambda x: {"margin": float(small_event((x["u1"], x["u2"])))},
        (QuantityOfInterest("margin", "safety margin", "1"),),
        name="curved-margin",
    )
    form = form_hlrf(ModelLimitState(model, "margin", 0.0, failure="below"))
    print(
        f"small event: {small.lower:.3e} <= P <= {small.upper:.3e}, "
        f"first order {form.probability:.3e}, inside: {form.probability in small}"
    )
    mean = certify_mean(lambda x: (x[0] + 0.3 * x[1] ** 2) ** 2, STANDARD)
    print(f"mean square {mean.lower:.8f} to {mean.upper:.8f}, exact 1.27")
    interval_figure(output)

    burn = [Normal(0.0, 0.002), Normal(0.0, 0.002)]
    arrival = certify_probability(squared_miss, burn, 0.012**2, tolerance=2e-3)
    stream = random.Random(SEED + 1)
    count = 16_000
    hits = sum(
        sampled_miss((stream.gauss(0.0, 0.002), stream.gauss(0.0, 0.002))) <= 0.012**2
        for _ in range(count)
    )
    error = math.sqrt(arrival.lower * (1.0 - arrival.lower) / count)
    print(
        f"arrival: {arrival.lower:.4f} <= P <= {arrival.upper:.4f} from "
        f"{arrival.models} verified integrations; sampled {hits / count:.4f} "
        f"+- {error:.4f}"
    )


if __name__ == "__main__":
    main()
