"""Figures of the measurement and calibration guide.

One exact computation, no sampling: the bias of one quantized reading of a
constant input, against the standard deviation of the input noise, for two
inputs (0.3 and 0.1 step above a code). The mean of any number of readings
keeps this bias, so the figure shows when averaging can and cannot remove
quantization error. The facts are the numbers the caption in the guide
quotes; they match fixture FX-04-QUANT-AVERAGING.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB], [EQ-MEAS-INST-002].

"""

from __future__ import annotations

from typing import Any

from uncertis.measurement import Quantizer
from uncertis.visualization import theme

from . import GuideFigure

WIDE = (7.6, 4.4)


def _bias_curve(offset: float, sds: list[float]) -> list[float]:
    """Return the bias of one quantized reading of ``offset`` for each noise SD.

    References:
        [EQ-MEAS-INST-002].

    """
    q = Quantizer(1.0)
    return [q.reading_moments(offset, sd).bias for sd in sds]


def _quantization_bias() -> tuple[Any, dict[str, str]]:
    """Draw the bias of averaged quantized readings against the input noise.

    References:
        [EQ-MEAS-INST-002].

    """
    sds = [i / 100 for i in range(0, 121)]
    high = _bias_curve(0.3, sds)
    low = _bias_curve(0.1, sds)
    q = Quantizer(1.0)
    facts = {
        "bias_zero": f"{q.reading_moments(0.3, 0.0).bias:.1f}",
        "bias_tenth": f"{q.reading_moments(0.3, 0.1).bias:.3f}",
        "bias_half": f"{q.reading_moments(0.3, 0.5).bias:.4f}",
        "bias_one": f"{abs(q.reading_moments(0.3, 1.0).bias):.0e}",
    }
    axes = theme.new_axes(figsize=WIDE)
    main = theme.role_colour("observed")
    context = theme.role_colour("model")
    theme.reference_line(axes, y=0.0, label="no bias", entity="truth")
    theme.line(axes, sds, high, color=main)
    theme.line(axes, sds, low, color=context, width=1.4)
    axes.set_xlim(0.0, 1.2)
    axes.set_ylim(-0.32, 0.03)
    # Labels sit at the level of each flat start, right of the steep rise,
    # where no line passes.
    axes.text(0.13, high[0], "input 0.3 step above a code", color=main, va="center")
    axes.text(0.35, low[0], "input 0.1 step above a code", color=context, va="center")
    theme.axis_labels(
        axes,
        "Standard deviation of the input noise (steps)",
        "Bias of the mean reading (steps)",
    )
    theme.title_block(
        axes,
        "Averaging removes quantization bias only once the noise\n"
        "reaches about half a step",
        "Exact bias of one rounded reading of a constant input; "
        "the mean of n readings keeps it",
    )
    return axes.figure, facts


FIGURES = [
    GuideFigure(
        name="measurement-quantization-bias",
        guide="measurement-and-calibration",
        alt=(
            "Bias of the mean of rounded readings against the standard deviation "
            "of the input noise, for constant inputs 0.3 and 0.1 step above a code"
        ),
        draw=_quantization_bias,
    ),
]
