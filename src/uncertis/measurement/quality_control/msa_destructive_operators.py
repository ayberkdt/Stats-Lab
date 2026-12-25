"""Operators in a destructive gauge layout.

Each part is read once and destroyed, so a part can be read by one operator
only. The layout crosses operators with batches and nests parts in batches:
``o`` operators each read ``n`` different parts of each of ``b`` batches,

``y_ijk = mu + O_i + B_j + (OB)_ij + w_ijk``,

where ``w_ijk`` is the part-to-part variation inside a batch plus the
repeatability. The two enter only through their sum ``sigma_w^2``, so the
mean squares estimate the operator, batch and operator-by-batch components
and the within sum; the part and repeatability components are separated only
when a separate repeated study of the same gauge supplies the repeatability.
Without it they are bounded, never estimated.

References:
    [EQ-MEAS-MSA-043], [EQ-MEAS-MSA-044], [REF-SEARLE-CASELLA-MCCULLOCH-1992].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import seeded_generator

__all__ = [
    "DestructiveOperatorStudy",
    "DestructiveOperatorSimulation",
    "destructive_operator_study",
    "simulate_destructive_operator_study",
]


@dataclass(frozen=True)
class DestructiveOperatorStudy:
    """ANOVA of operators crossed with batches in a destructive layout.

    Attributes:
        operators: Number of operators ``o``.
        batches: Number of batches ``b``.
        parts_per_cell: Parts ``n`` read by each operator in each batch.
        mean_squares: ``"O"``, ``"B"``, ``"OB"`` and ``"W"`` mean squares.
        degrees_of_freedom: ``o - 1``, ``b - 1``, ``(o - 1)(b - 1)`` and
            ``o b (n - 1)``.
        components: Moment estimates (unconstrained, negative values are
            reported as computed): ``"operator"``, ``"batch"``,
            ``"interaction"`` and ``"within"`` (part plus repeatability).
        total: Sum of the four estimated quantities, the variance of one
            reading.
        part: ``MS_W - MS_R`` when a repeated study was supplied, else
            ``None``.
        repeatability: ``MS_R`` when a repeated study was supplied, else
            ``None``.
        repeatability_bound: ``(0, max(within, 0))`` when no repeated study
            was supplied, else ``None``.
        identifiable: Whether part and repeatability are separated.
        grand_mean: Mean of all readings.

    References:
        [EQ-MEAS-MSA-043], [EQ-MEAS-MSA-044].

    """

    operators: int
    batches: int
    parts_per_cell: int
    mean_squares: dict[str, float]
    degrees_of_freedom: dict[str, int]
    components: dict[str, float]
    total: float
    part: float | None
    repeatability: float | None
    repeatability_bound: tuple[float, float] | None
    identifiable: bool
    grand_mean: float

    @_equation("EQ-MEAS-MSA-043")
    @_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
    def expected_mean_squares(
        self,
        operator: float,
        batch: float,
        interaction: float,
        part: float,
        repeatability: float,
    ) -> dict[str, float]:
        """Return the expected mean squares for given variance components.

        The part and repeatability variances enter only through their sum.

        Args:
            operator: ``sigma_O^2``.
            batch: ``sigma_B^2``.
            interaction: ``sigma_OB^2``.
            part: Part-to-part variance inside a batch.
            repeatability: ``sigma_e^2``.

        Returns:
            ``E(MS_W) = sigma_w^2``, ``E(MS_OB) = sigma_w^2 + n sigma_OB^2``,
            ``E(MS_O) = E(MS_OB) + n b sigma_O^2`` and
            ``E(MS_B) = E(MS_OB) + n o sigma_B^2``.

        Equation:
            [EQ-MEAS-MSA-043].

        References:
            [REF-SEARLE-CASELLA-MCCULLOCH-1992] (not read for this record).

        """
        n, o, b = self.parts_per_cell, self.operators, self.batches
        within = part + repeatability
        ob = within + n * interaction
        return {
            "W": within,
            "OB": ob,
            "O": ob + n * b * operator,
            "B": ob + n * o * batch,
        }


@_equation("EQ-MEAS-MSA-043")
@_equation("EQ-MEAS-MSA-044")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.destructive_operator_study",
    operation="measurement.quality_control.destructive_variance_components",
)
def destructive_operator_study(
    y: Sequence[Sequence[Sequence[float]]],
    *,
    repeated_mean_square: float | None = None,
    repeated_dof: int | None = None,
) -> DestructiveOperatorStudy:
    """Fit operators crossed with batches in a destructive layout by ANOVA.

    The moment estimators, derived here, are
    ``sigma_O^2 = (MS_O - MS_OB) / (n b)``,
    ``sigma_B^2 = (MS_B - MS_OB) / (n o)``,
    ``sigma_OB^2 = (MS_OB - MS_W) / n`` and ``sigma_w^2 = MS_W``. With a
    repeated study of the same gauge (``MS_R``), ``sigma_e^2 = MS_R`` and
    the part variance is ``MS_W - MS_R``.

    Args:
        y: ``y[i][j][k]``: operator ``i``, batch ``j``, part ``k`` of that
            operator in that batch; balanced, at least two operators,
            two batches and two parts per cell.
        repeated_mean_square: Mean square of a separate repeated study of the
            gauge on a stable reference, or ``None``.
        repeated_dof: Its degrees of freedom (required with the mean square).

    Returns:
        The ANOVA table, the components and the identification status.

    Raises:
        ValueError: If the array is ragged, too small or not finite, or the
            repeated study is incomplete or not positive.

    Equation:
        [EQ-MEAS-MSA-043], [EQ-MEAS-MSA-044].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992] (not read for this record).

    """
    o = len(y)
    if o < 2:
        raise ValueError("a destructive study needs at least two operators")
    b = len(y[0])
    if b < 2:
        raise ValueError("a destructive study needs at least two batches")
    n = len(y[0][0])
    if n < 2:
        raise ValueError("a destructive study needs at least two parts per cell")
    for op in y:
        if len(op) != b or any(len(cell) != n for cell in op):
            raise ValueError("the study must be balanced")
    data = [
        [[require_finite_real(v, name="reading") for v in cell] for cell in op]
        for op in y
    ]
    cell = [[math.fsum(c) / n for c in op] for op in data]
    op_mean = [math.fsum(row) / b for row in cell]
    batch_mean = [math.fsum(cell[i][j] for i in range(o)) / o for j in range(b)]
    grand = math.fsum(op_mean) / o
    ss_o = n * b * math.fsum((m - grand) ** 2 for m in op_mean)
    ss_b = n * o * math.fsum((m - grand) ** 2 for m in batch_mean)
    ss_ob = n * math.fsum(
        (cell[i][j] - op_mean[i] - batch_mean[j] + grand) ** 2
        for i in range(o)
        for j in range(b)
    )
    ss_w = math.fsum(
        (v - cell[i][j]) ** 2 for i in range(o) for j in range(b) for v in data[i][j]
    )
    df = {"O": o - 1, "B": b - 1, "OB": (o - 1) * (b - 1), "W": o * b * (n - 1)}
    ms = {"O": ss_o / df["O"], "B": ss_b / df["B"], "OB": ss_ob / df["OB"]}
    ms["W"] = ss_w / df["W"]
    comps = {
        "operator": (ms["O"] - ms["OB"]) / (n * b),
        "batch": (ms["B"] - ms["OB"]) / (n * o),
        "interaction": (ms["OB"] - ms["W"]) / n,
        "within": ms["W"],
    }
    part: float | None = None
    rep: float | None = None
    bound: tuple[float, float] | None = (0.0, max(ms["W"], 0.0))
    if (repeated_mean_square is None) != (repeated_dof is None):
        raise ValueError("give both the repeated mean square and its dof, or neither")
    if repeated_mean_square is not None and repeated_dof is not None:
        rep = require_finite_real(repeated_mean_square, name="repeated_mean_square")
        if rep <= 0.0 or not repeated_dof >= 1:
            raise ValueError("the repeated study needs a positive mean square and dof")
        part = ms["W"] - rep
        bound = None
    return DestructiveOperatorStudy(
        operators=o,
        batches=b,
        parts_per_cell=n,
        mean_squares=ms,
        degrees_of_freedom=df,
        components=comps,
        total=math.fsum(comps.values()),
        part=part,
        repeatability=rep,
        repeatability_bound=bound,
        identifiable=rep is not None,
        grand_mean=grand,
    )


@dataclass(frozen=True)
class DestructiveOperatorSimulation:
    """Seeded mean of the moment estimators of a destructive layout.

    Attributes:
        truth: True ``operator``, ``batch``, ``interaction`` and ``within``.
        replications: Data sets simulated.
        mean: Mean of each estimator.
        bias_se: Monte Carlo standard error of each mean.
        seed: Seed of the generator.

    References:
        [EQ-MEAS-MSA-044].

    """

    truth: dict[str, float]
    replications: int
    mean: dict[str, float]
    bias_se: dict[str, float]
    seed: int


@_equation("EQ-MEAS-MSA-044")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.simulate_destructive_operator_study",
    operation="measurement.gauge.estimator_simulation",
)
def simulate_destructive_operator_study(
    operators: int,
    batches: int,
    parts: int,
    *,
    operator: float,
    batch: float,
    interaction: float,
    part: float,
    repeatability: float,
    replications: int = 500,
    seed: int = 1,
) -> DestructiveOperatorSimulation:
    """Simulate the destructive layout and average the moment estimators.

    Part and repeatability are drawn as separate normal effects of each
    reading and added; only their sum can matter to the estimators.

    Args:
        operators: Number of operators ``o``.
        batches: Number of batches ``b``.
        parts: Parts per operator and batch ``n``.
        operator: ``sigma_O^2``.
        batch: ``sigma_B^2``.
        interaction: ``sigma_OB^2``.
        part: Part-to-part variance inside a batch.
        repeatability: ``sigma_e^2``.
        replications: Number of simulated data sets.
        seed: Seed of ``random.Random``.

    Returns:
        The mean of each estimator with its standard error.

    Raises:
        ValueError: If a variance is negative or the counts are too small.

    Equation:
        [EQ-MEAS-MSA-044].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992] (not read for this record).

    """
    if replications < 2:
        raise ValueError("replications must be at least 2")
    var = [operator, batch, interaction, part, repeatability]
    if any(v < 0.0 for v in var):
        raise ValueError("variances must be non-negative")
    sd = [math.sqrt(v) for v in var]
    rng = seeded_generator(seed)
    keys = ("operator", "batch", "interaction", "within")
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(replications):
        eo = [rng.gauss(0.0, sd[0]) for _ in range(operators)]
        eb = [rng.gauss(0.0, sd[1]) for _ in range(batches)]
        y = []
        for i in range(operators):
            row = []
            for j in range(batches):
                shared = 5.0 + eo[i] + eb[j] + rng.gauss(0.0, sd[2])
                row.append(
                    [
                        shared + rng.gauss(0.0, sd[3]) + rng.gauss(0.0, sd[4])
                        for _ in range(parts)
                    ]
                )
            y.append(row)
        fit = destructive_operator_study(y)
        for k in keys:
            draws[k].append(fit.components[k])
    truth = {
        "operator": operator,
        "batch": batch,
        "interaction": interaction,
        "within": part + repeatability,
    }
    mean = {k: math.fsum(v) / replications for k, v in draws.items()}
    se = {
        k: math.sqrt(
            math.fsum((x - mean[k]) ** 2 for x in v) / (replications - 1) / replications
        )
        for k, v in draws.items()
    }
    return DestructiveOperatorSimulation(truth, replications, mean, se, seed)
