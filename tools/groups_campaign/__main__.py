"""Run the parts of the campaign and report.

References:
    [REF-UNCERTIS-REPORTING].

"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Callable, Sequence

from tools import groups_campaign
from tools.groups_campaign import (
    equations,
    fields,
    groups,
    integrals,
    keeping,
    laws,
    matrices,
    media,
    memory,
    operators,
    predictions,
    safety,
    shapes,
    steering,
    subspaces,
    symmetry,
)
from tools.groups_campaign._tally import Tally

SHOWN = 8

PARTS: dict[str, tuple[Callable[[random.Random, int], Tally], int]] = {
    "algebras": (groups.algebras, 200),
    "series": (groups.series, 1000),
    "maps": (groups.maps, 2000),
    "means": (groups.means, 500),
    "harmonic": (groups.harmonic, 40),
    "directions": (laws.directions, 100),
    "products": (laws.products, 2),
    "filters": (laws.filters, 200),
    "networks": (laws.networks, 500),
    "functions": (matrices.functions, 500),
    "actions": (matrices.actions, 500),
    "growth": (matrices.growth, 300),
    "koopman": (operators.koopman, 200),
    "rates": (operators.rates, 70),
    "densities": (operators.densities, 40),
    "carleman": (operators.carleman, 300),
    "equations": (equations.equations, 200),
    "reduction": (equations.reduction, 200),
    "integrals": (integrals.integrals, 120),
    "sets": (safety.sets, 150),
    "safety": (safety.safety, 100),
    "barriers": (safety.barriers, 100),
    "noise": (safety.noise, 30),
    "keeping": (keeping.keeping, 20),
    "sharpness": (keeping.sharpness, 1),
    "arrivals": (keeping.arrivals, 20),
    "fields": (fields.fields, 100),
    "conserved": (symmetry.conserved, 25),
    "models": (symmetry.models, 100),
    "predictions": (predictions.predictions, 300),
    "steering": (steering.steering, 100),
    "subspaces": (subspaces.subspaces, 50),
    "media": (media.media, 100),
    "memory": (memory.memory, 100),
    "topology": (shapes.topology, 200),
    "features": (shapes.features, 200),
    "regions": (shapes.regions, 60),
    "modes": (shapes.modes, 200),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the parts and report.

    References:
        [EQ-OPER-RES-001]. No equation is evaluated.

    """
    parser = argparse.ArgumentParser(
        description=str(groups_campaign.__doc__).split("\n", 1)[0]
    )
    parser.add_argument("--part", action="append", choices=sorted(PARTS))
    parser.add_argument("--count", type=int, help="problems per part")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args(argv)
    failed = False
    for name in options.part or PARTS:
        run, count = PARTS[name]
        start = time.perf_counter()
        tally = run(random.Random(f"{name}-{options.seed}"), options.count or count)
        print(
            f"{name}: {tally.checks} checks, {len(tally.violations)} violations, "
            f"{time.perf_counter() - start:.0f} s"
        )
        for key, number in sorted(tally.outcomes.items()):
            print(f"    {key}: {number}")
        for key, values in tally.numbers.items():
            values.sort()
            middle = values[len(values) // 2]
            print(
                f"    {key}: least {values[0]:.2e}, median {middle:.2e}, "
                f"largest {values[-1]:.2e} ({len(values)} numbers)"
            )
        for line in tally.violations[:SHOWN]:
            print(f"    VIOLATION {line}")
        failed = failed or bool(tally.violations)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
