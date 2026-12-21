"""Reproducible splits by independent unit, never by random rows.

Rows of a measurement file that share a day, an instrument or an orbit arc
are not independent, so a split must keep each such *unit* whole.
:func:`plan_unit_split` orders the distinct units by a seed derived from the
unit name through the library's seed lineage [EQ-MEAS-OBS-006], so the order
depends only on the root seed, the stage and the unit names, never on the
row order of the file or on a platform hash. The ordered units are cut into
named parts by exact largest-remainder rounding of the declared fractions.
The result is a :class:`~uncertis.measurement.data.dataset_manifest.SplitDeclaration`
with the units and a digest of every part; register it in the manifest
(``DatasetManifest.with_split``) before any fit. :func:`assign_rows` then
maps the rows of an ingested table to parts and refuses a unit that the
declaration does not contain, since a new unit means the registered split no
longer covers the data.

Experimental (unreleased; ADR-0355).

References:
    [REF-NIST-FIPS-180-4]. Equation [EQ-MEAS-OBS-006].

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core.seed_lineage import SeedLineage
from uncertis.measurement.data.dataset_csv import OK, IngestTable
from uncertis.measurement.data.dataset_manifest import SplitDeclaration

__all__ = ["assign_rows", "plan_unit_split", "table_units", "verify_split_plan"]


@_equation("EQ-MEAS-OBS-006")
@_scientific_method("uncertis.table_units", operation="measurement.data.unit_listing")
def table_units(table: IngestTable, unit_column: str) -> tuple[str, ...]:
    """Return the distinct units of a column, sorted.

    Args:
        table: Ingested table.
        unit_column: Column that names the independent unit.

    Returns:
        The distinct unit texts in sorted order.

    Raises:
        ValueError: If the column is unknown or a row has a missing or
            invalid unit; a row without a unit cannot be placed in a split.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """
    i = table.column_index(unit_column)
    units: set[str] = set()
    for row in table.rows:
        if row.states[i] != OK:
            raise ValueError(
                f"record {row.record}: the unit in column {unit_column!r} is "
                f"{row.states[i]}"
            )
        units.add(str(row.values[i]))
    return tuple(sorted(units))


@_equation("EQ-MEAS-OBS-006")
def _counts(fractions: Mapping[str, float], n: int) -> dict[str, int]:
    """Cut ``n`` units into integer part sizes by largest remainder.

    Args:
        fractions: Positive fractions summing to one.
        n: Number of units.

    Returns:
        Part sizes in declared order; ties go to the earlier part.

    Raises:
        ValueError: If a fraction is not positive, they do not sum to one,
            or some part would receive no unit.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """
    exact = {name: Fraction(repr(float(f))) for name, f in fractions.items()}
    if not exact or any(q <= 0 for q in exact.values()):
        raise ValueError("fractions must be positive")
    if sum(exact.values()) != 1:
        raise ValueError("fractions must sum to exactly one")
    quotas = {name: q * n for name, q in exact.items()}
    sizes = {name: int(q) for name, q in quotas.items()}  # floor: q >= 0
    spare = n - sum(sizes.values())
    order = sorted(
        quotas, key=lambda k: (-(quotas[k] - sizes[k]), list(quotas).index(k))
    )
    for name in order[:spare]:
        sizes[name] += 1
    empty = [name for name, size in sizes.items() if size == 0]
    if empty:
        raise ValueError(f"{n} units are too few: parts {empty} would be empty")
    return sizes


@_equation("EQ-MEAS-OBS-006")
@_scientific_method(
    "uncertis.plan_unit_split", operation="measurement.data.unit_split_planning"
)
def plan_unit_split(
    split_id: str,
    units: Iterable[str],
    fractions: Mapping[str, float],
    *,
    unit_column: str,
    root_seed: int,
    stage: str = "split",
) -> SplitDeclaration:
    """Plan a split of independent units into named parts.

    The result does not depend on the order in which the units are given:
    duplicates are merged and the units are ordered by their lineage seed
    (ties by name).

    Args:
        split_id: Identifier of the split in the manifest.
        units: Unit identifiers (for example the days of a campaign).
        fractions: Part name to fraction; positive, summing to exactly one
            in decimal arithmetic (``0.7`` and ``0.3``, not ``0.1 * 3``).
        unit_column: Name of the column that holds the unit.
        root_seed: Non-negative root seed of the lineage.
        stage: Lineage stage name; another stage gives another order.

    Returns:
        The declaration, ready for ``DatasetManifest.with_split``.

    Raises:
        ValueError: If a unit is empty, fractions are invalid, or there are
            too few units for every part to get at least one.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """
    distinct = sorted({str(u) for u in units})
    if not distinct or not all(distinct):
        raise ValueError("units must be nonempty text and at least one is needed")
    sizes = _counts(fractions, len(distinct))
    lineage = SeedLineage(root_seed, stage)
    ordered = sorted(distinct, key=lambda u: (lineage.seed(u), u))
    parts: list[tuple[str, tuple[str, ...]]] = []
    start = 0
    for name, size in sizes.items():
        parts.append((name, tuple(ordered[start : start + size])))
        start += size
    return SplitDeclaration(
        split_id,
        unit_column,
        root_seed,
        stage,
        tuple((n, float(f)) for n, f in fractions.items()),
        tuple(parts),
    )


@_equation("EQ-MEAS-OBS-006")
@_scientific_method(
    "uncertis.verify_split_plan", operation="measurement.data.unit_split_planning"
)
def verify_split_plan(declaration: SplitDeclaration) -> None:
    """Check that a declaration is what the planner gives for its inputs.

    The units, fractions, root seed and stage stored in the declaration are
    fed to :func:`plan_unit_split` again; a hand-edited assignment whose
    digests were recomputed is refused here.

    Args:
        declaration: A declaration read from a manifest.

    Raises:
        ValueError: If the recomputed parts differ from the declared ones.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """
    again = plan_unit_split(
        declaration.split_id,
        declaration.units(),
        dict(declaration.fractions),
        unit_column=declaration.unit_column,
        root_seed=declaration.root_seed,
        stage=declaration.stage,
    )
    if again.parts != declaration.parts:
        raise ValueError(
            f"split {declaration.split_id!r} is not reproduced by its seed "
            "and fractions"
        )


@_equation("EQ-MEAS-OBS-006")
@_scientific_method(
    "uncertis.assign_rows", operation="measurement.data.unit_split_assignment"
)
def assign_rows(
    table: IngestTable, declaration: SplitDeclaration
) -> dict[str, tuple[str, ...]]:
    """Assign the rows of a table to the parts of a declared split.

    Args:
        table: Ingested table.
        declaration: Split registered in the manifest of the table.

    Returns:
        Part name to the identifiers of its rows, in file order. A unit is
        never shared between parts.

    Raises:
        ValueError: If a row has a unit that the declaration does not
            contain, or a missing or invalid unit.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """
    i = table.column_index(declaration.unit_column)
    owner = declaration.part_of()
    out: dict[str, list[str]] = {name: [] for name, _ in declaration.parts}
    for row in table.rows:
        if row.states[i] != OK:
            raise ValueError(f"record {row.record}: the unit is {row.states[i]}")
        unit = str(row.values[i])
        if unit not in owner:
            raise ValueError(
                f"record {row.record}: unit {unit!r} is not in split "
                f"{declaration.split_id!r}; declare a new split instead of editing it"
            )
        out[owner[unit]].append(row.row_id)
    return {name: tuple(ids) for name, ids in out.items()}
