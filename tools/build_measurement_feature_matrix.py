"""Generate ``docs/research/measurement-feature-matrix.md``.

The matrix maps every work package of the measurement roadmap to what the
repository contains for it: status, decision record, test files, fixtures
covered and still uncited, the modules and public names the progress ledger
points to, and the open items the ledger lists. Nothing is typed twice: the
rows come from ``docs/research/measurement-expansion-progress.md``, the
fixtures from ``docs/research/measurement-roadmap/data/fixtures.json`` and
the public names from the imported modules (``__all__`` when defined,
otherwise the public names the module defines). A reference that cannot be
resolved (a missing test file, an unknown fixture, a module or name that does
not import) stops the build with ``ValueError`` instead of producing a table
that looks complete.

Run from the repository root::

    PYTHONPATH=src python tools/build_measurement_feature_matrix.py

``tests/test_measurement_protocols.py`` fails when the committed file is
stale.
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs" / "research" / "measurement-expansion-progress.md"
FIXTURES = ROOT / "docs" / "research" / "measurement-roadmap" / "data" / "fixtures.json"
TARGET = ROOT / "docs" / "research" / "measurement-feature-matrix.md"

_TEST = re.compile(r"tests/[A-Za-z0-9_]+\.py")
_FIXTURE = re.compile(r"FX-\d\d-[A-Z0-9]+(?:-[A-Z0-9]+)*")
_TOKEN = re.compile(r"`([a-z_]+(?:\.[A-Za-z_][A-Za-z0-9_]*)+)`")


@dataclass(frozen=True)
class Row:
    """One row of the progress ledger.

    Attributes:
        key: Work package number (``"01"``) or ``"S0"`` for the slice.
        title: Package name as written in the ledger.
        priority: Priority column.
        decision: Decision record column.
        status: Status column.
        evidence: Evidence column, unchanged.

    References:
        Project documentation tooling. No equation is evaluated.

    """

    key: str
    title: str
    priority: str
    decision: str
    status: str
    evidence: str


def parse_ledger(text: str) -> tuple[Row, ...]:
    """Return the table rows of the progress ledger.

    Args:
        text: Content of the ledger file.

    Returns:
        The rows in table order.

    Raises:
        ValueError: If no row is found or a package key repeats.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    rows: list[Row] = []
    for line in text.replace("\r\n", "\n").splitlines():
        if not line.startswith("| ") or not line.endswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split(" | ", 4)]
        if len(cells) != 5 or cells[0] == "Package" or set(cells[0]) <= set("-|"):
            continue
        number = re.match(r"(\d\d) ", cells[0])
        key = number.group(1) if number else "S0"
        rows.append(Row(key, *cells))
    if not rows:
        raise ValueError("no ledger rows found")
    keys = [row.key for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate package keys: {keys}")
    return tuple(rows)


def load_fixtures() -> dict[str, str]:
    """Return the fixture identifiers mapped to their work package.

    Returns:
        ``{"FX-02-SHARED-REF": "02", ...}``.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    return {item["id"]: str(item["wp"]) for item in data["fixtures"]}


def _public_names(module: ModuleType) -> tuple[str, ...]:
    """Return the public names of a module, sorted case-insensitively.

    Args:
        module: Imported module.

    Returns:
        ``__all__`` when present, otherwise the classes and functions the
        module defines itself whose names do not start with an underscore.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    declared = getattr(module, "__all__", None)
    if declared is not None:
        return tuple(sorted(declared, key=str.lower))
    names = [
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and (inspect.isclass(value) or inspect.isfunction(value))
        and getattr(value, "__module__", None) == module.__name__
    ]
    return tuple(sorted(names, key=str.lower))


def _packages() -> frozenset[str]:
    """Return the names of the top-level ``uncertis`` subpackages.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    import uncertis

    return frozenset(
        info.name for info in pkgutil.iter_modules(uncertis.__path__) if info.ispkg
    )


def resolve_targets(
    evidence: str,
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Resolve the dotted code references of an evidence cell.

    Args:
        evidence: Evidence text of one ledger row.

    Returns:
        Modules (dotted name relative to ``uncertis``) mapped to their
        public names, and the references that name a single object inside a
        module (``"uq.SourceGraph"``).

    Raises:
        ValueError: If a reference starts with a ``uncertis`` subpackage and
            resolves to neither a module nor an attribute of one.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    packages = _packages()
    modules: dict[str, tuple[str, ...]] = {}
    objects: list[str] = []
    for token in dict.fromkeys(_TOKEN.findall(evidence)):
        if token.split(".")[0] not in packages:
            continue
        try:
            module = importlib.import_module(f"uncertis.{token}")
        except ModuleNotFoundError:
            parent, _, name = token.rpartition(".")
            try:
                owner = importlib.import_module(f"uncertis.{parent}")
            except ModuleNotFoundError as error:
                raise ValueError(f"cannot resolve `{token}`") from error
            if not hasattr(owner, name):
                raise ValueError(f"cannot resolve `{token}`") from None
            objects.append(token)
        else:
            modules[token] = _public_names(module)
    return modules, tuple(objects)


def _open_items(evidence: str) -> str:
    """Return the trailing clause that ends with ``not started``.

    Args:
        evidence: Evidence text of one ledger row.

    Returns:
        The clause after the last semicolon, or an empty string.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    text = evidence.strip()
    if not text.endswith("not started"):
        return ""
    return text.rsplit("; ", 1)[-1][: -len(" not started")].strip()


def render() -> str:
    """Return the Markdown feature matrix.

    Returns:
        The document text with LF line endings.

    Raises:
        ValueError: If a test file, fixture, module or name cited by the
            ledger does not exist.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    rows = parse_ledger(LEDGER.read_text(encoding="utf-8"))
    fixtures = load_fixtures()
    summary = [
        "| Package | Priority | Decision | Status | Fixtures covered | Tests | "
        "Modules |",
        "|---|---|---|---|---|---|---|",
    ]
    details: list[str] = []
    for row in rows:
        tests = tuple(dict.fromkeys(_TEST.findall(row.evidence)))
        for test in tests:
            if not (ROOT / test).is_file():
                raise ValueError(f"{row.key}: missing test file {test}")
        cited = tuple(dict.fromkeys(_FIXTURE.findall(row.evidence)))
        unknown = [fx for fx in cited if fx not in fixtures]
        if unknown:
            raise ValueError(f"{row.key}: unknown fixtures {unknown}")
        own = sorted(fx for fx, wp in fixtures.items() if wp == row.key)
        covered = [fx for fx in own if fx in cited]
        outside = [fx for fx in cited if fixtures[fx] != row.key]
        modules, objects = resolve_targets(row.evidence)
        label = f"{len(covered)} of {len(own)}" if own else "none defined"
        summary.append(
            f"| {row.title} | {row.priority} | {row.decision} | {row.status} | "
            f"{label} | {len(tests)} | {len(modules) + len(objects)} |"
        )
        details.append(f"### {row.title}\n")
        details.append(
            f"- Status: {row.status}; priority {row.priority}; "
            f"decision record {row.decision}."
        )
        details.append(
            "- Tests: "
            + (", ".join(f"`{t}`" for t in tests) if tests else "none cited")
        )
        details.append(
            "- Fixtures covered: "
            + (", ".join(f"`{fx}`" for fx in covered) if covered else "none")
        )
        if outside:
            details.append(
                "- Fixtures of other packages exercised: "
                + ", ".join(f"`{fx}`" for fx in outside)
            )
        missing = [fx for fx in own if fx not in cited]
        if missing:
            details.append(
                "- Fixtures not yet cited: " + ", ".join(f"`{fx}`" for fx in missing)
            )
        for dotted, names in modules.items():
            listed = ", ".join(f"`{n}`" for n in names) if names else "none"
            details.append(f"- `uncertis.{dotted}` ({len(names)} public): {listed}")
        if objects:
            details.append(
                "- Named objects: " + ", ".join(f"`uncertis.{o}`" for o in objects)
            )
        open_items = _open_items(row.evidence)
        details.append(
            f"- Not started: {open_items}" if open_items else "- Not started: -"
        )
        details.append("")
    header = (
        "# Measurement feature matrix\n\n"
        "Generated by `tools/build_measurement_feature_matrix.py` from "
        "[the progress ledger](measurement-expansion-progress.md), the "
        "fixture file of the [measurement roadmap]"
        "(measurement-roadmap/00_START_HERE.md) and the public names of the "
        "imported modules. Do not edit by hand: change the ledger and rerun "
        "the tool. A module row lists the names the module exports; a name "
        "listed under a package, not a module, is cited as an object.\n"
    )
    return (
        header
        + "\n## Summary\n\n"
        + "\n".join(summary)
        + "\n\n## Packages\n\n"
        + "\n".join(details).rstrip()
        + "\n"
    )


def main() -> None:
    """Write ``docs/research/measurement-feature-matrix.md``.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    TARGET.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    sys.exit(main())
