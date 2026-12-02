"""Contract test: every roadmap fixture is exercised by a repository test.

Work package 17 (``17_VALIDATION_RELEASE.md``, "Fixture discipline") requires
that every number taken from the oracle catalogue names its fixture ID in the
test, and that a fixture whose note describes a trap is exercised on that
trap. This module reads ``docs/research/measurement-roadmap/data/fixtures.json``
and checks, by text and by syntax tree, that

* every fixture ID appears in at least one other test file (in a name, a
  docstring or a comment);
* every ``FX-..`` identifier used in a test exists in the catalogue (no
  invented IDs);
* the tests of the five trap fixtures reference the trap itself.

The module never imports the roadmap code or scipy. A fixture without a test
is an open item of the progress ledger; known open items are listed in
``OPEN_ITEMS`` (empty today) and the check fails if any other fixture loses
its test.
"""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FIXTURES = (
    TESTS.parent
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "fixtures.json"
)
ID_PATTERN = re.compile(r"FX-[0-9]{2}-[A-Z0-9]+(?:-[A-Z0-9]+)*")

#: Fixtures that have no repository test yet. Each is an open item of the
#: progress ledger; removing an entry here is the evidence that a test now
#: exists (the contract test reports an entry that has become covered).
OPEN_ITEMS: frozenset[str] = frozenset()

#: Trap fixtures of 17 "Fixture discipline": fixture ID, the trap, and the
#: regular expressions that the source of its tests must all match.
TRAPS = (
    (
        "FX-05-YORK-PEARSON",
        "both York standard-error conventions",
        (
            r"standard_error_convention",
            r"scaled_covariance",
            r"0\.057985",
            r"0\.0706203",
        ),
    ),
    (
        "FX-06-GRR-BALANCED",
        "raw negative variance component",
        (r"negative_components", r"-0\.0007916666667", r"truncation"),
    ),
    (
        "FX-05-INVERSE",
        "first-order gap in inverse prediction",
        (r"relative_gap", r"monte_carlo_draws", r"0\.1368393218"),
    ),
    (
        "FX-05-LOD-POISSON",
        "anti-conservative normal rule at Poisson background mean 4",
        (
            r"poisson_critical_count\(4\.0",
            r"normal_rule_false_positive",
            r"0\.05113361579",
            r"assertGreater\(\w+\.normal_rule_false_positive, 0\.05\)",
        ),
    ),
    (
        "FX-09-PAIRWISE-NONPSD",
        "non-PSD pairwise matrix",
        (r"positive_semidefinite", r"assertFalse", r"-1\.0"),
    ),
)


def load_fixture_ids() -> list[str]:
    """Return the fixture IDs of the roadmap catalogue.

    Returns:
        IDs in catalogue order.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    document = json.loads(FIXTURES.read_text(encoding="utf-8"))
    return [item["id"] for item in document["fixtures"]]


def covering_files() -> list[Path]:
    """Return the test files that may cover a fixture (this module excluded).

    Returns:
        Sorted paths of ``tests/**/*.py`` other than this file.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    return sorted(p for p in TESTS.rglob("*.py") if p != Path(__file__).resolve())


def ids_by_file() -> dict[Path, set[str]]:
    """Return, per test file, the fixture-like identifiers it mentions.

    Returns:
        Mapping of path to the set of ``FX-..`` strings found in its text.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    found: dict[Path, set[str]] = {}
    for path in covering_files():
        text = path.read_text(encoding="utf-8")
        found[path] = set(ID_PATTERN.findall(text))
    return found


def trap_sources(fixture_id: str) -> str:
    """Return the source of every test that names a fixture.

    A function or method counts when its name (with underscores read as
    hyphens) or its docstring contains the fixture ID.

    Args:
        fixture_id: Fixture ID such as ``"FX-05-INVERSE"``.

    Returns:
        The concatenated source segments; empty when no test names it.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    needle = fixture_id.lower().replace("-", "_")
    parts: list[str] = []
    for path in covering_files():
        text = path.read_text(encoding="utf-8")
        if fixture_id not in text and needle not in text.lower():
            continue
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            doc = ast.get_docstring(node) or ""
            if fixture_id in doc or needle in node.name.lower():
                segment = ast.get_source_segment(text, node)
                if segment:
                    parts.append(segment)
    return "\n".join(parts)


class FixtureCoverageTests(unittest.TestCase):
    """Every catalogue fixture has a test and no test invents a fixture."""

    def test_every_fixture_id_appears_in_a_test(self) -> None:
        """Each ID of fixtures.json is named in at least one test file."""
        catalogue = load_fixture_ids()
        self.assertEqual(len(catalogue), len(set(catalogue)), "duplicate IDs")
        mentioned = set().union(*ids_by_file().values())
        uncovered = sorted(set(catalogue) - mentioned)
        covered = len(catalogue) - len(uncovered)
        report = (
            f"fixture coverage {covered}/{len(catalogue)}; "
            f"without a test: {uncovered}; known open items: {sorted(OPEN_ITEMS)}"
        )
        unexpected = [item for item in uncovered if item not in OPEN_ITEMS]
        self.assertEqual(unexpected, [], report)
        stale = sorted(OPEN_ITEMS & mentioned)
        self.assertEqual(
            stale, [], f"covered now, remove from OPEN_ITEMS: {stale}; {report}"
        )
        self.assertTrue(set(OPEN_ITEMS) <= set(catalogue), report)

    def test_no_test_mentions_an_invented_fixture_id(self) -> None:
        """Every FX-.. string in a test exists in fixtures.json."""
        catalogue = set(load_fixture_ids())
        invented = {
            path.name: sorted(ids - catalogue)
            for path, ids in ids_by_file().items()
            if ids - catalogue
        }
        self.assertEqual(
            invented,
            {},
            f"IDs not in the catalogue ({len(catalogue)} fixtures): {invented}",
        )

    def test_catalogue_ids_follow_the_naming_pattern(self) -> None:
        """Catalogue IDs match the pattern the scanner uses."""
        for fixture_id in load_fixture_ids():
            self.assertIsNotNone(ID_PATTERN.fullmatch(fixture_id), fixture_id)

    def test_trap_fixtures_exist_and_carry_a_trap_description(self) -> None:
        """The five trap fixtures are in the catalogue, with a note or traps."""
        document = json.loads(FIXTURES.read_text(encoding="utf-8"))
        by_id = {item["id"]: item for item in document["fixtures"]}
        for fixture_id, trap, _ in TRAPS:
            self.assertIn(fixture_id, by_id, trap)
        # The note of the York fixture names the two conventions; the Poisson
        # fixture records the background-mean-4 case in its outputs.
        self.assertIn("sqrt(S/(n-2))", by_id["FX-05-YORK-PEARSON"]["note"])
        self.assertIn("case_mean_4_c", by_id["FX-05-LOD-POISSON"]["outputs"])
        self.assertIn("negative", by_id["FX-06-GRR-BALANCED"]["note"])
        self.assertIn("full-size", by_id["FX-05-INVERSE"]["note"])
        self.assertIn("refuse", by_id["FX-09-PAIRWISE-NONPSD"]["note"])

    def test_trap_fixtures_are_exercised_on_the_trap(self) -> None:
        """Tests of the trap fixtures reference the trap, not only a value."""
        for fixture_id, trap, patterns in TRAPS:
            source = trap_sources(fixture_id)
            self.assertNotEqual(source, "", f"{fixture_id}: no test names it")
            for pattern in patterns:
                self.assertRegex(
                    source,
                    pattern,
                    f"{fixture_id} ({trap}): no test matches {pattern!r}",
                )


if __name__ == "__main__":
    unittest.main()
