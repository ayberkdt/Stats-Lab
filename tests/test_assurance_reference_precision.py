"""Reference precision of the test modules does not depend on the order of the modules.

The working precision of ``mpmath`` (``mp.dps``, ``mp.prec``) is one global
setting of the process. A test module that sets it once, at import, computes
its references with whatever a module that ran earlier left behind: every
module is imported before the first test runs, and several modules change
the precision inside their tests. A reference computed with too few digits
then fails a correct result, in one order of the modules and not in another.

The rule checked here is structural. A test module that assigns the
precision at module level must define ``setUpModule`` and assign it there
too, so that the precision is set again when the tests of the module start.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
_SETTINGS = ("dps", "prec")


def _precision_targets(statements: list[ast.stmt]) -> set[str]:
    """Return the precision attributes assigned by the given statements."""
    found: set[str] = set()
    for statement in statements:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Attribute) and target.attr in _SETTINGS:
                found.add(target.attr)
    return found


def _module_level_and_fixture(source: str) -> tuple[set[str], set[str]]:
    """Return the settings assigned at module level and inside ``setUpModule``."""
    tree = ast.parse(source)
    at_import = _precision_targets(tree.body)
    in_fixture: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "setUpModule":
            in_fixture = _precision_targets(node.body)
    return at_import, in_fixture


class ReferencePrecisionIsSetBeforeTheTests(unittest.TestCase):
    """A precision assigned at import is assigned again by ``setUpModule``."""

    def test_modules_that_set_the_precision_at_import(self) -> None:
        """Every such module repeats the assignment in ``setUpModule``."""
        checked = 0
        for path in sorted(_TESTS.glob("test_*.py")):
            at_import, in_fixture = _module_level_and_fixture(
                path.read_text(encoding="utf-8")
            )
            if not at_import:
                continue
            checked += 1
            with self.subTest(module=path.name):
                self.assertTrue(
                    at_import <= in_fixture,
                    f"{path.name} sets {sorted(at_import)} at import only",
                )
        self.assertGreater(checked, 0)

    def test_the_scan_sees_a_module_without_the_fixture(self) -> None:
        """Negative control: an assignment at import alone is reported."""
        at_import, in_fixture = _module_level_and_fixture(
            "import mpmath\nmpmath.mp.dps = 50\n"
        )
        self.assertEqual(at_import, {"dps"})
        self.assertEqual(in_fixture, set())

    def test_the_scan_accepts_a_module_with_the_fixture(self) -> None:
        """An assignment repeated in ``setUpModule`` is accepted."""
        at_import, in_fixture = _module_level_and_fixture(
            "import mpmath\nmpmath.mp.dps = 50\n\n"
            "def setUpModule():\n    mpmath.mp.dps = 50\n"
        )
        self.assertEqual(at_import, in_fixture)

    def test_an_assignment_inside_a_test_is_not_a_module_setting(self) -> None:
        """A precision set inside a function is not an import-time setting."""
        at_import, _ = _module_level_and_fixture(
            "import mpmath\n\ndef helper():\n    mpmath.mp.dps = 30\n"
        )
        self.assertEqual(at_import, set())


if __name__ == "__main__":
    unittest.main()
