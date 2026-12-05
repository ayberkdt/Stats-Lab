"""Tests of the deprecated ``probstat`` alias of ``uncertis`` (ADR-0451).

The library was renamed from ``probstat`` to ``uncertis``. The alias package
must hand out the very same module objects under the old names, warn once
with ``DeprecationWarning``, and refuse names that have no ``uncertis``
counterpart instead of inventing modules.
"""

import importlib
import subprocess
import sys
import unittest
import warnings

import uncertis
import uncertis.numerics.linalg.krylov


def _import_alias() -> object:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return importlib.import_module("probstat")


class AliasIdentityTests(unittest.TestCase):
    """Old names resolve to the identical new module objects."""

    def setUp(self) -> None:
        """Import the alias package with its warning silenced."""
        _import_alias()

    def test_submodule_is_the_same_object(self) -> None:
        """A submodule imported by its old name is the new module."""
        old = importlib.import_module("probstat.linalg.krylov")
        self.assertIs(old, uncertis.numerics.linalg.krylov)
        self.assertEqual(old.__name__, "uncertis.numerics.linalg.krylov")

    def test_names_imported_through_the_alias_are_identical(self) -> None:
        """A class imported through the alias is the new class."""
        import uncertis.inverse
        from probstat.inverse import CalibrationProblem

        self.assertIs(CalibrationProblem, uncertis.inverse.CalibrationProblem)

    def test_no_second_copy_of_a_module_is_executed(self) -> None:
        """Only the old and new names point at the one module."""
        importlib.import_module("probstat.distributions")
        copies = [
            name
            for name, module in sys.modules.items()
            if module is sys.modules["uncertis.stats.distributions"]
        ]
        self.assertIn("uncertis.stats.distributions", copies)
        self.assertLessEqual(
            set(copies), {"uncertis.stats.distributions", "probstat.distributions"}
        )

    def test_version_is_forwarded(self) -> None:
        """The alias reports the version of uncertis."""
        self.assertEqual(sys.modules["probstat"].__version__, uncertis.__version__)

    def test_unknown_name_is_refused(self) -> None:
        """A name without an uncertis counterpart is not invented."""
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("probstat.no_such_package_here")


class AliasWarningTests(unittest.TestCase):
    """A fresh interpreter warns once when the old name is imported."""

    def test_import_warns_with_deprecation(self) -> None:
        """Two alias imports give exactly one deprecation warning."""
        code = (
            "import warnings\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always')\n"
            "    import probstat.statistics\n"
            "    import probstat.linalg\n"
            "kinds = [w.category.__name__ for w in caught\n"
            "         if 'renamed to' in str(w.message)]\n"
            "print(kinds)\n"
        )
        result = subprocess.run(
            (sys.executable, "-c", code),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "['DeprecationWarning']")


if __name__ == "__main__":
    unittest.main()
