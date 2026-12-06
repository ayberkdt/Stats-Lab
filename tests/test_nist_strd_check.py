"""Tests for ``tools/nist_strd_check.py`` on small files in the NIST format.

The certified NIST data are not stored in the repository, so these tests
write synthetic files whose certified values are exact.
"""

from __future__ import annotations

import importlib.util
import io
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_tool():
    """Import ``tools/nist_strd_check.py`` as a module."""
    path = ROOT / "tools" / "nist_strd_check.py"
    spec = importlib.util.spec_from_file_location("nist_strd_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


tool = _load_tool()

# Three observations whose mean, deviation and lag-1 autocorrelation are
# exact: 10000002, 1 and -0.5.
UNIVARIATE = """Dataset Name:  NumAcc1
Sample Mean                                ybar:  10000002 (exact)
Sample Standard Deviation (denom. = n-1)      s:         1 (exact)
Sample Autocorrelation Coefficient (lag 1) r(1):      -0.5 (exact)

Data: Y
     10000001
     10000003
     10000002
"""


def _nonlinear_file(b1: float, b2: float) -> str:
    """Return a Misra1a-format file with noise-free data from ``b1, b2``."""
    xs = [77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3]
    rows = "\n".join(f"  {b1 * (1 - math.exp(-b2 * x))!r}  {x!r}" for x in xs)
    return f"""Dataset Name:  Misra1a
Model:  y = b1*(1-exp[-b2*x])  +  e

  b1 =   500         250           {b1!r}  1.0E+00
  b2 =   1.0E-04     5.0E-04       {b2!r}  1.0E-06

Data:   y               x
{rows}
"""


class NistStrdCheckTests(unittest.TestCase):
    """The tool parses the NIST format and assigns the programme's statuses."""

    def setUp(self) -> None:
        """Give each test an empty directory."""
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.dir = Path(holder.name)

    def test_digits_are_the_capped_log_relative_error(self) -> None:
        """Equal values give 15 digits; a zero certified value uses ``|a|``."""
        self.assertEqual(tool.digits(2.0, 2.0), 15.0)
        self.assertAlmostEqual(tool.digits(1.001, 1.0), 3.0, places=6)
        self.assertAlmostEqual(tool.digits(1e-8, 0.0), 8.0, places=6)
        self.assertEqual(tool.digits(math.nan, 1.0), 0.0)

    def test_univariate_case_passes_with_exact_values(self) -> None:
        """The three certified statistics are reproduced."""
        path = self.dir / "NumAcc1.dat"
        path.write_text(UNIVARIATE)
        case = tool.check_univariate("NumAcc1", path)
        self.assertEqual(case.status, "PASS", case)
        self.assertEqual(case.details["mean"], 15.0)

    def test_noise_free_nonlinear_problem_passes_from_both_starts(self) -> None:
        """Both starts recover parameters that generated the data."""
        path = self.dir / "Misra1a.dat"
        path.write_text(_nonlinear_file(238.94, 5.5016e-4))
        cases = tool.check_nonlinear(
            "Misra1a", path, tolerance=1e-12, max_iterations=500, difference=True
        )
        self.assertEqual([c.status for c in cases], ["PASS", "PASS"], cases)
        self.assertEqual(cases[0].details["jacobian"], "central differences")
        self.assertGreaterEqual(cases[0].digits, 6.0)

    def test_missing_files_are_not_run_and_the_exit_code_is_zero(self) -> None:
        """An empty directory gives ``NOT_RUN`` for every case, not a pass."""
        cases = tool.run(self.dir, tolerance=1e-10, max_iterations=200, difference=True)
        self.assertTrue(cases)
        self.assertEqual({c.status for c in cases}, {"NOT_RUN"})
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(tool.main([str(self.dir)]), 0)
        self.assertIn("| nonlinear | 27 | 0 |", out.getvalue())


if __name__ == "__main__":
    unittest.main()
