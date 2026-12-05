"""Tests for the common solver status vocabulary and the source audit (ADR-0432)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import probstat
from probstat.foundations import solver_status as ss
from probstat.linalg import DenseOperator, conjugate_gradient

SPEC_LIST = (
    "converged",
    "max_iterations",
    "budget_exhausted",
    "stagnation",
    "breakdown",
    "nonfinite",
    "invalid_structure",
    "infeasible_certified",
    "unbounded_certified",
    "suspected_infeasible",
    "singular",
    "nondifferentiable",
    "unsupported",
    "cancelled",
)

# A SAMPLE of base-commit files, pinned by name so that modules added later do
# not change the test: the files that hold a vocabulary status literal in a
# solver or result class. It is not every file with a status literal; a scan of
# the whole tree (test_full_tree_scan_finds_the_other_status_files) finds more.
AUDITED = (
    "foundations/evidence_records.py",
    "inverse/goal_posterior.py",
    "inverse/linear_problem.py",
    "inverse/reduced_functional.py",
    "linalg/gmres.py",
    "linalg/incomplete_factorization.py",
    "linalg/kkt.py",
    "linalg/krylov.py",
    "linalg/sparse_factorization.py",
    "numerics/solution_derivatives.py",
    "optimization/box_active_set.py",
    "optimization/interior_point.py",
    "optimization/lbfgs.py",
    "optimization/operator_least_squares.py",
    "optimization/qp.py",
    "optimization/qp_active_set.py",
    "optimization/riemannian.py",
    "optimization/saa.py",
    "optimization/sgd.py",
)

# The discrepancies between those modules and the vocabulary at the base
# commit: findings for the ledger, not fixes. A change here is a decision.
EXPECTED_OUTSIDE = {
    "": ("linalg/gmres.py",),
    "ambiguous": (
        "linalg/kkt.py",
        "optimization/qp.py",
        "optimization/qp_active_set.py",
    ),
    "early_stop": ("optimization/qp_active_set.py",),
    "full_row_rank": ("linalg/kkt.py",),
    "inconsistent": (
        "linalg/kkt.py",
        "optimization/qp.py",
        "optimization/qp_active_set.py",
    ),
    "iterative": ("inverse/linear_problem.py",),
    "minimum_norm": ("inverse/linear_problem.py",),
    "not_converged": ("inverse/linear_problem.py",),
    "optimal": ("inverse/linear_problem.py", "optimization/qp_active_set.py"),
    "redundant_consistent": ("linalg/kkt.py",),
    "unbounded": ("optimization/qp_active_set.py",),
    "unique": ("inverse/linear_problem.py",),
}


class VocabularyTests(unittest.TestCase):
    """The fourteen statuses of document 01 and the predicates."""

    def test_list_is_the_specification_list_in_order(self) -> None:
        """The constants equal the specification list; names are the values."""
        self.assertEqual(ss.STATUSES, SPEC_LIST)
        self.assertEqual(len(set(ss.STATUSES)), 14)
        for status in SPEC_LIST:
            self.assertEqual(getattr(ss, status.upper()), status)
            self.assertTrue(ss.is_status(status))

    def test_only_converged_is_success(self) -> None:
        """No other status, unknown string or non-string is a success."""
        self.assertEqual([s for s in SPEC_LIST if ss.is_success(s)], ["converged"])
        for bad in (
            "success",
            "ok",
            "optimal",
            "Converged",
            " converged",
            "",
            None,
            1,
            True,
            b"converged",
        ):
            self.assertFalse(ss.is_success(bad), bad)
            self.assertFalse(ss.is_status(bad), bad)

    def test_certified_statuses(self) -> None:
        """Only the two certified statuses assert a proof; converged does not."""
        self.assertEqual(
            sorted(s for s in SPEC_LIST if ss.is_certified(s)),
            ["infeasible_certified", "unbounded_certified"],
        )
        self.assertFalse(ss.is_certified("suspected_infeasible"))
        self.assertFalse(ss.is_certified("converged"))
        self.assertFalse(ss.is_certified(None))


class MappingTests(unittest.TestCase):
    """map_external_status never maps an unknown name to success."""

    TABLE = {
        "optimal": "converged",
        "infeasible": "suspected_infeasible",
        "iter": "max_iterations",
    }

    def test_listed_names_map(self) -> None:
        """Names in the table translate."""
        self.assertEqual(ss.map_external_status("optimal", self.TABLE), "converged")
        self.assertEqual(ss.map_external_status("iter", self.TABLE), "max_iterations")

    def test_unknown_names_are_unsupported_never_success(self) -> None:
        """Unlisted spellings, other cases, None and numbers become unsupported."""
        for name in (
            "Optimal",
            "optimal ",
            "success",
            "",
            None,
            0,
            float("nan"),
            ("optimal",),
        ):
            result = ss.map_external_status(name, self.TABLE)
            self.assertEqual(result, "unsupported", name)
            self.assertFalse(ss.is_success(result))
        self.assertEqual(ss.map_external_status("optimal", {}), "unsupported")

    def test_table_with_a_non_status_is_refused(self) -> None:
        """A typo in a table value raises, even for a name not asked for."""
        with self.assertRaises(ValueError):
            ss.map_external_status("a", {"a": "converged", "b": "converge"})
        with self.assertRaises(ValueError):
            ss.map_external_status("a", {"a": None})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            ss.map_external_status("a", [("a", "converged")])  # type: ignore[arg-type]


class ExistingResultStatusTests(unittest.TestCase):
    """A result class of the library that has a status uses the vocabulary."""

    def test_krylov_statuses_are_in_the_vocabulary(self) -> None:
        """CG on a 2 x 2 system: converged, then max_iterations after one step."""
        operator = DenseOperator([[4.0, 1.0], [1.0, 3.0]])
        done = conjugate_gradient(operator, [1.0, 2.0])
        self.assertEqual(done.status, "converged")
        self.assertTrue(ss.is_success(done.status))
        cut = conjugate_gradient(
            operator, [1.0, 2.0], max_iterations=1, tolerance=1e-14
        )
        self.assertEqual(cut.status, "max_iterations")
        self.assertFalse(ss.is_success(cut.status))
        stopped = conjugate_gradient(operator, [1.0, 2.0], callback=lambda *_: True)
        self.assertTrue(ss.is_status(stopped.status))
        self.assertFalse(ss.is_success(stopped.status))


class AuditTests(unittest.TestCase):
    """audit_status_strings on synthetic sources and on the library."""

    SOURCE = """
class R:
    status: str = ""

def f(flag):
    status = "converged" if flag else "weird"
    reason, status = ("a", "stagnation") if flag else ("b", "oops")
    out = make(status="keyword_one")
    if status == "cmp_one" or status in ("cmp_two", "converged"):
        pass
    obj.status = "attr"
    return out

_STATUS_OF = {"x": "mapped"}
other = "ignored"

class S:
    @property
    def status(self):
        return "returned"
"""

    def test_synthetic_source_is_read_exactly(self) -> None:
        """Every pattern is found with its context; other literals are ignored."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "m.py").write_text(self.SOURCE, encoding="utf-8")
            digest = hashlib.sha256((root / "m.py").read_bytes()).hexdigest()
            audit = ss.audit_status_strings(root)
            self.assertEqual(
                hashlib.sha256((root / "m.py").read_bytes()).hexdigest(), digest
            )
        found = sorted((o.value, o.context) for o in audit.occurrences)
        self.assertEqual(
            found,
            sorted(
                [
                    ("", "default"),
                    ("converged", "assignment"),
                    ("weird", "assignment"),
                    ("stagnation", "assignment"),
                    ("oops", "assignment"),
                    ("keyword_one", "keyword"),
                    ("cmp_one", "comparison"),
                    ("cmp_two", "comparison"),
                    ("converged", "comparison"),
                    ("attr", "assignment"),
                    ("mapped", "mapping"),
                    ("returned", "return"),
                ]
            ),
        )
        self.assertEqual(
            sorted(audit.outside_vocabulary()),
            [
                "",
                "attr",
                "cmp_one",
                "cmp_two",
                "keyword_one",
                "mapped",
                "oops",
                "returned",
                "weird",
            ],
        )

    def test_missing_module_raises(self) -> None:
        """A named module that does not exist is an error, not an empty audit."""
        with self.assertRaises(FileNotFoundError):
            ss.audit_status_strings(modules=("linalg/no_such_module.py",))

    def test_recorded_discrepancies_of_the_base_modules(self) -> None:
        """The literals outside the vocabulary are exactly the recorded list."""
        root = Path(probstat.__file__).parent
        if not (root / "linalg" / "gmres.py").is_file():
            self.skipTest("source files are not installed")
        audit = ss.audit_status_strings(modules=AUDITED)
        self.assertEqual(audit.outside_vocabulary(), EXPECTED_OUTSIDE)
        # every pinned file really holds at least one literal (the pin is live)
        self.assertEqual(set(audit.strings_by_module()), set(AUDITED))

    def test_full_tree_scan_finds_the_other_status_files(self) -> None:
        """The whole tree has many more files with status literals than the pin."""
        root = Path(probstat.__file__).parent
        if not (root / "linalg" / "gmres.py").is_file():
            self.skipTest("source files are not installed")
        audit = ss.audit_status_strings()
        by_module = audit.strings_by_module()
        self.assertGreater(len(audit.scanned), 900)
        self.assertGreater(len(by_module), len(AUDITED))
        # literals of solvers and workflows that the pinned sample leaves out
        self.assertIn(
            "maximum iterations reached",
            by_module["aerospace/combustion_instability.py"],
        )
        self.assertIn("not_converged", by_module["inverse/profile_extended.py"])
        self.assertIn("nonfinite_loss", by_module["inverse/sbi_workflow.py"])
        self.assertIn("numerical_failure", by_module["aerospace/entry.py"])
        outside = audit.outside_vocabulary()
        self.assertIn("overflow", outside)
        self.assertIn("singular derivative", outside)

    def test_vocabulary_literals_used_are_all_valid_statuses(self) -> None:
        """Literals inside the vocabulary are spelled as in the list."""
        root = Path(probstat.__file__).parent
        if not (root / "linalg" / "gmres.py").is_file():
            self.skipTest("source files are not installed")
        audit = ss.audit_status_strings(modules=AUDITED)
        inside = {o.value for o in audit.occurrences} - set(EXPECTED_OUTSIDE)
        self.assertTrue(inside <= set(SPEC_LIST))
        self.assertIn("converged", inside)


if __name__ == "__main__":
    unittest.main()
