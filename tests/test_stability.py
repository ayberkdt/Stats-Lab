"""Tests for API stability labels and the deprecation decorator."""

from __future__ import annotations

import importlib
import pkgutil
import unittest
import warnings

import uncertis
from uncertis.core import PACKAGE_STABILITY, deprecated, package_stability


class StabilityLabelTests(unittest.TestCase):
    """Every top-level package carries exactly one valid label."""

    def test_every_package_is_labelled(self) -> None:
        """Labels cover the package areas and nothing else (ADR-0452).

        Each top-level package is an area, or a namespace (``stats``,
        ``engineering``) whose subpackages are all areas.
        """
        top = {
            info.name
            for info in pkgutil.iter_modules(uncertis.__path__)
            if info.ispkg and not info.name.startswith("_")
        }
        areas = set(PACKAGE_STABILITY)
        expected = set()
        for name in top:
            if name in areas:
                expected.add(name)
                continue
            module = importlib.import_module(f"uncertis.{name}")
            self.assertFalse(hasattr(module, "__all__"), name)
            expected.update(
                f"{name}.{info.name}"
                for info in pkgutil.iter_modules(module.__path__)
                if info.ispkg and not info.name.startswith("_")
            )
        self.assertLessEqual(expected, areas)
        for area in areas:
            self.assertTrue(
                hasattr(importlib.import_module(f"uncertis.{area}"), "__path__"), area
            )
        self.assertLessEqual(
            set(PACKAGE_STABILITY.values()), {"stable", "provisional", "experimental"}
        )

    def test_lookup_accepts_dotted_names(self) -> None:
        """Submodules inherit the label of the longest area that holds them."""
        self.assertEqual(package_stability("uncertis.numerics.linalg.qr"), "stable")
        self.assertEqual(package_stability("stats.causal"), "experimental")
        self.assertEqual(
            package_stability("uncertis.stats.causal.any_module"), "experimental"
        )
        with self.assertRaises(KeyError):
            package_stability("causal")
        with self.assertRaises(KeyError):
            package_stability("uncertis.nonexistent")
        with self.assertRaises(KeyError):
            package_stability("stats")


class DeprecatedDecoratorTests(unittest.TestCase):
    """The decorator warns at the caller and keeps the wrapped behaviour."""

    def test_warning_message_and_behaviour(self) -> None:
        """Calls still work, warn once per call, and point at the caller."""

        @deprecated(since="0.15", removal="0.17", alternative="new_square")
        def old_square(x: float) -> float:
            """Return x squared."""
            return x * x

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(old_square(3.0), 9.0)
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, DeprecationWarning)
        text = str(caught[0].message)
        self.assertIn("since 0.15", text)
        self.assertIn("removed in 0.17", text)
        self.assertIn("use new_square instead", text)
        self.assertEqual(caught[0].filename, __file__)
        self.assertEqual(old_square.__name__, "old_square")
        self.assertIn("Deprecated:", old_square.__doc__ or "")

    def test_note_keeps_docstring_dedent(self) -> None:
        """inspect.getdoc still removes the body indentation."""
        import inspect

        @deprecated(since="0.15", removal="0.17")
        def documented(x: float) -> float:
            """Return x.

            Args:
                x: Value.

            """
            return x

        text = inspect.getdoc(documented) or ""
        self.assertIn("\nArgs:\n    x: Value.", text)
        self.assertTrue(text.rstrip().endswith("0.17."))

    def test_versions_are_required(self) -> None:
        """Empty version strings are rejected when the decorator is built."""
        with self.assertRaises(ValueError):
            deprecated(since="", removal="0.17")


if __name__ == "__main__":
    unittest.main()
