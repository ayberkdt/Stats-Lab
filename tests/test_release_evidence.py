"""The public signature snapshot and the release evidence manifest (ADR-0361).

Expected values come from routes that do not share code with the tools:
``hashlib`` over the files, a line scan of the ledger and the test files,
hand-written signature texts and synthetic logs, and mutations of a copy of
the committed snapshot.
"""

from __future__ import annotations

import copy
import enum
import getpass
import hashlib
import importlib
import importlib.util
import inspect
import json
import platform
import re
import shutil
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = ROOT / "docs" / "api-signatures.json"
HAS_GIT = shutil.which("git") is not None and (ROOT / ".git").exists()


def _load_tool(name: str) -> ModuleType:
    """Import ``tools/<name>.py`` as a module."""
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SIGNATURES = _load_tool("generate_api_signatures")
EVIDENCE = _load_tool("release_evidence")


REGENERATE = "PYTHONPATH=src python tools/generate_api_signatures.py"


def exported_modules() -> dict[str, list[str]]:
    """Return ``__all__`` of every package and subpackage that defines one.

    This walks ``uncertis`` with ``pkgutil`` and does not use the generator;
    namespace packages (``stats``, ``engineering``) define no ``__all__``.
    """
    import pkgutil

    import uncertis

    found: dict[str, list[str]] = {}

    def visit(parent: ModuleType) -> None:
        for info in pkgutil.iter_modules(parent.__path__):
            if not info.ispkg or info.name.startswith("_"):
                continue
            package = importlib.import_module(f"{parent.__name__}.{info.name}")
            if getattr(package, "__all__", None):
                found[package.__name__] = list(package.__all__)
            visit(package)

    visit(uncertis)
    return found


def oracle_label(dotted: str, name: str) -> str | None:
    """Return the stability label of an exported name from its origin.

    The label of the exporting package, except that a class or function
    defined in a module (or package) that ``package_stability`` calls
    experimental is experimental. A constant has no defining module, so its
    label cannot be derived this way and ``None`` is returned.
    """
    from uncertis.core.stability import package_stability

    value = getattr(importlib.import_module(dotted), name)
    if not (
        inspect.isclass(value)
        or inspect.isroutine(value)
        or hasattr(value, "__wrapped__")
    ):
        return None
    origin = getattr(value, "__module__", None)
    if (
        isinstance(origin, str)
        and origin.startswith("uncertis.")
        and package_stability(origin) == "experimental"
    ):
        return "experimental"
    return str(package_stability(dotted))


def listing_problems(committed: dict[str, Any]) -> list[str]:
    """List stable or provisional names that the snapshot does not match.

    Experimental names are skipped on both sides.
    """
    problems: list[str] = []
    exported = exported_modules()
    for dotted, names in exported.items():
        recorded = committed["modules"].get(dotted, {})
        if len(names) != len(set(names)):
            problems.append(f"{dotted}.__all__ lists a name twice")
        for name in names:
            label = oracle_label(dotted, name)
            if label not in (None, "experimental") and name not in recorded:
                problems.append(
                    f"{dotted}.{name} ({label}) is exported but not in the "
                    f"snapshot; regenerate with: {REGENERATE}"
                )
        for name, entry in recorded.items():
            if entry["stability"] != "experimental" and name not in names:
                problems.append(
                    f"{dotted}.{name} ({entry['stability']}) is in the snapshot "
                    f"but no longer exported; regenerate with: {REGENERATE}"
                )
    for dotted, recorded in committed["modules"].items():
        if dotted not in exported:
            for name, entry in recorded.items():
                if entry["stability"] != "experimental":
                    problems.append(
                        f"{dotted}.{name} ({entry['stability']}) is in the "
                        f"snapshot but the module is gone; regenerate with: "
                        f"{REGENERATE}"
                    )
    return problems


def all_strings(value: object) -> list[str]:
    """Return every string in a nested JSON-like value (keys included)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out: list[str] = []
        for key, item in value.items():
            out += all_strings(key) + all_strings(item)
        return out
    if isinstance(value, list | tuple):
        return [text for item in value for text in all_strings(item)]
    return []


def leaked_strings(
    value: object, private: list[str], names: Sequence[str] = ()
) -> list[str]:
    """Return strings that contain a private text or a Windows drive path.

    The strings are the decoded values, so a path whose backslashes the JSON
    text escapes is still found. ``private`` holds paths, matched anywhere in
    a string. ``names`` holds a user or host name, which may be an ordinary
    word ("runner" on a CI machine), so it counts only as the whole string, a
    path component or the part on either side of an ``@``.
    """
    drive = re.compile(r"[A-Za-z]:[\\/]")
    patterns = [
        re.compile(r"(?:^|[\\/@])" + re.escape(name) + r"(?:$|[\\/@])")
        for name in names
        if name
    ]
    return [
        text
        for text in all_strings(value)
        if drive.search(text)
        or any(item and item in text for item in private)
        or any(pattern.search(text) for pattern in patterns)
    ]


_FRESH: list[dict[str, Any]] = []


def fresh_snapshot() -> dict[str, Any]:
    """Build the snapshot of the code once and reuse it in this module."""
    if not _FRESH:
        _FRESH.append(SIGNATURES.build_snapshot())
    return _FRESH[0]


class Colour(enum.Enum):
    """A scratch enumeration for the default-rendering tests."""

    RED = 1


def _with_defaults(
    a: int,
    b: int = 0,
    /,
    c: int = 1,
    *rest: int,
    d: None = None,
    e: float = 1.0,
    **extra: int,
) -> None:
    """Scratch function with every parameter kind."""


class SignatureRenderingTests(unittest.TestCase):
    """Defaults and signatures are written the same way on every platform."""

    def test_literal_defaults(self) -> None:
        """Literals keep their repr; floats use ten significant digits."""
        cases = [
            (None, "None"),
            (True, "True"),
            (3, "3"),
            ("x", "'x'"),
            (b"b", "b'b'"),
            (0.1, "0.1"),
            (1.0, "1.0"),
            (-2.0, "-2.0"),
            (1e-10, "1e-10"),
            (float("inf"), "inf"),
            (float("-inf"), "-inf"),
            (1e16, "1e+16"),
            (0.00017482633870405, "0.0001748263387"),
            ((1, 2), "(1, 2)"),
            ((1,), "(1,)"),
            ((), "()"),
            ((1.5, "a"), "(1.5, 'a')"),
            (frozenset({3, 1, 2}), "frozenset({1, 2, 3})"),
            (Colour.RED, "Colour.RED"),
        ]
        for value, expected in cases:
            with self.subTest(value=expected):
                self.assertEqual(SIGNATURES.render_default(value), expected)
        self.assertEqual(SIGNATURES.render_default([1, 2]), "[1, 2]")
        self.assertEqual(SIGNATURES.render_default({"k": 1.0}), "{'k': 1.0}")
        self.assertEqual(SIGNATURES.render_default(float("nan")), "nan")

    def test_non_literal_default_hides_memory_address(self) -> None:
        """An arbitrary object is written as its type name."""
        text = SIGNATURES.render_default(object())
        self.assertEqual(text, "<object>")
        self.assertEqual(SIGNATURES.render_default(len), "<builtin_function_or_method>")

    def test_last_bit_of_a_float_default_is_not_recorded(self) -> None:
        """Two values one unit in the last place apart render identically.

        ``erf(1/sqrt(2))`` is a default evaluated at import time; the C
        libraries of Windows and Linux give ``0.6826894921370857`` and
        ``0.6826894921370859``.
        """
        first, second = 0.6826894921370857, 0.6826894921370859
        self.assertNotEqual(first, second)
        self.assertEqual(
            SIGNATURES.render_default(first), SIGNATURES.render_default(second)
        )
        self.assertEqual(SIGNATURES.render_default(first), "0.6826894921")
        self.assertNotEqual(
            SIGNATURES.render_default(0.5), SIGNATURES.render_default(0.5000001)
        )

    def test_parameter_kinds_and_markers(self) -> None:
        """Positional-only, var-positional, keyword-only and var-keyword."""
        text = SIGNATURES.render_signature(inspect.signature(_with_defaults))
        self.assertEqual(text, "(a, b=0, /, c=1, *rest, d=None, e=1.0, **extra)")

    def test_bare_star_and_empty(self) -> None:
        """A keyword-only parameter without ``*args`` gets a bare ``*``."""

        def keyword_only(x: int, *, y: int = 2) -> None:
            """Scratch function."""

        def nothing() -> None:
            """Scratch function."""

        def positional_only(x: int, /) -> None:
            """Scratch function."""

        render = SIGNATURES.render_signature
        self.assertEqual(render(inspect.signature(keyword_only)), "(x, *, y=2)")
        self.assertEqual(render(inspect.signature(nothing)), "()")
        self.assertEqual(render(inspect.signature(positional_only)), "(x, /)")

    def test_annotations_are_not_part_of_the_text(self) -> None:
        """Changing only an annotation does not change the text."""

        def plain(x, y=1):  # type: ignore[no-untyped-def]
            """Scratch function."""

        def annotated(x: list[int], y: int = 1) -> str:
            """Scratch function."""
            return ""

        render = SIGNATURES.render_signature
        self.assertEqual(
            render(inspect.signature(plain)), render(inspect.signature(annotated))
        )

    def test_enumeration_class_signature_is_fixed(self) -> None:
        """Python 3.11 and 3.12 disagree about ``inspect.signature(Enum)``."""
        entry = SIGNATURES.describe(Colour, "class")
        self.assertEqual(entry, {"kind": "class", "signature": "(value)"})

    def test_describe_constant_and_function(self) -> None:
        """A constant records its type, a function its signature."""
        self.assertEqual(
            SIGNATURES.describe(2.5, "constant"), {"kind": "constant", "type": "float"}
        )
        self.assertEqual(
            SIGNATURES.describe(_with_defaults, "function"),
            {
                "kind": "function",
                "signature": "(a, b=0, /, c=1, *rest, d=None, e=1.0, **extra)",
            },
        )


class SnapshotSyncTests(unittest.TestCase):
    """``docs/api-signatures.json`` matches the code, as far as it promises."""

    committed: dict[str, Any]
    fresh: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the committed snapshot and build a fresh one."""
        cls.committed = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        cls.fresh = fresh_snapshot()

    def test_snapshot_is_in_sync_for_stable_and_provisional_names(self) -> None:
        """Stable and provisional names must equal the committed snapshot.

        Names that are experimental in both the snapshot and the code are not
        compared: an experimental name may change in any release (ADR-0048),
        so its entry may lag until the next regeneration. Run
        ``PYTHONPATH=src python tools/generate_api_signatures.py`` to refresh
        the file.
        """
        problems = SIGNATURES.compare_snapshots(self.committed, self.fresh)
        self.assertEqual(problems, [], "\n".join(problems))

    def test_every_stable_or_provisional_name_is_listed(self) -> None:
        """Each stable or provisional exported name is in the snapshot.

        The names come from ``__all__`` of every package and public
        subpackage, read here without the generator. Experimental names are
        left out of the comparison: one may be added or removed without a
        failure (ADR-0048).
        """
        problems = listing_problems(self.committed)
        self.assertEqual(problems, [], "\n".join(problems))
        total = sum(len(names) for names in self.committed["modules"].values())
        self.assertEqual(self.committed["public_names"], total, REGENERATE)

    def test_committed_text_is_the_generator_output_for_the_same_data(self) -> None:
        """Rendering the committed data again gives the committed text.

        A Windows checkout with ``core.autocrlf`` may hold ``CRLF`` line ends;
        the comparison is made after they are normalised. The two texts are
        compared as a truth value, so that a failure does not run a line
        diff over thousands of lines.
        """
        raw = SNAPSHOT_PATH.read_bytes().decode("utf-8")
        text = raw.replace("\r\n", "\n")
        self.assertNotIn("\r", text)
        self.assertTrue(
            SIGNATURES.render(self.committed) == text,
            f"docs/api-signatures.json is not in the generator's format; {REGENERATE}",
        )
        self.assertTrue(text.isascii())

    def test_no_entry_depends_on_a_memory_address_or_a_version(self) -> None:
        """No signature carries an address, a function repr or an enum repr."""
        text = SNAPSHOT_PATH.read_text(encoding="utf-8")
        for pattern in (r"0x[0-9a-fA-F]{4,}", r"<function", r"<class", r" at 0x"):
            with self.subTest(pattern=pattern):
                self.assertIsNone(re.search(pattern, text))
        for entries in self.committed["modules"].values():
            for entry in entries.values():
                self.assertIn(
                    entry["kind"], {"class", "function", "module", "constant"}
                )
                self.assertIn(
                    entry["stability"], {"stable", "provisional", "experimental"}
                )

    def test_hand_read_signatures_of_stable_names(self) -> None:
        """Three stable signatures, written from the source files."""
        modules = self.committed["modules"]
        self.assertEqual(
            modules["uncertis.stats.descriptive"]["variance"]["signature"],
            "(values, *, ddof=0)",
        )
        self.assertEqual(
            modules["uncertis.numerics"]["integrate"]["signature"],
            "(function, lower, upper, *, method='auto', abs_tol=0.0, "
            "rel_tol=1e-10, limit=200, max_level=9)",
        )
        self.assertEqual(
            modules["uncertis.stats.distributions"]["Normal"]["signature"],
            "(mu=0.0, sigma=1.0)",
        )
        for module, name in (
            ("uncertis.stats.descriptive", "variance"),
            ("uncertis.numerics", "integrate"),
            ("uncertis.stats.distributions", "Normal"),
        ):
            self.assertEqual(modules[module][name]["stability"], "stable")

    def test_labels_equal_the_label_of_the_defining_module(self) -> None:
        """Every recorded label equals ``package_stability`` of the origin.

        The oracle reads ``__module__`` of the exported object and asks
        ``package_stability`` for it, so a name from an experimental module
        inside a stable or provisional package must be experimental, with or
        without an ``__all__`` in that module.
        """
        wrong: list[str] = []
        for dotted, entries in self.committed["modules"].items():
            module = importlib.import_module(dotted)
            for name, entry in entries.items():
                if not hasattr(module, name):
                    continue  # an experimental name that has been removed
                expected = oracle_label(dotted, name)
                if expected is not None and entry["stability"] != expected:
                    wrong.append(
                        f"{dotted}.{name}: snapshot {entry['stability']}, "
                        f"expected {expected}"
                    )
        self.assertEqual(wrong, [], "\n".join(wrong) + f"\n{REGENERATE}")


class ModuleLabelTests(unittest.TestCase):
    """Names of the modules in ``MODULE_STABILITY`` are experimental.

    Four of the eight modules define no ``__all__``. The label of their names
    used to be the package's, in the API reference (an existing defect, found
    in review) and in the snapshot.
    """

    committed: dict[str, Any]
    reference: ModuleType
    reference_text: str

    @classmethod
    def setUpClass(cls) -> None:
        """Read the committed files and load the reference generator."""
        cls.committed = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        cls.reference = _load_tool("generate_api_reference")
        path = ROOT / "docs" / "api-reference.md"
        cls.reference_text = path.read_text(encoding="utf-8").replace("\r\n", "\n")

    def _exported_from(self, module_name: str) -> list[tuple[str, str]]:
        """Return ``(package, name)`` pairs defined in a labelled module."""
        from uncertis.core.stability import PACKAGE_STABILITY

        parts = module_name.split(".")
        package = next(
            ".".join(parts[:k])
            for k in range(len(parts), 0, -1)
            if ".".join(parts[:k]) in PACKAGE_STABILITY
        )
        dotted = f"uncertis.{package}"
        owner = importlib.import_module(dotted)
        full = f"uncertis.{module_name}"
        found = []
        for name in owner.__all__:
            origin = getattr(getattr(owner, name), "__module__", None)
            if isinstance(origin, str) and (
                origin == full or origin.startswith(full + ".")
            ):
                found.append((dotted, name))
        return found

    def test_each_labelled_module_end_to_end(self) -> None:
        """Snapshot, fresh snapshot and API reference agree for each module."""
        from uncertis.core.stability import MODULE_STABILITY, PACKAGE_STABILITY

        fresh = SIGNATURES.build_snapshot()
        for module_name, label in sorted(MODULE_STABILITY.items()):
            pairs = self._exported_from(module_name)
            with self.subTest(module=module_name):
                self.assertTrue(pairs, f"{module_name} exports no public name")
                for dotted, name in pairs:
                    package_label = PACKAGE_STABILITY[dotted.removeprefix("uncertis.")]
                    self.assertEqual(
                        self.committed["modules"][dotted][name]["stability"], label
                    )
                    self.assertEqual(fresh["modules"][dotted][name]["stability"], label)
                    labels = self.reference._module_labels(dotted, package_label)
                    if package_label != label:
                        self.assertEqual(labels.get(name), label, f"{dotted}.{name}")
                        row = re.search(
                            rf"^\| `{re.escape(name)}` \| \w+ \| \*{label}\.\*",
                            self.reference_text,
                            flags=re.MULTILINE,
                        )
                        self.assertIsNotNone(row, f"{name} row has no label marker")

    def test_names_that_were_mislabelled_before_the_fix(self) -> None:
        """Regression: these names came out stable or provisional."""
        labels = self.reference._module_labels("uncertis.numerics", "stable")
        for name in ("AdjointGradient", "rk4_adjoint_gradient", "EventSensitivity"):
            self.assertEqual(labels.get(name), "experimental", name)
        labels = self.reference._module_labels("uncertis.stats.descriptive", "stable")
        self.assertEqual(labels.get("LogWeightAccumulator"), "experimental")
        labels = self.reference._module_labels("uncertis.uq.monte_carlo", "provisional")
        self.assertEqual(labels.get("defensive_mixture"), "experimental")


class ExperimentalChangeTests(unittest.TestCase):
    """Adding or removing an experimental name does not fail; others do."""

    committed: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the committed snapshot."""
        cls.committed = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    def test_new_experimental_name_is_tolerated(self) -> None:
        """A name added to an experimental package is not a problem."""
        import uncertis.engineering.aerospace as aerospace

        def fragment() -> None:
            """Scratch function."""

        names = [*aerospace.__all__, "FragmentAlias"]
        with (
            mock.patch.object(aerospace, "__all__", names),
            mock.patch.object(aerospace, "FragmentAlias", fragment, create=True),
        ):
            fresh = SIGNATURES.build_snapshot()
            self.assertEqual(listing_problems(self.committed), [])
        self.assertIn(
            "FragmentAlias", fresh["modules"]["uncertis.engineering.aerospace"]
        )
        self.assertEqual(SIGNATURES.compare_snapshots(self.committed, fresh), [])

    def test_removed_experimental_name_is_tolerated(self) -> None:
        """A name removed from an experimental package is not a problem."""
        import uncertis.engineering.aerospace as aerospace

        names = list(aerospace.__all__)
        removed = names.pop(0)
        with mock.patch.object(aerospace, "__all__", names):
            fresh = SIGNATURES.build_snapshot()
            self.assertEqual(listing_problems(self.committed), [])
        self.assertNotIn(removed, fresh["modules"]["uncertis.engineering.aerospace"])
        self.assertEqual(SIGNATURES.compare_snapshots(self.committed, fresh), [])

    def test_new_stable_name_is_reported_with_the_command(self) -> None:
        """A name added to a stable package fails and says how to regenerate."""
        import uncertis.stats.descriptive as statistics

        def brand_new(values: list[float]) -> None:
            """Scratch function."""

        names = [*statistics.__all__, "brand_new"]
        with (
            mock.patch.object(statistics, "__all__", names),
            mock.patch.object(statistics, "brand_new", brand_new, create=True),
        ):
            fresh = SIGNATURES.build_snapshot()
            listed = listing_problems(self.committed)
        compared = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(listed), 1)
        self.assertIn("uncertis.stats.descriptive.brand_new", listed[0])
        self.assertIn(REGENERATE, listed[0])
        self.assertEqual(len(compared), 1)
        self.assertIn(REGENERATE, compared[0])

    def test_removed_stable_name_message_ends_with_the_command(self) -> None:
        """The deprecation rule comes first, the regeneration command last."""
        fresh = copy.deepcopy(self.committed)
        del fresh["modules"]["uncertis.stats.descriptive"]["variance"]
        (message,) = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertIn("deprecated(since=", message)
        self.assertTrue(message.endswith(REGENERATE), message)
        self.assertLess(message.index("deprecated("), message.index(REGENERATE))

    def test_cached_function_is_recorded_as_a_function(self) -> None:
        """``functools.cache`` wrappers keep the signature of the function."""
        import functools

        @functools.cache
        def rule(order: int, *, mode: str = "a") -> int:
            """Scratch cached function."""
            return order

        self.assertEqual(
            SIGNATURES.describe(rule, "constant"),
            {"kind": "function", "signature": "(order, *, mode='a')"},
        )
        entry = self.committed["modules"]["uncertis.uq"]["gauss_hermite_rule"]
        self.assertEqual(entry["kind"], "function")
        self.assertEqual(entry["signature"], "(order)")

    def test_added_required_parameter_of_a_cached_function_is_detected(self) -> None:
        """Replace a provisional cached function by one with a new parameter."""
        import functools

        import uncertis.uq as uq

        @functools.cache
        def gauss_hermite_rule(order: int, extra: int) -> int:
            """Scratch replacement."""
            return order + extra

        with mock.patch.object(uq, "gauss_hermite_rule", gauss_hermite_rule):
            fresh = SIGNATURES.build_snapshot()
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 1)
        self.assertIn("uncertis.uq.gauss_hermite_rule (provisional)", problems[0])
        self.assertIn("(order, extra)", problems[0])


class SnapshotDetectionTests(unittest.TestCase):
    """A changed, removed or renamed public name is detected."""

    committed: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the committed snapshot."""
        cls.committed = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    def _pick(self, label: str) -> tuple[str, str]:
        """Return the first function of a label with a recorded signature."""
        for module, entries in sorted(self.committed["modules"].items()):
            for name, entry in sorted(entries.items()):
                if (
                    entry["stability"] == label
                    and entry["kind"] == "function"
                    and entry["signature"] != "unavailable"
                ):
                    return module, name
        raise AssertionError(f"no {label} function in the snapshot")

    def test_identical_snapshots_have_no_problem(self) -> None:
        """A snapshot equals itself."""
        self.assertEqual(
            SIGNATURES.compare_snapshots(self.committed, copy.deepcopy(self.committed)),
            [],
        )

    def test_changed_stable_signature_is_reported_with_the_rule(self) -> None:
        """Edit one stable signature in a copy; the message names the rule."""
        module, name = "uncertis.stats.descriptive", "variance"
        fresh = copy.deepcopy(self.committed)
        fresh["modules"][module][name]["signature"] = "(values, *, ddof=1)"
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 1)
        self.assertIn("uncertis.stats.descriptive.variance", problems[0])
        self.assertIn("(values, *, ddof=0)", problems[0])
        self.assertIn("(values, *, ddof=1)", problems[0])
        self.assertIn("deprecated(", problems[0])
        self.assertIn("ADR-0048", problems[0])

    def test_removed_or_renamed_stable_name_points_to_the_deprecation_rule(
        self,
    ) -> None:
        """Remove ``variance`` and add ``variance2``: both are reported."""
        module = "uncertis.stats.descriptive"
        fresh = copy.deepcopy(self.committed)
        entry = fresh["modules"][module].pop("variance")
        fresh["modules"][module]["variance2"] = entry
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 2)
        removed = next(p for p in problems if p.startswith(f"{module}.variance "))
        self.assertIn("no longer exported", removed)
        self.assertIn("deprecation period", removed)
        self.assertIn("deprecated(since=", removed)
        added = next(p for p in problems if p.startswith(f"{module}.variance2"))
        self.assertIn("regenerate", added)

    def test_provisional_name_is_compared_too(self) -> None:
        """A provisional signature change is reported."""
        module, name = self._pick("provisional")
        fresh = copy.deepcopy(self.committed)
        fresh["modules"][module][name]["signature"] = "(changed)"
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 1)
        self.assertIn(f"{module}.{name} (provisional)", problems[0])

    def test_experimental_names_may_change(self) -> None:
        """Changing, removing or adding experimental names is not reported."""
        module, name = self._pick("experimental")
        fresh = copy.deepcopy(self.committed)
        fresh["modules"][module][name]["signature"] = "(changed)"
        fresh["modules"][module]["brand_new_name"] = {
            "kind": "function",
            "signature": "()",
            "stability": "experimental",
        }
        victim = next(
            n
            for n, e in sorted(fresh["modules"][module].items())
            if e["stability"] == "experimental" and n != name
        )
        del fresh["modules"][module][victim]
        self.assertEqual(SIGNATURES.compare_snapshots(self.committed, fresh), [])

    def test_promotion_and_demotion_are_reported(self) -> None:
        """A label change of a name is a difference in either direction."""
        module, name = self._pick("experimental")
        promoted = copy.deepcopy(self.committed)
        promoted["modules"][module][name]["stability"] = "provisional"
        problems = SIGNATURES.compare_snapshots(self.committed, promoted)
        self.assertEqual(len(problems), 1)
        self.assertIn("from experimental to provisional", problems[0])
        demoted = copy.deepcopy(self.committed)
        module, name = "uncertis.stats.descriptive", "variance"
        demoted["modules"][module][name]["stability"] = "experimental"
        problems = SIGNATURES.compare_snapshots(self.committed, demoted)
        self.assertEqual(len(problems), 1)
        self.assertIn("from stable to experimental", problems[0])

    def test_removed_module_with_stable_names_is_reported(self) -> None:
        """Dropping a whole stable module lists every one of its names."""
        fresh = copy.deepcopy(self.committed)
        removed = fresh["modules"].pop("uncertis.stats.descriptive")
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        promised = [n for n, e in removed.items() if e["stability"] != "experimental"]
        self.assertGreater(len(promised), 10)
        self.assertEqual(len(problems), len(promised))

    def test_monkeypatched_stable_function_is_detected_end_to_end(self) -> None:
        """Replace a stable function by one with another signature."""
        import uncertis.numerics

        def integrate(function, lower, upper, extra=1):  # type: ignore[no-untyped-def]
            """Scratch replacement with a different signature."""

        with mock.patch.object(uncertis.numerics, "integrate", integrate):
            fresh = SIGNATURES.build_snapshot()
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 1)
        self.assertIn("uncertis.numerics.integrate (stable)", problems[0])
        self.assertIn("(function, lower, upper, extra=1)", problems[0])

    def test_monkeypatched_experimental_function_is_tolerated(self) -> None:
        """The same replacement on an experimental function is not reported."""
        module_name, name = self._pick("experimental")
        module = importlib.import_module(module_name)

        def replacement(only_this):  # type: ignore[no-untyped-def]
            """Scratch replacement with a different signature."""

        with mock.patch.object(module, name, replacement):
            fresh = SIGNATURES.build_snapshot()
        self.assertEqual(
            fresh["modules"][module_name][name]["signature"], "(only_this)"
        )
        self.assertEqual(SIGNATURES.compare_snapshots(self.committed, fresh), [])


class NumstatAndLogTests(unittest.TestCase):
    """Parsers of git and test-log text, on synthetic input."""

    def test_numstat_summary(self) -> None:
        """Insertions, deletions, binary files and directories."""
        text = (
            "10\t2\tsrc/a.py\n"
            "3\t0\tsrc/sub/b.py\n"
            "-\t-\tdocs/figure.png\n"
            "1\t1\tREADME.md\n"
            "5\t4\tdocs/x.md\n"
        )
        result = EVIDENCE.parse_numstat(text)
        self.assertEqual(result["files"], 5)
        self.assertEqual(result["insertions"], 19)
        self.assertEqual(result["deletions"], 7)
        self.assertEqual(result["binary_files"], 1)
        self.assertEqual(
            result["by_directory"],
            {
                ".": {"files": 1, "insertions": 1, "deletions": 1},
                "docs": {"files": 2, "insertions": 5, "deletions": 4},
                "src": {"files": 2, "insertions": 13, "deletions": 2},
            },
        )
        self.assertEqual(EVIDENCE.parse_numstat("")["files"], 0)

    def test_pytest_summary_lines(self) -> None:
        """A quiet summary, a decorated one and a failing one."""
        quiet = "...\n12434 passed, 86 skipped in 123.45s (0:02:03)\n"
        result = EVIDENCE.parse_test_log(quiet)
        self.assertEqual(result["format"], "pytest")
        self.assertEqual(result["counts"], {"passed": 12434, "skipped": 86})
        self.assertEqual(result["duration_s"], 123.45)
        self.assertIs(result["all_passed"], True)
        decorated = "=== 5 passed, 1 warning in 0.50s ===\n"
        result = EVIDENCE.parse_test_log(decorated)
        self.assertEqual(result["counts"], {"passed": 5, "warning": 1})
        self.assertIs(result["all_passed"], True)
        failing = "=== 2 failed, 8 passed, 1 error in 3.00s ===\n"
        result = EVIDENCE.parse_test_log(failing)
        self.assertEqual(result["counts"], {"failed": 2, "passed": 8, "error": 1})
        self.assertIs(result["all_passed"], False)

    def test_unittest_summary_lines(self) -> None:
        """OK with skips, and FAILED."""
        good = "....\n" + "-" * 70 + "\nRan 74 tests in 3.201s\n\nOK (skipped=2)\n"
        result = EVIDENCE.parse_test_log(good)
        self.assertEqual(result["format"], "unittest")
        self.assertEqual(result["counts"], {"run": 74, "skipped": 2})
        self.assertEqual(result["duration_s"], 3.201)
        self.assertIs(result["all_passed"], True)
        bad = "Ran 10 tests in 1.0s\n\nFAILED (failures=1, errors=2)\n"
        result = EVIDENCE.parse_test_log(bad)
        self.assertEqual(result["counts"], {"run": 10, "failures": 1, "errors": 2})
        self.assertIs(result["all_passed"], False)
        plain = "Ran 3 tests in 0.1s\n\nOK\n"
        self.assertEqual(EVIDENCE.parse_test_log(plain)["counts"], {"run": 3})

    def test_unrecognised_log_claims_nothing(self) -> None:
        """Silence is not success: an unknown log has no verdict."""
        for text in ("", "all good\n", "Ran tests\n"):
            with self.subTest(text=text):
                result = EVIDENCE.parse_test_log(text)
                self.assertEqual(result["format"], "unrecognized")
                self.assertIsNone(result["all_passed"])
                self.assertEqual(result["counts"], {})

    def test_log_records_carry_a_digest_and_no_path(self) -> None:
        """The record has the label, size and SHA-256 of the file bytes."""
        content = b"x\nRan 4 tests in 0.2s\n\nOK\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unit.log"
            path.write_bytes(content)
            records = EVIDENCE.summarise_test_logs([f"linux={path}", str(path)])
        self.assertEqual([r["label"] for r in records], ["linux", "unit.log"])
        for record in records:
            self.assertEqual(record["sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(record["bytes"], len(content))
            self.assertNotIn(directory, json.dumps(record))
            self.assertEqual(record["counts"], {"run": 4})

    def test_later_pytest_failure_overrides_an_earlier_unittest_ok(self) -> None:
        """The last summary counts; an earlier OK does not hide a failure."""
        text = (
            "Ran 4 tests in 0.1s\n\nOK\n=== FAILURES ===\n...\n"
            "=== 3 failed, 2 passed in 1.0s ===\n"
        )
        result = EVIDENCE.parse_test_log(text)
        self.assertEqual(result["format"], "pytest")
        self.assertEqual(result["counts"], {"failed": 3, "passed": 2})
        self.assertIs(result["all_passed"], False)
        self.assertEqual(result["summaries"], 2)
        self.assertIs(result["mixed_formats"], True)

    def test_earlier_failure_is_not_hidden_by_a_later_pass(self) -> None:
        """A failed step followed by a passing step is not an overall pass."""
        text = "Ran 4 tests in 0.1s\n\nFAILED (failures=1)\n=== 5 passed in 1.0s ===\n"
        result = EVIDENCE.parse_test_log(text)
        self.assertEqual(result["format"], "pytest")
        self.assertIs(result["all_passed"], False)
        both = "=== 5 passed in 1.0s ===\nRan 4 tests in 0.1s\n\nOK\n"
        result = EVIDENCE.parse_test_log(both)
        self.assertEqual(result["format"], "unittest")
        self.assertIs(result["all_passed"], True)
        self.assertIs(result["mixed_formats"], True)
        self.assertEqual(result["summaries"], 2)

    def test_expected_failures_are_not_failures(self) -> None:
        """``expected failures=2`` is its own count and the run passed."""
        text = "Ran 10 tests in 1.0s\n\nOK (skipped=1, expected failures=2)\n"
        result = EVIDENCE.parse_test_log(text)
        self.assertEqual(
            result["counts"], {"run": 10, "skipped": 1, "expected_failures": 2}
        )
        self.assertIs(result["all_passed"], True)
        text = "Ran 10 tests in 1.0s\n\nFAILED (failures=1, unexpected successes=1)\n"
        result = EVIDENCE.parse_test_log(text)
        self.assertEqual(
            result["counts"], {"run": 10, "failures": 1, "unexpected_successes": 1}
        )
        self.assertIs(result["all_passed"], False)

    def test_a_run_of_no_tests_is_not_a_pass(self) -> None:
        """``Ran 0 tests ... OK``, ``NO TESTS RAN`` and pytest's empty run."""
        for text in (
            "Ran 0 tests in 0.000s\n\nOK\n",
            "Ran 0 tests in 0.000s\n\nNO TESTS RAN\n",
            "=== no tests ran in 0.01s ===\n",
        ):
            with self.subTest(text=text):
                result = EVIDENCE.parse_test_log(text)
                self.assertIsNone(result["all_passed"])
                self.assertIs(result["no_tests_run"], True)
        self.assertIs(
            EVIDENCE.parse_test_log("Ran 1 test in 0.0s\n\nOK\n")["no_tests_run"],
            False,
        )

    def test_git_diff_is_asked_without_user_configuration(self) -> None:
        """The diff stat names ``--no-renames`` and ``--no-ext-diff``."""
        calls: list[tuple[str, ...]] = []

        def fake_git(root: Path, *args: str) -> str | None:
            calls.append(args)
            if args[0] == "rev-parse":
                return "a" * 40 + "\n"
            if args[0] == "status":
                return ""
            return "1\t0\tx.py\n"

        with mock.patch.object(EVIDENCE, "_git", fake_git):
            state = EVIDENCE.git_state(ROOT, "HEAD")
        (diff_call,) = [c for c in calls if c[0] == "diff"]
        for flag in ("--numstat", "--no-renames", "--no-ext-diff", "--no-textconv"):
            self.assertIn(flag, diff_call)
        self.assertEqual(state["baseline"]["diff"]["files"], 1)


class QueueTableTests(unittest.TestCase):
    """The ledger queue is read as data."""

    def test_synthetic_table(self) -> None:
        """Ranges, escaped pipes, back-ticked status and a CRLF text."""
        text = (
            "# Ledger\n\n## Work queue\n\n"
            "| Queue item | Status | Evidence or open part |\n"
            "|---|---|---|\n"
            "| Q00 first item | verified | done a \\| b |\n"
            "| Q01 second, with comma | `partial` | open |\n"
            "| Q16–Q18 range | deferred | — |\n"
            "| Q24 last | proposed | — |\n\n"
            "## Next\n\n| Q99 not read | verified | x |\n"
        ).replace("\n", "\r\n")
        rows = EVIDENCE.parse_queue_table(text)
        self.assertEqual(
            rows,
            [
                {"id": "Q00", "title": "first item", "status": "verified"},
                {"id": "Q01", "title": "second, with comma", "status": "partial"},
                {"id": "Q16–Q18", "title": "range", "status": "deferred"},
                {"id": "Q24", "title": "last", "status": "proposed"},
            ],
        )

    def test_malformed_ledgers_are_refused(self) -> None:
        """A missing section, an empty table and a row without status fail."""
        with self.assertRaises(ValueError):
            EVIDENCE.parse_queue_table("# nothing\n")
        with self.assertRaises(ValueError):
            EVIDENCE.parse_queue_table("## Work queue\n\n| a | b |\n|---|---|\n")
        with self.assertRaises(ValueError):
            EVIDENCE.parse_queue_table(
                "## Work queue\n\n| a | b |\n|---|---|\n| Q01 x |  | y |\n"
            )
        with self.assertRaises(ValueError):
            EVIDENCE.parse_queue_table(
                "## Work queue\n\n| a | b |\n|---|---|\n| not an item | done | y |\n"
            )

    def test_blank_line_inside_the_table_is_refused(self) -> None:
        """Rows after a break would be dropped silently, so it is an error."""
        text = (
            "## Work queue\n\n| a | b |\n|---|---|\n| Q01 x | verified | y |\n\n"
            "| Q02 y | verified | z |\n"
        )
        with self.assertRaisesRegex(ValueError, "after the end"):
            EVIDENCE.parse_queue_table(text)

    def test_unknown_status_is_refused(self) -> None:
        """A misspelt status is not accepted."""
        text = "## Work queue\n\n| a | b |\n|---|---|\n| Q01 x | verfied | y |\n"
        with self.assertRaisesRegex(ValueError, "unknown queue status"):
            EVIDENCE.parse_queue_table(text)
        self.assertEqual(
            EVIDENCE.QUEUE_STATUSES,
            {"verified", "partial", "proposed", "blocked", "deferred", "rejected"},
        )

    def test_range_with_spaces_around_the_dash(self) -> None:
        """``Q16 – Q18`` and ``Q16-Q18`` give the id ``Q16–Q18``."""
        for item, expected in (
            ("Q16 – Q18 range", "Q16–Q18"),
            ("Q16 - Q18 range", "Q16-Q18"),
            ("Q16–Q18 range", "Q16–Q18"),
        ):
            text = f"## Work queue\n\n| a | b |\n|---|---|\n| {item} | deferred | y |\n"
            with self.subTest(item=item):
                (row,) = EVIDENCE.parse_queue_table(text)
                self.assertEqual(row["id"], expected)
                self.assertEqual(row["title"], "range")

    def test_statuses_of_the_real_ledger_are_all_known(self) -> None:
        """The validated set equals the set the ledger actually uses."""
        queue = EVIDENCE.ledger_queue(ROOT)
        self.assertTrue(set(queue["by_status"]) <= EVIDENCE.QUEUE_STATUSES)

    def test_real_ledger_statuses(self) -> None:
        """Each ledger row appears in the manifest with its status."""
        path = ROOT / "docs" / "research" / "engineering-infrastructure-progress.md"
        lines = path.read_text(encoding="utf-8").splitlines()
        start = lines.index("## Work queue")
        expected: list[tuple[str, str]] = []
        for line in lines[start + 1 :]:
            match = re.match(r"^\| (Q\d+[^|]*?) \| (\w+) \|", line)
            if match:
                expected.append((match.group(1), match.group(2)))
            elif expected and not line.startswith("|"):
                break
        queue = EVIDENCE.ledger_queue(ROOT)
        got = [(f"{i['id']} {i['title']}", i["status"]) for i in queue["items"]]
        self.assertEqual(got, expected)
        self.assertGreaterEqual(len(got), 19)
        self.assertEqual(got[0][0], "Q00 baseline audit")
        allowed = {"verified", "partial", "proposed", "blocked", "deferred", "rejected"}
        self.assertTrue({status for _, status in got} <= allowed)
        tally: dict[str, int] = {}
        for _, status in expected:
            tally[status] = tally.get(status, 0) + 1
        self.assertEqual(queue["by_status"], dict(sorted(tally.items())))


class ManifestTests(unittest.TestCase):
    """The manifest for this checkout builds offline with the expected keys."""

    manifest: dict[str, Any]
    log_dir: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        """Build one manifest with the network switched off."""
        cls.log_dir = tempfile.TemporaryDirectory()
        cls.log_path = Path(cls.log_dir.name) / "tests.log"
        cls.log_path.write_bytes(b"Ran 7 tests in 0.5s\n\nOK (skipped=1)\n")
        with mock.patch("socket.socket", side_effect=AssertionError("network")):
            cls.manifest = EVIDENCE.build_manifest(
                ROOT,
                baseline="HEAD" if HAS_GIT else None,
                test_logs=[f"unit={cls.log_path}"],
                snapshot=fresh_snapshot(),
            )

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the scratch log."""
        cls.log_dir.cleanup()

    def test_top_level_keys(self) -> None:
        """Exactly the documented keys, JSON serialisable."""
        self.assertEqual(
            set(self.manifest),
            {
                "schema",
                "kind",
                "statement",
                "not_done",
                "generated_utc",
                "git",
                "environment",
                "package",
                "counts",
                "count_definitions",
                "stability",
                "benchmark_results",
                "ledger_queue",
                "sbom",
                "test_logs",
            },
        )
        self.assertEqual(self.manifest["kind"], "release-evidence-manifest")
        self.assertEqual(self.manifest["schema"], 1)
        self.assertRegex(self.manifest["generated_utc"], r"^\d{4}-\d\d-\d\dT\d\d:")
        json.loads(EVIDENCE.render_json(self.manifest))

    def test_it_says_what_it_is(self) -> None:
        """The statement denies certification and the not-done list is there."""
        statement = self.manifest["statement"]
        self.assertIn("evidence of what was checked", statement)
        self.assertIn("not a certification", statement)
        joined = " ".join(self.manifest["not_done"])
        self.assertIn("test suite was not run", joined)
        self.assertIn("No network", joined)
        markdown = EVIDENCE.render_markdown(self.manifest)
        self.assertIn("not a certification", markdown)

    def test_versions_only_from_the_environment(self) -> None:
        """The environment block has four version fields and nothing personal."""
        environment = self.manifest["environment"]
        self.assertEqual(
            set(environment), {"python", "implementation", "platform", "machine"}
        )
        self.assertEqual(environment["python"], platform.python_version())
        try:
            user = getpass.getuser()
        except (KeyError, OSError):
            user = ""
        private = [str(ROOT), ROOT.as_posix()]
        names = [item for item in (user, platform.node()) if len(item) >= 5]
        # Decoded strings, not the JSON text: ``render_json`` escapes ``\``, so
        # a Windows path in the file would not match its plain spelling.
        self.assertEqual(leaked_strings(self.manifest, private, names), [])
        markdown = EVIDENCE.render_markdown(self.manifest)
        for item in private:
            self.assertNotIn(item, markdown)
        self.assertEqual(leaked_strings(markdown.splitlines(), [], names), [])
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", markdown))

    def test_the_leak_check_finds_a_windows_path(self) -> None:
        """The detector sees a drive path that JSON writes with doubled slashes."""
        leaky = {"a": ["ok", {"b": "D:\\work\\repo\\file"}]}
        self.assertEqual(leaked_strings(leaky, []), ["D:\\work\\repo\\file"])
        encoded = EVIDENCE.render_json(leaky)
        self.assertNotIn("D:\\work", encoded)  # the raw text hides the path
        self.assertEqual(
            leaked_strings({"c": "x/home/me/y"}, ["/home/me"]), ["x/home/me/y"]
        )
        self.assertEqual(leaked_strings({"c": "clean"}, ["/home/me"]), [])

    def test_the_leak_check_matches_a_name_only_as_a_component(self) -> None:
        """A user name that is an ordinary word is found only where it names.

        The CI user is called ``runner``; a sentence about what a test runner
        collects must not count as a leak, while the name as a whole value, a
        path component or either side of ``@`` must.
        """
        names = ["runner"]
        prose = "the number of cases a runner collects"
        self.assertEqual(leaked_strings({"c": prose}, [], names), [])
        self.assertEqual(leaked_strings({"c": "runners"}, [], names), [])
        for text in ("runner", "/home/runner/work", "C\\Users\\runner", "runner@box"):
            self.assertEqual(leaked_strings({"c": text}, [], names), [text])

    def test_package_version(self) -> None:
        """The version equals the line in ``pyproject.toml`` read here."""
        import uncertis

        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        found = re.search(r'^version = "([^"]+)"', pyproject, flags=re.MULTILINE)
        assert found is not None
        package = self.manifest["package"]
        self.assertEqual(package["pyproject"], found.group(1))
        self.assertEqual(package["imported"], uncertis.__version__)
        self.assertTrue(package["consistent"])

    def test_counts_equal_an_independent_recount(self) -> None:
        """Equations, references, ADRs, tests, packages and public names."""
        counts = self.manifest["counts"]
        registry = (ROOT / "docs" / "equation-registry.md").read_text(encoding="utf-8")
        references = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
        self.assertEqual(
            counts["equations"],
            sum(1 for line in registry.splitlines() if line.startswith("### EQ-")),
        )
        self.assertEqual(
            counts["references"],
            sum(1 for line in references.splitlines() if line.startswith("## REF-")),
        )
        adr_files = [
            p for p in (ROOT / "docs" / "adr").iterdir() if re.match(r"ADR-\d+", p.name)
        ]
        self.assertEqual(counts["adrs"], len(adr_files))
        packages = [
            p
            for p in (ROOT / "src" / "uncertis").iterdir()
            if p.is_dir() and (p / "__init__.py").is_file()
        ]
        self.assertEqual(counts["packages"], len(packages))
        total = 0
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            inside_class = False
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("class "):
                    inside_class = True
                elif line.startswith(("def ", "async def ")):
                    inside_class = False
                elif inside_class and re.match(r"^    def test\w*\(", line):
                    total += 1
        self.assertEqual(counts["tests"], total)
        exported = sum(len(names) for names in exported_modules().values())
        self.assertEqual(counts["public_names"], exported)
        self.assertEqual(set(counts), set(self.manifest["count_definitions"]))

    def test_counts_reuse_the_presentation_tool(self) -> None:
        """The deck floors are floors of the exact counts the manifest holds.

        This is a consistency check between two readings of the same files. It
        cannot show that ``repository_counts`` behaves as before the
        refactoring; that comparison was made once against the tool at commit
        ``dea6915b`` (ADR-0361, verification evidence).
        """
        presentation = _load_tool("build_presentation_data")
        counts = self.manifest["counts"]
        # The test count (an AST scan of every test file) is the slow part and
        # is covered by the recount test; reuse the manifest's value here.
        with mock.patch.object(
            presentation, "count_tests", return_value=counts["tests"]
        ):
            floors = presentation.repository_counts(ROOT)
        for key, step in (("tests", 100), ("equations", 50), ("references", 50)):
            self.assertEqual(floors[f"{key}_floor"], step * (counts[key] // step))
        self.assertEqual(floors["adrs_floor"], 10 * (counts["adrs"] // 10))
        self.assertEqual(floors["packages"], counts["packages"])

    def test_stability_matrix(self) -> None:
        """Tables equal ``foundations.stability``; name counts sum to the total."""
        from uncertis.core.stability import MODULE_STABILITY, PACKAGE_STABILITY

        stability = self.manifest["stability"]
        self.assertEqual(stability["packages"], dict(PACKAGE_STABILITY))
        self.assertEqual(stability["modules"], dict(MODULE_STABILITY))
        self.assertEqual(
            sum(stability["names"].values()), self.manifest["counts"]["public_names"]
        )
        self.assertEqual(
            set(stability["names"]) <= {"stable", "provisional", "experimental"}, True
        )

    def test_benchmark_digests_equal_hashlib(self) -> None:
        """Every JSON file of ``benchmarks/results`` appears with its digest."""
        files = sorted((ROOT / "benchmarks" / "results").glob("*.json"))
        records = self.manifest["benchmark_results"]
        self.assertEqual(
            [r["file"] for r in records],
            [f"benchmarks/results/{p.name}" for p in files],
        )
        self.assertGreaterEqual(len(records), 9)
        for path, record in zip(files, records, strict=True):
            with self.subTest(file=path.name):
                data = path.read_bytes()
                self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(record["bytes"], len(data))
                lf = data.replace(b"\r\n", b"\n")
                self.assertEqual(record["sha256_lf"], hashlib.sha256(lf).hexdigest())

    def test_benchmark_environment_is_the_recorded_one(self) -> None:
        """The recorded Python and platform come from the file's own fields."""
        for record in self.manifest["benchmark_results"]:
            path = ROOT / record["file"]
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):  # a bare list of rows records nothing
                data = {}
            for key in ("python", "platform"):
                holders = [
                    holder[key]
                    for holder in (data, data.get("meta"), data.get("environment"))
                    if isinstance(holder, dict) and key in holder
                ]
                with self.subTest(file=path.name, key=key):
                    if holders:
                        self.assertEqual(record["environment"][key], holders[0])
                    else:
                        self.assertNotIn(key, record["environment"])
            self.assertNotIn("thread_variables", record["environment"])

    def test_ledger_queue_is_in_the_manifest(self) -> None:
        """Q24 is listed with a status from the ledger."""
        items = {i["id"]: i["status"] for i in self.manifest["ledger_queue"]["items"]}
        self.assertIn("Q24", items)
        self.assertIn("Q00", items)
        self.assertEqual(items["Q00"], "verified")

    def test_test_log_summary_is_included(self) -> None:
        """The scratch log is summarised and digested."""
        logs = self.manifest["test_logs"]
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["label"], "unit")
        self.assertEqual(logs[0]["counts"], {"run": 7, "skipped": 1})
        self.assertEqual(
            logs[0]["sha256"],
            hashlib.sha256(b"Ran 7 tests in 0.5s\n\nOK (skipped=1)\n").hexdigest(),
        )

    @unittest.skipUnless(HAS_GIT, "needs a git checkout")
    def test_git_state(self) -> None:
        """The SHA is a full commit id and the baseline ``HEAD`` has no diff."""
        git = self.manifest["git"]
        self.assertRegex(git["sha"], r"^[0-9a-f]{40}$")
        self.assertEqual(git["baseline"]["sha"], git["sha"])
        self.assertEqual(git["baseline"]["diff"]["files"], 0)
        self.assertIsInstance(git["dirty_paths"], int)

    @unittest.skipUnless(HAS_GIT, "needs a git checkout")
    def test_unresolvable_baseline_is_reported_not_guessed(self) -> None:
        """A revision that does not exist gives no diff."""
        state = EVIDENCE.git_state(ROOT, "no-such-revision-0361")
        self.assertEqual(
            state["baseline"], {"requested": "no-such-revision-0361", "sha": None}
        )

    def test_outside_a_repository_the_sha_is_null(self) -> None:
        """A directory without git history gives ``None``, not an error."""
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(EVIDENCE, "_git", return_value=None):
                state = EVIDENCE.git_state(Path(directory), "HEAD")
        self.assertIsNone(state["sha"])
        self.assertIsNone(state["dirty_paths"])
        self.assertEqual(state["baseline"], {"requested": "HEAD", "sha": None})

    def test_command_line_writes_both_files(self) -> None:
        """``main`` writes ``manifest.json`` and ``manifest.md``."""
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "evidence"
            manifest = dict(self.manifest)
            manifest["sbom"] = EVIDENCE.sbom_record(ROOT)
            with mock.patch.object(EVIDENCE, "build_manifest", return_value=manifest):
                with mock.patch("builtins.print"):
                    status = EVIDENCE.main(["--out-dir", str(out)])
            self.assertEqual(status, 0)
            written = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(written, json.loads(EVIDENCE.render_json(manifest)))
            markdown = (out / "manifest.md").read_text(encoding="utf-8")
            self.assertTrue(markdown.startswith("# Release evidence"))
            self.assertIn("## Ledger queue", markdown)
            sbom_bytes = (out / "sbom.cdx.json").read_bytes()
            self.assertNotIn(b"\r", sbom_bytes)
            self.assertEqual(
                hashlib.sha256(sbom_bytes).hexdigest(),
                written["sbom"]["generated_sha256"],
            )

    def test_command_line_refuses_a_bad_artifact_path(self) -> None:
        """A missing ``--wheel`` gives status 2 and a message, not a traceback."""
        import io
        from contextlib import redirect_stderr

        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "x.whl")
            err = io.StringIO()
            with redirect_stderr(err):
                status = EVIDENCE.main(["--out-dir", directory, "--wheel", missing])
            self.assertEqual(status, 2)
            self.assertIn("refused", err.getvalue())
            self.assertFalse((Path(directory) / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
