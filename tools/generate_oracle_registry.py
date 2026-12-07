"""Build the oracle registry, its coverage matrix and the mutation report.

Run from the repository root::

    python tools/generate_oracle_registry.py            # check against the files
    python tools/generate_oracle_registry.py --write    # rewrite the files

The registry ``docs/oracle-registry.json`` joins the hand-written metadata of
``tools/oracle_registry_metadata.py`` with facts read from the repository:
SHA-256 digests of the stored data files (raw bytes are platform dependent, so
the digest kept is that of the bytes with ``CRLF`` replaced by ``LF``, as in
``tools/release_evidence.py``), record counts, the environment the data files
record, an import scan of every producer by syntax tree, and the consumer tests
found by name. The coverage matrix ``docs/oracle-coverage.md`` is generated
from the registry. ``--write`` also runs the mutation checks of
``tests/oracle_mutations.py`` and stores their outcome in the registry.

A reference refresh is a reviewed act: ``--write`` refuses to change the
digest of a data file unless ``--reason TEXT`` is given, and then keeps the
previous digest and the reason in the entry.

The evidence axes follow the numerical certification ladder of the oracle
specification: E1 analytic or property check, E2 independent numerical or
certified reference, E3 cross-implementation parity, E4 replicated statistical
calibration. An axis is shown only when a type tag of the entry maps to it
(``AXIS_OF_TYPE``); a tag that is optional or a single-seed statistical window
does not give the full axis.

References:
    [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

"""

from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import importlib.util
import json
import re
import sys
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = Path("docs") / "oracle-registry.json"
COVERAGE = Path("docs") / "oracle-coverage.md"
COMMAND = "python tools/generate_oracle_registry.py --write"
META = "tools/oracle_registry_metadata.py"
NOT_RECORDED = "not recorded"
SCHEMA = 1

ORACLE_TYPES = (
    "exact_rational",
    "arbitrary_precision",
    "published_reference",
    "external_library",
    "statistical",
    "metamorphic",
)
AXIS_OF_TYPE = {
    "exact_rational": "E1",
    "metamorphic": "E1",
    "arbitrary_precision": "E2",
    "published_reference": "E2",
    "external_library": "E3",
    "statistical": "E4",
}
#: Evidence grade of a type tag. A statistical tag has none: a calibration
#: window says how often an interval covers, not how accurate a value is.
GRADE_OF_TYPE = {
    "exact_rational": "A",
    "arbitrary_precision": "B",
    "published_reference": "C",
    "external_library": "D",
    "metamorphic": "E",
}
GRADES = ("A", "B", "C", "D", "E")
ID_PATTERN = re.compile(r"^[A-Z]+(?:-[A-Z]+)*-\d{2}$")
AF_PATTERN = re.compile(r"^AF-\d{2}$")
#: Cheap text filter: only files that can mention an ID are parsed.
CANDIDATE = re.compile(r"AF-\d\d|test_af_\d\d_")


def _load_module(name: str, path: Path) -> ModuleType:
    """Import a Python file by path.

    Args:
        name: Module name to register.
        path: File to import.

    Returns:
        The imported module.

    References:
        No mathematical equation is evaluated.

    """
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def metadata(root: Path = ROOT) -> Any:
    """Return the hand-written metadata module of the checkout ``root``.

    Args:
        root: Repository root.

    Returns:
        The module ``tools/oracle_registry_metadata.py``.

    References:
        No mathematical equation is evaluated.

    """
    return _load_module(
        "oracle_registry_metadata", root / "tools" / "oracle_registry_metadata.py"
    )


def sha256_lf(path: Path) -> str:
    """Return the SHA-256 digest of a file after ``CRLF`` becomes ``LF``.

    Args:
        path: File to read.

    Returns:
        The hexadecimal digest, the same on every platform and equal to the
        digest of the committed blob when the repository stores ``LF``.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def lf_bytes(path: Path) -> bytes:
    """Return the bytes of a file after ``CRLF`` becomes ``LF``.

    Args:
        path: File to read.

    Returns:
        The content with ``CRLF`` replaced by ``LF``.

    References:
        No mathematical equation is evaluated.

    """
    return path.read_bytes().replace(bytes([13, 10]), bytes([10]))


# ---------------------------------------------------------------------------
# Syntax-tree scans
# ---------------------------------------------------------------------------


def parse(path: Path) -> ast.Module:
    """Parse a Python file.

    Args:
        path: File to parse.

    Returns:
        The syntax tree.

    References:
        No mathematical equation is evaluated.

    """
    return parse_text(path.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=512)
def parse_text(text: str) -> ast.Module:
    """Parse Python source, keeping the tree of a text already parsed.

    Args:
        text: Python source. The syntax trees are shared between callers and
            must not be modified.

    Returns:
        The syntax tree.

    References:
        No mathematical equation is evaluated.

    """
    return ast.parse(text)


def import_scan(path: Path) -> dict[str, Any]:
    """Scan a Python file for imports by syntax tree.

    Args:
        path: File to scan.

    Returns:
        ``imports_uncertis`` (an import of ``uncertis`` at any depth, a
        relative import, a dynamic import call whose module name is not a
        string literal, or ``eval``/``exec``, or a string constant that starts
        with ``uncertis``; a dynamic import of a literal name such as
        ``__import__("scipy")`` is read as an import of that module),
        ``third_party`` (sorted
        top-level modules that are neither standard library nor ``uncertis``)
        and ``uncertis_packages`` (sorted package areas of the ``uncertis``
        names imported, see :func:`package_area`).

    References:
        No mathematical equation is evaluated.

    """
    return dict(_import_scan_text(path.read_text(encoding="utf-8")))


@functools.lru_cache(maxsize=1)
def _areas() -> frozenset[str]:
    """Return the package areas: the keys of ``PACKAGE_STABILITY``.

    The table is read from this repository's ``core/stability.py`` by syntax
    tree, so the tool does not import the library.

    References:
        No mathematical equation is evaluated.

    """
    path = Path(__file__).resolve().parents[1] / "src/uncertis/core/stability.py"
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "PACKAGE_STABILITY"
            and isinstance(node.value, ast.Call)
        ):
            return frozenset(ast.literal_eval(node.value.args[0]))
    raise ValueError(f"no PACKAGE_STABILITY table in {path}")


def package_area(name: str) -> str:
    """Return the package area of a dotted name below ``uncertis``.

    Args:
        name: Dotted name without the ``uncertis.`` prefix.

    Returns:
        The longest package area (ADR-0452) that contains ``name``, else its
        first component.

    References:
        No mathematical equation is evaluated.

    """
    parts = name.split(".")
    for k in range(len(parts), 0, -1):
        candidate = ".".join(parts[:k])
        if candidate in _areas():
            return candidate
    return parts[0]


@functools.lru_cache(maxsize=512)
def _import_scan_text(text: str) -> dict[str, Any]:
    """Scan Python source for imports (cached by the text).

    Args:
        text: Python source.

    Returns:
        The result of :func:`import_scan`; callers must not modify it.

    References:
        No mathematical equation is evaluated.

    """
    tree = parse_text(text)
    found_uncertis = False
    third_party: set[str] = set()
    modules: set[str] = set()
    packages: set[str] = set()
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in stdlib and root != "uncertis":
                    modules.add(alias.name)
                if root == "uncertis":
                    found_uncertis = True
                    parts = alias.name.split(".")
                    if len(parts) > 1:
                        packages.add(package_area(".".join(parts[1:])))
                elif root not in stdlib:
                    third_party.add(root)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if node.level:
                found_uncertis = True
            elif root == "uncertis":
                found_uncertis = True
                rest = module.split(".", 1)[1] if "." in module else ""
                packages.update(
                    package_area(f"{rest}.{alias.name}" if rest else alias.name)
                    for alias in node.names
                )
            elif root and root not in stdlib and root != "__future__":
                third_party.add(root)
                modules.add(module)
                modules.update(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name in {"__import__", "import_module"}:
                target = node.args[0] if node.args else None
                literal = (
                    target.value
                    if isinstance(target, ast.Constant)
                    and isinstance(target.value, str)
                    and not target.value.startswith(".")
                    else None
                )
                if literal is None:
                    found_uncertis = True
                elif literal.split(".")[0] == "uncertis":
                    found_uncertis = True
                elif literal.split(".")[0] not in stdlib:
                    third_party.add(literal.split(".")[0])
                    modules.add(literal)
            elif name in {"eval", "exec"}:
                found_uncertis = True
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("uncertis")
        ):
            found_uncertis = True
    return {
        "imports_uncertis": found_uncertis,
        "third_party": sorted(third_party),
        "modules": sorted(modules),
        "uncertis_packages": sorted(packages),
    }


def resolve_local(root: Path, origin: Path, module: str) -> Path | None:
    """Find the repository file that an imported module name refers to.

    Args:
        root: Repository root.
        origin: File that contains the import.
        module: Dotted module name.

    Returns:
        The file (``name.py`` or ``name/__init__.py``) found next to the
        importing file or in ``tests``, ``tools``, ``benchmarks`` or the root,
        or None when the name is not a repository module.

    References:
        No mathematical equation is evaluated.

    """
    parts = module.split(".")
    for base in (
        origin.parent,
        root / "tests",
        root / "tools",
        root / "benchmarks",
        root,
    ):
        target = base.joinpath(*parts)
        for candidate in (target.with_suffix(".py"), target / "__init__.py"):
            if candidate.is_file():
                return candidate
    return None


def transitive_scan(root: Path, file: Path) -> dict[str, Any]:
    """Scan a producer and every repository module it imports, recursively.

    Args:
        root: Repository root.
        file: Producer file.

    Returns:
        ``imports_uncertis`` (any scanned file imports ``uncertis`` or uses
        a construct that :func:`import_scan` flags), ``third_party`` (sorted
        top-level modules that are neither standard library, ``uncertis`` nor
        a repository module), ``local_modules`` (repository files reached, as
        POSIX paths relative to ``root``, the producer excluded) and
        ``uncertis_packages``. Dynamic imports and imports by
        ``importlib`` of a computed name are not followed.

    References:
        No mathematical equation is evaluated.

    """
    seen: dict[Path, dict[str, Any]] = {}
    pending = [file.resolve()]
    third: set[str] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen[current] = import_scan(current)
        for module in seen[current]["modules"]:
            target = resolve_local(root, current, module)
            if target is not None:
                pending.append(target.resolve())
            elif module.split(".")[0] in seen[current]["third_party"]:
                third.add(module.split(".")[0])
    local = sorted(
        p.relative_to(root.resolve()).as_posix() for p in seen if p != file.resolve()
    )
    # A root name whose every import resolved locally is not third party.
    return {
        "imports_uncertis": any(r["imports_uncertis"] for r in seen.values()),
        "third_party": sorted(third),
        "local_modules": local,
        "uncertis_packages": sorted(
            {p for r in seen.values() for p in r["uncertis_packages"]}
        ),
    }


def function_reaches_decimal(path: Path, function: str) -> bool:
    """Tell whether a producer function reaches the ``decimal`` module.

    Args:
        path: Producer file.
        function: Name of a top-level function in it.

    Returns:
        True when the function, or a top-level function of the same file that
        it calls (transitively), uses the name ``Decimal`` or ``localcontext``.

    References:
        No mathematical equation is evaluated.

    """
    tree = parse(path)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    seen: set[str] = set()
    pending = [function]
    while pending:
        name = pending.pop()
        if name in seen or name not in functions:
            continue
        seen.add(name)
        for node in ast.walk(functions[name]):
            if isinstance(node, ast.Name):
                if node.id in {"Decimal", "localcontext"}:
                    return True
                if node.id in functions:
                    pending.append(node.id)
    return False


def class_source(path: Path, class_name: str) -> str:
    """Return the source text of one class of a Python file.

    Args:
        path: File to read.
        class_name: Name of a top-level class.

    Returns:
        The class source, or an empty string when there is no such class.

    References:
        No mathematical equation is evaluated.

    """
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8")
    for node in parse(path).body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return ast.get_source_segment(text, node) or ""
    return ""


def function_source(path: Path, function: str) -> str:
    """Return the source text of the first function or method of that name.

    Args:
        path: File to read.
        function: Function or method name.

    Returns:
        The source of the definition, or an empty string when the file or the
        function is missing.

    References:
        No mathematical equation is evaluated.

    """
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8")
    for node in ast.walk(parse(path)):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            return ast.get_source_segment(text, node) or ""
    return ""


def test_methods(path: Path) -> list[str]:
    """Return the names of all ``test_*`` methods and functions of a file.

    Args:
        path: Test file.

    Returns:
        Sorted method names (``Class.method``) and function names.

    References:
        No mathematical equation is evaluated.

    """
    names: list[str] = []
    for node in parse(path).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            names.extend(
                f"{node.name}.{item.name}"
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test_")
            )
    return sorted(names)


def referenced_ids(path: Path) -> tuple[set[str], set[str]]:
    """Return the acceptance fixture IDs that a test file uses and mentions.

    A use is a string argument of a call named ``fixture`` that is an
    ``AF-NN`` ID, or a test whose name starts with ``test_af_NN_``. Other ID
    families (the ``FX-`` measurement fixtures) are not scanned. A mention is
    any string constant that is exactly an ID (``"AF-07"``), for example in a
    list of identifiers.

    Args:
        path: Test file.

    Returns:
        The IDs used and the IDs mentioned (every use is also a mention).

    References:
        No mathematical equation is evaluated.

    """
    used: set[str] = set()
    mentioned: set[str] = set()
    for node in ast.walk(parse(path)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if AF_PATTERN.match(node.value):
                mentioned.add(node.value)
        elif isinstance(node, ast.FunctionDef):
            match = re.match(r"test_af_(\d\d)_", node.name)
            if match:
                used.add(f"AF-{match.group(1)}")
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name == "fixture":
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and AF_PATTERN.match(arg.value)
                    ):
                        used.add(arg.value)
    return used, mentioned | used


def consumer_scan(root: Path) -> dict[str, dict[str, Any]]:
    """Find, for each referenced acceptance ID, the files that use or mention it.

    Args:
        root: Repository root.

    Returns:
        ``{id: {"used": {file: [test methods named test_af_NN_...]},
        "mentioned": [files]}}`` over every ``tests/test_*.py`` file except the
        registry test itself.

    References:
        No mathematical equation is evaluated.

    """
    result: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "tests").glob("test_*.py")):
        relative = path.relative_to(root).as_posix()
        if relative == "tests/test_oracle_registry.py":
            continue
        if not CANDIDATE.search(path.read_text(encoding="utf-8")):
            continue
        used, mentioned = referenced_ids(path)
        methods = test_methods(path)
        for identifier in sorted(mentioned):
            slot = result.setdefault(identifier, {"used": {}, "mentioned": []})
            slot["mentioned"].append(relative)
            if identifier in used:
                prefix = "test_af_" + identifier[3:] + "_"
                slot["used"][relative] = [
                    m for m in methods if m.split(".")[-1].startswith(prefix)
                ]
    return result


# ---------------------------------------------------------------------------
# Measurement fixtures (FX-)
# ---------------------------------------------------------------------------

FX_PATTERN = re.compile(r"FX-\d\d-[A-Z0-9]+(?:-[A-Z0-9]+)*")
FX_ID_FORM = re.compile(r"^FX-\d\d-[A-Z0-9]+(?:-[A-Z0-9]+)*$")
#: Keyword names that carry a tolerance when they appear in a call of a test.
TOLERANCE_KEYS = frozenset(
    {
        "places",
        "delta",
        "rel_tol",
        "abs_tol",
        "rtol",
        "atol",
        "tol",
        "tolerance",
        "rel",
        "abs",
        "eps",
    }
)
EXACT_ASSERTIONS = frozenset(
    {
        "assertEqual",
        "assertListEqual",
        "assertTupleEqual",
        "assertDictEqual",
        "assertSequenceEqual",
        "assertCountEqual",
    }
)
BOUND_SIGNS = {
    "assertLess": "<",
    "assertLessEqual": "<=",
    "assertGreater": ">",
    "assertGreaterEqual": ">=",
}
BOUND_ASSERTIONS = frozenset(BOUND_SIGNS)
#: Test modules that check the structure of the catalogue (a trap note, the
#: presence of an output key), not a stored value. A fixture they name is not
#: linked to its stored values through them.
META_TEST_FILES = frozenset({"tests/test_measurement_fixture_coverage.py"})
#: Value checks, from the strongest: the test reads the stored catalogue, or
#: quotes an output of the fixture; the others name the fixture without a
#: literal that equals a stored output.
VALUE_LINKS = (
    "stored_file",
    "literal_match",
    "no_literal_match",
    "no_assertion",
    "file_level_only",
)


def segment(lines: Sequence[bytes], node: ast.AST) -> str:
    """Return the source text of a node.

    Args:
        lines: Source lines of the module, as bytes with their line ends.
        node: Syntax node with positions.

    Returns:
        The text of the node (empty when it has no position). Unlike
        ``ast.get_source_segment`` it does not split the whole module on every
        call.

    References:
        No mathematical equation is evaluated.

    """
    first = getattr(node, "lineno", None)
    last = getattr(node, "end_lineno", None)
    if first is None or last is None:
        return ""
    start: int = getattr(node, "col_offset", 0)
    end: int = getattr(node, "end_col_offset", 0)
    chunk: bytes
    if first == last:
        chunk = lines[first - 1][start:end]
    else:
        chunk = (
            lines[first - 1][start:]
            + b"".join(lines[first : last - 1])
            + lines[last - 1][:end]
        )
    return chunk.decode("utf-8")


def normalized(text: str) -> str:
    """Collapse every run of whitespace to one space.

    Args:
        text: Any text.

    Returns:
        The text with single spaces.

    References:
        No mathematical equation is evaluated.

    """
    return " ".join(text.split())


def fx_leaves(value: Any, prefix: str = "") -> dict[str, float]:
    """Flatten the numbers of a stored fixture output.

    Args:
        value: A JSON value (dictionary, list or number).
        prefix: Key path so far.

    Returns:
        ``{key path: number}`` for every finite non-zero number (booleans are
        not numbers).

    References:
        No mathematical equation is evaluated.

    """
    found: dict[str, float] = {}
    if isinstance(value, bool):
        return found
    if isinstance(value, (int, float)):
        if value == value and abs(value) != float("inf") and value != 0:
            found[prefix] = float(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            found.update(fx_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.update(fx_leaves(item, f"{prefix}[{index}]"))
    return found


NUMBER_TEXT = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def written_digits(text: str) -> int:
    """Count the significant digits of a number as it is written.

    Args:
        text: A number such as ``0.804719``, ``25.0`` or ``1.2e-5``.

    Returns:
        The digits after the leading zeros are dropped. Trailing zeros count
        after a decimal point (``25.0`` has three) and not in a plain integer
        (``2500`` has two).

    References:
        No mathematical equation is evaluated.

    """
    mantissa = text.lower().replace("_", "").split("e")[0].lstrip("+-")
    if "." in mantissa:
        digits = mantissa.replace(".", "").lstrip("0")
    else:
        digits = mantissa.lstrip("0").rstrip("0")
    return len(digits)


def literal_matches(value: float, digits: int, leaf: float) -> bool:
    """Tell whether a written number equals a stored output to its digits.

    Args:
        value: Number written in a test.
        digits: Its significant digits as written.
        leaf: Number stored in the catalogue.

    Returns:
        True when the number has at least three significant digits and equals
        the stored number rounded to that many significant digits (signs are
        ignored).

    References:
        No mathematical equation is evaluated.

    """
    if digits < 3 or value == 0 or leaf == 0:
        return False
    return float(f"{abs(leaf):.{digits}g}") == abs(value)


def numeric_literals(node: ast.AST, lines: Sequence[bytes]) -> set[tuple[float, int]]:
    """Return the numbers written in a syntax tree, with their digits.

    Args:
        node: Any node.
        lines: Source lines of the module, as bytes (see :func:`segment`).

    Returns:
        ``(absolute value, significant digits)`` for each integer or float
        constant and for each string that is entirely a number (such as the
        ``"9.664"`` passed to a comparison helper). A docstring is prose and
        is not read, so numbers quoted in a docstring are not counted.

    References:
        No mathematical equation is evaluated.

    """
    found: set[tuple[float, int]] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Constant) or isinstance(child.value, bool):
            continue
        if isinstance(child.value, (int, float)):
            written = segment(lines, child) or repr(child.value)
            found.add((abs(float(child.value)), written_digits(written)))
        elif isinstance(child.value, str) and NUMBER_TEXT.match(child.value.strip()):
            found.add((abs(float(child.value)), written_digits(child.value.strip())))
    return found


def enclosing_chain(
    tree: ast.Module,
) -> list[tuple[int, int, list[ast.AST]]]:
    """List the line span of every definition with the definitions around it.

    Args:
        tree: Parsed module.

    Returns:
        ``(first line, last line, chain)`` for each function and class, where
        the chain runs from the outermost definition to this one.

    References:
        No mathematical equation is evaluated.

    """
    spans: list[tuple[int, int, list[ast.AST]]] = []

    def visit(node: ast.AST, chain: list[ast.AST]) -> None:
        """Collect the spans below ``node``.

        Args:
            node: Node to descend into.
            chain: Definitions that enclose it.

        References:
            No mathematical equation is evaluated.

        """
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                first = child.lineno - len(child.decorator_list)
                below = [*chain, child]
                spans.append((first, child.end_lineno or child.lineno, below))
                visit(child, below)
            elif isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case)):
                visit(child, chain)

    visit(tree, [])
    return spans


def fx_mentions(
    text: str, spans: Sequence[tuple[int, int, list[ast.AST]]]
) -> dict[str, dict[str, Any]]:
    """Find where each ``FX-`` identifier is named in one test file.

    Args:
        text: Source of the file.
        spans: Result of :func:`enclosing_chain` for the file.

    Returns:
        ``{id: {"tests": names, "classes": names, "scopes": labels}}``. A test
        is a ``test_*`` function or method that holds the identifier anywhere
        in its text (docstring, comment, string or name), including a function
        nested in it. A class is a class that names it outside its methods (a
        class docstring or a class-level comment). The scope labels are
        ``test``, ``class:NAME``, ``helper:NAME`` and ``module``.

    References:
        No mathematical equation is evaluated.

    """
    found: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(text.splitlines(), 1):
        for match in FX_PATTERN.finditer(line):
            slot = found.setdefault(
                match.group(0), {"tests": set(), "classes": set(), "scopes": set()}
            )
            inside = [chain for a, b, chain in spans if a <= number <= b]
            chain = max(inside, key=len) if inside else []
            tests = [n for n in chain if getattr(n, "name", "").startswith("test_")]
            functions = [n for n in chain if not isinstance(n, ast.ClassDef)]
            classes = [n for n in chain if isinstance(n, ast.ClassDef)]
            if tests and isinstance(tests[0], ast.FunctionDef):
                owner = classes[0].name + "." if classes else ""
                slot["tests"].add(owner + tests[0].name)
                slot["scopes"].add("test")
            elif (
                functions
                and classes
                and chain.index(functions[0]) > chain.index(classes[0])
            ):
                # A helper method (``setUp``, ``setUpClass``, a loader): the
                # tests of its class use what it loads.
                slot["classes"].add(classes[0].name)
                slot["scopes"].add(
                    "helper:"
                    + classes[0].name
                    + "."
                    + getattr(functions[0], "name", "")
                )
            elif functions:
                slot["scopes"].add("helper:" + getattr(functions[0], "name", ""))
            elif classes:
                slot["classes"].add(classes[0].name)
                slot["scopes"].add("class:" + classes[0].name)
            else:
                slot["scopes"].add("module")
    return found


def method_nodes(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    """Return the ``test_*`` functions and methods of a module by name.

    Args:
        tree: Parsed module.

    Returns:
        ``{"Class.method" or "function": node}``.

    References:
        No mathematical equation is evaluated.

    """
    nodes: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            nodes[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                    nodes[f"{node.name}.{item.name}"] = item
    return nodes


def module_constants(tree: ast.Module, lines: Sequence[bytes]) -> dict[str, str]:
    """Return the module-level names bound to a number, with their source text.

    Args:
        tree: Parsed module.
        lines: Source lines of the module, as bytes (see :func:`segment`).

    Returns:
        ``{name: source of the value}`` for ``NAME = <number>`` statements.

    References:
        No mathematical equation is evaluated.

    """
    constants: dict[str, str] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, (int, float))
        ):
            constants[node.targets[0].id] = segment(lines, node.value) or ""
    return constants


#: Assertion method names of ``unittest.TestCase``; any other name that a test
#: calls and that starts with ``assert`` is a helper defined in the test file.
STANDARD_ASSERTIONS = frozenset(
    name for name in dir(unittest.TestCase) if name.startswith("assert")
)


def helper_definitions(
    spans: Sequence[tuple[int, int, list[ast.AST]]],
) -> dict[str, ast.FunctionDef]:
    """Return the functions of a module whose name looks like an assertion.

    Args:
        spans: Result of :func:`enclosing_chain`.

    Returns:
        ``{name: first definition}`` for every function or method (at any
        depth) named ``assert...`` or ``assert_...`` that is not a
        ``unittest`` method.

    References:
        No mathematical equation is evaluated.

    """
    found: dict[str, ast.FunctionDef] = {}
    for _first, _last, chain in spans:
        node = chain[-1]
        if (
            isinstance(node, ast.FunctionDef)
            and node.name.startswith("assert")
            and node.name not in STANDARD_ASSERTIONS
        ):
            found.setdefault(node.name, node)
    return found


def helper_tolerance(
    node: ast.FunctionDef, lines: Sequence[bytes], call: ast.Call | None = None
) -> str:
    """Describe the tolerance that an assertion helper applies in one call.

    Args:
        node: The helper definition.
        lines: Source lines of the module, as bytes (see :func:`segment`).
        call: The call of the helper in the test. Its positional and keyword
            arguments are mapped to the parameter names of the helper.

    Returns:
        ``via NAME: ...``. For each tolerance-like parameter
        (:data:`TOLERANCE_KEYS`) and for each defaulted parameter that the
        call overrides: ``key=value`` with the value passed in the call, else
        the default. Failing that, the ``rel_tol`` and ``abs_tol`` keywords of
        the first ``isclose`` in the body, else the comparison of the first
        order assertion in the body
        (``abs(actual - float(text)) <= half_unit(text)``), else the keywords
        of the first ``assertAlmostEqual``, else ``not resolved``.

    References:
        No mathematical equation is evaluated.

    """
    arguments = node.args
    params = [a.arg for a in arguments.args if a.arg != "self"]
    defaults: dict[str, ast.AST] = dict(
        zip(
            params[len(params) - len(arguments.defaults) :],
            arguments.defaults,
            strict=True,
        )
    )
    for kwonly, value in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True):
        if value is not None:
            defaults[kwonly.arg] = value
    passed: dict[str, ast.AST] = {}
    if call is not None:
        passed.update(zip(params, call.args, strict=False))
        passed.update({k.arg: k.value for k in call.keywords if k.arg})
    shown = []
    for key in [*params, *(k.arg for k in arguments.kwonlyargs)]:
        if key in passed and (key in TOLERANCE_KEYS or key in defaults):
            shown.append(f"{key}={normalized(segment(lines, passed[key]) or '')}")
        elif key in defaults and key in TOLERANCE_KEYS:
            shown.append(f"{key}={normalized(segment(lines, defaults[key]) or '')}")
    if shown:
        return f"via {node.name}: " + ", ".join(sorted(shown))
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        name = getattr(child.func, "attr", getattr(child.func, "id", ""))
        if name == "isclose":
            shown = [
                f"{k.arg}={normalized(segment(lines, k.value) or '')}"
                for k in child.keywords
                if k.arg in {"rel_tol", "abs_tol"}
            ]
            if shown:
                return f"via {node.name}: " + ", ".join(sorted(shown))
        if name in {"assertLessEqual", "assertLess"} and len(child.args) >= 2:
            sign = "<=" if name == "assertLessEqual" else "<"
            left = normalized(segment(lines, child.args[0]) or "")
            right = normalized(segment(lines, child.args[1]) or "")
            return f"via {node.name}: {left} {sign} {right}"
        if name == "assertAlmostEqual":
            shown = [
                f"{k.arg}={normalized(segment(lines, k.value) or '')}"
                for k in child.keywords
                if k.arg in TOLERANCE_KEYS
            ]
            if shown:
                return f"via {node.name}: " + ", ".join(sorted(shown))
    return f"via {node.name}: not resolved"


def read_assertions(
    node: ast.FunctionDef,
    lines: Sequence[bytes],
    constants: Mapping[str, str],
    helpers: Mapping[str, ast.FunctionDef] | None = None,
) -> tuple[set[str], set[str]]:
    """Read the assertions and tolerances written in one test.

    Args:
        node: The test function.
        lines: Source lines of the module, as bytes (see :func:`segment`).
        constants: Module-level numeric constants (name to source text).
        helpers: Assertion helpers defined in the module (see
            :func:`helper_definitions`).

    Returns:
        The assertion names (``assert`` for a bare statement) and the
        tolerances as written: ``key=value`` for a keyword in
        :data:`TOLERANCE_KEYS` or a third positional ``places`` of
        ``assertAlmostEqual`` (a name bound to a module-level number is shown
        with its value), ``places=7 (default)`` for ``assertAlmostEqual``
        without either, ``exact`` for the equality assertions, ``bound<=LIMIT``
        (with the sign of the assertion and the limit as written) for the order
        assertions, and ``via NAME: ...`` for an assertion helper of
        the file, with the tolerance passed in that call (see
        :func:`helper_tolerance`). The tolerances are pooled over the whole
        test: every call in the body counts, whichever value it checks.

    References:
        No mathematical equation is evaluated.

    """
    assertions: set[str] = set()
    tolerances: set[str] = set()

    def shown(value: ast.AST) -> str:
        """Return the source of a tolerance value with a resolved constant.

        Args:
            value: Syntax node of the value.

        Returns:
            Normalised source text, followed by the constant it names.

        References:
            No mathematical equation is evaluated.

        """
        source = normalized(segment(lines, value) or "")
        if isinstance(value, ast.Name) and value.id in constants:
            source += f" (= {constants[value.id]})"
        return source

    for child in ast.walk(node):
        if isinstance(child, ast.Assert):
            assertions.add("assert")
        if not isinstance(child, ast.Call):
            continue
        name = getattr(child.func, "attr", getattr(child.func, "id", ""))
        keywords = {k.arg: k.value for k in child.keywords if k.arg}
        for key, value in keywords.items():
            if key in TOLERANCE_KEYS:
                tolerances.add(f"{key}={shown(value)}")
        if not name.startswith("assert"):
            continue
        assertions.add(name)
        if name in EXACT_ASSERTIONS:
            tolerances.add("exact")
        elif name in BOUND_ASSERTIONS:
            if len(child.args) >= 2:
                limit = shown(child.args[1])
                tolerances.add(f"bound{BOUND_SIGNS[name]}{limit}")
            else:
                tolerances.add("bound")
        elif name == "assertAlmostEqual":
            if "places" not in keywords and "delta" not in keywords:
                if len(child.args) >= 3:
                    tolerances.add(f"places={shown(child.args[2])}")
                else:
                    tolerances.add("places=7 (default)")
        elif name not in STANDARD_ASSERTIONS and helpers is not None:
            if name in helpers:
                tolerances.add(helper_tolerance(helpers[name], lines, child))
            else:
                tolerances.add(f"via {name}: not defined in the file")
    return assertions, tolerances


def profile_tests(
    tree: ast.Module,
    text: str,
    wanted: set[str],
    helpers: Mapping[str, ast.FunctionDef],
) -> dict[str, dict[str, Any]]:
    """Read the assertions, tolerances and written numbers of some tests.

    Args:
        tree: Parsed module.
        text: Source of the module.
        wanted: Names of the tests to read.
        helpers: Assertion helpers of the module (:func:`helper_definitions`).

    Returns:
        ``{test name: {"assertions": set, "tolerances": set, "numbers": set}}``
        where ``numbers`` holds the numbers written in the test and in the
        module-level assignments whose name the test uses.

    References:
        No mathematical equation is evaluated.

    """
    lines = text.encode("utf-8").splitlines(keepends=True)
    constants = module_constants(tree, lines)
    assigned = {
        target.id: stmt.value
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        for target in stmt.targets
        if isinstance(target, ast.Name)
    }
    profile: dict[str, dict[str, Any]] = {}
    for name, node in method_nodes(tree).items():
        if name not in wanted:
            continue
        assertions, tolerances = read_assertions(node, lines, constants, helpers)
        numbers = numeric_literals(node, lines)
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and child.id in assigned:
                numbers |= numeric_literals(assigned[child.id], lines)
        profile[name] = {
            "assertions": assertions,
            "tolerances": tolerances,
            "numbers": numbers,
        }
    return profile


def value_link(
    tests: Sequence[str],
    profile: Mapping[str, Mapping[str, Any]],
    uses_stored: bool,
    leaves: Mapping[str, float],
) -> tuple[str, int]:
    """Classify how the tests of a file tie to the stored values of a fixture.

    Args:
        tests: Names of the tests that name the fixture.
        profile: Result of :func:`profile_tests`.
        uses_stored: Whether the module reads the catalogue file and uses the
            ID as a string constant.
        leaves: Numeric outputs of the fixture (see :func:`fx_leaves`).

    Returns:
        ``(link, matched)``. ``stored_file`` when ``uses_stored``;
        ``literal_match`` when a number written in a test (or in a module
        assignment it names) equals a stored output to the digits written,
        with the number of distinct outputs so matched; ``no_assertion`` when
        none of the tests contains an assertion; otherwise ``no_literal_match``
        (the stored outputs are short numbers or text, or the test recomputes
        them).

    References:
        No mathematical equation is evaluated.

    """
    numbers: set[tuple[float, int]] = set()
    asserted = False
    for name in tests:
        numbers |= profile[name]["numbers"]
        asserted = asserted or bool(profile[name]["assertions"])
    matched = {
        key
        for key, leaf in leaves.items()
        if any(literal_matches(v, d, leaf) for v, d in numbers)
    }
    if uses_stored:
        return "stored_file", len(matched)
    if matched:
        return "literal_match", len(matched)
    if not asserted:
        return "no_assertion", 0
    return "no_literal_match", 0


def fx_consumers(
    root: Path, catalogue: Mapping[str, Mapping[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Find the consumer test files of every measurement fixture.

    Args:
        root: Repository root.
        catalogue: ``{id: stored fixture record}``.

    Returns:
        ``{id: [consumer record]}`` over every ``test_*.py`` file under
        ``tests`` except the registry test, the files sorted by path. The
        assertions and tolerances of a record are the union over the whole of
        each listed test, not only over the statements that check this
        fixture. A record has the
        file, the tests that name the fixture (directly, or through a class
        that names it in its docstring or in a helper method such as
        ``setUp``), the subset of those that name it in their own text
        (``named_in_body``; the others are attributed through the class), the
        scope labels, the assertion names, the tolerances as
        written, the value link and the number of stored outputs that a number
        written in a test equals.

    References:
        No mathematical equation is evaluated.

    """
    result: dict[str, list[dict[str, Any]]] = {}
    for path in sorted((root / "tests").rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative == "tests/test_oracle_registry.py" or not path.name.startswith(
            "test_"
        ):
            continue
        text = path.read_text(encoding="utf-8")
        if not FX_PATTERN.search(text):
            continue
        tree = parse_text(text)
        spans = enclosing_chain(tree)
        mentions = fx_mentions(text, spans)
        every = set(method_nodes(tree))
        wanted: set[str] = set()
        for found in mentions.values():
            wanted |= set(found["tests"])
            for class_name in found["classes"]:
                wanted |= {n for n in every if n.startswith(class_name + ".")}
        profile = profile_tests(tree, text, wanted, helper_definitions(spans))
        reads_catalogue = "fixtures.json" in text and relative not in META_TEST_FILES
        strings = (
            {
                n.value
                for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            }
            if reads_catalogue
            else set()
        )
        for identifier, found in sorted(mentions.items()):
            names = set(found["tests"])
            for class_name in found["classes"]:
                names |= {n for n in profile if n.startswith(class_name + ".")}
            tests = sorted(names)
            leaves = fx_leaves(catalogue.get(identifier, {}).get("outputs", {}))
            if tests:
                link, matched = value_link(
                    tests, profile, identifier in strings, leaves
                )
            else:
                link, matched = "file_level_only", 0
            result.setdefault(identifier, []).append(
                {
                    "file": relative,
                    "tests": tests,
                    "named_in_body": sorted(found["tests"]),
                    "scopes": sorted(found["scopes"]),
                    "assertions": sorted(
                        {a for n in tests for a in profile[n]["assertions"]}
                    ),
                    "tolerances": sorted(
                        {t for n in tests for t in profile[n]["tolerances"]}
                    ),
                    "value_link": link,
                    "matched_outputs": matched,
                }
            )
    return result


def catalogue_digest(record: Mapping[str, Any]) -> str:
    """Return the SHA-256 digest of one stored fixture record.

    Args:
        record: One element of ``fixtures`` in the catalogue file.

    Returns:
        The hexadecimal digest of the canonical JSON text (sorted keys,
        compact separators, ASCII), which depends only on the stored values.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def reference_entries(root: Path) -> dict[str, str]:
    """Return the entries of ``docs/references.md`` by key.

    Args:
        root: Repository root.

    Returns:
        ``{key: entry text with whitespace collapsed}`` for every ``## REF-...``
        heading.

    References:
        No mathematical equation is evaluated.

    """
    text = (root / "docs" / "references.md").read_text(encoding="utf-8")
    parts = re.split(r"^## (REF-[A-Za-z0-9-]+)[ 	]*$", text, flags=re.MULTILINE)
    return {parts[i]: normalized(parts[i + 1]) for i in range(1, len(parts) - 1, 2)}


def other_reference_files(root: Path, files: Sequence[str]) -> dict[str, list[str]]:
    """Find the fixture IDs named in files outside the tests.

    Args:
        root: Repository root.
        files: Repository-relative paths to scan.

    Returns:
        ``{id: [files]}``.

    References:
        No mathematical equation is evaluated.

    """
    found: dict[str, list[str]] = {}
    for relative in files:
        text = (root / relative).read_text(encoding="utf-8")
        for identifier in sorted(set(FX_PATTERN.findall(text))):
            found.setdefault(identifier, []).append(relative)
    return found


def build_measurement(root: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build the registry section of the measurement fixtures.

    Args:
        root: Repository root.
        spec: ``MEASUREMENT`` of the metadata module.

    Returns:
        ``catalogue`` (the stored file and its recorded environment),
        ``producer``, ``external_files`` and ``fixtures`` (one record per
        stored fixture, in catalogue order).

    References:
        No mathematical equation is evaluated.

    """
    catalogue_path = root / spec["catalogue"]["path"]
    stored = json.loads(catalogue_path.read_text(encoding="utf-8"))
    records = {r["id"]: r for r in stored["fixtures"]}
    consumers = fx_consumers(root, records)
    elsewhere = other_reference_files(root, spec["other_reference_files"])
    producer = dict(spec["producer"])
    scan = transitive_scan(root, root / producer["file"])
    producer["found_imports_uncertis"] = scan["imports_uncertis"]
    producer["found_third_party_imports"] = scan["third_party"]
    producer["found_local_modules"] = scan["local_modules"]
    names = [Path(item["path"]).name for item in spec["external_files"]]
    names.append(Path(spec["catalogue"]["path"]).name)
    readers: dict[str, list[str]] = {name: [] for name in names}
    scanned = [
        p.relative_to(root).as_posix() for p in sorted((root / "tests").rglob("*.py"))
    ] + list(spec["other_reference_files"])
    for relative in scanned:
        text = (root / relative).read_text(encoding="utf-8")
        for name in names:
            if name in text:
                readers[name].append(relative)
    external = [
        {
            "path": item["path"],
            "role": item["role"],
            "sha256_lf": sha256_lf(root / item["path"]),
            "bytes_lf": len(lf_bytes(root / item["path"])),
            "read_by": readers[Path(item["path"]).name],
        }
        for item in spec["external_files"]
    ]
    fixtures = []
    for record in stored["fixtures"]:
        identifier = record["id"]
        cls = record["evidence"]
        kind = spec["reference_kinds"].get(cls, NOT_RECORDED)
        published = spec["published"].get(identifier)
        entry: dict[str, Any] = {
            "id": identifier,
            "wp": record["wp"],
            "title": record["title"],
            "catalogue_evidence_class": cls,
            "reference_kind": kind,
            "catalogue_check": record["check"],
            "printed_value_discrepancy": "source_discrepancy" in record,
            "catalogue_digest": catalogue_digest(record),
            "source": (
                {
                    "key": published[0],
                    "location": published[1],
                    "location_named_in_reference_entry": published[2] is not None,
                    "named_token": published[2],
                }
                if published
                else None
            ),
            "data_files": [
                f["path"]
                for f in external
                if identifier in spec["external_users"].get(f["path"], [])
            ],
            "other_references": elsewhere.get(identifier, []),
            "consumers": consumers.get(identifier, []),
        }
        fixtures.append(entry)
    return {
        "catalogue": data_file_record(root, spec["catalogue"]),
        "catalogue_read_by": readers[Path(spec["catalogue"]["path"]).name],
        "table": spec["table"],
        "producer": producer,
        "external_files": external,
        "regenerate": spec["regenerate"],
        "fixtures": fixtures,
    }


def best_value_link(entry: Mapping[str, Any]) -> str:
    """Return the strongest value link among the consumers of a fixture.

    Args:
        entry: A measurement fixture record.

    Returns:
        One of :data:`VALUE_LINKS`, or ``"no_consumer"``.

    References:
        No mathematical equation is evaluated.

    """
    links = [c["value_link"] for c in entry["consumers"]]
    for link in VALUE_LINKS:
        if link in links:
            return link
    return "no_consumer"


def fx_identifiers_in_tests(root: Path) -> dict[str, set[str]]:
    """Find every ``FX-`` identifier that a file under ``tests`` names.

    Args:
        root: Repository root.

    Returns:
        ``{id: {files}}`` over every Python file under ``tests`` except the
        registry test (which quotes identifiers to test the checks). Only the
        hyphenated form is found: a test named ``test_fx_NN_...`` whose text
        lacks the identifier is not seen (the names are not identifiers, so
        they cannot be checked against the catalogue).

    References:
        No mathematical equation is evaluated.

    """
    used: dict[str, set[str]] = {}
    for path in sorted((root / "tests").rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative == "tests/test_oracle_registry.py":
            continue
        for identifier in FX_PATTERN.findall(path.read_text(encoding="utf-8")):
            used.setdefault(identifier, set()).add(relative)
    return used


def unregistered_fx_problems(
    used: Mapping[str, set[str]], registered: Sequence[str], spec: Mapping[str, Any]
) -> list[str]:
    """Report the ``FX-`` identifiers that tests name and the registry lacks.

    Args:
        used: Result of :func:`fx_identifiers_in_tests`.
        registered: Registered measurement fixture IDs.
        spec: ``MEASUREMENT`` of the metadata module.

    Returns:
        One problem per unregistered ID, naming the files, the catalogue to
        add it to and the regeneration command.

    References:
        No mathematical equation is evaluated.

    """
    return [
        f"unknown fixture ID {identifier} named in "
        + ", ".join(sorted(files))
        + f". Add the fixture to the catalogue {spec['catalogue']['path']} "
        f"(its generator is {spec['producer']['file']}), then run `{COMMAND}`"
        for identifier, files in sorted(used.items())
        if identifier not in registered
    ]


def check_external_files(
    root: Path, section: Mapping[str, Any], spec: Mapping[str, Any]
) -> list[str]:
    """Report a stored external data file of the catalogue that is not registered.

    Args:
        root: Repository root.
        section: ``measurement_fixtures`` of the registry.
        spec: ``MEASUREMENT`` of the metadata module.

    Returns:
        One problem for each file under the external data folder that the
        registry does not list, naming the table to edit.

    References:
        No mathematical equation is evaluated.

    """
    registered = {item["path"] for item in section["external_files"]}
    folder = root / spec["external_directory"]
    found = (
        sorted(p.relative_to(root).as_posix() for p in folder.rglob("*") if p.is_file())
        if folder.is_dir()
        else []
    )
    return [
        f"stored file {relative} is not registered. Add it to external_files in "
        f"MEASUREMENT of {META}, then run `{COMMAND}`"
        for relative in found
        if relative not in registered
    ]


def check_measurement(
    root: Path, registry: Mapping[str, Any], spec: Mapping[str, Any]
) -> list[str]:
    """Check the measurement fixture section against the repository.

    Args:
        root: Repository root.
        registry: The registry (stored or built).
        spec: ``MEASUREMENT`` of the metadata module.

    Returns:
        Problem descriptions: a catalogue fixture that is not registered (or the
        reverse), a duplicate or malformed ID, an ``FX-`` ID named in a test
        that is not in the catalogue, a fixture with no consumer, a consumer
        file or test that does not exist, a recorded tolerance that no longer
        occurs in the tests it is read from, an unknown reference kind, a
        published fixture without a source (or another one with a source), a
        source key that is not in ``docs/references.md`` or a location text
        that its entry no longer holds, a changed catalogue or external file
        digest, and a producer that imports ``uncertis`` or an unlisted
        third-party module.

    References:
        No mathematical equation is evaluated.

    """
    section = registry["measurement_fixtures"]
    problems: list[str] = []
    stored = json.loads((root / spec["catalogue"]["path"]).read_text(encoding="utf-8"))
    catalogue_ids = [r["id"] for r in stored["fixtures"]]
    registered = [e["id"] for e in section["fixtures"]]
    if len(set(registered)) != len(registered):
        problems.append("duplicate measurement fixture ID in the registry")
    for identifier in registered:
        if not FX_ID_FORM.match(identifier):
            problems.append(f"malformed measurement fixture ID {identifier!r}")
    for identifier in sorted(set(catalogue_ids) - set(registered)):
        problems.append(
            f"{identifier}: in the catalogue but not registered; run `{COMMAND}`"
        )
    for identifier in sorted(set(registered) - set(catalogue_ids)):
        problems.append(f"{identifier}: registered but not in the catalogue")
    problems += unregistered_fx_problems(
        fx_identifiers_in_tests(root), registered, spec
    )
    published_kind = spec["reference_kinds"]["published_value_reproduced"]
    records = {r["id"]: r for r in stored["fixtures"]}
    references = reference_entries(root)
    cache: dict[str, Any] = {}
    for entry in section["fixtures"]:
        problems += check_measurement_entry(
            root, entry, spec, published_kind, references, cache
        )
        record = records.get(entry["id"])
        if record is not None and catalogue_digest(record) != entry["catalogue_digest"]:
            problems.append(
                f"{entry['id']}: the catalogue record changed since it was "
                f"registered; a deliberate refresh is regenerated with "
                f"`{section['regenerate']}` and registered with `{COMMAND} "
                "--reason TEXT`"
            )
    problems += check_external_files(root, section, spec)
    for item in section["external_files"]:
        problems += check_data_file(
            root,
            "FX-catalogue",
            {"path": item["path"], "sha256_lf": item["sha256_lf"]},
            section["regenerate"],
        )
    problems += check_data_file(
        root, "FX-catalogue", section["catalogue"], section["regenerate"]
    )
    probe = {"id": "FX-catalogue", "producer": section["producer"]}
    problems += check_producer(root, probe)
    return problems


def check_measurement_entry(
    root: Path,
    entry: Mapping[str, Any],
    spec: Mapping[str, Any],
    published_kind: str,
    references: Mapping[str, str] | None = None,
    cache: dict[str, Any] | None = None,
) -> list[str]:
    """Check one measurement fixture record.

    Args:
        root: Repository root.
        entry: The record.
        spec: ``MEASUREMENT`` of the metadata module.
        published_kind: Reference kind name of a published example.
        references: Result of :func:`reference_entries`; read when omitted.
        cache: Parsed consumer files shared between calls (optional).

    Returns:
        Problem descriptions for this fixture.

    References:
        No mathematical equation is evaluated.

    """
    identifier = entry["id"]
    problems: list[str] = []
    if entry["reference_kind"] not in set(spec["reference_kinds"].values()):
        problems.append(f"{identifier}: unknown reference kind")
    if (entry["reference_kind"] == published_kind) != (entry["source"] is not None):
        problems.append(
            f"{identifier}: a published example needs a source (key and "
            "location), and only a published example has one"
        )
    source = entry["source"]
    if source is not None:
        if references is None:
            references = reference_entries(root)
        text = references.get(source["key"])
        if text is None:
            problems.append(
                f"{identifier}: {source['key']} is not in docs/references.md"
            )
        elif source["named_token"] is not None and source["named_token"] not in text:
            problems.append(
                f"{identifier}: {source['key']} no longer contains "
                f"{source['named_token']!r}"
            )
    if not any(c["tests"] for c in entry["consumers"]):
        problems.append(
            f"{identifier}: registered fixture that no test names (a test needs the "
            "ID in its name, docstring or body, or in the docstring of its class)"
        )
    for consumer in entry["consumers"]:
        path = root / consumer["file"]
        if not path.is_file():
            problems.append(f"{identifier}: consumer {consumer['file']} is missing")
            continue
        key = consumer["file"]
        if cache is None or key not in cache:
            text = path.read_text(encoding="utf-8")
            parsed = (
                text,
                text.encode("utf-8").splitlines(keepends=True),
                method_nodes(parse_text(text)),
            )
            if cache is not None:
                cache[key] = parsed
        else:
            parsed = cache[key]
        text, lines, nodes = parsed
        body = ""
        for name in consumer["tests"]:
            if name not in nodes:
                problems.append(f"{identifier}: {consumer['file']} has no test {name}")
            else:
                body += normalized(segment(lines, nodes[name]) or "")
        for tolerance in consumer["tolerances"]:
            if tolerance.startswith("via "):
                helper = tolerance[4:].split(":", 1)[0]
                if f"def {helper}(" not in text:
                    problems.append(
                        f"{identifier}: helper {helper} of {consumer['file']} "
                        "is not defined there any more"
                    )
                continue
            if tolerance.startswith("bound"):
                value = tolerance[len("bound") :].lstrip("<>=")
            else:
                value = tolerance.split("=", 1)[1] if "=" in tolerance else ""
            value = value.split(" (=")[0]
            if value and "(default)" not in value and value not in body:
                problems.append(
                    f"{identifier}: tolerance {tolerance!r} not found in the "
                    f"tests of {consumer['file']}"
                )
    for relative in entry["data_files"]:
        if not (root / relative).is_file():
            problems.append(f"{identifier}: data file {relative} is missing")
    return problems


# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------


def resolve(data: Any, path: Sequence[str]) -> Any:
    """Follow a key path in loaded JSON.

    Args:
        data: Loaded JSON.
        path: Keys to follow.

    Returns:
        The value (a list becomes its length), or ``"not recorded"``.

    References:
        No mathematical equation is evaluated.

    """
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return NOT_RECORDED
        data = data[key]
    return len(data) if isinstance(data, list) else data


def data_file_record(root: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Describe one stored data file.

    Args:
        root: Repository root.
        spec: Metadata of the file (path, role, counts, environment).

    Returns:
        The path, role, digest, size, counts and recorded environment.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    path = root / spec["path"]
    data = json.loads(path.read_text(encoding="utf-8"))
    record: dict[str, Any] = {
        "path": spec["path"],
        "role": spec["role"],
        "sha256_lf": sha256_lf(path),
        "bytes_lf": len(path.read_bytes().replace(b"\r\n", b"\n")),
        "counts": {k: resolve(data, p) for k, p in spec["counts"].items()},
        "recorded_environment": {
            k: resolve(data, p) for k, p in spec["environment"].items()
        }
        or NOT_RECORDED,
    }
    return record


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def axis_labels(tags: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the axes with ``*`` appended for optional-only axes.

    Args:
        tags: Oracle type tags.

    Returns:
        Labels such as ``["E1", "E2", "E3*"]``.

    References:
        No mathematical equation is evaluated.

    """
    firm: set[str] = set()
    optional: set[str] = set()
    for tag in tags:
        if tag["type"] == "statistical" and not tag.get("replicated", False):
            continue
        axis = AXIS_OF_TYPE[tag["type"]]
        (optional if tag.get("optional") else firm).add(axis)
    return sorted(firm) + [a + "*" for a in sorted(optional - firm)]


def grade_labels(tags: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the evidence grades with ``*`` appended for optional-only grades.

    Args:
        tags: Oracle type tags.

    Returns:
        Labels such as ``["A", "B", "D*"]``; empty for statistical tags alone.

    References:
        No mathematical equation is evaluated.

    """
    firm: set[str] = set()
    optional: set[str] = set()
    for tag in tags:
        grade = GRADE_OF_TYPE.get(tag["type"])
        if grade is None:
            continue
        (optional if tag.get("optional") else firm).add(grade)
    return sorted(firm) + [g + "*" for g in sorted(optional - firm)]


def grade_counts(entries: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count the entries by each grade they hold without an optional check.

    Args:
        entries: Built registry entries.

    Returns:
        The number of entries per grade, the number with at least one of
        A, B or C, the number with D or E only, and the number with none.

    References:
        No mathematical equation is evaluated.

    """
    counts = dict.fromkeys(GRADES, 0)
    strong = weak_only = none = 0
    for entry in entries:
        firm = {g for g in entry["evidence_grades"] if not g.endswith("*")}
        for grade in firm:
            counts[grade] += 1
        if firm & {"A", "B", "C"}:
            strong += 1
        elif firm:
            weak_only += 1
        else:
            none += 1
    return {
        **counts,
        "with_A_B_or_C": strong,
        "with_D_or_E_only": weak_only,
        "without_accuracy_grade": none,
    }


def build_entry(
    root: Path, entry: Mapping[str, Any], scan: dict[str, Any]
) -> dict[str, Any]:
    """Join one metadata entry with the facts read from the repository.

    Args:
        root: Repository root.
        entry: Hand-written metadata.
        scan: Result of :func:`consumer_scan`.

    Returns:
        The registry entry.

    References:
        No mathematical equation is evaluated.

    """
    producer = dict(entry["producer"])
    producer_file: str | None = producer.get("file")
    consumers: list[dict[str, Any]]
    if entry["consumers"] == "discovered":
        found = scan.get(entry["id"], {}).get("used", {})
        consumers = [
            {"file": file, "tests": tests} for file, tests in sorted(found.items())
        ]
        if producer_file is None:
            # The producer is the consumer test module that names the ID.
            own = [c["file"] for c in consumers if c["tests"]]
            producer["file"] = own[0] if len(own) == 1 else NOT_RECORDED
            producer_file = producer["file"]
    else:
        consumers = [dict(c) for c in entry["consumers"]]
    if (
        producer.get("language") == "python"
        and producer_file is not None
        and producer_file != NOT_RECORDED
    ):
        found_scan = transitive_scan(root, root / producer_file)
        producer["found_imports_uncertis"] = found_scan["imports_uncertis"]
        producer["found_third_party_imports"] = found_scan["third_party"]
        producer["found_local_modules"] = found_scan["local_modules"]
        if producer.get("function"):
            producer["uses_decimal"] = function_reaches_decimal(
                root / producer_file, producer["function"]
            )
    else:
        producer["found_imports_uncertis"] = "not applicable"
        producer["found_third_party_imports"] = "not applicable"
        producer["found_local_modules"] = "not applicable"
    result = {
        "id": entry["id"],
        "kind": entry["kind"],
        "estimand": entry["estimand"],
        "oracle_type": entry["oracle_types"][0]["type"],
        "oracle_types": [dict(t) for t in entry["oracle_types"]],
        "evidence_axes": axis_labels(entry["oracle_types"]),
        "evidence_grades": grade_labels(entry["oracle_types"]),
        "producer": producer,
        "consumers": consumers,
        "data_files": [data_file_record(root, s) for s in entry["data_files"]],
        "tolerances": [dict(t) for t in entry["tolerances"]],
        "packages": list(entry["packages"]),
        "adr": entry["adr"],
        "regenerate": entry["regenerate"],
        "source_read_level": entry["source_read_level"],
    }
    return result


def build_registry(root: Path = ROOT) -> dict[str, Any]:
    """Build the registry without the mutation outcomes.

    Args:
        root: Repository root.

    Returns:
        The registry as a JSON-ready mapping.

    References:
        No mathematical equation is evaluated.

    """
    meta = metadata(root)
    scan = consumer_scan(root)
    entries = [build_entry(root, e, scan) for e in meta.ENTRIES]
    return {
        "schema": SCHEMA,
        "generator": "tools/generate_oracle_registry.py",
        "metadata": "tools/oracle_registry_metadata.py",
        "digest_note": (
            "sha256_lf is the SHA-256 of the file with CRLF replaced by LF, "
            "equal on every platform; raw-byte digests are not stored because "
            "a Windows checkout changes them."
        ),
        "axis_rule": (
            "E1: exact_rational, metamorphic; E2: arbitrary_precision, "
            "published_reference; E3: external_library; E4: statistical only "
            "with replicates. A * marks an axis that is shown only by an "
            "optional check (skipped when the library is absent). No other "
            "axis (E0, E5, E6) is claimed."
        ),
        "grade_rule": (
            "A: exact_rational (exact arithmetic on the stated inputs); "
            "B: arbitrary_precision (an independent high-precision value; "
            "how the producer checks its own convergence is in its "
            "independence note); C: published_reference; D: external_library "
            "(parity with another implementation); E: metamorphic (an "
            "invariant, no accuracy by itself). A statistical tag carries no "
            "grade. The grade follows the type tag and is not a review of the "
            "producer. A * marks a grade shown only by an optional check."
        ),
        "grade_counts": grade_counts(entries),
        "entries": entries,
        "unregistered_data_files": dict(meta.UNREGISTERED_DATA_FILES),
        "measurement_fixtures": build_measurement(root, meta.MEASUREMENT),
    }


def existing_registry(root: Path) -> dict[str, Any] | None:
    """Return the stored registry, or None when there is none.

    Args:
        root: Repository root.

    Returns:
        The loaded registry or None.

    References:
        No mathematical equation is evaluated.

    """
    path = root / REGISTRY
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def data_records(registry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """List every stored-file record of a registry.

    Args:
        registry: The registry.

    Returns:
        The data file records of the entries, then the measurement catalogue
        file and its external data files.

    References:
        No mathematical equation is evaluated.

    """
    records = [r for entry in registry["entries"] for r in entry["data_files"]]
    section = registry.get("measurement_fixtures")
    if section is not None:
        records.append(section["catalogue"])
        records.extend(section["external_files"])
    return records


def carry_history(
    new: dict[str, Any], old: dict[str, Any] | None, reason: str | None
) -> list[str]:
    """Keep the history of digests that changed, and refuse an unreviewed one.

    Args:
        new: Registry just built (modified in place).
        old: Stored registry or None.
        reason: Review reason given on the command line.

    Returns:
        The paths whose digest changed.

    Raises:
        SystemExit: If a digest changed and no reason is given.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    changed: list[str] = []
    old_files: dict[str, dict[str, Any]] = {}
    if old is not None:
        for record in data_records(old):
            old_files[record["path"]] = record
    for record in data_records(new):
        before = old_files.get(record["path"])
        history = list(before.get("history", [])) if before else []
        if before is not None and before["sha256_lf"] != record["sha256_lf"]:
            changed.append(record["path"])
            if not reason:
                continue
            history.append({"sha256_lf": before["sha256_lf"], "reason": reason})
        if history:
            record["history"] = history
    if changed and not reason:
        raise SystemExit(
            "digest changed for "
            + ", ".join(changed)
            + ": a reference refresh is a reviewed change; rerun with "
            "--reason TEXT to record the previous digest"
        )
    return changed


def mutation_report() -> list[dict[str, Any]]:
    """Run every mutation check and the unmutated control.

    Returns:
        One record per mutation: key, defect, what is patched, the suites, the
        control outcome (``control_failed`` must be empty), the failing tests
        with the defect installed and ``caught``.

    References:
        No mathematical equation is evaluated.

    """
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
    import oracle_mutations as om

    report: list[dict[str, Any]] = []
    for mutation in om.MUTATIONS:
        control = om.run_suites(mutation.suites)
        outcome = om.run_mutation(mutation)
        required = [
            t for t in outcome["failed"] if "numpy" not in t and "scipy" not in t
        ]
        record: dict[str, Any] = {
            "key": mutation.key,
            "defect": mutation.defect,
            "patched": mutation.patched,
            "suites": list(mutation.suites),
            "control_failed": control["failed"],
            "caught": bool(outcome["failed"]) and not control["failed"],
            "required_failing_tests": required,
        }
        if mutation.fixture:
            record["fixture"] = mutation.fixture
            record["reference_kind"] = mutation.reference_kind
        report.append(record)
    return report


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def check_ids(entries: Sequence[Mapping[str, Any]]) -> list[str]:
    """Report duplicate and malformed fixture IDs.

    Args:
        entries: Registry entries.

    Returns:
        Problem descriptions, empty when the IDs are unique and well formed.

    References:
        No mathematical equation is evaluated.

    """
    problems: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        identifier = entry["id"]
        if identifier in seen:
            problems.append(f"duplicate fixture ID {identifier}")
        seen.add(identifier)
        if not ID_PATTERN.match(identifier):
            problems.append(f"malformed fixture ID {identifier!r}")
    return problems


def check_references(
    entries: Sequence[Mapping[str, Any]], scan: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Report IDs that a test refers to but the registry does not hold.

    Args:
        entries: Registry entries.
        scan: Result of :func:`consumer_scan`.

    Returns:
        Problem descriptions.

    References:
        No mathematical equation is evaluated.

    """
    known = {entry["id"] for entry in entries}
    return [
        f"unknown fixture ID {identifier} referenced in "
        + ", ".join(sorted(slot["mentioned"]))
        + f". Add an _af(...) entry to ACCEPTANCE_ENTRIES in {META}, then run "
        f"`{COMMAND}`"
        for identifier, slot in sorted(scan.items())
        if identifier not in known
    ]


def check_consumers(root: Path, entry: Mapping[str, Any]) -> list[str]:
    """Report a registered fixture that no consumer test uses.

    Args:
        root: Repository root.
        entry: One registry entry.

    Returns:
        Problem descriptions. An acceptance fixture needs at least one test
        file that uses its ID; a stored-data fixture needs each declared
        consumer file to exist and to contain the declared token.

    References:
        No mathematical equation is evaluated.

    """
    identifier = entry["id"]
    consumers = entry["consumers"]
    if not consumers:
        return [f"{identifier}: registered fixture with no consumer"]
    problems: list[str] = []
    for consumer in consumers:
        path = root / consumer["file"]
        if not path.is_file():
            problems.append(f"{identifier}: consumer {consumer['file']} is missing")
        elif "token" in consumer and consumer["token"] not in path.read_text(
            encoding="utf-8"
        ):
            problems.append(
                f"{identifier}: {consumer['file']} no longer contains "
                f"{consumer['token']!r}"
            )
    return problems


def check_data_file(
    root: Path, identifier: str, record: Mapping[str, Any], regenerate: str
) -> list[str]:
    """Report a stored data file whose digest differs from the registry.

    Args:
        root: Repository root.
        identifier: Fixture ID.
        record: Registry record of the file.
        regenerate: Command that regenerates the data.

    Returns:
        Problem descriptions with the regeneration command.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    path = root / record["path"]
    if not path.is_file():
        return [f"{identifier}: data file {record['path']} is missing"]
    digest = sha256_lf(path)
    if digest == record["sha256_lf"]:
        return []
    return [
        f"{identifier}: {record['path']} has digest {digest} but the registry "
        f"holds {record['sha256_lf']}. A deliberate refresh is regenerated with "
        f"`{regenerate}` and then registered with `{COMMAND} --reason TEXT`; "
        "an unintended change must be reverted."
    ]


def check_producer(root: Path, entry: Mapping[str, Any]) -> list[str]:
    """Compare the declared and the found imports of a producer.

    Args:
        root: Repository root.
        entry: One registry entry.

    Returns:
        Problem descriptions. For a Python producer the syntax-tree scan must
        agree with ``imports_uncertis`` in both directions; a producer in
        another language must declare ``"not applicable"``.

    References:
        No mathematical equation is evaluated.

    """
    identifier = entry["id"]
    producer = entry["producer"]
    declared = producer["imports_uncertis"]
    if producer["language"] != "python":
        if declared != "not applicable":
            return [f"{identifier}: non-Python producer must declare not applicable"]
        return []
    file = producer["file"]
    if file in (None, NOT_RECORDED) or not (root / file).is_file():
        return [f"{identifier}: producer file {file!r} is missing"]
    scan = transitive_scan(root, root / file)
    found = scan["imports_uncertis"]
    if declared is False and found:
        via = (
            f" (it also reads {', '.join(scan['local_modules'])})"
            if scan["local_modules"]
            else ""
        )
        return [
            f"{identifier}: producer {file}{via} imports uncertis (by syntax "
            "tree, following repository modules) but the registry says it does not"
        ]
    if declared is False:
        allowed = set(producer.get("allowed_third_party") or [])
        extra = sorted(set(scan["third_party"]) - allowed)
        if extra:
            return [
                f"{identifier}: producer {file} imports {', '.join(extra)}, which "
                f"the independence statement does not allow (allowed: "
                f"{sorted(allowed)}); edit allowed_third_party in {META} or "
                "remove the import"
            ]
    if declared is True and not found:
        return [
            f"{identifier}: the registry says producer {file} imports uncertis "
            "but the syntax tree shows no such import"
        ]
    return []


def check_tolerances(root: Path, entry: Mapping[str, Any]) -> list[str]:
    """Check that each stated tolerance is still written in its source.

    Args:
        root: Repository root.
        entry: One registry entry.

    Returns:
        Problem descriptions.

    References:
        No mathematical equation is evaluated.

    """
    problems: list[str] = []
    for tolerance in entry["tolerances"]:
        path = root / tolerance["file"]
        if not path.is_file():
            problems.append(
                f"{entry['id']}: tolerance file {tolerance['file']} is missing"
            )
            continue
        if "class" in tolerance:
            text = class_source(path, tolerance["class"])
        else:
            text = path.read_text(encoding="utf-8")
        if tolerance["token"] not in text:
            where = tolerance.get("class", tolerance["file"])
            problems.append(
                f"{entry['id']}: tolerance text {tolerance['token']!r} not found "
                f"in {where}"
            )
    return problems


def check_tags(root: Path, entry: Mapping[str, Any]) -> list[str]:
    """Check the oracle type tags and their evidence.

    Args:
        root: Repository root.
        entry: One registry entry.

    Returns:
        Problem descriptions.

    References:
        No mathematical equation is evaluated.

    """
    problems: list[str] = []
    identifier = entry["id"]
    for tag in entry["oracle_types"]:
        if tag["type"] not in ORACLE_TYPES:
            problems.append(f"{identifier}: unknown oracle type {tag['type']!r}")
            continue
        if tag["type"] == "statistical" and not isinstance(tag.get("replicated"), bool):
            problems.append(f"{identifier}: statistical tag must state replicated")
        evidence = tag.get("evidence")
        if evidence is None:
            if tag is not entry["oracle_types"][0]:
                problems.append(f"{identifier}: tag {tag['type']} has no evidence")
        elif evidence["kind"] == "producer_uses_decimal":
            if not entry["producer"].get("uses_decimal"):
                problems.append(
                    f"{identifier}: tag {tag['type']} claims decimal evidence "
                    "but the producer function does not reach decimal"
                )
        elif evidence["kind"] == "token":
            path = root / evidence["file"]
            if "function" in evidence:
                text = function_source(path, evidence["function"])
                where = f"{evidence['function']} in {evidence['file']}"
            else:
                text = path.read_text(encoding="utf-8") if path.is_file() else ""
                where = evidence["file"]
            if evidence["token"] not in text:
                problems.append(
                    f"{identifier}: evidence {evidence['token']!r} not found in {where}"
                )
        else:
            problems.append(f"{identifier}: unknown evidence kind")
    return problems


def check_packages(root: Path, entry: Mapping[str, Any]) -> list[str]:
    """Check that the declared packages exist and are imported.

    Args:
        root: Repository root.
        entry: One registry entry.

    Returns:
        Problem descriptions. Each declared package must be a ``uncertis``
        package or module and must be imported by a consumer or the producer.

    References:
        No mathematical equation is evaluated.

    """
    imported: set[str] = set()
    files = [c["file"] for c in entry["consumers"]]
    producer = entry["producer"]
    if producer["language"] == "python" and producer["file"] not in (
        None,
        NOT_RECORDED,
    ):
        files.append(producer["file"])
    problems: list[str] = []
    for file in files:
        if not (root / file).is_file():
            problems.append(f"{entry['id']}: file {file} is missing")
            continue
        imported.update(import_scan(root / file)["uncertis_packages"])
    for package in entry["packages"]:
        base = root / "src" / "uncertis" / Path(*package.split("."))
        if not (base.is_dir() or base.with_suffix(".py").is_file()):
            problems.append(f"{entry['id']}: uncertis has no package {package!r}")
        elif package not in imported:
            problems.append(f"{entry['id']}: no consumer imports uncertis.{package}")
    return problems


def check_adr(root: Path, entry: Mapping[str, Any]) -> list[str]:
    """Check that the cited ADR file exists.

    Args:
        root: Repository root.
        entry: One registry entry.

    Returns:
        Problem descriptions; ``"not recorded"`` is accepted as stated.

    References:
        No mathematical equation is evaluated.

    """
    adr = entry["adr"]
    if adr == NOT_RECORDED:
        return []
    if not list((root / "docs" / "adr").glob(f"{adr}-*.md")):
        return [f"{entry['id']}: no file for {adr} in docs/adr"]
    return []


def check_unaccounted_files(root: Path, registry: Mapping[str, Any]) -> list[str]:
    """Report stored JSON files that are neither registered nor excused.

    Args:
        root: Repository root.
        registry: The registry.

    Returns:
        Problem descriptions for every ``tests/data`` and
        ``benchmarks/results`` JSON file that is unaccounted for, and for every
        excused file that does not exist.

    References:
        No mathematical equation is evaluated.

    """
    registered = {
        record["path"] for e in registry["entries"] for record in e["data_files"]
    }
    excused = set(registry["unregistered_data_files"])
    problems: list[str] = []
    for folder in ("tests/data", "benchmarks/results"):
        for path in sorted((root / folder).glob("*.json")):
            relative = path.relative_to(root).as_posix()
            if relative not in registered | excused:
                problems.append(
                    f"stored file {relative} is neither registered nor excused. "
                    f"Add an entry to DATA_ENTRIES (a fixture that a test uses as "
                    f"an expected value) or a line with a reason to "
                    f"UNREGISTERED_DATA_FILES in {META}, then run `{COMMAND}`"
                )
    for relative in sorted(excused):
        if not (root / relative).is_file():
            problems.append(f"unregistered file {relative} does not exist")
    return problems


def validate(
    registry: Mapping[str, Any],
    root: Path = ROOT,
    scan: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    """Run every registry check.

    Args:
        registry: The registry to check (normally the stored one).
        root: Repository root.
        scan: Result of :func:`consumer_scan`; computed when omitted.

    Returns:
        All problems found, empty when the registry is consistent.

    References:
        No mathematical equation is evaluated.

    """
    entries = registry["entries"]
    problems = check_ids(entries)
    problems += check_references(
        entries, scan if scan is not None else consumer_scan(root)
    )
    for entry in entries:
        problems += check_consumers(root, entry)
        problems += check_producer(root, entry)
        problems += check_tolerances(root, entry)
        problems += check_tags(root, entry)
        problems += check_packages(root, entry)
        problems += check_adr(root, entry)
        for record in entry["data_files"]:
            problems += check_data_file(root, entry["id"], record, entry["regenerate"])
    problems += check_unaccounted_files(root, registry)
    if "measurement_fixtures" in registry:
        problems += check_measurement(root, registry, metadata(root).MEASUREMENT)
    return problems


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def render_measurement(section: Mapping[str, Any]) -> list[str]:
    """Render the measurement fixture part of the coverage matrix.

    Args:
        section: ``measurement_fixtures`` of the registry.

    Returns:
        Markdown lines: the catalogue and producer, the count by reference
        kind, the stored data files, the fixtures whose source location is not
        named in its reference entry, and one row per fixture.

    References:
        No mathematical equation is evaluated.

    """
    fixtures = section["fixtures"]
    catalogue = section["catalogue"]
    environment = catalogue["recorded_environment"]
    producer = section["producer"]
    lines = [
        "",
        "## Measurement fixtures",
        "",
        f"The catalogue `{catalogue['path']}` holds "
        f"{catalogue['counts']['fixtures']} fixtures with the `FX-` prefix "
        f"(`{section['table']}` lists them). It is produced by "
        f"`{producer['file']}` (regenerate with `{section['regenerate']}`), "
        "which imports "
        + ", ".join(f"`{m}`" for m in producer["found_third_party_imports"])
        + " and not `uncertis`. The catalogue records "
        + ", ".join(f"{k} {v}" for k, v in environment.items())
        + ". The kind of reference of a fixture is read from the evidence "
        "class that the catalogue records for it; the repository does not "
        "check that class against the source, and a published example is "
        "only as good as the reading of that source (see the note below the "
        "next table). A test is counted as a consumer when its name, "
        "docstring or body (or the docstring or a helper of its class) names "
        "the ID; `named_in_body` in the JSON lists the tests that name it in "
        "their own text, the others come in through their class. The "
        "assertions and tolerances of a consumer are pooled over the whole of "
        "each listed test, whichever value an assertion checks; the value "
        "link is read from what the test writes.",
        "",
        "| Reference kind | Fixtures | Stored file | Literal match "
        "| No literal match |",
        "|---|---|---|---|---|",
    ]
    kinds = sorted({e["reference_kind"] for e in fixtures})
    for kind in kinds:
        group = [e for e in fixtures if e["reference_kind"] == kind]
        links = [best_value_link(e) for e in group]
        lines.append(
            f"| `{kind}` | {len(group)} | {links.count('stored_file')} | "
            f"{links.count('literal_match')} | {links.count('no_literal_match')} |"
        )
    lines += [
        "",
        "Value links. `stored_file`: the test module reads the catalogue file "
        "and uses the ID (the catalogue's own structure test is excluded). "
        "`literal_match`: a number written in a test (three "
        "or more significant digits) equals a stored output rounded to the "
        "digits written. `no_literal_match`: no such number; the stored "
        "outputs are short numbers or text, or the test recomputes them. The "
        "link is a reading of the test text, not a proof that the assertion "
        "compares against it.",
        "",
        "Stored data files of the catalogue:",
        "",
        "| File | SHA-256 (CRLF to LF) | Named in |",
        "|---|---|---|",
        f"| `{catalogue['path']}` | `{catalogue['sha256_lf']}` | "
        + ", ".join(f"`{r}`" for r in section["catalogue_read_by"])
        + " |",
    ]
    for item in section["external_files"]:
        readers = ", ".join(f"`{r}`" for r in item["read_by"]) or "no file"
        lines.append(f"| `{item['path']}` | `{item['sha256_lf']}` | {readers} |")
    unnamed = [
        e
        for e in fixtures
        if e["source"] and not e["source"]["location_named_in_reference_entry"]
    ]
    lines += [
        "",
        f"{len(unnamed)} of "
        f"{sum(1 for e in fixtures if e['source'])} published examples cite a "
        "location that the entry of `docs/references.md` for its source key "
        "does not name; the table below marks each of them "
        '"(not named in the entry)".',
        "",
        "| ID | Kind | Source | Consumer files | Tests | Value link |",
        "|---|---|---|---|---|---|",
    ]
    for e in fixtures:
        source = e["source"]
        where = (
            f"{source['key']}, {source['location']}"
            + (
                ""
                if source["location_named_in_reference_entry"]
                else " (not named in the entry)"
            )
            if source
            else "-"
        )
        tests = sum(len(c["tests"]) for c in e["consumers"])
        lines.append(
            f"| {e['id']} | `{e['reference_kind']}` | {where} | "
            f"{len(e['consumers'])} | {tests} | `{best_value_link(e)}` |"
        )
    return lines


def render_markdown(registry: Mapping[str, Any]) -> str:
    """Render the coverage matrix.

    Args:
        registry: The registry.

    Returns:
        Markdown text with the type-by-package matrix, the per-fixture table,
        the mutation checks and the statement of limits.

    References:
        No mathematical equation is evaluated.

    """
    entries = registry["entries"]
    packages = sorted({p for e in entries for p in e["packages"]})
    lines = [
        "# Oracle coverage matrix",
        "",
        "Generated by `tools/generate_oracle_registry.py` from "
        "`docs/oracle-registry.json`; do not edit by hand. Regenerate with "
        f"`{COMMAND}`.",
        "",
        f"The registry holds {len(entries)} fixtures. This is a list of what "
        "is checked against which kind of reference, not a ranking and not a "
        "claim of numerical certification.",
        "",
        "## Oracle types by package",
        "",
        "Each cell counts the fixtures that carry the type tag and exercise "
        "the package; a fixture with several tags or packages is counted in "
        "each. A tag marked optional (skipped when a third-party library is "
        "absent) still counts here. An empty row means that no registered "
        "fixture has that type.",
        "",
        "| Oracle type | " + " | ".join(packages) + " | fixtures |",
        "|---|" + "---|" * (len(packages) + 1),
    ]
    for kind in ORACLE_TYPES:
        tagged = [
            e for e in entries if any(t["type"] == kind for t in e["oracle_types"])
        ]
        cells = [
            str(sum(1 for e in tagged if p in e["packages"])) or "0" for p in packages
        ]
        cells = [c if c != "0" else "." for c in cells]
        lines.append(f"| `{kind}` | " + " | ".join(cells) + f" | {len(tagged)} |")
    lines += [
        "",
        "## Fixtures and evidence axes",
        "",
        "Axes follow the certification ladder of the oracle specification "
        "(E1 analytic or property, E2 independent numerical or certified "
        "reference, E3 cross-implementation parity, E4 replicated statistical "
        "calibration). The rule that maps a type tag to an axis is stored in "
        "the registry (`axis_rule`). `*` marks an axis shown only by an "
        "optional check. A single-seed statistical window gives no E4. E0, E5 "
        "and E6 are not claimed for any fixture.",
        "",
        "Grades name the kind of reference behind a fixture: A exact "
        "arithmetic, B an independent high-precision value, C a published "
        "reference, D parity with another implementation, E an invariant. "
        "They follow the type tags (`grade_rule` in the registry) and are "
        "not ordered: an invariant shows no accuracy by itself, and a "
        "statistical tag has no grade. Fixtures holding each grade without "
        "an optional check (a fixture can hold several): "
        + ", ".join(f"{g} {registry['grade_counts'][g]}" for g in GRADES)
        + f". Of {len(entries)} fixtures, "
        f"{registry['grade_counts']['with_A_B_or_C']} hold at least one of "
        f"A, B or C, {registry['grade_counts']['with_D_or_E_only']} hold D or "
        f"E only and {registry['grade_counts']['without_accuracy_grade']} "
        "hold none (statistical calibration). No fixture holds C: the "
        "certified NIST values are checked by `tools/nist_strd_check.py` "
        "from data files kept outside the repository.",
        "",
        "| ID | Estimand | Types | Axes | Grades | Packages | Producer "
        "| Imports uncertis | ADR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        types = ", ".join(
            f"`{t['type']}`" + ("*" if t.get("optional") else "")
            for t in e["oracle_types"]
        )
        producer = e["producer"]
        where = producer["file"] or NOT_RECORDED
        if producer.get("function"):
            where += f"::{producer['function']}"
        lines.append(
            f"| {e['id']} | {e['estimand']} | {types} | "
            f"{' '.join(e['evidence_axes']) or '-'} | "
            f"{' '.join(e['evidence_grades']) or '-'} | {', '.join(e['packages'])} | "
            f"`{where}` | {producer['found_imports_uncertis']} | {e['adr']} |"
        )
    lines += [
        "",
        "In the Types column `*` marks an optional tag.",
        "",
        "## Stored data files",
        "",
        "| Fixture | File | SHA-256 (CRLF to LF) | Recorded environment |",
        "|---|---|---|---|",
    ]
    for e in entries:
        for record in e["data_files"]:
            env = record["recorded_environment"]
            text = (
                NOT_RECORDED
                if env == NOT_RECORDED
                else ", ".join(f"{k}={v}" for k, v in env.items() if k != "packages")
            )
            lines.append(
                f"| {e['id']} | `{record['path']}` | `{record['sha256_lf']}` | {text} |"
            )
    lines += [
        "",
        "Stored JSON files that are not registered as oracles:",
        "",
    ]
    for path, reason in sorted(registry["unregistered_data_files"].items()):
        lines.append(f"- `{path}`: {reason}.")
    mutations = registry.get("mutation_checks", [])
    lines += [
        "",
        "## Mutation checks",
        "",
        "Each known scientific defect is installed in memory (the source tree "
        "is not edited) and the matched existing tests are run; a defect is "
        "caught when at least one of them fails while they pass without it.",
        "",
        "| Defect | Patched | Matched tests | Caught |",
        "|---|---|---|---|",
    ]
    for m in mutations:
        fixture = (
            f" ({m['fixture']}, `{m['reference_kind']}`)" if "fixture" in m else ""
        )
        lines.append(
            f"| {m['defect']}{fixture} | {m['patched']} | "
            f"{', '.join('`' + s + '`' for s in m['suites'])} | "
            f"{'yes' if m['caught'] else 'NO'} |"
        )
    lines += render_measurement(registry["measurement_fixtures"])
    lines += [
        "",
        "## What this does not cover",
        "",
        "- The measurement fixtures are registered with the kind of reference "
        "that the catalogue records and with the tests that name them, but "
        "no check compares a published value with its source: where the "
        "reference entry does not name the cited location, the table above "
        "says so.",
        "- The tolerance of a measurement fixture is the tolerance written in "
        "the tests that name it (a keyword, a positional `places`, the "
        "tolerance passed to or defaulted by a helper of the test file, the "
        "`isclose` keywords inside a helper, an equality check, or the limit "
        "of an order assertion), pooled over each whole test, not a tolerance "
        "derived from the source. A tolerance in a helper that the file does "
        "not define is recorded as not resolved.",
        "- Defects of the specification list other than the three above (drop a "
        "failed sample, swap time units, wrong tail, leakage) have no mutation "
        "check yet. The measurement fixtures have one mutation check for each of "
        "three kinds of reference (published example, closed form, cross "
        "route), not one for each fixture; no check exists for the secondary "
        "example and convention kinds.",
        "- No acceptance or stored-data fixture is tagged `published_reference`: "
        "the code does not record the read level of a published source for any "
        "of them.",
        "",
    ]
    return "\n".join(lines)


def diff_measurement(
    stored: Mapping[str, Any] | None, fresh: Mapping[str, Any] | None
) -> list[str]:
    """Describe how two measurement fixture sections differ.

    Args:
        stored: The section on disk, or None.
        fresh: The section built from the repository now, or None.

    Returns:
        Short lines per part and per fixture; empty when they are equal.

    References:
        No mathematical equation is evaluated.

    """
    if stored is None or fresh is None:
        return [] if stored == fresh else ["measurement_fixtures section differs"]
    lines: list[str] = []
    for key in sorted(set(stored) | set(fresh)):
        if key not in {"fixtures", "external_files"} and stored.get(key) != fresh.get(
            key
        ):
            lines.append(f"measurement {key} differs")
    old_files = {f["path"]: f for f in stored.get("external_files", [])}
    new_files = {f["path"]: f for f in fresh.get("external_files", [])}
    for path in sorted(set(old_files) | set(new_files)):
        if old_files.get(path) != new_files.get(path):
            lines.append(f"measurement data file {path} differs")
    old = {e["id"]: e for e in stored.get("fixtures", [])}
    new = {e["id"]: e for e in fresh.get("fixtures", [])}
    for identifier in sorted(set(old) | set(new)):
        if identifier not in old:
            lines.append(f"{identifier}: measurement fixture is new")
        elif identifier not in new:
            lines.append(f"{identifier}: measurement fixture is gone")
        elif old[identifier] != new[identifier]:
            fields = [
                field
                for field in sorted(set(old[identifier]) | set(new[identifier]))
                if old[identifier].get(field) != new[identifier].get(field)
            ]
            lines.append(f"{identifier}: differs in {', '.join(fields)}")
    return lines


def diff_registries(stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> list[str]:
    """Describe, per entry and field, how two registries differ.

    Args:
        stored: The registry on disk (without ``mutation_checks``).
        fresh: The registry built from the repository now.

    Returns:
        Short lines such as ``AF-05: consumers differ (added
        tests/test_x.py)``; empty when the registries are equal.

    References:
        No mathematical equation is evaluated.

    """
    lines: list[str] = []
    for key in sorted(set(stored) | set(fresh)):
        if key not in {"entries", "measurement_fixtures"} and stored.get(
            key
        ) != fresh.get(key):
            lines.append(f"top-level field {key!r} differs")
    lines += diff_measurement(
        stored.get("measurement_fixtures"), fresh.get("measurement_fixtures")
    )
    old = {e["id"]: e for e in stored.get("entries", [])}
    new = {e["id"]: e for e in fresh.get("entries", [])}
    for identifier in sorted(set(old) | set(new)):
        if identifier not in old:
            lines.append(f"{identifier}: entry is new")
        elif identifier not in new:
            lines.append(f"{identifier}: entry is gone")
        else:
            for field in sorted(set(old[identifier]) | set(new[identifier])):
                a, b = old[identifier].get(field), new[identifier].get(field)
                if a == b:
                    continue
                detail = ""
                if field == "consumers":
                    names_a = {c["file"] for c in a or []}
                    names_b = {c["file"] for c in b or []}
                    added, removed = (
                        sorted(names_b - names_a),
                        sorted(names_a - names_b),
                    )
                    detail = (
                        f" (added {added}, removed {removed})"
                        if (added or removed)
                        else " (test names changed)"
                    )
                elif field == "data_files":
                    detail = " (digest, size or counts changed)"
                lines.append(f"{identifier}: {field} differs{detail}")
    return lines


def render_json(registry: Mapping[str, Any]) -> str:
    """Render the registry as JSON text.

    Args:
        registry: The registry.

    Returns:
        Indented JSON with a trailing newline.

    References:
        No mathematical equation is evaluated.

    """
    return json.dumps(registry, indent=2, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Check or rewrite the registry and the coverage matrix.

    Args:
        argv: Command-line arguments.

    Returns:
        Zero when the files match (or were written), one otherwise.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="rewrite the files")
    parser.add_argument("--reason", help="review reason for a changed digest")
    arguments = parser.parse_args(argv)
    old = existing_registry(ROOT)
    registry = build_registry(ROOT)
    if arguments.write:
        problems = validate(registry, ROOT)
        if problems:
            print("\n".join(problems))
            return 1
        carry_history(registry, old, arguments.reason)
        registry["mutation_checks"] = mutation_report()
        (ROOT / REGISTRY).write_text(
            render_json(registry), encoding="utf-8", newline="\n"
        )
        (ROOT / COVERAGE).write_text(
            render_markdown(registry), encoding="utf-8", newline="\n"
        )
        return 0 if all(m["caught"] for m in registry["mutation_checks"]) else 1
    if old is None:
        print("no registry stored; run with --write")
        return 1
    stored = {k: v for k, v in old.items() if k != "mutation_checks"}
    fresh = {k: v for k, v in registry.items()}
    for record in data_records(stored):
        record.pop("history", None)
    problems = validate(old, ROOT)
    if stored != fresh:
        problems.append(
            "the stored registry differs from the repository; "
            + COMMAND
            + "\n  "
            + "\n  ".join(diff_registries(stored, fresh))
        )
    if problems:
        print("\n".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
