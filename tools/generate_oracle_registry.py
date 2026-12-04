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
import hashlib
import importlib.util
import json
import re
import sys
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
    return ast.parse(path.read_text(encoding="utf-8"))


def import_scan(path: Path) -> dict[str, Any]:
    """Scan a Python file for imports by syntax tree.

    Args:
        path: File to scan.

    Returns:
        ``imports_probstat`` (an import of ``probstat`` at any depth, a
        relative import, a dynamic import call or ``eval``/``exec``, or a
        string constant that starts with ``probstat``), ``third_party`` (sorted
        top-level modules that are neither standard library nor ``probstat``)
        and ``probstat_packages`` (sorted names of the ``probstat`` packages and
        modules imported).

    References:
        No mathematical equation is evaluated.

    """
    tree = parse(path)
    found_probstat = False
    third_party: set[str] = set()
    modules: set[str] = set()
    packages: set[str] = set()
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in stdlib and root != "probstat":
                    modules.add(alias.name)
                if root == "probstat":
                    found_probstat = True
                    parts = alias.name.split(".")
                    if len(parts) > 1:
                        packages.add(parts[1])
                elif root not in stdlib:
                    third_party.add(root)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if node.level:
                found_probstat = True
            elif root == "probstat":
                found_probstat = True
                parts = module.split(".")
                if len(parts) > 1:
                    packages.add(parts[1])
                else:
                    packages.update(alias.name for alias in node.names)
            elif root and root not in stdlib and root != "__future__":
                third_party.add(root)
                modules.add(module)
                modules.update(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name in {"__import__", "import_module", "eval", "exec"}:
                found_probstat = True
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("probstat")
        ):
            found_probstat = True
    return {
        "imports_probstat": found_probstat,
        "third_party": sorted(third_party),
        "modules": sorted(modules),
        "probstat_packages": sorted(packages),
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
        ``imports_probstat`` (any scanned file imports ``probstat`` or uses
        a construct that :func:`import_scan` flags), ``third_party`` (sorted
        top-level modules that are neither standard library, ``probstat`` nor
        a repository module), ``local_modules`` (repository files reached, as
        POSIX paths relative to ``root``, the producer excluded) and
        ``probstat_packages``. Dynamic imports and imports by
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
        "imports_probstat": any(r["imports_probstat"] for r in seen.values()),
        "third_party": sorted(third),
        "local_modules": local,
        "probstat_packages": sorted(
            {p for r in seen.values() for p in r["probstat_packages"]}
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
        producer["found_imports_probstat"] = found_scan["imports_probstat"]
        producer["found_third_party_imports"] = found_scan["third_party"]
        producer["found_local_modules"] = found_scan["local_modules"]
        if producer.get("function"):
            producer["uses_decimal"] = function_reaches_decimal(
                root / producer_file, producer["function"]
            )
    else:
        producer["found_imports_probstat"] = "not applicable"
        producer["found_third_party_imports"] = "not applicable"
        producer["found_local_modules"] = "not applicable"
    result = {
        "id": entry["id"],
        "kind": entry["kind"],
        "estimand": entry["estimand"],
        "oracle_type": entry["oracle_types"][0]["type"],
        "oracle_types": [dict(t) for t in entry["oracle_types"]],
        "evidence_axes": axis_labels(entry["oracle_types"]),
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
        "entries": entries,
        "unregistered_data_files": dict(meta.UNREGISTERED_DATA_FILES),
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
        for entry in old["entries"]:
            for record in entry["data_files"]:
                old_files[record["path"]] = record
    for entry in new["entries"]:
        for record in entry["data_files"]:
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
        report.append(
            {
                "key": mutation.key,
                "defect": mutation.defect,
                "patched": mutation.patched,
                "suites": list(mutation.suites),
                "control_failed": control["failed"],
                "caught": bool(outcome["failed"]) and not control["failed"],
                "required_failing_tests": required,
            }
        )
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
        agree with ``imports_probstat`` in both directions; a producer in
        another language must declare ``"not applicable"``.

    References:
        No mathematical equation is evaluated.

    """
    identifier = entry["id"]
    producer = entry["producer"]
    declared = producer["imports_probstat"]
    if producer["language"] != "python":
        if declared != "not applicable":
            return [f"{identifier}: non-Python producer must declare not applicable"]
        return []
    file = producer["file"]
    if file in (None, NOT_RECORDED) or not (root / file).is_file():
        return [f"{identifier}: producer file {file!r} is missing"]
    scan = transitive_scan(root, root / file)
    found = scan["imports_probstat"]
    if declared is False and found:
        via = (
            f" (it also reads {', '.join(scan['local_modules'])})"
            if scan["local_modules"]
            else ""
        )
        return [
            f"{identifier}: producer {file}{via} imports probstat (by syntax "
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
            f"{identifier}: the registry says producer {file} imports probstat "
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
        Problem descriptions. Each declared package must be a ``probstat``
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
        imported.update(import_scan(root / file)["probstat_packages"])
    for package in entry["packages"]:
        base = root / "src" / "probstat"
        if not ((base / package).is_dir() or (base / f"{package}.py").is_file()):
            problems.append(f"{entry['id']}: probstat has no package {package!r}")
        elif package not in imported:
            problems.append(f"{entry['id']}: no consumer imports probstat.{package}")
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
    return problems


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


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
        "| ID | Estimand | Types | Axes | Packages | Producer "
        "| Imports probstat | ADR |",
        "|---|---|---|---|---|---|---|---|",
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
            f"{' '.join(e['evidence_axes']) or '-'} | {', '.join(e['packages'])} | "
            f"`{where}` | {producer['found_imports_probstat']} | {e['adr']} |"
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
        lines.append(
            f"| {m['defect']} | {m['patched']} | "
            f"{', '.join('`' + s + '`' for s in m['suites'])} | "
            f"{'yes' if m['caught'] else 'NO'} |"
        )
    lines += [
        "",
        "## What this does not cover",
        "",
        "- The measurement fixtures under `docs/research/measurement-roadmap/` "
        "and their external data are not registered.",
        "- Defects of the specification list other than the three above (drop a "
        "failed sample, swap time units, wrong tail, leakage) have no mutation "
        "check yet.",
        "- No fixture is registered as `published_reference`: the code does not "
        "record the read level of a published source for any of them.",
        "",
    ]
    return "\n".join(lines)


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
        if key != "entries" and stored.get(key) != fresh.get(key):
            lines.append(f"top-level field {key!r} differs")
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
    for entry in stored["entries"]:
        for record in entry["data_files"]:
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
