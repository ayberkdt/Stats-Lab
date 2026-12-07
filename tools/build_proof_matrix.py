"""Build and check the proof-to-code matrix of the Lean sources.

Run from the repository root::

    python tools/build_proof_matrix.py            # verify the metadata only
    python tools/build_proof_matrix.py --write    # rewrite the JSON and Markdown
    python tools/build_proof_matrix.py --check    # exit 1 when the files are stale

The hand-written rows live in ``tools/proof_matrix_metadata.py``. For every
row this tool checks, against the sources and without Lean:

* every named theorem is declared in its Lean file, inside the namespace the
  name gives (``theorem``, ``lemma``, ``def``, ``abbrev``, ``instance`` or
  ``structure``);
* the consumer (a function, class or ``Class.method``) exists, found by syntax
  tree;
* every test exists, found by syntax tree;
* every decision record number has a file in ``docs/adr/``;
* the equation key is in ``docs/equation-registry.md``;
* the relation and the gaps belong to the fixed vocabulary;
* a row without a consumer lists no test.

The output stores the SHA-256 of each Lean file with ``LF`` line endings, so a
later edit of a proof makes the stored matrix stale, and whether the file
contains ``sorry`` or ``admit`` outside comments. Whether the Lean sources
build is not checked here: ``formal/check.sh`` does that.

References:
    [REF-PYTHON-AST], [REF-NIST-FIPS-180-4]. No mathematical equation is
    evaluated.

"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = (
    Path("docs") / "research" / "formal-verification" / "proof-to-code-matrix.json"
)
OUT_MD = Path("docs") / "research" / "formal-verification" / "proof-to-code-matrix.md"
METADATA = Path("tools") / "proof_matrix_metadata.py"
LEAN_DIR = Path("formal") / "StatsLabFormal"
AXIOM_AUDIT = Path("formal") / "AxiomAudit.lean"
COMMAND = "python tools/build_proof_matrix.py --write"
SCHEMA = 1

RELATIONS = (
    "same formula evaluated in floating point",
    "algebraic identity behind the implementation",
    "property of the stored constants",
    "bound used in documentation only",
    "no consumer",
)
GAPS = (
    "real arithmetic, not floating point",
    "approximation or truncation not covered",
    "algorithm convergence not covered",
    "model validity not covered",
    "hypothesis not checked at run time",
    "statement narrower than the documented claim",
    "none identified",
)
NO_CONSUMER = "no consumer"
NO_GAP = "none identified"
DECLARATION = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*"
    r"(theorem|lemma|def|abbrev|instance|structure)\s+([^\s({:\[]+)"
)
NAMESPACE = re.compile(r"^\s*namespace\s+(\S+)")
SECTION = re.compile(r"^\s*(?:noncomputable\s+)?section\b")
END = re.compile(r"^\s*end\b")
MUTUAL = re.compile(r"^\s*mutual\b")
FORBIDDEN_TOKENS = re.compile(r"\b(sorry|admit)\b")
AUDIT_LINE = re.compile(r"^#print axioms\s+(\S+)", re.MULTILINE)
EQUATION_HEADING = re.compile(r"^###\s+(EQ-[A-Z0-9-]+)", re.MULTILINE)
RECORD_FIELDS = (
    "theorem",
    "lean_file",
    "claim",
    "hypotheses",
    "adr",
    "equation",
    "consumer",
    "relation",
    "tests",
    "gap",
)


def normalize_text(text: str) -> str:
    """Return ``text`` with ``LF`` line endings.

    Args:
        text: Text that may contain ``CRLF`` or lone ``CR`` line ends.

    Returns:
        The text with every line end replaced by ``LF``.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_text(path: Path) -> str:
    """Read a UTF-8 file and normalise its line endings.

    Args:
        path: File to read.

    Returns:
        The text with ``LF`` line endings.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    return normalize_text(path.read_bytes().decode("utf-8"))


def sha256_lf(text: str) -> str:
    """Return the SHA-256 digest of the text in UTF-8 with ``LF`` line ends.

    Args:
        text: Text of a file.

    Returns:
        Lower-case hexadecimal digest.

    References:
        [REF-NIST-FIPS-180-4].

    """
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def strip_lean_comments(text: str) -> str:
    """Blank out comments and string literals of Lean source.

    Block comments (``/- ... -/``, nested, including documentation comments)
    and line comments (``-- ...``) are replaced by spaces, and so are string
    literals, with every line break kept so that line numbers survive.

    Args:
        text: Lean source.

    Returns:
        Source of the same length in which comments and strings are blank.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    out: list[str] = []
    i, n, depth = 0, len(text), 0
    while i < n:
        two = text[i : i + 2]
        char = text[i]
        if depth:
            if two == "/-":
                depth += 1
                out.append("  ")
                i += 2
            elif two == "-/":
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if char == "\n" else " ")
                i += 1
        elif two == "/-":
            depth = 1
            out.append("  ")
            i += 2
        elif two == "--":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        elif char == '"':
            out.append(" ")
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    out.append(" ")
                    i += 1
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append(" ")
                i += 1
        else:
            out.append(char)
            i += 1
    return "".join(out)


def forbidden_tokens(text: str) -> list[str]:
    """Return the ``sorry`` and ``admit`` tokens that occur outside comments.

    Args:
        text: Lean source.

    Returns:
        Sorted distinct tokens found in code.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    return sorted(set(FORBIDDEN_TOKENS.findall(strip_lean_comments(text))))


def declared_names(text: str) -> set[str]:
    """Return the fully qualified names declared in a Lean file.

    The scan follows ``namespace``, ``section``, ``mutual`` and ``end`` lines
    and the keywords ``theorem``, ``lemma``, ``def``, ``abbrev``, ``instance``
    and ``structure``. A name written with dots (``T6.exact``) is qualified by
    the enclosing namespaces as Lean does; a ``_root_`` prefix is absolute.

    Args:
        text: Lean source.

    Returns:
        The set of qualified names.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    stack: list[tuple[str, str]] = []
    names: set[str] = set()
    for line in strip_lean_comments(text).split("\n"):
        space = NAMESPACE.match(line)
        if space:
            stack.append(("namespace", space.group(1)))
            continue
        if SECTION.match(line):
            stack.append(("section", ""))
            continue
        if MUTUAL.match(line):
            stack.append(("mutual", ""))
            continue
        if END.match(line):
            if stack:
                stack.pop()
            continue
        found = DECLARATION.match(line)
        if found:
            name = found.group(2)
            if name.startswith("_root_."):
                names.add(name[len("_root_.") :])
                continue
            prefix = ".".join(part for kind, part in stack if kind == "namespace")
            names.add(f"{prefix}.{name}" if prefix else name)
    return names


def audited_names(root: Path) -> set[str]:
    """Return the theorem names that ``formal/AxiomAudit.lean`` prints axioms of.

    Args:
        root: Repository root.

    Returns:
        The names after ``#print axioms``.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    path = root / AXIOM_AUDIT
    if not path.is_file():
        return set()
    return set(AUDIT_LINE.findall(strip_lean_comments(read_text(path))))


def equation_keys(root: Path) -> set[str]:
    """Return the keys of ``docs/equation-registry.md``.

    Args:
        root: Repository root.

    Returns:
        The ``EQ-...`` keys that head a section.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    return set(
        EQUATION_HEADING.findall(read_text(root / "docs" / "equation-registry.md"))
    )


def adr_numbers(root: Path) -> set[int]:
    """Return the numbers of the decision records in ``docs/adr/``.

    Args:
        root: Repository root.

    Returns:
        The integers of the ``ADR-nnnn-*.md`` files.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    found: set[int] = set()
    for path in (root / "docs" / "adr").glob("ADR-*.md"):
        match = re.match(r"ADR-(\d+)-", path.name)
        if match:
            found.add(int(match.group(1)))
    return found


def python_symbol_exists(root: Path, relative: str, dotted: str) -> str | None:
    """Check that a function, class or ``Class.method`` exists in a Python file.

    The file is parsed, not imported. A plain name is looked up among the
    top-level definitions; ``Class.method`` among the members of a top-level
    class.

    Args:
        root: Repository root.
        relative: Repository-relative path of the Python file.
        dotted: Name or ``Class.method``.

    Returns:
        ``None`` when the symbol exists, otherwise a readable reason.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    path = root / relative
    if not path.is_file():
        return f"file {relative} does not exist"
    try:
        tree = ast.parse(read_text(path), filename=relative)
    except SyntaxError as error:
        return f"file {relative} does not parse: {error}"
    scope: list[ast.stmt] = list(tree.body)
    parts = dotted.split(".")
    for index, part in enumerate(parts):
        match = [
            node
            for node in scope
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and node.name == part
        ]
        if not match:
            where = ".".join(parts[:index]) or "module level"
            return f"{relative} has no definition '{part}' at {where}"
        node = match[0]
        scope = list(node.body) if isinstance(node, ast.ClassDef) else []
    return None


def load_records(root: Path) -> list[dict[str, Any]]:
    """Import the hand-written table by path and return a deep copy.

    Args:
        root: Repository root.

    Returns:
        The list of records.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    path = root / METADATA
    spec = importlib.util.spec_from_file_location("proof_matrix_metadata", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return copy.deepcopy(list(module.RECORDS))


def lean_files(root: Path) -> list[str]:
    """Return the repository-relative paths of every Lean source of the project.

    Args:
        root: Repository root.

    Returns:
        Sorted paths below ``formal/StatsLabFormal/``.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    return sorted(
        p.relative_to(root).as_posix() for p in (root / LEAN_DIR).glob("*.lean")
    )


def row_names(record: Mapping[str, Any]) -> list[str]:
    """Return every theorem name of a record, the first one and the others.

    Args:
        record: One metadata record.

    Returns:
        ``theorem`` followed by ``also``.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    return [str(record.get("theorem", "")), *[str(n) for n in record.get("also", [])]]


def check_vocabulary(record: Mapping[str, Any]) -> list[str]:
    """Check the fields, the relation and the gaps of one record.

    Args:
        record: One metadata record.

    Returns:
        Readable messages; empty when the record is well formed.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    label = str(record.get("theorem", "?"))
    errors = [
        f"{label}: missing field '{field}'"
        for field in RECORD_FIELDS
        if field not in record
    ]
    if errors:
        return errors
    if record["relation"] not in RELATIONS:
        errors.append(
            f"{label}: relation '{record['relation']}' is not in the vocabulary"
        )
    gaps = record["gap"]
    if not gaps:
        errors.append(f"{label}: gap list is empty (write 'none identified' if so)")
    for gap in gaps:
        if gap not in GAPS:
            errors.append(f"{label}: gap '{gap}' is not in the vocabulary")
    if NO_GAP in gaps and len(gaps) > 1:
        errors.append(f"{label}: 'none identified' cannot be combined with other gaps")
    if len(set(gaps)) != len(gaps):
        errors.append(f"{label}: repeated gap")
    if (record["consumer"] is None) != (record["relation"] == NO_CONSUMER):
        errors.append(
            f"{label}: relation 'no consumer' must go with consumer None, and only then"
        )
    if record["consumer"] is None and record["tests"]:
        errors.append(f"{label}: a row without a consumer cannot list tests")
    for field in ("claim", "note"):
        value = record.get(field)
        if value is not None and not str(value).isascii():
            errors.append(f"{label}: {field} has non-ASCII characters")
    for text in [*record["hypotheses"], *record["gap"]]:
        if not str(text).isascii():
            errors.append(f"{label}: non-ASCII text in '{text}'")
    return errors


def check_theorems(
    record: Mapping[str, Any], declarations: Mapping[str, set[str]], root: Path
) -> list[str]:
    """Check that every theorem name is declared in the Lean file of the record.

    Args:
        record: One metadata record.
        declarations: Qualified declared names per repository-relative Lean path.
        root: Repository root.

    Returns:
        Readable messages; empty when every name is declared.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    lean_file = str(record["lean_file"])
    if lean_file not in declarations:
        return [f"{record['theorem']}: Lean file {lean_file} does not exist"]
    names = declarations[lean_file]
    errors: list[str] = []
    for name in row_names(record):
        if name in names:
            continue
        last = name.rsplit(".", 1)[-1]
        elsewhere = sorted(n for n in names if n.rsplit(".", 1)[-1] == last)
        hint = (
            f"; '{last}' is declared as {', '.join(elsewhere)}"
            if elsewhere
            else f"; no declaration ends in '{last}'"
        )
        errors.append(f"{name}: not declared in {lean_file}{hint}")
    return errors


def check_consumer(record: Mapping[str, Any], root: Path) -> list[str]:
    """Check that the consumer of a record exists.

    Args:
        record: One metadata record.
        root: Repository root.

    Returns:
        Readable messages; empty when there is no consumer or it exists.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    consumer = record["consumer"]
    if consumer is None:
        return []
    reason = python_symbol_exists(root, consumer["file"], consumer["name"])
    if reason is None:
        return []
    return [f"{record['theorem']}: consumer {consumer['name']}: {reason}"]


def check_tests(record: Mapping[str, Any], root: Path) -> list[str]:
    """Check that every test of a record exists.

    Args:
        record: One metadata record.
        root: Repository root.

    Returns:
        Readable messages; empty when every test exists.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    errors: list[str] = []
    for test in record["tests"]:
        reason = python_symbol_exists(root, test["file"], test["name"])
        if reason is not None:
            errors.append(f"{record['theorem']}: test {test['name']}: {reason}")
    return errors


def check_references(
    record: Mapping[str, Any], adrs: set[int], equations: set[str]
) -> list[str]:
    """Check the decision records and the equation key of a record.

    Args:
        record: One metadata record.
        adrs: Numbers of the files in ``docs/adr/``.
        equations: Keys of the equation registry.

    Returns:
        Readable messages; empty when every reference resolves.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    errors = [
        f"{record['theorem']}: ADR-{number:04d} has no file in docs/adr/"
        for number in record["adr"]
        if number not in adrs
    ]
    key = record["equation"]
    if key is not None and key not in equations:
        errors.append(f"{record['theorem']}: equation {key} is not in the registry")
    return errors


def uncovered_files(records: Sequence[Mapping[str, Any]], root: Path) -> list[str]:
    """Return the Lean files that no record mentions.

    Args:
        records: Metadata records.
        root: Repository root.

    Returns:
        Readable messages for each uncovered file.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    covered = {str(record.get("lean_file")) for record in records}
    return [
        f"{path}: no record covers this Lean file"
        for path in lean_files(root)
        if path not in covered
    ]


def check_records(
    records: Sequence[Mapping[str, Any]], root: Path
) -> tuple[list[str], dict[str, Any]]:
    """Run every check on every record.

    Args:
        records: Metadata records.
        root: Repository root.

    Returns:
        The readable error messages and the per-file facts (digest and the
        ``sorry``/``admit`` tokens found outside comments).

    References:
        [REF-PYTHON-AST], [REF-NIST-FIPS-180-4]. No mathematical equation is
        evaluated.

    """
    adrs, equations = adr_numbers(root), equation_keys(root)
    declarations: dict[str, set[str]] = {}
    facts: dict[str, Any] = {}
    for path in lean_files(root):
        text = read_text(root / path)
        declarations[path] = declared_names(text)
        facts[path] = {
            "sha256": sha256_lf(text),
            "forbidden_tokens": forbidden_tokens(text),
        }
    errors: list[str] = []
    seen: Counter[str] = Counter()
    for record in records:
        problems = check_vocabulary(record)
        errors.extend(problems)
        if problems:
            continue
        for name in row_names(record):
            seen[name] += 1
        errors.extend(check_theorems(record, declarations, root))
        errors.extend(check_consumer(record, root))
        errors.extend(check_tests(record, root))
        errors.extend(check_references(record, adrs, equations))
    errors.extend(
        f"{name}: listed in more than one row" for name, n in seen.items() if n > 1
    )
    errors.extend(uncovered_files(records, root))
    errors.extend(
        f"{path}: contains {', '.join(info['forbidden_tokens'])} outside comments"
        for path, info in facts.items()
        if info["forbidden_tokens"]
    )
    return errors, facts


def build_document(
    records: Sequence[Mapping[str, Any]], facts: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Assemble the JSON document.

    Args:
        records: Checked metadata records.
        facts: Per-file digests and forbidden tokens from :func:`check_records`.
        root: Repository root.

    Returns:
        The document as a dictionary.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    audited = audited_names(root)
    order = {id(record): index for index, record in enumerate(records)}
    rows: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda r: (r["lean_file"], order[id(r)])):
        names = row_names(record)
        row: dict[str, Any] = {
            "theorem": record["theorem"],
            "also": list(record.get("also", [])),
            "lean_file": record["lean_file"],
            "lean_sha256": facts[record["lean_file"]]["sha256"],
            "lean_has_sorry_or_admit": bool(
                facts[record["lean_file"]]["forbidden_tokens"]
            ),
            "claim": record["claim"],
            "hypotheses": list(record["hypotheses"]),
            "adr": [f"ADR-{number:04d}" for number in record["adr"]],
            "equation": record["equation"],
            "consumer": record["consumer"],
            "relation": record["relation"],
            "tests": list(record["tests"]),
            "gap": list(record["gap"]),
            "note": record.get("note"),
            "listed_in_axiom_audit": [name for name in names if name in audited],
            "not_in_axiom_audit": [name for name in names if name not in audited],
        }
        rows.append(row)
    files = {
        path: {
            "sha256": info["sha256"],
            "lean_has_sorry_or_admit": bool(info["forbidden_tokens"]),
            "records": sum(1 for row in rows if row["lean_file"] == path),
        }
        for path, info in sorted(facts.items())
    }
    return {
        "schema": SCHEMA,
        "command": COMMAND,
        "sha256_note": "SHA-256 of the Lean file with LF line endings",
        "summary": summarize(rows),
        "files": files,
        "records": rows,
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count rows by relation and gap and list the rows with no independent test.

    Args:
        rows: Rows of the JSON document.

    Returns:
        The summary dictionary.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    relations = Counter(str(row["relation"]) for row in rows)
    gaps = Counter(gap for row in rows for gap in row["gap"])
    untested = [str(row["theorem"]) for row in rows if not row["tests"]]
    return {
        "records": len(rows),
        "by_relation": {name: relations.get(name, 0) for name in RELATIONS},
        "by_gap": {name: gaps.get(name, 0) for name in GAPS},
        "without_independent_test": len(untested),
        "without_independent_test_among_rows_with_consumer": sum(
            1 for row in rows if not row["tests"] and row["consumer"] is not None
        ),
        "theorems_without_independent_test": untested,
    }


PREFACE = """\
# Proof-to-code matrix

This table relates every Lean theorem that the repository's notes rely on to
the library code that uses the statement and to the tests that check that code.
It exists so that "there is a Lean proof" is not read as "the Python code is
verified".

What a row establishes: the Lean statement, with exactly the hypotheses listed,
holds for real numbers (or for the exact rationals of the statement). The
`Consumer` column names the library function that evaluates the same formula,
relies on the same identity or cites the bound; the relation says which of
these it is. The `Tests` column lists only tests whose expected value does not
come from the consumer itself (a closed form, exact rational arithmetic, a
stored external reference or another implementation); an empty cell is a
finding.

What a row does not establish: that the Python execution is correct. Floating
point rounding, truncation of an expansion, the convergence of an algorithm,
the validity of the physical or statistical model and the run-time check of a
hypothesis are separate questions, named in the `Gaps` column when they are
known. The relation "bound used in documentation only" means that no function
evaluates the statement and the code or its notes quote it as a reason.

Whether the Lean sources compile is checked by `formal/check.sh`, not by this
tool. `formal/AxiomAudit.lean` prints the axioms of the theorems it lists; a row
shows how many of its names that file lists.

This file is generated by `tools/build_proof_matrix.py` from
`tools/proof_matrix_metadata.py`; the SHA-256 of each Lean file (with LF line
endings) is stored in the JSON twin, so an edit of a proof makes the stored
matrix stale until it is regenerated.
"""


def escape_cell(text: str) -> str:
    """Escape a Markdown table cell.

    Args:
        text: Cell text.

    Returns:
        The text with pipes escaped and line breaks turned into ``<br>``.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    return text.replace("|", "\\|").replace("\n", "<br>")


def short_name(name: str) -> str:
    """Return a theorem name without the ``StatsLab.`` prefix.

    Args:
        name: Fully qualified Lean name.

    Returns:
        The name below the ``StatsLab`` namespace.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    return name[len("StatsLab.") :] if name.startswith("StatsLab.") else name


def theorem_cell(row: Mapping[str, Any]) -> str:
    """Return the Markdown cell of the theorem column.

    Args:
        row: One row of the JSON document.

    Returns:
        The theorem, the further theorems of the row and the audit count.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    lines = [f"`{short_name(row['theorem'])}`"]
    lines.extend(f"`{short_name(name)}`" for name in row["also"])
    total = 1 + len(row["also"])
    lines.append(f"(in axiom audit: {len(row['listed_in_axiom_audit'])} of {total})")
    if row["adr"]:
        lines.append(", ".join(row["adr"]))
    return escape_cell("\n".join(lines))


def consumer_cell(row: Mapping[str, Any]) -> str:
    """Return the Markdown cell of the consumer column.

    Args:
        row: One row of the JSON document.

    Returns:
        The consumer, its file, its equation key and the relation.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    consumer = row["consumer"]
    if consumer is None:
        lines = ["none"]
    else:
        lines = [f"`{consumer['name']}`", f"`{consumer['file']}`"]
    if row["equation"]:
        lines.append(row["equation"])
    lines.append(f"Relation: {row['relation']}.")
    return escape_cell("\n".join(lines))


def tests_cell(row: Mapping[str, Any]) -> str:
    """Return the Markdown cell of the tests column.

    Args:
        row: One row of the JSON document.

    Returns:
        The independent tests, or a statement that there is none.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    if not row["tests"]:
        return "none"
    return escape_cell(
        "\n".join(
            f"`{t['file'].removeprefix('tests/')}::{t['name']}`" for t in row["tests"]
        )
    )


def render_markdown(document: Mapping[str, Any]) -> str:
    """Render the Markdown matrix from the JSON document.

    Args:
        document: The document of :func:`build_document`.

    Returns:
        The Markdown text with ``LF`` line endings.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    summary = document["summary"]
    rows = document["records"]
    out: list[str] = [PREFACE, "## Summary", ""]
    out.append(
        f"{summary['records']} rows over {len(document['files'])} Lean files. "
        f"{summary['without_independent_test']} rows list no independent test "
        f"({summary['without_independent_test_among_rows_with_consumer']} of them "
        "have a consumer)."
    )
    out.extend(["", "| Relation | Rows |", "|---|---|"])
    out.extend(
        f"| {name} | {count} |" for name, count in summary["by_relation"].items()
    )
    out.extend(["", "| Gap | Rows |", "|---|---|"])
    out.extend(f"| {name} | {count} |" for name, count in summary["by_gap"].items())
    out.extend(
        [
            "",
            "| Lean file | Rows | `sorry` or `admit` outside comments |",
            "|---|---|---|",
        ]
    )
    for path, info in document["files"].items():
        flag = "yes" if info["lean_has_sorry_or_admit"] else "no"
        name = path.removeprefix("formal/StatsLabFormal/")
        out.append(f"| `{name}` | {info['records']} | {flag} |")
    for path in document["files"]:
        group = [row for row in rows if row["lean_file"] == path]
        out.extend(["", f"## {path.removeprefix('formal/StatsLabFormal/')}", ""])
        out.append("| Theorem | Claim | Hypotheses | Consumer | Tests | Gaps |")
        out.append("|---|---|---|---|---|---|")
        for row in group:
            hypotheses = escape_cell("\n".join(f"- {h}" for h in row["hypotheses"]))
            gaps = escape_cell("\n".join(f"- {g}" for g in row["gap"]))
            claim = row["claim"]
            if row["note"]:
                claim = f"{claim}\n\nNote: {row['note']}"
            out.append(
                f"| {theorem_cell(row)} | {escape_cell(claim)} | {hypotheses} | "
                f"{consumer_cell(row)} | {tests_cell(row)} | {gaps} |"
            )
    return "\n".join(out) + "\n"


def render_json(document: Mapping[str, Any]) -> str:
    """Render the JSON document.

    Args:
        document: The document of :func:`build_document`.

    Returns:
        The JSON text with ``LF`` line endings and a final newline.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"


def stale_records(stored: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """Name the records whose Lean file changed since the stored matrix.

    Args:
        stored: The stored JSON document.
        current: The document that the sources produce now.

    Returns:
        Readable messages: one per Lean file whose digest differs, and one per
        record present on one side only.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    messages: list[str] = []
    stored_files, current_files = stored.get("files", {}), current["files"]
    for path in sorted(set(stored_files) | set(current_files)):
        old = stored_files.get(path, {}).get("sha256")
        new = current_files.get(path, {}).get("sha256")
        if old != new:
            messages.append(
                f"{path}: SHA-256 changed since the matrix was written "
                f"(stored {str(old)[:12]}, now {str(new)[:12]})"
            )
    old_names = {r["theorem"] for r in stored.get("records", [])}
    new_names = {r["theorem"] for r in current["records"]}
    messages.extend(
        f"{name}: not in the stored matrix" for name in sorted(new_names - old_names)
    )
    messages.extend(
        f"{name}: only in the stored matrix" for name in sorted(old_names - new_names)
    )
    return messages


def generate(root: Path) -> tuple[str, str, list[str]]:
    """Check the metadata and render both output files.

    Args:
        root: Repository root.

    Returns:
        The JSON text, the Markdown text and the error messages (empty when
        every check passed; the texts are then valid).

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    records = load_records(root)
    errors, facts = check_records(records, root)
    if errors:
        return "", "", errors
    document = build_document(records, facts, root)
    return render_json(document), render_markdown(document), []


def stored_differences(root: Path, json_text: str, md_text: str) -> list[str]:
    """Compare the stored files with the generated texts, line endings aside.

    Args:
        root: Repository root.
        json_text: Generated JSON.
        md_text: Generated Markdown.

    Returns:
        Readable messages; empty when both stored files are current.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    messages: list[str] = []
    for relative, text in ((OUT_JSON, json_text), (OUT_MD, md_text)):
        path = root / relative
        if not path.is_file():
            messages.append(f"{relative.as_posix()}: missing")
        elif read_text(path) != normalize_text(text):
            messages.append(f"{relative.as_posix()}: differs from the generated text")
    if messages and (root / OUT_JSON).is_file():
        try:
            stored = json.loads(read_text(root / OUT_JSON))
            current = json.loads(json_text)
        except ValueError:
            return messages
        messages.extend(stale_records(stored, current))
    return messages


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments; ``sys.argv[1:]`` when ``None``.

    Returns:
        ``0`` on success and ``1`` when a check fails or the files are stale.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="rewrite both files")
    group.add_argument(
        "--check", action="store_true", help="fail if the files are stale"
    )
    args = parser.parse_args(argv)
    json_text, md_text, errors = generate(ROOT)
    if errors:
        print("proof-to-code matrix: the metadata does not match the sources:")
        for message in errors:
            print(f"  - {message}")
        return 1
    if args.write:
        for relative, text in ((OUT_JSON, json_text), (OUT_MD, md_text)):
            (ROOT / relative).write_bytes(normalize_text(text).encode("utf-8"))
            print(f"wrote {relative.as_posix()}")
        return 0
    if args.check:
        differences = stored_differences(ROOT, json_text, md_text)
        if differences:
            print(f"proof-to-code matrix is stale; run: {COMMAND}")
            for message in differences:
                print(f"  - {message}")
            return 1
        print("proof-to-code matrix is current")
        return 0
    print("proof-to-code matrix: metadata matches the sources")
    return 0


if __name__ == "__main__":
    sys.exit(main())
