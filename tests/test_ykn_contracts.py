"""Keep the YKN method contracts tied to the code and tests they quote.

Each contract in ``science/ykn/contracts.json`` names a public symbol, and its
conditions quote the source lines that check them (``x_condition_basis``).
Each claim in ``science/ykn/cases.json`` names the tests that support it and
quotes the assertion line (``basis``). These tests fail as soon as an edit
removes a quoted line, renames a test or moves a method declaration, so a
contract cannot silently drift away from the code it describes.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import unicodedata
from functools import cache
from importlib import import_module
from pathlib import Path

from uncertis._scimeta import metadata_of

_ROOT = Path(__file__).resolve().parents[1]
_CONTRACTS = json.loads(
    (_ROOT / "science/ykn/contracts.json").read_text(encoding="utf-8")
)
_CASES = json.loads((_ROOT / "science/ykn/cases.json").read_text(encoding="utf-8"))
#: Claims a contract requires on purpose before any test supports them; the
#: evidence audit reports them as open (science/ykn/README.md).
_OPEN_CLAIMS = frozenset({"uncertis.orbital_cubature_transform#collision_validation"})


def _squash(text: str) -> str:
    """Compare quotes without layout: lower-case letters and digits only."""
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", text).lower())


def _resolve(symbol: str) -> object:
    """Import ``symbol`` (``package.module.Name`` or ``package.module.Class.name``)."""
    parts = symbol.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            target: object = import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for part in parts[cut:]:
            target = getattr(target, part)
        return target
    raise ImportError(symbol)


@cache
def _test_functions(path: str) -> dict[str, str]:
    """Map ``Class::test`` and ``::test`` of a test file to their source."""
    text = (_ROOT / path).read_text(encoding="utf-8")
    lines = text.splitlines()
    found: dict[str, str] = {}

    def add(owner: str, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[f"{owner}::{node.name}"] = "\n".join(
                lines[node.lineno - 1 : node.end_lineno]
            )

    for node in ast.parse(text).body:
        add("", node)
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                add(node.name, item)
    return found


def _case_source(case: str) -> str | None:
    """Return the source of a registry case ``tests.module.Class::test``."""
    head, _, test = case.partition("::")
    parts = head.split(".")
    for cut in range(len(parts), 0, -1):
        path = "/".join(parts[:cut]) + ".py"
        if (_ROOT / path).is_file():
            owner = ".".join(parts[cut:])
            return _test_functions(path).get(f"{owner}::{test}")
    return None


def test_contracts_name_declared_symbols() -> None:
    """Every contract's symbol exists and declares that method ID."""
    failures = []
    for method_id, entry in _CONTRACTS.items():
        try:
            target = _resolve(entry["public_symbol"])
        except (ImportError, AttributeError) as exc:
            failures.append((method_id, f"cannot import: {exc}"))
            continue
        method = (metadata_of(inspect.unwrap(target)) or {}).get("method") or {}
        if method.get("method_id") != method_id:
            failures.append((method_id, f"declares {method.get('method_id')!r}"))
    assert not failures, failures[:20]


def test_condition_basis_lines_are_in_the_source() -> None:
    """Each quoted condition line is still in the function it describes."""
    failures = []
    for method_id, entry in _CONTRACTS.items():
        basis = entry["spec"].get("x_condition_basis") or {}
        if not basis:
            continue
        source = _squash(
            inspect.getsource(inspect.unwrap(_resolve(entry["public_symbol"])))
        )
        for condition, line in basis.items():
            if _squash(line) not in source:
                failures.append((method_id, condition, line))
    assert not failures, failures[:20]


def test_claims_cite_existing_tests_and_assertions() -> None:
    """Each claim's tests exist and one of them contains its quoted assertion."""
    claims = {
        claim["claim_id"]
        for entry in _CONTRACTS.values()
        for claim in entry["spec"]["required_claims"]
    }
    failures = []
    for record in _CASES:
        if record["claim_id"] not in claims:
            failures.append((record["claim_id"], "no contract requires this claim"))
            continue
        sources = [_case_source(case) for case in record["cases"]]
        missing = [
            case
            for case, source in zip(record["cases"], sources, strict=True)
            if source is None
        ]
        if missing:
            failures.append((record["claim_id"], f"missing tests {missing}"))
            continue
        basis = record.get("basis")
        if basis and not any(
            _squash(basis) in _squash(source or "") for source in sources
        ):
            failures.append((record["claim_id"], f"assertion not found: {basis}"))
    assert not failures, failures[:20]


def test_every_required_claim_has_cases() -> None:
    """A contract never requires a claim that no test record supports."""
    recorded = {record["claim_id"]: record for record in _CASES}
    failures = []
    for method_id, entry in _CONTRACTS.items():
        for claim in entry["spec"]["required_claims"]:
            record = recorded.get(claim["claim_id"])
            if record is None and claim["claim_id"] not in _OPEN_CLAIMS:
                failures.append((method_id, claim["claim_id"], "no cases"))
            elif record is not None and record["kind"] != claim["requirement"]["kind"]:
                failures.append(
                    (method_id, claim["claim_id"], "kind differs from its cases")
                )
    assert not failures, failures[:20]


#: YKN's oracle kinds (``ykn.evidence.records.ORACLE_KINDS``); the evidence
#: plugin refuses any other value when it marks a test.
_ORACLE_KINDS = frozenset(
    {
        "hand_derivation",
        "symbolic_or_high_precision",
        "independent_implementation",
        "certified_bound",
        "experimental",
        "formal_proof",
        "human_review",
        "exact_solution",
        "manufactured_solution",
        "manufactured_universe",
        "none",
    }
)


def test_claims_use_ykn_oracle_kinds() -> None:
    """Each claim's oracle is a YKN kind, and an independent test has one."""
    failures = []
    for record in _CASES:
        kind = record["oracle"]["kind"]
        if kind not in _ORACLE_KINDS:
            failures.append((record["claim_id"], f"oracle kind {kind!r}"))
        elif record["kind"] == "independent_numerical_test" and kind == "none":
            failures.append((record["claim_id"], "independent test without oracle"))
    assert not failures, failures[:20]


def test_every_contract_has_a_review_stamp() -> None:
    """A contract enters the register only with a review stamp.

    ``science/ykn/review_queue.py --stamp`` records a review and
    ``--accept-unflagged`` records the risk rule's acceptance; the queue then
    reopens a contract only where its code, tests or wording change.
    """
    stamps = json.loads(
        (_ROOT / "science/ykn/review_stamps.json").read_text(encoding="utf-8")
    )["stamps"]
    assert sorted(set(_CONTRACTS) - set(stamps))[:20] == []
    assert sorted(set(stamps) - set(_CONTRACTS))[:20] == []
