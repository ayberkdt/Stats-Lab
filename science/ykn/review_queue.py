"""Decide which method contracts need a review, and record the reviews made.

``python science/ykn/review_queue.py`` prints the queue;
``--json`` prints it in full; ``--stamp`` records reviews.

A review is recorded as a *stamp* in ``review_stamps.json``: the reviewer, the
round, the git revision reviewed and a fingerprint of what was read, made
separately for the function's source, the summary, the conditions and each
claim's wording and tests. A fingerprint is the digest of the syntax tree, so
layout and comments do not change it.

A contract enters the queue only for something not yet reviewed:

- it has no stamp;
- its source, summary or conditions changed since the stamp;
- a claim's wording or one of its tests changed since the stamp, or the claim
  is new.

What already passed a review and did not change is never queued again.

Within a queued contract, only *risky* claims go to a reviewer. The rule
(``RISK_RULE``) was measured on the three model review rounds of 2026-12
(3,920 contracts, 9,231 claims, 378 claims changed by a reviewer):

- ``external_reference``: an independent test against an external
  implementation (12.1% changed) or a published value (8.3%);
- ``shared_code_reference``: an independent test whose body calls other
  Uncertis code (7.3% changed, against 2.6% for the other independent tests);
- ``quantifier``: the proposition speaks of each, every, all or any (6.6%
  changed, against 3.7%).

Together the flags mark 44% of the claims and held 78% of the changes. A
claim the rule does not flag changed in 1.6% of cases.
Conditions changed in 0.4% of cases and are left to the basis checks in
``tests/test_ykn_contracts.py``. A claim the rule does not flag is accepted
without a model review; its stamp names the rule as reviewer.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import json
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STAMPS = HERE / "review_stamps.json"
RISK_RULE = "risk-v1"
REVIEWERS = ("person", "model", f"rule:{RISK_RULE}")
#: Drafting labels of a reference that comes from outside the code under test.
EXTERNAL_ORACLES = frozenset({"independent_implementation", "published_value"})
_QUANTIFIER = re.compile(r"\b(each|every|all|any)\b", re.IGNORECASE)

Reader = Callable[[str], "str | None"]
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


# --------------------------------------------------------------------------
# Reading files at a revision
# --------------------------------------------------------------------------


def worktree_reader(root: Path = ROOT) -> Reader:
    """Read repository files from the working tree."""

    def read(path: str) -> str | None:
        target = root / path
        return target.read_text(encoding="utf-8") if target.is_file() else None

    return cache(read)


def git_reader(revision: str, root: Path = ROOT) -> Reader:
    """Read repository files as they were at ``revision``."""
    process = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None
    stdin, stdout = process.stdin, process.stdout

    def read(path: str) -> str | None:
        stdin.write(f"{revision}:{path}\n".encode())
        stdin.flush()
        header = stdout.readline().decode().split()
        if len(header) < 3 or header[1] == "missing":
            return None
        data = stdout.read(int(header[2]))
        stdout.read(1)
        return data.decode("utf-8")

    return cache(read)


# --------------------------------------------------------------------------
# Locating definitions and tests
# --------------------------------------------------------------------------


@cache
def locate(public_symbol: str) -> tuple[str, str] | None:
    """Return the defining file (repository path) and qualified name."""
    parts = public_symbol.split(".")
    target: Any = None
    for cut in range(len(parts) - 1, 0, -1):
        try:
            target = import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        owner: Any = None
        for part in parts[cut:]:
            owner, target = target, getattr(target, part)
        if isinstance(owner, type):
            raw = inspect.getattr_static(owner, parts[-1], target)
            target = getattr(raw, "fget", None) or getattr(raw, "func", raw)
        break
    else:
        return None
    target = inspect.unwrap(target)
    try:
        path = Path(inspect.getsourcefile(target) or "").resolve()
    except TypeError:
        return None
    try:
        relative = path.relative_to(ROOT).as_posix()
    except ValueError:
        return None
    return relative, target.__qualname__


@cache
def _parse(text: str) -> ast.Module:
    return ast.parse(text)


def find_node(text: str, qualname: str) -> ast.AST | None:
    """Return the class or function ``qualname`` defined in ``text``."""
    scope: list[ast.stmt] = _parse(text).body
    node: ast.AST | None = None
    for part in qualname.split("."):
        if part == "<locals>":
            continue
        node = next(
            (
                item
                for item in scope
                if isinstance(item, _DEFINITIONS) and item.name == part
            ),
            None,
        )
        if node is None:
            return None
        scope = getattr(node, "body", [])
    return node


def case_location(case: str, read: Reader) -> tuple[str, str] | None:
    """Return the test file and qualified name of ``tests.module.Class::test``."""
    head, _, test = case.partition("::")
    parts = head.split(".")
    for cut in range(len(parts), 0, -1):
        path = "/".join(parts[:cut]) + ".py"
        if read(path) is not None:
            owner = ".".join(parts[cut:])
            return path, f"{owner}.{test}" if owner else test
    return None


# --------------------------------------------------------------------------
# Fingerprints
# --------------------------------------------------------------------------


def digest(value: object) -> str:
    """Return a short digest of a JSON value."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


#: Decorators that carry citations and method IDs. Raising a citation's review
#: state edits them, so they are left out of a definition's fingerprint.
METADATA_DECORATORS = frozenset(
    {"source", "equation", "scientific_method"}
    | {"_source", "_equation", "_scientific_method"}
)


def _is_metadata(decorator: ast.expr) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    name = target.attr if isinstance(target, ast.Attribute) else None
    if isinstance(target, ast.Name):
        name = target.id
    return name in METADATA_DECORATORS


def canonical_dump(node: object) -> str:
    """Return the text of a syntax tree, equal on every supported Python.

    ``ast.dump`` cannot be stored: since Python 3.13 it leaves empty lists out,
    and before 3.12 definitions have no ``type_params``. Both changed every
    digest, so a stamp made on one version reported the whole register as
    changed on another. The format written here is that of ``ast.dump`` on
    Python 3.12, on which the recorded stamps were made.
    """
    if isinstance(node, list):
        return f"[{', '.join(canonical_dump(item) for item in node)}]"
    if not isinstance(node, ast.AST):
        return repr(node)
    fields = []
    for name in node._fields:
        value = getattr(node, name, None)
        if value is None and getattr(type(node), name, ...) is None:
            continue  # an optional field that is absent
        fields.append(f"{name}={canonical_dump(value)}")
    if isinstance(node, _DEFINITIONS) and "type_params" not in node._fields:
        fields.append("type_params=[]")
    return f"{type(node).__name__}({', '.join(fields)})"


def node_digest(read: Reader, path: str, qualname: str) -> str | None:
    """Digest the syntax tree of a definition; ``None`` when it is absent.

    Layout, comments and citation decorators do not change the digest; code,
    docstrings and other decorators do.
    """
    text = read(path)
    if text is None:
        return None
    node = find_node(text, qualname)
    if node is None:
        return None
    if isinstance(node, _DEFINITIONS):
        kept = [d for d in node.decorator_list if not _is_metadata(d)]
        node = copy.copy(node)
        node.decorator_list = kept
    return digest(canonical_dump(node))


@dataclass(frozen=True)
class Register:
    """The contract and claim registers at one revision."""

    contracts: Mapping[str, Any]
    cases: Mapping[str, Any]

    @classmethod
    def read(cls, read: Reader) -> Register:
        """Load both registers through ``read``."""
        contracts = json.loads(read("science/ykn/contracts.json") or "{}")
        cases = json.loads(read("science/ykn/cases.json") or "[]")
        return cls(contracts, {record["claim_id"]: record for record in cases})


def fingerprint(
    method_id: str, register: Register, read: Reader
) -> dict[str, Any] | None:
    """Fingerprint what a reviewer of ``method_id`` reads at one revision."""
    entry = register.contracts.get(method_id)
    if entry is None:
        return None
    spec = entry["spec"]
    where = locate(entry["public_symbol"])
    claims: dict[str, dict[str, str | None]] = {}
    for claim in spec["required_claims"]:
        record = register.cases.get(claim["claim_id"], {})
        tests = []
        for case in record.get("cases", []):
            location = case_location(case, read)
            tests.append(None if location is None else node_digest(read, *location))
        claims[claim["claim_id"]] = {
            "text": digest(
                [claim.get("proposition"), record.get("basis"), record.get("scope")]
            ),
            "tests": digest(tests),
        }
    return {
        "source": None if where is None else node_digest(read, *where),
        "summary": digest([spec.get("summary"), spec.get("limitations")]),
        "conditions": digest([spec.get("conditions"), spec.get("x_condition_basis")]),
        "claims": claims,
    }


# --------------------------------------------------------------------------
# Risk
# --------------------------------------------------------------------------


@cache
def _uncertis_names(test_text: str) -> frozenset[str]:
    """Names a test module imports from Uncertis."""
    names: set[str] = set()
    for node in ast.walk(_parse(test_text)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "uncertis"
        ):
            names |= {alias.asname or alias.name for alias in node.names}
    return frozenset(names)


def risk_flags(
    claim: Mapping[str, Any], record: Mapping[str, Any], own_name: str, read: Reader
) -> list[str]:
    """Return the flags of ``RISK_RULE`` that a claim raises."""
    flags = []
    independent = record.get("kind") == "independent_numerical_test"
    labels = {record.get("x_oracle"), (record.get("oracle") or {}).get("kind")}
    if independent and labels & EXTERNAL_ORACLES:
        flags.append("external_reference")
    if independent:
        for case in record.get("cases", []):
            location = case_location(case, read)
            text = None if location is None else read(location[0])
            node = None if text is None else find_node(text, location[1])
            if node is None or text is None:
                continue
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            used |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            if (used & _uncertis_names(text)) - {own_name}:
                flags.append("shared_code_reference")
                break
    if _QUANTIFIER.search(claim.get("proposition") or ""):
        flags.append("quantifier")
    return flags


# --------------------------------------------------------------------------
# Queue
# --------------------------------------------------------------------------


@dataclass
class QueueItem:
    """What of one contract a reviewer must read, and why."""

    method_id: str
    reasons: list[str] = field(default_factory=list)
    review_summary: bool = False
    claims: dict[str, list[str]] = field(default_factory=dict)
    accepted: list[str] = field(default_factory=list)

    @property
    def needs_reviewer(self) -> bool:
        """Whether anything is left for a model or a person."""
        return self.review_summary or bool(self.claims)

    def as_dict(self) -> dict[str, Any]:
        """Return the item as JSON."""
        return {
            "method_id": self.method_id,
            "reasons": self.reasons,
            "review_summary": self.review_summary,
            "claims": self.claims,
            "accepted_by_rule": self.accepted,
        }


def queue_item(
    method_id: str,
    register: Register,
    stamp: Mapping[str, Any] | None,
    read: Reader,
) -> QueueItem | None:
    """Compare a contract with its stamp; ``None`` when nothing is new."""
    current = fingerprint(method_id, register, read)
    if current is None:
        return None
    item = QueueItem(method_id)
    entry = register.contracts[method_id]
    own_name = entry["public_symbol"].rsplit(".", 1)[-1]
    if stamp is None:
        item.reasons.append("not_reviewed")
    else:
        for part in ("source", "summary", "conditions"):
            if stamp.get(part) != current[part]:
                item.reasons.append(f"{part}_changed")
        item.review_summary = bool(
            {"source_changed", "summary_changed"} & set(item.reasons)
        )
    old_claims: Mapping[str, Any] = (stamp or {}).get("claims", {})
    source_changed = "source_changed" in item.reasons
    for claim in entry["spec"]["required_claims"]:
        claim_id = claim["claim_id"]
        record = register.cases.get(claim_id, {})
        old = old_claims.get(claim_id)
        why = []
        if stamp is not None and old is None:
            why.append("new_claim")
        elif old is not None:
            if old.get("text") != current["claims"][claim_id]["text"]:
                why.append("wording_changed")
            if old.get("tests") != current["claims"][claim_id]["tests"]:
                why.append("tests_changed")
        if stamp is not None and not why and not source_changed:
            continue
        flags = risk_flags(claim, record, own_name, read)
        if why:
            item.claims[claim_id] = why + flags
        elif flags:
            item.claims[claim_id] = flags
        else:
            item.accepted.append(claim_id)
    if not item.reasons and not item.claims and not item.accepted:
        return None
    changes = {"new_claim", "wording_changed", "tests_changed"}
    if any(changes & set(why) for why in item.claims.values()):
        item.reasons.append("claims_changed")
    return item


def build_queue(
    register: Register, stamps: Mapping[str, Any], read: Reader
) -> list[QueueItem]:
    """Return the queue for every contract, in register order."""
    queue = []
    for method_id in register.contracts:
        item = queue_item(method_id, register, stamps.get(method_id), read)
        if item is not None:
            queue.append(item)
    return queue


# --------------------------------------------------------------------------
# Stamps
# --------------------------------------------------------------------------


def load_stamps(path: Path = STAMPS) -> dict[str, Any]:
    """Return the stamp register, empty when it does not exist yet."""
    if not path.is_file():
        return {"schema_version": 1, "risk_rule": RISK_RULE, "stamps": {}}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def save_stamps(data: Mapping[str, Any], path: Path = STAMPS) -> None:
    """Write the stamp register, one contract per line, in sorted order."""
    head = {key: value for key, value in data.items() if key != "stamps"}
    lines = [json.dumps(head, sort_keys=True)[:-1] + ', "stamps": {']
    stamps = data["stamps"]
    for number, key in enumerate(sorted(stamps)):
        comma = "," if number < len(stamps) - 1 else ""
        entry = json.dumps(stamps[key], ensure_ascii=False, sort_keys=True)
        lines.append(f"{json.dumps(key)}: {entry}{comma}")
    lines.append("}}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def stamp(
    data: dict[str, Any],
    method_ids: Iterable[str],
    *,
    reviewer: str,
    round_name: str,
    revision: str,
    register: Register,
    read: Reader,
) -> list[str]:
    """Stamp ``method_ids`` as reviewed at ``revision``; return the missing IDs."""
    if reviewer not in REVIEWERS:
        raise ValueError(f"reviewer must be one of {REVIEWERS}")
    missing = []
    for method_id in method_ids:
        prints = fingerprint(method_id, register, read)
        if prints is None:
            missing.append(method_id)
            continue
        data["stamps"][method_id] = {
            "reviewer": reviewer,
            "round": round_name,
            "revision": revision,
            **prints,
        }
    return missing


def _head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short=8", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    """Print the queue or record stamps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the whole queue")
    parser.add_argument(
        "--stamp", nargs="+", metavar="METHOD_ID", help="record a review of these"
    )
    parser.add_argument(
        "--accept-unflagged",
        action="store_true",
        help="stamp queued contracts that have no risky claim, as the rule",
    )
    parser.add_argument("--reviewer", choices=REVIEWERS, default="model")
    parser.add_argument("--round", dest="round_name", default="")
    args = parser.parse_args(argv)
    for entry in (ROOT / "src", ROOT):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))
    read = worktree_reader()
    register = Register.read(read)
    data = load_stamps()
    if args.stamp or args.accept_unflagged:
        ids = list(args.stamp or [])
        reviewer = args.reviewer
        if args.accept_unflagged:
            reviewer = f"rule:{RISK_RULE}"
            ids = [
                item.method_id
                for item in build_queue(register, data["stamps"], read)
                if not item.needs_reviewer
            ]
        missing = stamp(
            data,
            ids,
            reviewer=reviewer,
            round_name=args.round_name or "unnamed",
            revision=_head(),
            register=register,
            read=read,
        )
        save_stamps(data)
        print(f"stamped {len(ids) - len(missing)}; not in the register: {missing}")
        return 1 if missing else 0
    queue = build_queue(register, data["stamps"], read)
    if args.json:
        print(json.dumps([item.as_dict() for item in queue], indent=1))
        return 0
    to_review = [item for item in queue if item.needs_reviewer]
    claims = sum(len(item.claims) for item in queue)
    reasons: dict[str, int] = {}
    for item in queue:
        for reason in item.reasons:
            reasons[reason] = reasons.get(reason, 0) + 1
    print(f"contracts: {len(register.contracts)}, stamped: {len(data['stamps'])}")
    print(f"queued: {len(queue)} {reasons}")
    print(
        f"for a reviewer: {len(to_review)} contracts, {claims} claims, "
        f"{sum(item.review_summary for item in queue)} summaries"
    )
    print(
        "accepted by the rule once stamped: "
        f"{sum(len(item.accepted) for item in queue)} claims"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
