"""Check the numerical assurance ledger and decide the release gate from it.

``docs/research/numerical-assurance-ledger.json`` lists every finding of the
numerical assurance programme with its decision record, severity, status and
the test files that cover it. This tool reads that file, not a prose summary:

``python tools/assurance_ledger.py``
    Check the ledger against the repository (exit 1 on a problem): known
    vocabulary, unique identifiers, existing decision records and test files,
    a covering test for every finding that claims a repair, and as many
    findings per record as the record's Context section numbers.

``python tools/assurance_ledger.py --gate``
    The same check, then the release rule: a finding of severity P0 or P1
    whose status is ``open`` or ``partial`` blocks (exit 1). The counts by
    severity and status are printed either way.

``python tools/assurance_ledger.py --run REPORT.json``
    Run every listed test file once with pytest and write the outcome per
    file and per finding. Outcomes are ``PASS``, ``FAIL``, ``INFRA_ERROR``
    (pytest could not collect or run the file) and ``NOT_RUN``; they are not
    merged. Exit 1 unless every file passed.

A status is what the record states, not a measurement: ``fixed`` means a
repair with a test that fails on the previous code, ``declared`` that the
routine now reports the condition (a warning, a refusal or
``converged=False``) without removing it, ``partial`` that part is repaired
and the rest is listed as open. The gate does not replace a review; it makes
an open critical finding impossible to overlook.

References:
    No mathematical equation is evaluated. The status and outcome vocabulary
    is that of ``docs/research/numerical-assurance-progress.md``.

"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path("docs/research/numerical-assurance-ledger.json")
SCHEMA = 1
SEVERITIES = ("P0", "P1", "P2", "P3", "research", "process")
CRITICAL = ("P0", "P1")
STATUSES = (
    "verified",
    "fixed",
    "declared",
    "partial",
    "open",
    "deferred",
    "rejected",
    "unreproduced",
)
#: Statuses that claim a repair or a report and therefore need a test.
NEEDS_TEST = ("verified", "fixed", "declared", "partial")
BLOCKING = ("open", "partial")
OUTCOMES = ("PASS", "FAIL", "INFRA_ERROR", "NOT_RUN")
FIELDS = ("id", "record", "severity", "status", "title", "tests", "note")
RECORD_PATTERN = re.compile(r"^ADR-\d{4}$")
NUMBERED_ITEM = re.compile(r"^\d+\. \*\*", re.MULTILINE)


def load(root: Path = ROOT) -> dict[str, Any]:
    """Read the ledger.

    Args:
        root: Repository root.

    Returns:
        The parsed ledger.

    References:
        No mathematical equation is evaluated.

    """
    with (root / LEDGER).open(encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def record_path(root: Path, record: str) -> Path | None:
    """Return the file of a decision record, or ``None``.

    Args:
        root: Repository root.
        record: Identifier such as ``ADR-0481``.

    Returns:
        The path of the record when exactly one file carries the number.

    References:
        No mathematical equation is evaluated.

    """
    found = sorted((root / "docs" / "adr").glob(f"{record}-*.md"))
    return found[0] if len(found) == 1 else None


def numbered_findings(path: Path) -> int:
    """Count the numbered items of a record's Context section.

    Args:
        path: File of the decision record.

    Returns:
        The number of lines of the form ``N. **...`` between the headings
        ``## Context`` and ``## Decision``; zero when the section has none.

    References:
        No mathematical equation is evaluated.

    """
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    start = text.find("\n## Context")
    end = text.find("\n## Decision")
    if start < 0 or end < start:
        return 0
    return len(NUMBERED_ITEM.findall(text[start:end]))


def check(ledger: Mapping[str, Any], root: Path = ROOT) -> list[str]:
    """Return the problems of the ledger; empty when it is consistent.

    Args:
        ledger: Parsed ledger.
        root: Repository root.

    Returns:
        One sentence per problem.

    References:
        No mathematical equation is evaluated.

    """
    problems: list[str] = []
    if ledger.get("schema") != SCHEMA:
        problems.append(f"schema is {ledger.get('schema')!r}, expected {SCHEMA}")
    findings = ledger.get("findings")
    if not isinstance(findings, list) or not findings:
        return [*problems, "the ledger has no findings"]
    seen: set[str] = set()
    per_record: Counter[str] = Counter()
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict) or sorted(finding) != sorted(FIELDS):
            problems.append(f"entry {index} does not have exactly the fields {FIELDS}")
            continue
        name = finding["id"]
        if not isinstance(name, str) or not name:
            problems.append(f"entry {index} has no identifier")
            continue
        if name in seen:
            problems.append(f"{name}: identifier used twice")
        seen.add(name)
        if finding["severity"] not in SEVERITIES:
            problems.append(f"{name}: unknown severity {finding['severity']!r}")
        if finding["status"] not in STATUSES:
            problems.append(f"{name}: unknown status {finding['status']!r}")
        if not isinstance(finding["title"], str) or not finding["title"].strip():
            problems.append(f"{name}: empty title")
        record = finding["record"]
        if record is not None:
            if not isinstance(record, str) or not RECORD_PATTERN.match(record):
                problems.append(f"{name}: record {record!r} is not ADR-NNNN")
            elif record_path(root, record) is None:
                problems.append(f"{name}: no decision record file for {record}")
            else:
                per_record[record] += 1
        tests = finding["tests"]
        if not isinstance(tests, list) or any(not isinstance(t, str) for t in tests):
            problems.append(f"{name}: tests is not a list of paths")
            continue
        for test in tests:
            if not (root / test).is_file():
                problems.append(f"{name}: test file {test} does not exist")
        if finding["status"] in NEEDS_TEST and finding["severity"] in SEVERITIES[:4]:
            if not tests:
                problems.append(
                    f"{name}: status {finding['status']} without a covering test"
                )
        if finding["status"] in ("partial", "open", "deferred", "unreproduced"):
            if not isinstance(finding["note"], str) or not finding["note"].strip():
                problems.append(
                    f"{name}: status {finding['status']} needs a note saying what "
                    "is left"
                )
    for record, expected in sorted(ledger.get("numbered_records", {}).items()):
        path = record_path(root, record)
        if path is None:
            problems.append(f"numbered_records: no decision record file for {record}")
            continue
        in_record = numbered_findings(path)
        if in_record != expected:
            problems.append(
                f"{record}: the Context section numbers {in_record} findings, the "
                f"ledger expects {expected}"
            )
        if per_record[record] != expected:
            problems.append(
                f"{record}: {per_record[record]} ledger entries for {expected} "
                "numbered findings"
            )
    return problems


def blockers(ledger: Mapping[str, Any]) -> list[str]:
    """Return the identifiers that block a release.

    Args:
        ledger: Parsed ledger.

    Returns:
        Findings of severity P0 or P1 whose status is ``open`` or ``partial``.

    References:
        No mathematical equation is evaluated.

    """
    return [
        f["id"]
        for f in ledger["findings"]
        if f["severity"] in CRITICAL and f["status"] in BLOCKING
    ]


def summary(ledger: Mapping[str, Any]) -> list[str]:
    """Return the counts by severity and status as text lines.

    Args:
        ledger: Parsed ledger.

    Returns:
        A Markdown table, one row per severity.

    References:
        No mathematical equation is evaluated.

    """
    counts: Counter[tuple[str, str]] = Counter(
        (f["severity"], f["status"]) for f in ledger["findings"]
    )
    used = [s for s in STATUSES if any(counts[(v, s)] for v in SEVERITIES)]
    lines = [
        "| Severity | " + " | ".join(used) + " | Total |",
        "|---|" + "---:|" * (len(used) + 1),
    ]
    for severity in SEVERITIES:
        row = [counts[(severity, s)] for s in used]
        if sum(row):
            cells = " | ".join(str(v) for v in row)
            lines.append(f"| {severity} | {cells} | {sum(row)} |")
    return lines


def outcome_of(returncode: int) -> str:
    """Translate a pytest exit code.

    Args:
        returncode: Exit code of ``python -m pytest``.

    Returns:
        ``PASS`` for 0, ``FAIL`` for 1 (tests ran and at least one failed),
        ``INFRA_ERROR`` otherwise (interrupted, internal error, usage error or
        no test collected).

    References:
        No mathematical equation is evaluated.

    """
    if returncode == 0:
        return "PASS"
    if returncode == 1:
        return "FAIL"
    return "INFRA_ERROR"


def run(ledger: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Run every listed test file once and return the outcomes.

    Args:
        ledger: Parsed ledger.
        root: Repository root.

    Returns:
        ``files`` (outcome and exit code per test file) and ``findings``
        (the worst outcome of the files of each finding, ``NOT_RUN`` for a
        finding without a test).

    References:
        No mathematical equation is evaluated.

    """
    files = sorted({t for f in ledger["findings"] for t in f["tests"]})
    results: dict[str, dict[str, Any]] = {}
    for file in files:
        if not (root / file).is_file():
            results[file] = {"outcome": "INFRA_ERROR", "returncode": None}
            continue
        done = subprocess.run(  # noqa: S603 - fixed command, paths from the ledger
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", file],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        tail = done.stdout.strip().splitlines()[-1:] or [""]
        results[file] = {
            "outcome": outcome_of(done.returncode),
            "returncode": done.returncode,
            "last_line": tail[0],
        }
    order = {name: rank for rank, name in enumerate(OUTCOMES)}
    per_finding = {}
    for finding in ledger["findings"]:
        outcomes = [results[t]["outcome"] for t in finding["tests"]]
        per_finding[finding["id"]] = (
            max(outcomes, key=lambda name: order[name]) if outcomes else "NOT_RUN"
        )
    return {"schema": SCHEMA, "files": results, "findings": per_finding}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments; ``None`` for ``sys.argv``.

    Returns:
        The exit code.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gate", action="store_true", help="apply the release rule")
    parser.add_argument("--run", metavar="REPORT", help="run the tests, write a report")
    args = parser.parse_args(argv)
    ledger = load()
    problems = check(ledger)
    for problem in problems:
        print(f"ledger: {problem}")
    if problems:
        return 1
    print(f"ledger: {len(ledger['findings'])} findings, consistent")
    code = 0
    if args.gate:
        print("\n".join(summary(ledger)))
        blocking = blockers(ledger)
        if blocking:
            print("gate: blocked by " + ", ".join(blocking))
            code = 1
        else:
            print("gate: no open or partial finding of severity P0 or P1")
    if args.run:
        report = run(ledger)
        Path(args.run).write_text(
            json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        tally = Counter(v["outcome"] for v in report["files"].values())
        print("run: " + ", ".join(f"{name} {tally[name]}" for name in OUTCOMES[:3]))
        if tally["PASS"] != len(report["files"]):
            code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
