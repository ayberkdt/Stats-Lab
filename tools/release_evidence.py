"""Write a release evidence manifest for the current checkout.

The manifest is a JSON file (and a short Markdown rendering) that states what
the checkout looks like at the moment it is written: the git commit and its
diff against a baseline, the interpreter and platform versions, the package
version, counts of public names, equations, tests and ADRs, the stability
matrix, the SHA-256 digest and recorded environment of every JSON file in
``benchmarks/results``, the status of every queue item of the engineering
progress ledger, whether the stored software bill of materials still equals
the one built from ``pyproject.toml`` (and, with ``--wheel`` and ``--sdist``,
the SHA-256 of the built artifacts, also written as ``sbom.cdx.json``), and,
when given, summaries of test logs.

It is evidence of what was checked, not a certification: the tool does not
run the test suite, does not start a benchmark, does not use the network and
does not record the user name, host name, paths or environment variables.
A test summary appears only when the caller passes a log of a run that was
made elsewhere, and a digest of a file proves only that the bytes equal those
the digest was computed from, not who produced them.

Usage::

    PYTHONPATH=src python tools/release_evidence.py --baseline <rev> \
        --test-log windows=pytest-windows.log --out-dir release-evidence

References:
    [REF-PROBSTAT-REPORTING], [REF-NIST-FIPS-180-4], [REF-PYTHON-AST],
    [REF-CYCLONEDX-BOM-1-6].

"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
LEDGER = Path("docs") / "research" / "engineering-infrastructure-progress.md"
RESULTS = Path("benchmarks") / "results"
STATEMENT = (
    "This file records what was observed in one checkout when it was written: "
    "the commit, the versions, the counts, the digests of stored benchmark "
    "results and, when supplied, the summaries of test logs from runs made "
    "elsewhere. It is evidence of what was checked. It is not a "
    "certification, a guarantee of correctness or a statement about any "
    "other checkout. A digest shows that bytes are unchanged, not who "
    "produced them."
)
COUNT_DEFINITIONS = {
    "tests": "test methods defined directly in classes of tests/test_*.py, not "
    "the number of cases a runner collects (dynamically generated cases and "
    "subtests are not counted)",
    "equations": "headings '### EQ-' in docs/equation-registry.md",
    "references": "headings '## REF-' in docs/references.md",
    "adrs": "files docs/adr/ADR-*.md",
    "packages": "top-level directories of src/probstat with an __init__.py",
    "public_names": "names in the __all__ of every package and public "
    "subpackage, as in docs/api-signatures.json",
}
QUEUE_STATUSES = frozenset(
    {"verified", "partial", "proposed", "blocked", "deferred", "rejected"}
)
NOT_DONE = (
    "The test suite was not run by this tool.",
    "No benchmark was run by this tool.",
    "No network access was used.",
    "No user name, host name, path or environment variable is recorded.",
)
_ENVIRONMENT_KEYS = (
    "python",
    "implementation",
    "platform",
    "machine",
    "processor",
    "cpu_count",
    "mode",
    "command",
    "generated_utc",
    "finished_utc",
)


def _load(name: str, filename: str) -> ModuleType:
    """Import a sibling script of ``tools/`` as a module.

    Args:
        name: Module name to register.
        filename: File name inside ``tools/``.

    Returns:
        The imported module.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file's bytes as lower-case hex.

    Args:
        path: File to read.

    Returns:
        The 64-character hexadecimal digest of the raw bytes.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_file_lf(path: Path) -> str:
    """Return the SHA-256 digest of a file after ``CRLF`` becomes ``LF``.

    A text file checked out on Windows with ``core.autocrlf`` has other bytes
    than the same file on Linux, so the digest of the raw bytes differs
    between the two checkouts. The digest of the line-ending-normalised bytes
    is the same on both and equals the digest of the committed blob when the
    repository stores the file with ``LF``.

    Args:
        path: File to read.

    Returns:
        The hexadecimal digest of the bytes with every ``CRLF`` replaced by
        ``LF``.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _git(root: Path, *args: str) -> str | None:
    """Run a read-only git command in ``root``.

    Args:
        root: Repository root.
        *args: Arguments after ``git``.

    Returns:
        Standard output, or ``None`` if git is missing or the command fails.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    try:
        done = subprocess.run(
            ["git", "-c", "core.quotepath=off", *args],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def parse_numstat(text: str) -> dict[str, Any]:
    """Summarise the output of ``git diff --numstat``.

    Args:
        text: Lines ``added<TAB>deleted<TAB>path``; a binary file shows ``-``
            for both counts.

    Returns:
        ``files``, ``insertions``, ``deletions``, ``binary_files`` and
        ``by_directory``: the same counts per first path segment (a file in
        the root counts under ``.``).

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    files = insertions = deletions = binary = 0
    by_directory: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        added, removed, path = parts
        top = path.split("/", 1)[0] if "/" in path else "."
        bucket = by_directory.setdefault(
            top, {"files": 0, "insertions": 0, "deletions": 0}
        )
        files += 1
        bucket["files"] += 1
        if added == "-" or removed == "-":
            binary += 1
            continue
        insertions += int(added)
        deletions += int(removed)
        bucket["insertions"] += int(added)
        bucket["deletions"] += int(removed)
    return {
        "files": files,
        "insertions": insertions,
        "deletions": deletions,
        "binary_files": binary,
        "by_directory": dict(sorted(by_directory.items())),
    }


def git_state(root: Path, baseline: str | None = None) -> dict[str, Any]:
    """Return the commit, the dirty-tree count and the diff against a baseline.

    Args:
        root: Repository root.
        baseline: A revision to compare ``HEAD`` with, or ``None``.

    Returns:
        ``sha`` (``None`` outside a repository), ``dirty_paths`` (number of
        paths in ``git status --porcelain``, not their names), and
        ``baseline`` (``None`` or the resolved SHA with the numstat summary
        of ``baseline..HEAD``). A baseline that does not resolve gives
        ``{"requested": ..., "sha": None}`` instead of a guess.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    sha = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain")
    state: dict[str, Any] = {
        "sha": sha.strip() if sha else None,
        "dirty_paths": None if status is None else len(status.splitlines()),
        "baseline": None,
    }
    if baseline is not None:
        resolved = _git(root, "rev-parse", "--verify", f"{baseline}^{{commit}}")
        if resolved is None:
            state["baseline"] = {"requested": baseline, "sha": None}
        else:
            stat = _git(
                root,
                "diff",
                "--numstat",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                resolved.strip(),
                "HEAD",
            )
            entry: dict[str, Any] = {
                "requested": baseline,
                "sha": resolved.strip(),
            }
            entry["diff"] = None if stat is None else parse_numstat(stat)
            state["baseline"] = entry
    return state


def environment_versions() -> dict[str, str]:
    """Return interpreter and platform versions, and nothing else.

    Returns:
        ``python`` (``platform.python_version()``), ``implementation``,
        ``platform`` (``platform.platform()``, operating system name and
        version) and ``machine`` (architecture).

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def package_version(root: Path) -> dict[str, Any]:
    """Return the package version from ``pyproject.toml`` and from the import.

    Args:
        root: Repository root.

    Returns:
        ``pyproject`` (text), ``imported`` (``probstat.__version__``),
        ``consistent`` (they are equal) and ``import_inside_checkout`` (the
        imported package lives under ``root/src``).

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    import probstat

    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    found = re.search(r'^version = "([^"]+)"', text, flags=re.MULTILINE)
    declared = found.group(1) if found else None
    location = Path(probstat.__file__ or "").resolve()
    inside = (root / "src").resolve() in location.parents
    return {
        "pyproject": declared,
        "imported": probstat.__version__,
        "consistent": declared == probstat.__version__,
        "import_inside_checkout": inside,
    }


def stability_matrix(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Return the stability matrix of the package and of the public names.

    Args:
        snapshot: A snapshot from ``generate_api_signatures.build_snapshot``.

    Returns:
        ``packages`` and ``modules`` (the label tables of
        ``foundations.stability``) and ``names`` (the number of public names
        per label, counting a module-level override by the module's label).

    References:
        Project API policy [REF-PROBSTAT-API]. No mathematical equation is
        evaluated.

    """
    from probstat.foundations.stability import MODULE_STABILITY, PACKAGE_STABILITY

    names = Counter(
        entry["stability"]
        for module in snapshot["modules"].values()
        for entry in module.values()
    )
    return {
        "packages": dict(sorted(PACKAGE_STABILITY.items())),
        "modules": dict(sorted(MODULE_STABILITY.items())),
        "names": dict(sorted(names.items())),
    }


def benchmark_records(root: Path) -> list[dict[str, Any]]:
    """Return digest and recorded environment of each stored benchmark file.

    Args:
        root: Repository root.

    Returns:
        One entry per ``benchmarks/results/*.json`` file in name order:
        ``file`` (relative POSIX path), ``bytes``, ``sha256`` (of the raw
        bytes in this checkout), ``sha256_lf`` (of the bytes with ``CRLF``
        replaced by ``LF``, equal on every platform) and ``environment`` (the
        keys among ``python``, ``platform``,
        ``machine``, ``processor``, ``implementation``, ``cpu_count``,
        ``mode``, ``command``, ``generated_utc`` and ``finished_utc`` that
        the file records in its ``environment`` or ``meta`` object or at the
        top level, or an empty mapping).

    References:
        [REF-NIST-FIPS-180-4], Project documentation tooling
        [REF-PROBSTAT-REPORTING]. No mathematical equation is evaluated.

    """
    records: list[dict[str, Any]] = []
    for path in sorted((root / RESULTS).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        environment: dict[str, Any] = {}
        if isinstance(data, dict):
            for source in (data, data.get("meta"), data.get("environment")):
                if not isinstance(source, dict):
                    continue
                for key in _ENVIRONMENT_KEYS:
                    if key in source and not isinstance(source[key], dict | list):
                        environment[key] = source[key]
        records.append(
            {
                "file": (RESULTS / path.name).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "sha256_lf": sha256_file_lf(path),
                "environment": environment,
            }
        )
    return records


def _cells(line: str) -> list[str]:
    """Split a Markdown table row into trimmed cells, keeping escaped pipes.

    Args:
        line: A row that starts with ``|``.

    Returns:
        The cell texts.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    body = line.strip()
    body = body[1:-1] if body.endswith("|") else body[1:]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", body)]


def parse_queue_table(text: str) -> list[dict[str, str]]:
    """Read the ``Work queue`` table of the progress ledger as data.

    Args:
        text: Ledger text.

    Returns:
        One entry per row: ``id`` (``Q00`` or a range such as ``Q16–Q18``;
        spaces around the dash are removed), ``title`` and ``status`` (the
        first word of the second cell, which must be one of ``QUEUE_STATUSES``).

    Raises:
        ValueError: If the section or its table is missing or empty, a row has
            no queue identifier or no status, a status is not one of
            ``QUEUE_STATUSES``, or a line that starts with ``|`` follows the
            end of the table inside the section (for example after a blank
            line, which would silently drop the rows below it).

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    lines = text.replace("\r\n", "\n").split("\n")
    try:
        start = lines.index("## Work queue")
    except ValueError:
        raise ValueError("ledger has no '## Work queue' section") from None
    rows: list[dict[str, str]] = []
    in_table = False
    ended = False
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        if not line.startswith("|"):
            ended = ended or in_table
            continue
        if ended:
            raise ValueError(
                f"table row after the end of the work queue table: {line[:80]!r}"
            )
        cells = _cells(line)
        if not in_table:
            in_table = True
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        head = re.match(r"^(Q\d+(?:\s*[–-]\s*Q\d+)?)\s+(.*)$", cells[0])
        if head is None or len(cells) < 2 or not cells[1].strip():
            raise ValueError(f"unreadable queue row: {line[:80]!r}")
        status = cells[1].split()[0].strip("`")
        if status not in QUEUE_STATUSES:
            raise ValueError(f"unknown queue status {status!r}: {line[:80]!r}")
        rows.append(
            {
                "id": re.sub(r"\s+", "", head.group(1)),
                "title": head.group(2),
                "status": status,
            }
        )
    if not rows:
        raise ValueError("work queue table has no rows")
    return rows


def ledger_queue(root: Path) -> dict[str, Any]:
    """Return the queue items of the ledger and a count per status.

    Args:
        root: Repository root.

    Returns:
        ``source`` (relative path), ``items`` (see :func:`parse_queue_table`)
        and ``by_status``.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    text = (root / LEDGER).read_text(encoding="utf-8")
    items = parse_queue_table(text)
    counts = Counter(item["status"] for item in items)
    return {
        "source": LEDGER.as_posix(),
        "items": items,
        "by_status": dict(sorted(counts.items())),
    }


_PYTEST_WORDS = (
    "passed",
    "failed",
    "skipped",
    "error",
    "errors",
    "xfailed",
    "xpassed",
    "deselected",
    "warnings",
    "warning",
)


_UNITTEST_RAN = re.compile(r"^Ran (\d+) tests? in ([0-9.]+)s$")
_PYTEST_TIMING = re.compile(r"\bin ([0-9.]+)s\b(?: \([0-9:]+\))?$")


def _summary_at(tail: Sequence[str], index: int) -> dict[str, Any] | None:
    """Read the pytest or unittest summary that starts at ``tail[index]``.

    Args:
        tail: Stripped, non-empty log lines.
        index: Position of the candidate summary line.

    Returns:
        ``format``, ``counts``, ``duration_s``, ``all_passed``,
        ``summary_line`` and ``no_tests_run``, or ``None`` if the line is not
        the start of a summary.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING], pytest and
        unittest report formats [REF-PYTHON-UNITTEST]. No mathematical
        equation is evaluated.

    """
    line = tail[index]
    ran = _UNITTEST_RAN.match(line)
    if ran is not None:
        run = int(ran.group(1))
        counts = {"run": run}
        verdict = ""
        for later in tail[index + 1 :]:
            if _UNITTEST_RAN.match(later):
                break
            if later.startswith(("OK", "FAILED", "NO TESTS RAN")):
                verdict = later
                break
        inner = re.search(r"\((.*)\)", verdict)
        if inner is not None:
            for word, number in re.findall(r"([a-z][a-z ]*?)=(\d+)", inner.group(1)):
                counts[word.strip().replace(" ", "_")] = int(number)
        no_tests = run == 0 or verdict.startswith("NO TESTS RAN")
        passed: bool | None
        if no_tests or not verdict:
            passed = None
        else:
            passed = verdict.startswith("OK")
        return {
            "format": "unittest",
            "counts": counts,
            "duration_s": float(ran.group(2)),
            "all_passed": passed,
            "summary_line": " | ".join((line, verdict)).strip(" |"),
            "no_tests_run": no_tests,
        }
    text = line.strip("= ").strip()
    empty = re.match(r"^no tests ran in ([0-9.]+)s", text)
    if empty is not None:
        return {
            "format": "pytest",
            "counts": {},
            "duration_s": float(empty.group(1)),
            "all_passed": None,
            "summary_line": text,
            "no_tests_run": True,
        }
    timing = _PYTEST_TIMING.search(text)
    if timing is None:
        return None
    found = re.findall(r"(\d+) (\w+)", text[: timing.start()])
    pytest_counts = {w: int(n) for n, w in found if w in _PYTEST_WORDS}
    if not pytest_counts:
        return None
    bad = sum(pytest_counts.get(word, 0) for word in ("failed", "error", "errors"))
    none_ran = pytest_counts.get("passed", 0) == 0 and bad == 0
    return {
        "format": "pytest",
        "counts": pytest_counts,
        "duration_s": float(timing.group(1)),
        "all_passed": None if none_ran else bad == 0,
        "summary_line": text,
        "no_tests_run": none_ran and not any(pytest_counts.values()),
    }


def parse_test_log(text: str) -> dict[str, Any]:
    """Summarise a pytest or unittest log from its last lines.

    Only the final 60 lines are read. Every summary in them is found: a
    pytest summary is a line that ends with ``in <seconds>s`` (optionally
    followed by ``(h:mm:ss)`` and ``=`` rules) and starts with outcome counts;
    a unittest summary is ``Ran N tests in <seconds>s`` followed by ``OK``,
    ``FAILED`` or ``NO TESTS RAN`` and the counts in parentheses (a name such
    as ``expected failures`` becomes ``expected_failures``). The reported
    fields are those of the last summary in the log. The verdict covers all of
    them: a log whose last summary passes but whose earlier summary failed has
    ``all_passed`` false, and a later failure is never hidden by an earlier
    ``OK``.

    Args:
        text: Log text.

    Returns:
        ``format`` (``pytest``, ``unittest`` or ``unrecognized``), ``counts``
        (outcome name to number), ``duration_s``, ``summary_line``,
        ``summaries`` (how many summaries were found), ``mixed_formats``,
        ``no_tests_run`` (a run of zero tests, which is not a pass) and
        ``all_passed``: ``False`` if any summary reports a failure or error,
        ``True`` if every summary passed and ran at least one test, otherwise
        ``None`` (an unrecognised log, a run of no tests, a missing verdict).

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING], pytest and
        unittest report formats [REF-PYTHON-UNITTEST]. No mathematical
        equation is evaluated.

    """
    tail = [line.strip() for line in text.splitlines()[-60:] if line.strip()]
    found = [
        summary
        for index in range(len(tail) - 1, -1, -1)
        if (summary := _summary_at(tail, index)) is not None
    ]
    if not found:
        return {
            "format": "unrecognized",
            "counts": {},
            "duration_s": None,
            "all_passed": None,
            "summary_line": "",
            "no_tests_run": False,
            "summaries": 0,
            "mixed_formats": False,
        }
    verdicts = [summary["all_passed"] for summary in found]
    if False in verdicts:
        overall: bool | None = False
    else:
        overall = True if all(v is True for v in verdicts) else None
    result = dict(found[0])
    result["all_passed"] = overall
    result["summaries"] = len(found)
    result["mixed_formats"] = len({summary["format"] for summary in found}) > 1
    return result


def summarise_test_logs(specs: Sequence[str]) -> list[dict[str, Any]]:
    """Summarise the logs named as ``LABEL=PATH`` (or just ``PATH``).

    Args:
        specs: Log arguments. The label defaults to the file name.

    Returns:
        One record per log: ``label``, ``sha256`` and ``bytes`` of the file
        and the fields of :func:`parse_test_log`. The path is not recorded.

    Raises:
        FileNotFoundError: If a log file does not exist.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING],
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    records: list[dict[str, Any]] = []
    for spec in specs:
        label, sep, location = spec.partition("=")
        path = Path(location if sep else spec)
        label = label if sep else path.name
        data = path.read_bytes()
        record: dict[str, Any] = {
            "label": label,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        record.update(parse_test_log(data.decode("utf-8", errors="replace")))
        records.append(record)
    return records


def sbom_record(
    root: Path,
    *,
    wheel: Path | None = None,
    sdist: Path | None = None,
) -> dict[str, Any]:
    """Summarise the software bill of materials built from ``pyproject.toml``.

    The record states the format, whether the stored file
    ``docs/sbom.cdx.json`` equals what ``tools/generate_sbom.py`` builds now
    (the same comparison as the signature snapshot check), the digest of the
    record built now (with the artifact hashes when paths are given), the
    number of components and the SHA-256 of each given artifact.

    Args:
        root: Repository root.
        wheel: Built wheel to hash, or ``None``.
        sdist: Built sdist to hash, or ``None``.

    Returns:
        ``format``, ``stored_file``, ``stored_in_sync``, ``stored_problems``,
        ``generated_sha256`` (of the LF text built now), ``components`` and
        ``artifacts`` (a list of ``kind``, ``name`` and ``sha256``).

    Raises:
        FileNotFoundError: If an artifact path is not an existing file.
        ValueError: If a requirement or an artifact file name cannot be read.

    References:
        [REF-CYCLONEDX-BOM-1-6], [REF-NIST-FIPS-180-4]. No mathematical
        equation is evaluated.

    """
    return sbom_record_and_text(root, wheel=wheel, sdist=sdist)[0]


def sbom_record_and_text(
    root: Path,
    *,
    wheel: Path | None = None,
    sdist: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Build the bill of materials once; return its summary and its text.

    The digest in the summary is that of the returned text, so a caller that
    writes the text writes the bytes the digest describes.

    Args:
        root: Repository root.
        wheel: Built wheel to hash, or ``None``.
        sdist: Built sdist to hash, or ``None``.

    Returns:
        The record of :func:`sbom_record` and the LF text of the record.

    Raises:
        FileNotFoundError: If an artifact path is not an existing file.
        ValueError: If a requirement or an artifact file name cannot be read.

    References:
        [REF-CYCLONEDX-BOM-1-6], [REF-NIST-FIPS-180-4]. No mathematical
        equation is evaluated.

    """
    generator = _load("generate_sbom", "generate_sbom.py")
    built = generator.build_sbom(root, wheel=wheel, sdist=sdist)
    text = generator.render_json(built)
    problems = generator.check_stored(root)
    artifacts = [
        {
            "kind": next(
                p["value"]
                for p in c["properties"]
                if p["name"] == "probstat:artifact-kind"
            ),
            "name": c["name"],
            "sha256": c["hashes"][0]["content"],
        }
        for c in built["components"]
        if c["type"] == "file"
    ]
    record = {
        "format": f"CycloneDX {built['specVersion']} JSON",
        "stored_file": generator.STORED.as_posix(),
        "stored_in_sync": not problems,
        "stored_problems": problems,
        "generated_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "components": len(built["components"]),
        "artifacts": artifacts,
    }
    return record, text


def build_manifest(
    root: Path = ROOT,
    *,
    baseline: str | None = None,
    test_logs: Sequence[str] = (),
    now: datetime | None = None,
    snapshot: Mapping[str, Any] | None = None,
    wheel: Path | None = None,
    sdist: Path | None = None,
    sbom: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the release evidence manifest.

    Args:
        root: Repository root.
        baseline: Revision to diff ``HEAD`` against, or ``None``.
        test_logs: ``LABEL=PATH`` strings of logs to summarise.
        now: Time stamp to record (UTC); the current time when omitted.
        snapshot: A signature snapshot already built by
            ``generate_api_signatures.build_snapshot``; built when omitted.
        wheel: Built wheel whose hash goes into the ``sbom`` record.
        sdist: Built sdist whose hash goes into the ``sbom`` record.
        sbom: A record already built by :func:`sbom_record_and_text`, used
            instead of building one again.

    Returns:
        A JSON-serialisable dictionary with the keys ``schema``, ``kind``,
        ``statement``, ``not_done``, ``generated_utc``, ``git``,
        ``environment``, ``package``, ``counts``, ``count_definitions``,
        ``stability``,
        ``benchmark_results``, ``ledger_queue``, ``sbom`` and ``test_logs``.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING],
        [REF-PROBSTAT-API], [REF-CYCLONEDX-BOM-1-6]. No mathematical equation is
        evaluated.

    """
    if importlib.util.find_spec("probstat") is None:
        sys.path.insert(0, str(root / "src"))
    signatures = _load("generate_api_signatures", "generate_api_signatures.py")
    presentation = _load("build_presentation_data", "build_presentation_data.py")
    if snapshot is None:
        snapshot = signatures.build_snapshot()
    counts = presentation.exact_counts(root)
    counts["public_names"] = snapshot["public_names"]
    stamp = (now or datetime.now(UTC)).astimezone(UTC)
    return {
        "schema": SCHEMA,
        "kind": "release-evidence-manifest",
        "statement": STATEMENT,
        "not_done": list(NOT_DONE),
        "generated_utc": stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_state(root, baseline),
        "environment": environment_versions(),
        "package": package_version(root),
        "counts": dict(sorted(counts.items())),
        "count_definitions": dict(COUNT_DEFINITIONS),
        "stability": stability_matrix(snapshot),
        "benchmark_results": benchmark_records(root),
        "ledger_queue": ledger_queue(root),
        "sbom": dict(sbom)
        if sbom is not None
        else sbom_record(root, wheel=wheel, sdist=sdist),
        "test_logs": summarise_test_logs(test_logs),
    }


def render_json(manifest: Mapping[str, Any]) -> str:
    """Return the manifest as indented JSON with sorted keys and LF ends.

    Args:
        manifest: Result of :func:`build_manifest`.

    Returns:
        JSON text with a final newline.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def render_markdown(manifest: Mapping[str, Any]) -> str:
    """Return a short Markdown rendering of the manifest.

    Args:
        manifest: Result of :func:`build_manifest`.

    Returns:
        Markdown with the statement, the commit and diff, versions, counts,
        stability matrix, benchmark digests, queue statuses and test logs.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    git = manifest["git"]
    env = manifest["environment"]
    package = manifest["package"]
    out = [
        "# Release evidence",
        "",
        manifest["statement"],
        "",
        f"- Generated (UTC): {manifest['generated_utc']}",
        f"- Commit: `{git['sha']}` ({git['dirty_paths']} changed paths in the "
        "working tree)",
        f"- Python {env['python']} ({env['implementation']}), {env['platform']}, "
        f"{env['machine']}",
        f"- Package version: {package['pyproject']} in `pyproject.toml`, "
        f"{package['imported']} imported (consistent: {package['consistent']})",
    ]
    base = git["baseline"]
    if base is not None and base.get("diff") is not None:
        diff = base["diff"]
        out.append(
            f"- Against baseline `{base['sha']}`: {diff['files']} files, "
            f"+{diff['insertions']} / -{diff['deletions']} lines, "
            f"{diff['binary_files']} binary"
        )
    elif base is not None:
        out.append(f"- Baseline `{base['requested']}` did not resolve")
    counts = manifest["counts"]
    out += ["", "## Counts", ""]
    out.append(", ".join(f"{key}: {value}" for key, value in counts.items()))
    stab = manifest["stability"]
    out += [
        "",
        "## Stability",
        "",
        "| Label | Packages | Public names |",
        "|---|---|---|",
    ]
    for label in ("stable", "provisional", "experimental"):
        n_packages = sum(1 for v in stab["packages"].values() if v == label)
        out.append(f"| {label} | {n_packages} | {stab['names'].get(label, 0)} |")
    out += ["", "## Stored benchmark results", ""]
    out += ["| File | SHA-256 (LF) |", "|---|---|"]
    for record in manifest["benchmark_results"]:
        out.append(f"| `{record['file']}` | `{record['sha256_lf']}` |")
    queue = manifest["ledger_queue"]
    summary = ", ".join(f"{k}: {v}" for k, v in queue["by_status"].items())
    out += ["", "## Ledger queue", "", summary, "", "| Item | Status |", "|---|---|"]
    for item in queue["items"]:
        out.append(f"| {item['id']} {item['title']} | {item['status']} |")
    sbom = manifest["sbom"]
    out += [
        "",
        "## Software bill of materials",
        "",
        f"- Format: {sbom['format']}; {sbom['components']} components",
        f"- Stored `{sbom['stored_file']}` equals the record built now: "
        f"{sbom['stored_in_sync']}",
        f"- Digest of the record built now: `{sbom['generated_sha256']}`",
    ]
    out += [f"- {a['kind']} `{a['name']}`: `{a['sha256']}`" for a in sbom["artifacts"]]
    out += ["", "## Test logs", ""]
    if not manifest["test_logs"]:
        out.append("None supplied.")
    for log in manifest["test_logs"]:
        out.append(
            f"- {log['label']}: {log['format']}, {log['summary_line'] or 'no summary'}"
            f" (sha256 `{log['sha256'][:16]}`)"
        )
    out += ["", "## Not done by this tool", ""]
    out += [f"- {line}" for line in manifest["not_done"]]
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``manifest.json`` and ``manifest.md`` to the output directory.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` when omitted.

    Returns:
        Process exit status: 0 on success, 2 when a ``--wheel`` or ``--sdist``
        input is refused.

    References:
        Project documentation tooling [REF-PROBSTAT-REPORTING]. No
        mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baseline", help="revision to diff HEAD against")
    parser.add_argument(
        "--test-log",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="pytest or unittest log to summarise (repeatable)",
    )
    parser.add_argument("--wheel", type=Path, help="built wheel to hash")
    parser.add_argument("--sdist", type=Path, help="built sdist to hash")
    parser.add_argument("--out-dir", default="release-evidence", type=Path)
    args = parser.parse_args(argv)
    try:
        sbom_summary, sbom_text = sbom_record_and_text(
            ROOT, wheel=args.wheel, sdist=args.sdist
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    manifest = build_manifest(
        ROOT,
        baseline=args.baseline,
        test_logs=args.test_log,
        sbom=sbom_summary,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        render_json(manifest), encoding="utf-8", newline="\n"
    )
    (args.out_dir / "sbom.cdx.json").write_bytes(sbom_text.encode("ascii"))
    (args.out_dir / "manifest.md").write_text(
        render_markdown(manifest), encoding="utf-8", newline="\n"
    )
    print(f"wrote {args.out_dir / 'manifest.json'}, manifest.md and sbom.cdx.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
