"""Freeze two views of the same Uncertis pilot before running answer sessions."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from functools import cache
from pathlib import Path
from time import perf_counter

from blind_questions import QUESTIONS
from prepare import OUTPUT, REGISTERS, ROOT
from ykn.catalog.build import load_catalog
from ykn.catalog.query import find_methods, show_method
from ykn.memory.bundle import method_memory
from ykn.memory.files import load_store

SECTIONS = {"capabilities", "equations"}
MARKER = re.compile(r"\bEQ-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")


def read(path: Path):
    """Read a UTF-8 pilot register."""
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def declaration(method: str) -> tuple[str, str]:
    """Read the public method's original source declaration and docstring."""
    # The plain arm uses a repository text route independent of the YKN catalog.
    symbol = method.rsplit(".", 1)[-1]
    for path in sorted((ROOT / "src" / "uncertis").rglob("*.py")):
        content = path.read_text(encoding="utf-8")
        if f'"{method}"' not in content or f"def {symbol}(" not in content:
            continue
        for node in ast.parse(content).body:
            if isinstance(node, ast.FunctionDef) and node.name == symbol:
                lines = content.splitlines()
                start = min(
                    (d.lineno for d in node.decorator_list), default=node.lineno
                )
                signature = "\n".join(lines[start - 1 : node.body[0].lineno - 1])
                return path.relative_to(ROOT).as_posix(), signature + "\n" + (
                    ast.get_docstring(node) or ""
                )
    raise ValueError(f"unlocated public definition: {method}")


def _command(*args: str) -> dict:
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-m", "ykn", *args, "--json"],
        cwd=ROOT,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    try:
        return json.loads(run.stdout)
    except ValueError as exc:
        raise RuntimeError(f"YKN {' '.join(args)}: {run.stderr}") from exc


def main(destination: Path) -> None:
    """Freeze paired inputs for the same candidate methods."""
    contracts = read(REGISTERS / "contracts.json")
    cases = read(REGISTERS / "cases.json")
    notes = read(REGISTERS / "notes.json")
    store = load_store(OUTPUT / "notes")
    equations = read(OUTPUT / "equations.json")
    catalog = load_catalog(OUTPUT / "catalog.json")
    audit = _command("evidence", "audit")
    if not audit.get("claims") or not audit.get("methods"):
        raise ValueError("native evidence audit contains no methods or claims")
    if audit.get("catalog_digest") != catalog.digest or audit["summary"]["errors"]:
        raise ValueError("rebuild the catalog and resolve evidence audit errors")
    events = [
        read(path) for path in sorted((OUTPUT / "evidence" / "events").rglob("*.json"))
    ]
    # Shared public documentation route, used for both arms' equation locators.
    eq_lines = (
        (ROOT / "docs" / "equation-registry.md")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    headings = sorted(equations.values(), key=lambda row: row["line"])
    next_heading = {
        row["line"]: following["line"]
        for row, following in zip(headings[:-1], headings[1:], strict=True)
    }

    def entries(ids: set[str]) -> dict:
        result = {}
        for equation in sorted(ids & equations.keys()):
            row = equations[equation]
            start = row["line"]
            end = next_heading.get(start, len(eq_lines) + 1)
            result[equation] = {
                **row,
                "entry": "\n".join(eq_lines[start - 1 : end - 1]).strip(),
            }
        return result

    routes = {}
    decls = {}
    for method in contracts:
        path, source = declaration(method)
        match = re.search(r'operation="([^"]+)"', source)
        if match is None:
            raise ValueError(f"missing source operation: {method}")
        routes.setdefault(match[1], []).append(method)
        decls[method] = {"path": path, "source": source}

    output = []
    for key, route, facets, question in QUESTIONS:
        selected = set(facets.split())
        plain_start = perf_counter()
        ids = routes[route]
        plain = {
            "source_declarations": {method: decls[method] for method in ids},
            "contracts.json": {method: contracts[method]["spec"] for method in ids},
        }
        if "equations" in selected:
            plain["registry"] = entries(set(MARKER.findall(json.dumps(plain))))
        if "evidence" in selected:
            plain["cases.json"] = [
                case for case in cases if case["claim_id"].split("#")[0] in ids
            ]
            plain["ledger_events"] = [
                event
                for event in events
                if any(method + "#" in json.dumps(event) for method in ids)
            ]
        if "notes" in selected:
            plain["notes.json"] = notes
        plain_time = perf_counter() - plain_start

        native_start = perf_counter()
        page = find_methods(catalog, operation=route, include_conditional=True)
        native_ids = [match["method_id"] for match in page.matches]
        if set(native_ids) != set(ids):
            raise ValueError(
                f"different candidate universe for {route}: {native_ids} vs {ids}"
            )
        sections = ["summary", "validity", *sorted(selected & SECTIONS)]
        if selected & {"conditions", "evidence"}:
            sections.append("documentation")
        if "equations" in selected:
            sections.append("citations")
        native = {
            "discovery": [
                {
                    key: value
                    for key, value in match.items()
                    if key in {"method_id", "status"}
                }
                for match in page.matches
            ],
            "methods": {
                method: show_method(catalog, method, sections)["sections"]
                for method in native_ids
            },
        }
        if "equations" in selected:
            native["registry"] = entries(
                {
                    ref
                    for method in native["methods"].values()
                    for ref in method["equations"]
                }
            )
        if "evidence" in selected:
            native["audit"] = [
                {
                    name: row[name]
                    for name in (
                        "claim_id",
                        "support",
                        "scope",
                        "requirement",
                        "evidence",
                    )
                }
                for row in audit["claims"]
                if row["method_id"] in ids
            ]
            native["claim_text"] = {
                method: catalog.method(method)["spec"]["required_claims"]
                for method in ids
            }
            active_ids = {
                evidence["evidence_id"]
                for claim in native["audit"]
                for evidence in claim["evidence"]
                if evidence["status"] == "active"
            }
            native["recorded_oracles"] = {
                event["evidence_id"]: event["evidence"]["oracle"]
                for event in events
                if event["evidence_id"] in active_ids and event["action"] == "created"
            }
        if "notes" in selected:
            native["memory"] = {
                method: method_memory(
                    store, method, catalog.method(method)["spec"].get("x_notes", [])
                )
                for method in native_ids
            }
        native_time = perf_counter() - native_start
        output.append(
            {
                "id": key,
                "question": question,
                "contexts": {"repository": plain, "ykn": native},
                "projection_seconds": {"repository": plain_time, "ykn": native_time},
            }
        )
    destination.write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
