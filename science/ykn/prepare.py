"""Render native YKN inputs from the pilot's existing scientific registers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

if __package__:
    from .attributions import attribution_index, documented_citations
    from .call_graph import CallGraph
    from .equation_graph import equation_dependencies, equation_graph, registry_mentions
    from .relationships import relationship_index
else:
    from attributions import attribution_index, documented_citations
    from call_graph import CallGraph
    from equation_graph import equation_dependencies, equation_graph, registry_mentions
    from relationships import relationship_index

REGISTERS = Path(__file__).resolve().parent
ROOT = REGISTERS.parents[1]
OUTPUT = ROOT / ".science" / "uncertis-pilot"
HEADING = re.compile(r"(?m)^### (EQ-[A-Z0-9-]+)\b.*$")
SOURCE = re.compile(r"(?m)^- Source: ([^\n]*(?:\n  [^\n]+)*)")
CODE = re.compile(r"(?m)^- Code: ([^\n]*(?:\n  [^\n]+)*)")
CODE_SYMBOL = re.compile(r"`([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?:\([^`\n]*\))?`")


def _read(name: str) -> Any:
    return json.loads((REGISTERS / name).read_text(encoding="utf-8"))


#: Every file this run wrote or found current, so stale method and claim inputs
#: (a dropped claim, a deleted contract) can be removed afterwards.
_WRITTEN: set[str] = set()


def _write(relative: str, content: str) -> None:
    _WRITTEN.add(relative)
    destination = OUTPUT / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.read_text(encoding="utf-8") == content:
        return
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(destination)


def _json(document: object) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def pytest_nodeid(registered_case: str) -> str:
    """Convert a registry JUnit classname and test name to a pytest node ID."""
    classname, separator, test = registered_case.partition("::")
    if not separator or not test:
        raise ValueError(f"invalid test case: {registered_case}")
    parts = classname.split(".")
    for size in range(len(parts), 0, -1):
        filename = "/".join(parts[:size]) + ".py"
        if (ROOT / filename).is_file():
            return "::".join((filename, *parts[size:], test))
    raise ValueError(f"cannot find test file for {registered_case}")


def _equation_index() -> dict[str, dict[str, object]]:
    register = ROOT / "docs" / "equation-registry.md"
    content = register.read_text(encoding="utf-8")
    headings = list(HEADING.finditer(content))
    records: dict[str, dict[str, object]] = {}
    for start, end in zip(headings, [*headings[1:], None], strict=True):
        equation = start[1]
        if equation in records:
            raise ValueError(f"duplicate equation heading: {equation}")
        section = content[start.end() : end.start() if end else len(content)]
        source = SOURCE.search(section)
        code = CODE.search(section)
        code_names = set(CODE_SYMBOL.findall(code[1])) if code else set()
        source_citations = (
            {
                key: locations
                for key, locations in documented_citations(source[1]).items()
                if key.startswith("REF-")
            }
            if source
            else {}
        )
        records[equation] = {
            "code_symbols": sorted(name for name in code_names if "." in name),
            "code_members": sorted(name for name in code_names if "." not in name),
            "heading": start[0].removeprefix("### "),
            "line": content.count("\n", 0, start.start()) + 1,
            "path": register.relative_to(ROOT).as_posix(),
            "source_references": sorted(source_citations),
            "source_citations": source_citations,
        }
    return records


def main() -> None:
    """Write current method, claim, note and equation inputs."""
    equations = _equation_index()
    calls = CallGraph()
    attributions = attribution_index(ROOT, Path("src"), equations, calls=calls)
    relationships = relationship_index(
        attributions["definitions"], equations, calls, _read("equation_roles.json")
    )
    contracts = _read("contracts.json")
    cases = {record["claim_id"]: record for record in _read("cases.json")}
    for method_id, record in contracts.items():
        spec = record["spec"]
        dependencies = set(record["dependency_files"])
        dependencies.update(
            item["path"]
            for item in spec.get("x_research", ())
            if item["kind"] == "formal_source"
        )
        # The claim-to-test mapping is evidence input, not a new scientific definition.
        dependencies.add("science/ykn/cases.json")
        for claim in spec["required_claims"]:
            claim_id = claim["claim_id"]
            case = cases.get(claim_id)
            if case is None:
                continue
            # The registered numerical oracle and actual test implementation invalidate
            # an old event when they change.
            dependencies.update(
                pytest_nodeid(node).partition("::")[0] for node in case["cases"]
            )
            _write(
                f"claims/{claim_id}.claims.json",
                _json(
                    {
                        "schema_version": "1.0",
                        **claim,
                        "subject": {"kind": "method", "id": method_id},
                        "scope": case["scope"],
                        "oracle": {
                            name: case["oracle"][name] for name in ("kind", "revision")
                        },
                    }
                ),
            )
        _write(
            f"contracts/{method_id}.method.json",
            _json(
                {
                    "schema_version": "1.0",
                    "method_id": method_id,
                    **spec,
                    "x_dependency_files": sorted(dependencies),
                }
            ),
        )

    for record in _read("notes.json"):
        note = dict(record)
        if note["kind"] == "method" and note["id"] in contracts:
            note["method_id"] = note["id"]
        _write(f"notes/{note['id']}@{note['rev']}.md", "---\n" + _json(note) + "---\n")
    _prune("contracts", "*.method.json")
    _prune("claims", "*.claims.json")
    _write("equations.json", _json(equations))
    _write("attributions.json", _json(attributions))
    _write("relationships.json", _json(relationships))
    register = (ROOT / "docs" / "equation-registry.md").read_text(encoding="utf-8")
    graph, reasons = equation_graph(
        equations, relationships, registry_mentions(register, HEADING)
    )
    _write("equation_graph.json", _json(graph))
    _write("equation_graph.evidence.json", _json(reasons))
    dependencies = ROOT / "docs" / "equation-dependencies.json"
    content = _json(equation_dependencies(graph, reasons))
    if not dependencies.exists() or dependencies.read_text(encoding="utf-8") != content:
        dependencies.write_text(content, encoding="utf-8", newline="\n")


def _prune(folder: str, pattern: str) -> None:
    """Remove inputs in ``folder`` that no current register entry produced."""
    for path in (OUTPUT / folder).glob(pattern):
        if f"{folder}/{path.name}" not in _WRITTEN:
            path.unlink()


if __name__ == "__main__":
    main()
