"""Render native YKN inputs from the pilot's existing scientific registers."""

from __future__ import annotations

import json
import re
import textwrap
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


#: A personal name: at least two words, each capitalised, an initial or a particle.
_PERSON = re.compile(
    r"(?:[^\W\d_][\w'’.\-]*\s+)+(?:[^\W\d_][\w'’.\-]*)(?:,?\s+(?:Jr\.|Sr\.|I{2,3}))?"
)
_BIBLIOGRAPHIC_FIELDS = ("checked_at", "source", "status")


def author_list(text: str) -> list[str]:
    """Split the author text of a bibliography entry into names.

    A text whose parts do not all look like personal names is one corporate
    author ("National Aeronautics and Space Administration"), and is kept whole.
    """
    joined = " ".join(text.split())
    parts = [part for part in re.split(r",\s+and\s+|\s+and\s+|,\s+", joined) if part]
    names: list[str] = []
    for part in parts:
        if names and re.fullmatch(r"Jr\.?|Sr\.?|I{2,3}", part):
            names[-1] += f" {part}"
        else:
            names.append(part)
    personal = all(_PERSON.fullmatch(name) for name in names)
    if len(names) > 1 and personal:
        return names
    return [joined] if joined else []


def reference_records(manifest: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the bibliography as YKN ``Reference`` records.

    ``literature/manifest.json`` already holds what a record needs: it is read
    from ``docs/references.md`` and carries the check against Crossref,
    DataCite or arXiv. Only the shape changes here, so nothing has to be kept
    twice.
    """
    records = []
    for key, entry in sorted(manifest.items()):
        title, authors = entry["title"], author_list(entry["authors"])
        if not title:
            # Source files and web pages without a title of their own: the
            # manifest then holds the whole description as the author text.
            title = textwrap.shorten(entry["authors"], 200, placeholder=" ...")
            authors = []
        identifiers = {
            scheme: value
            for scheme, value in entry["identifiers"].items()
            if scheme in {"doi", "arxiv", "isbn", "url"}
            and (scheme != "url" or value.startswith("https://"))
        }
        records.append(
            {
                "schema_version": "1.0",
                "reference_id": key,
                "kind": entry["kind"],
                "title": title,
                "authors": authors,
                "year": entry["year"],
                "identifiers": identifiers,
                "bibliographic_check": {
                    field: entry["bibliographic_check"].get(field)
                    for field in _BIBLIOGRAPHIC_FIELDS
                },
            }
        )
    return records


def method_citations(
    method_id: str, definitions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return the ``@source`` links of a method as the sidecar's citation list."""
    links: list[dict[str, Any]] = []
    for definition in definitions:
        declared = definition["declarations"]
        if not any(
            item["decorator"] == "scientific_method" and item["args"] == [method_id]
            for item in declared
        ):
            continue
        for item in declared:
            if item["decorator"] != "source":
                continue
            kwargs = item["kwargs"]
            link = {
                "reference_id": item["args"][0],
                "locator": kwargs["where"],
                "review": kwargs.get("review", "pending"),
                "relation": kwargs.get("relation", "implements"),
            }
            if kwargs.get("note"):
                link["note"] = kwargs["note"]
            if link not in links:
                links.append(link)
    return links


def main() -> None:
    """Write current method, claim, note, reference and equation inputs."""
    equations = _equation_index()
    calls = CallGraph()
    attributions = attribution_index(ROOT, Path("src"), equations, calls=calls)
    relationships = relationship_index(
        attributions["definitions"], equations, calls, _read("equation_roles.json")
    )
    owners: dict[str, list[dict[str, Any]]] = {}
    for definitions in attributions["definitions"].values():
        for definition in definitions:
            for declaration in definition["declarations"]:
                if declaration["decorator"] == "scientific_method":
                    owners.setdefault(declaration["args"][0], []).append(definition)
    manifest = json.loads(
        (ROOT / "literature" / "manifest.json").read_text(encoding="utf-8")
    )
    _write("references.json", _json(reference_records(manifest["references"])))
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
                    "citations": method_citations(
                        method_id,
                        owners.get(method_id, []),
                    ),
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
