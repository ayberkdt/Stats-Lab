"""Tests of the reference, equation and implementation dependency graph."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from equation_graph import (  # noqa: E402
    equation_dependencies,
    equation_graph,
    registry_mentions,
)

HEADING = re.compile(r"^### (EQ-[A-Z0-9-]+) — .+$", re.MULTILINE)
REGISTER = """# Register

### EQ-T-001 — Base rule

`y = f(x)`.

- Domain: finite `x`.
- Source: [REF-A, Section 2].

### EQ-T-002 — Derived rule

`z = g(y)` with `y` from [EQ-T-001].

- Domain: as [EQ-T-001] and positive `y`.
- Meaning: unlike EQ-T-002 itself, it refines EQ-T-001.
- Source: [REF-B].

### EQ-T-003 — Independent rule

`w = 1`.
"""


def _merged() -> dict[str, dict]:
    headings = {
        "EQ-T-001": ("Base rule", 3, ["REF-A"]),
        "EQ-T-002": ("Derived rule", 10, ["REF-B"]),
        "EQ-T-003": ("Independent rule", 18, []),
    }
    return {
        key: {"heading": f"{key} — {title}", "line": line, "source_references": refs}
        for key, (title, line, refs) in headings.items()
    }


def _relationships(basis: str = "static_call") -> dict:
    base = "uncertis.m.base"
    derived = "uncertis.m.derived"
    return {
        "equation_links": {
            "EQ-T-001": [
                {
                    "symbol": base,
                    "line": 5,
                    "roles": [{"role": "computes", "basis": "registry_code"}],
                },
                {
                    "symbol": derived,
                    "line": 9,
                    "roles": [
                        {
                            "role": "uses",
                            "basis": basis,
                            "via": {"symbol": base, "line": 5},
                        }
                    ],
                },
            ],
            "EQ-T-002": [
                {
                    "symbol": derived,
                    "line": 9,
                    "roles": [{"role": "computes", "basis": "registry_code"}],
                }
            ],
        }
    }


def test_registry_mentions_name_the_field_and_skip_the_record_itself() -> None:
    """A record names other records in its fields, never itself."""
    mentions = registry_mentions(REGISTER, HEADING)
    assert set(mentions) == {"EQ-T-002"}
    fields = [item["field"] for item in mentions["EQ-T-002"]]
    assert fields == ["formula", "Domain", "Meaning"]
    assert all(item["equation"] == "EQ-T-001" for item in mentions["EQ-T-002"])
    line = REGISTER.splitlines()[mentions["EQ-T-002"][1]["line"] - 1]
    assert line.startswith("- Domain: as [EQ-T-001]")


def test_graph_edges_rest_on_their_source() -> None:
    """Every edge points from what is relied on to what relies on it."""
    graph, evidence = equation_graph(
        _merged(), _relationships(), registry_mentions(REGISTER, HEADING)
    )
    edges = {(e["from"], e["to"]): e for e in graph["edges"]}
    pair = ("equation:EQ-T-001", "equation:EQ-T-002")
    assert edges[pair]["relation"] == "uses_result"
    assert edges[pair]["certain"] is True
    reasons = evidence["edges"]["equation:EQ-T-001 -> equation:EQ-T-002"]
    assert {r["relation"] for r in reasons} == {
        "uses_result",
        "registry_reference",
        "registry_mention",
    }
    assert edges[("reference:REF-A", "equation:EQ-T-001")]["relation"] == "source"
    assert edges[("equation:EQ-T-002", "implementation:uncertis.m.derived")][
        "relation"
    ] == ("computes")
    assert len(edges) == len(graph["edges"])
    assert all(a != b for a, b in edges)
    ids = {node["id"] for node in graph["nodes"]}
    assert all(a in ids and b in ids for a, b in edges)
    assert all(not node["dependencies_complete"] for node in graph["nodes"])
    assert graph["graph_complete"] is False


def test_a_name_outside_formula_domain_and_source_is_only_a_mention() -> None:
    """A record named in ``Meaning`` or ``Status`` is a cross-reference."""
    register = REGISTER.replace(
        "`w = 1`.", "`w = 1`.\n\n- Status: superseded by [EQ-T-001]."
    )
    graph, evidence = equation_graph(
        _merged(), {"equation_links": {}}, registry_mentions(register, HEADING)
    )
    edges = {(e["from"], e["to"]): e for e in graph["edges"]}
    mention = edges[("equation:EQ-T-001", "equation:EQ-T-003")]
    assert (mention["relation"], mention["certain"]) == ("registry_mention", False)
    built = edges[("equation:EQ-T-001", "equation:EQ-T-002")]
    assert (built["relation"], built["certain"]) == ("registry_reference", True)
    table = equation_dependencies(graph, evidence)["equations"]
    assert table["EQ-T-003"] == [
        {
            "equation": "EQ-T-001",
            "relation": "registry_mention",
            "certain": False,
            "register": ["Status"],
        }
    ]


def test_code_against_the_register_direction_is_doubted() -> None:
    """A code link opposite to the register's stated derivation loses certainty."""
    relationships = {
        "equation_links": {
            "EQ-T-001": [
                {
                    "symbol": "uncertis.m.base",
                    "line": 5,
                    "roles": [{"role": "computes", "basis": "registry_code"}],
                }
            ],
            "EQ-T-002": [
                {
                    "symbol": "uncertis.m.derived",
                    "line": 9,
                    "roles": [{"role": "computes", "basis": "registry_code"}],
                },
                {
                    "symbol": "uncertis.m.base",
                    "line": 5,
                    "roles": [
                        {
                            "role": "uses",
                            "basis": "static_call",
                            "via": {"symbol": "uncertis.m.derived", "line": 9},
                        }
                    ],
                },
            ],
        }
    }
    graph, evidence = equation_graph(
        _merged(), relationships, registry_mentions(REGISTER, HEADING)
    )
    edges = {(e["from"], e["to"]): e for e in graph["edges"]}
    stated = edges[("equation:EQ-T-001", "equation:EQ-T-002")]
    against = edges[("equation:EQ-T-002", "equation:EQ-T-001")]
    assert (stated["relation"], stated["certain"]) == ("registry_reference", True)
    assert (against["relation"], against["certain"]) == ("uses_result", False)
    doubts = [
        r
        for r in evidence["edges"]["equation:EQ-T-002 -> equation:EQ-T-001"]
        if r["relation"] == "doubt"
    ]
    assert doubts == [{"relation": "doubt", "basis": "register_states_the_reverse"}]


def test_a_lexical_scope_use_alone_is_uncertain() -> None:
    """A use known only from the enclosing scope gives an uncertain edge."""
    graph, _ = equation_graph(_merged(), _relationships("lexical_scope"), {})
    edge = next(e for e in graph["edges"] if e["to"] == "equation:EQ-T-002")
    assert (edge["relation"], edge["certain"]) == ("uses_result", False)


def test_implementations_link_through_helpers_to_the_nearest_callee() -> None:
    """A ``calls`` edge passes helpers but stops at the first implementation."""
    relationships = _relationships()
    relationships["equation_links"]["EQ-T-003"] = [
        {
            "symbol": "uncertis.m.top",
            "line": 20,
            "roles": [{"role": "computes", "basis": "registry_code"}],
        }
    ]

    def call(caller: str, callee: str, kind: str = "direct") -> dict:
        return {
            "caller": {"symbol": f"uncertis.m.{caller}", "line": 1},
            "callee": {"symbol": f"uncertis.m.{callee}", "line": 1},
            "resolution": {kind: [7]},
        }

    relationships["calls"] = [
        call("top", "helper"),
        call("helper", "derived", "callback_argument"),
        call("derived", "base"),
    ]
    graph, evidence = equation_graph(_merged(), relationships, {})
    calls = {
        (e["from"], e["to"]): e["certain"]
        for e in graph["edges"]
        if e["relation"] == "calls"
    }
    implementation = "implementation:uncertis.m."
    assert calls == {
        (f"{implementation}derived", f"{implementation}top"): False,
        (f"{implementation}base", f"{implementation}derived"): True,
    }
    reasons = evidence["edges"][f"{implementation}derived -> {implementation}top"]
    assert reasons[0]["via"] == ["uncertis.m.helper"]


def test_dependency_summary_lists_register_fields_and_code_witness() -> None:
    """The tracked summary keeps the register fields and the calling code."""
    graph, evidence = equation_graph(
        _merged(), _relationships(), registry_mentions(REGISTER, HEADING)
    )
    summary = equation_dependencies(graph, evidence)["equations"]
    assert list(summary) == ["EQ-T-002"]
    (item,) = summary["EQ-T-002"]
    assert item["equation"] == "EQ-T-001"
    assert item["register"] == ["Domain", "Meaning", "formula"]
    assert item["code"] == [{"symbol": "m.derived", "via": "m.base"}]


def test_graph_passes_the_ykn_validator() -> None:
    """The graph is a valid YKN revalidation graph."""
    validator = pytest.importorskip("ykn.experimental.graph")
    graph, _ = equation_graph(
        _merged(), _relationships(), registry_mentions(REGISTER, HEADING)
    )
    assert validator.graph_problems(graph) == []
