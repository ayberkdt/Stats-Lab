"""Build the YKN dependency graph of references, equations and implementations.

The graph follows ``schemas/revalidation_graph.schema.json`` of YKN: an edge
``from -> to`` says that ``to`` rests on ``from``. Four relations are written:

* ``source``: ``reference:REF-X -> equation:EQ-Y`` when the register names the
  reference in the record's ``Source`` line;
* ``registry_reference``: ``equation:EQ-A -> equation:EQ-B`` when the formula,
  ``Domain`` or ``Source`` of record EQ-B names EQ-A (for example
  ``Domain: [EQ-A] with ...``): the statement of EQ-B is built on EQ-A;
* ``registry_mention``: the same direction when EQ-A is named only in another
  field of EQ-B, such as ``Meaning``, ``Code`` or ``Status``. Such a name is a
  cross-reference for the reader (``see EQ-A``, ``superseded by EQ-A``), not a
  mathematical dependency, so the edge is ``certain: false``;
* ``uses_result``: ``equation:EQ-A -> equation:EQ-B`` when a definition that
  computes EQ-B uses EQ-A through a call to a definition that computes EQ-A
  (the ``computes`` and ``uses`` roles of ``relationships.json``);
* ``computes``: ``equation:EQ-Y -> implementation:<symbol>`` for every
  definition with a ``computes`` role;
* ``calls``: ``implementation:<callee> -> implementation:<caller>`` when the
  caller reaches the callee in the static call graph, directly or through at
  most ``HELPER_DEPTH`` definitions that compute no equation. The edge is
  certain when every call on the shortest such chain was resolved from the
  code itself (``CERTAIN_CALLS``); a change to the callee's equation then
  reaches every implementation that runs it.

The schema allows one edge per ordered pair and no explanation on an edge, so
every reason for an edge is kept in a separate evidence document keyed by
``"<from> -> <to>"``. An edge resting only on a lexical-scope or documented
``uses`` role is ``certain: false``; impact analysis follows it all the same.
Two equations cannot each be built on the other. When both directions of a
pair are certain, the doubtful one loses its certainty and its evidence says
why (``relation: "doubt"``): a ``uses_result`` edge against the register's
own ``registry_reference`` in the other direction (a definition computing
both equations shares code; the register states which one is derived), or
both directions of a ``registry_reference`` (the two records name each other,
for example ``checked through EQ-A``), or both directions of a ``uses_result``
(code that computes both equations calls itself). Cycles of ``calls`` edges
are recursion in the code and stay as they are.

No node claims a complete dependency list: equations also rest on derivations
and assumptions that the register does not encode.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

EQUATION = re.compile(r"\bEQ-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
FIELD = re.compile(r"^- ([A-Z][A-Za-z ]+):", re.MULTILINE)
CERTAIN_USES = frozenset({"static_call", "static_return", "reviewed"})
#: Call resolutions read from the code itself rather than inferred.
CERTAIN_CALLS = frozenset(
    {"direct", "receiver_type", "property_getter", "dataclass_post_init"}
)
#: Most definitions that compute no equation a ``calls`` chain may pass.
HELPER_DEPTH = 3
#: Registry fields whose mention of another equation makes a dependency.
DEPENDENCY_FIELDS = frozenset({"formula", "Domain", "Source"})
#: Relations from the strongest to the weakest; a pair keeps the strongest one.
STRENGTH = ("uses_result", "registry_reference", "registry_mention")


def registry_mentions(content: str, heading: re.Pattern[str]) -> dict[str, list[dict]]:
    """Return, per record, the other records its text names and in which field.

    Args:
        content: Text of ``docs/equation-registry.md``.
        heading: Pattern whose first group is the equation id of a heading.

    Returns:
        ``{EQ-B: [{"equation": EQ-A, "field": "Domain", "line": n}, ...]}``.

    """
    headings = list(heading.finditer(content))
    mentions: dict[str, list[dict]] = {}
    for start, end in zip(headings, [*headings[1:], None], strict=True):
        record = start[1]
        body_start = start.end()
        body = content[body_start : end.start() if end else len(content)]
        fields = [(m.start(), m[1]) for m in FIELD.finditer(body)]
        found = []
        for match in EQUATION.finditer(body):
            if match[0] == record:
                continue
            field = "formula"
            for offset, name in fields:
                if offset <= match.start():
                    field = name
            found.append(
                {
                    "equation": match[0],
                    "field": field,
                    "line": content.count("\n", 0, body_start + match.start()) + 1,
                }
            )
        if found:
            mentions[record] = found
    return mentions


def _node(kind: str, name: str, label: str | None = None) -> dict[str, Any]:
    node: dict[str, Any] = {
        "id": f"{kind}:{name}",
        "kind": kind,
        "dependencies_complete": False,
    }
    if label:
        node["label"] = label[:500]
    return node


def equation_graph(
    equations: dict[str, dict[str, Any]],
    relationships: dict[str, Any],
    mentions: dict[str, list[dict]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the dependency graph and the evidence behind each edge.

    Args:
        equations: The equation index written to ``equations.json``.
        relationships: The relationship index written to ``relationships.json``.
        mentions: Output of :func:`registry_mentions`.

    Returns:
        ``(graph, evidence)``; the graph passes YKN's ``graph_problems``.

    """
    nodes: dict[str, dict[str, Any]] = {}
    reasons: dict[tuple[str, str], list[dict]] = defaultdict(list)
    relation: dict[tuple[str, str], str] = {}
    certain: dict[tuple[str, str], bool] = {}

    def edge(source: str, target: str, kind: str, sure: bool, reason: dict) -> None:
        pair = (source, target)
        reasons[pair].append({"relation": kind, **reason})
        old = relation.get(pair)
        if old is None or (
            kind in STRENGTH
            and (old not in STRENGTH or STRENGTH.index(kind) < STRENGTH.index(old))
        ):
            relation[pair] = kind
        certain[pair] = certain.get(pair, False) or sure

    for equation, record in equations.items():
        nodes[f"equation:{equation}"] = _node("equation", equation, record["heading"])
        for reference in record["source_references"]:
            nodes.setdefault(f"reference:{reference}", _node("reference", reference))
            edge(
                f"reference:{reference}",
                f"equation:{equation}",
                "source",
                True,
                {"basis": "registry_source", "line": record["line"]},
            )
    for record, found in mentions.items():
        for mention in found:
            other = mention["equation"]
            if record not in equations or other not in equations:
                continue
            dependency = mention["field"] in DEPENDENCY_FIELDS
            edge(
                f"equation:{other}",
                f"equation:{record}",
                "registry_reference" if dependency else "registry_mention",
                dependency,
                {
                    "basis": "registry_text",
                    "field": mention["field"],
                    "line": mention["line"],
                },
            )

    computes: dict[str, dict[str, dict]] = defaultdict(dict)
    uses: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for equation, links in relationships["equation_links"].items():
        for link in links:
            for role in link["roles"]:
                if role["role"] == "computes":
                    computes[link["symbol"]][equation] = {"line": link["line"], **role}
                elif role["role"] == "uses":
                    uses[link["symbol"]].append(
                        (equation, {"line": link["line"], **role})
                    )
    for symbol, computed in sorted(computes.items()):
        target = f"implementation:{symbol}"
        nodes.setdefault(target, _node("implementation", symbol))
        for equation, role in sorted(computed.items()):
            edge(
                f"equation:{equation}",
                target,
                "computes",
                True,
                {"basis": role["basis"], "symbol": symbol, "line": role["line"]},
            )
        for used, role in uses.get(symbol, ()):
            for equation in sorted(computed):
                if equation == used:
                    continue
                edge(
                    f"equation:{used}",
                    f"equation:{equation}",
                    "uses_result",
                    role["basis"] in CERTAIN_USES,
                    {
                        "basis": role["basis"],
                        "symbol": symbol,
                        "line": role["line"],
                        "computes_basis": computed[equation]["basis"],
                        **({"via": role["via"]} if "via" in role else {}),
                    },
                )

    _call_edges(relationships.get("calls", []), set(computes), edge)
    _doubt_reciprocal(relation, certain, reasons)

    pairs = sorted(relation)
    graph = {
        "schema_version": "1.0",
        "graph_complete": False,
        "nodes": [nodes[key] for key in sorted(nodes)],
        "edges": [
            {
                "from": a,
                "to": b,
                "relation": relation[(a, b)],
                "certain": certain[(a, b)],
            }
            for a, b in pairs
        ],
    }
    evidence = {
        "schema_version": "1.0",
        "edges": {f"{a} -> {b}": reasons[(a, b)] for a, b in pairs},
    }
    return graph, evidence


def _call_edges(calls: list[dict], implementations: set[str], edge: Any) -> None:
    """Add a ``calls`` edge for each implementation another one runs.

    A breadth-first search from each implementation follows outgoing calls
    through definitions that compute no equation and stops at the first
    implementation on each branch, so every edge names the nearest callee and
    the chain of helpers between.
    """
    outgoing: dict[str, dict[str, tuple[bool, list[int]]]] = defaultdict(dict)
    for call in calls:
        caller, callee = call["caller"]["symbol"], call["callee"]["symbol"]
        if caller == callee:
            continue
        sure = all(kind in CERTAIN_CALLS for kind in call["resolution"])
        lines = sorted(
            {line for found in call["resolution"].values() for line in found}
        )
        before = outgoing[caller].get(callee)
        outgoing[caller][callee] = (sure or (before[0] if before else False), lines)
    for start in sorted(implementations):
        seen = {start}
        frontier: list[tuple[str, list[str], bool, list[int]]] = [(start, [], True, [])]
        for _ in range(HELPER_DEPTH + 1):
            following = []
            for symbol, via, sure, lines in frontier:
                for callee, (hop_sure, hop_lines) in sorted(outgoing[symbol].items()):
                    if callee in seen:
                        continue
                    seen.add(callee)
                    chain_sure = sure and hop_sure
                    sites = lines or hop_lines
                    if callee in implementations:
                        edge(
                            f"implementation:{callee}",
                            f"implementation:{start}",
                            "calls",
                            chain_sure,
                            {"basis": "static_call_graph", "lines": sites, "via": via},
                        )
                    else:
                        following.append((callee, [*via, callee], chain_sure, sites))
            frontier = following


def _doubt_reciprocal(
    relation: dict[tuple[str, str], str],
    certain: dict[tuple[str, str], bool],
    reasons: dict[tuple[str, str], list[dict]],
) -> None:
    """Drop the certainty of the doubtful direction of a two-way equation pair."""
    for a, b in sorted(relation):
        if a > b or (b, a) not in relation or not a.startswith("equation:"):
            continue
        if not (certain[(a, b)] and certain[(b, a)]):
            continue
        kinds = {relation[(a, b)], relation[(b, a)]}
        if kinds == {"uses_result", "registry_reference"}:
            doubtful = [p for p in ((a, b), (b, a)) if relation[p] == "uses_result"]
            basis = "register_states_the_reverse"
        elif kinds == {"registry_reference"}:
            doubtful, basis = [(a, b), (b, a)], "register_names_both_ways"
        elif kinds == {"uses_result"}:
            doubtful, basis = [(a, b), (b, a)], "code_links_both_ways"
        else:
            continue
        for pair in doubtful:
            certain[pair] = False
            reasons[pair].append({"relation": "doubt", "basis": basis})


def _short(symbol: str) -> str:
    return symbol.removeprefix("uncertis.")


def equation_dependencies(graph: dict[str, Any], evidence: dict[str, Any]) -> dict:
    """Return, per equation, the equations it builds on and why.

    This is the tracked summary that ``tools/generate_math_reference.py``
    renders as the ``Builds on`` and ``Used by`` lines. Each entry lists the
    register fields that name the other equation and up to three code
    witnesses: a definition computing this equation that calls (``via``) a
    definition computing the other one.

    Returns:
        ``{"schema_version", "equations": {EQ-B: [{"equation": EQ-A,
        "relation": str, "certain": bool, "register": [...], "code": [...]},
        ...]}}``. A ``registry_mention`` entry is a cross-reference, not a
        dependency.

    """
    table: dict[str, list[dict]] = defaultdict(list)
    for item in graph["edges"]:
        if not (
            item["from"].startswith("equation:") and item["to"].startswith("equation:")
        ):
            continue
        reasons = evidence["edges"][f"{item['from']} -> {item['to']}"]
        register = sorted(
            {
                r["field"]
                for r in reasons
                if r["relation"] in {"registry_reference", "registry_mention"}
            }
        )
        witnesses = sorted(
            {
                (_short(r["symbol"]), _short(r["via"]["symbol"]) if "via" in r else "")
                for r in reasons
                if r["relation"] == "uses_result"
            }
        )
        entry: dict[str, Any] = {
            "equation": item["from"].removeprefix("equation:"),
            "relation": item["relation"],
            "certain": item["certain"],
        }
        if register:
            entry["register"] = register
        if witnesses:
            entry["code"] = [
                {"symbol": symbol, **({"via": via} if via else {})}
                for symbol, via in witnesses[:3]
            ]
            entry["code_witnesses"] = len(witnesses)
        table[item["to"].removeprefix("equation:")].append(entry)
    return {
        "schema_version": "1.0",
        "description": (
            "Generated by science/ykn/prepare.py from docs/equation-registry.md "
            "and the static call graph of src/uncertis; see "
            "science/ykn/equation_graph.py."
        ),
        "equations": {key: table[key] for key in sorted(table)},
    }
