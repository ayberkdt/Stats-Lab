"""Resolve a native catalog method or Python symbol against the equation register."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

if __package__:
    from .prepare import OUTPUT, ROOT
else:
    from prepare import OUTPUT, ROOT


def _artifact(name: str) -> dict:
    return json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))


def _symbol_equations(graph: dict, symbol: str) -> dict[str, list[dict]]:
    return {
        equation: matches
        for equation, links in graph["equation_links"].items()
        if (matches := [link for link in links if link["symbol"] == symbol])
    }


def _cited_equations(symbol: str, registry_index: dict) -> tuple[set[str], set[str]]:
    """Return the equations a symbol declares and those its docstring names.

    They are read from ``attributions.json``. The YKN catalog lists equations
    only when it is built with the equation patches of the pilot.
    """
    declared: set[str] = set()
    documented: set[str] = set()
    for definition in registry_index["definitions"].get(symbol, ()):
        documented.update(
            key for key in definition["documented_citations"] if key.startswith("EQ-")
        )
        declared.update(
            declaration["args"][0]
            for declaration in definition["declarations"]
            if declaration["decorator"] == "equation"
        )
    return declared, documented


def _call_chains(index: dict, symbol: str, depth: int) -> dict:
    """Traverse caller and callee edges without revisiting recursive components."""
    directions: dict[str, dict[tuple[str, int], list[dict]]] = {
        "callees": defaultdict(list),
        "callers": defaultdict(list),
    }
    roots: set[tuple[str, int]] = set()
    for edge in index["calls"]:
        caller = edge["caller"]["symbol"], edge["caller"]["line"]
        callee = edge["callee"]["symbol"], edge["callee"]["line"]
        directions["callees"][caller].append(edge)
        directions["callers"][callee].append(edge)
        roots.update(node for node in (caller, callee) if node[0] == symbol)

    results = {}
    endpoints = {"callees": "callee", "callers": "caller"}
    for direction, grouped in directions.items():
        frontier = roots
        visited = set(roots)
        found = []
        for level in range(1, depth + 1):
            following = set()
            for node in sorted(frontier):
                for edge in grouped[node]:
                    found.append({"distance": level, **edge})
                    target = edge[endpoints[direction]]
                    following.add((target["symbol"], target["line"]))
            frontier = following - visited
            if not frontier:
                break
            visited.update(frontier)
        results[direction] = found
    results["other_call_sites"] = [
        row for row in index["other_call_sites"] if row["symbol"] == symbol
    ]
    return results


def resolve_calls(symbol: str, *, depth: int = 2) -> dict:
    """Return bounded incoming and outgoing static call chains."""
    if depth < 1:
        raise ValueError("call depth must be at least one")
    if symbol not in _artifact("attributions")["definitions"]:
        raise ValueError(f"unknown Python definition: {symbol}")
    return {
        "subject": symbol,
        "depth": depth,
        **_call_chains(_artifact("relationships"), symbol, depth),
    }


def resolve_equation(equation: str) -> dict:
    """Find the definitions linked to a canonical equation and their roles."""
    try:
        location = _artifact("equations")[equation]
    except KeyError as exc:
        raise ValueError(f"unknown equation: {equation}") from exc
    return {
        "subject": equation,
        "equation": location,
        "links": _artifact("relationships")["equation_links"].get(equation, []),
        **_equation_neighbours(equation),
    }


def _equation_neighbours(equation: str) -> dict[str, list[dict]]:
    """Return the edges of the equation graph that end or start at ``equation``."""
    node = f"equation:{equation}"
    graph = _artifact("equation_graph")
    reasons = _artifact("equation_graph.evidence")["edges"]
    found: dict[str, list[dict]] = {"rests_on": [], "supports": []}
    for edge in graph["edges"]:
        if node not in (edge["from"], edge["to"]):
            continue
        key, other = (
            ("rests_on", edge["from"])
            if edge["to"] == node
            else ("supports", edge["to"])
        )
        found[key].append(
            {
                **edge,
                "node": other,
                "reasons": reasons[f"{edge['from']} -> {edge['to']}"],
            }
        )
    return found


def resolve_attributions(symbol: str) -> dict:
    """Locate the bibliography and equations for every definition of a symbol."""
    index = _artifact("attributions")
    equations = _artifact("equations")
    try:
        definitions = index["definitions"][symbol]
    except KeyError as exc:
        raise ValueError(f"unknown Python definition: {symbol}") from exc

    keys = set()
    for definition in definitions:
        keys.update(definition["documented_citations"])
        keys.update(
            declaration["args"][0]
            for declaration in definition["declarations"]
            if declaration["decorator"] in {"equation", "source"}
        )
    relationships = {}
    if (OUTPUT / "relationships.json").is_file():
        graph = _artifact("relationships")
        by_equation = _symbol_equations(graph, symbol)
        keys.update(by_equation)
        relationships = {
            "equation_relationships": by_equation,
            "calls": _call_chains(graph, symbol, 1),
        }
    linked_equations = {key: equations[key] for key in sorted(keys & equations.keys())}
    reference_ids = keys & index["references"].keys()
    for equation in linked_equations.values():
        reference_ids.update(equation["source_references"])
    return {
        "subject": symbol,
        "definitions": definitions,
        "equations": linked_equations,
        "references": {key: index["references"][key] for key in sorted(reference_ids)},
        **relationships,
    }


def resolve(name: str, *, audit: bool = False) -> dict:
    """Keep source declarations, docstring mentions and missing records distinct."""
    from ykn._core.config import load_config
    from ykn.catalog.build import load_catalog
    from ykn.evidence.audit import run_audit

    catalog = load_catalog(OUTPUT / "catalog.json")
    register = json.loads((OUTPUT / "equations.json").read_text(encoding="utf-8"))
    method = catalog.method(name)
    if method is None:
        symbols = [
            entry for entry in catalog.document["symbols"] if entry["symbol"] == name
        ]
        if len(symbols) != 1:
            raise ValueError(
                f"expected one indexed definition for {name}, found {len(symbols)}"
            )
        target = symbols[0]
    else:
        target = method
    declared, documented = _cited_equations(target["symbol"], _artifact("attributions"))
    result = {
        "subject": name,
        "catalog_digest": catalog.digest,
        "links": [
            {
                "equation_id": key,
                "declared": key in declared,
                "documented": key in documented,
                "registration": "located" if key in register else "unresolved",
                "location": register.get(key),
            }
            for key in sorted(declared | documented)
        ],
    }
    if (OUTPUT / "relationships.json").is_file():
        result["equation_relationships"] = _symbol_equations(
            _artifact("relationships"), target["symbol"]
        )
    if audit:
        if method is None:
            raise ValueError("evidence audit requires a method ID")
        report = run_audit(load_config(cwd=ROOT))
        if report.catalog_digest != catalog.digest:
            raise ValueError(
                "inputs changed, rebuild the catalog before joining claims"
            )
        result["conditions"] = method["spec"]["conditions"]
        result["controls"] = method["spec"].get("x_controls", {})
        result["policy"] = report.policy
        result["claims"] = [
            claim for claim in report.claims if claim["method_id"] == name
        ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="YKN method ID or Python qualified symbol")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="include current claims")
    mode.add_argument(
        "--attributions",
        action="store_true",
        help="look up every definition by Python symbol",
    )
    mode.add_argument(
        "--equation", action="store_true", help="look up function roles by equation ID"
    )
    mode.add_argument(
        "--calls", action="store_true", help="look up call chains by Python symbol"
    )
    parser.add_argument("--depth", type=int, default=2, help="call chain depth")
    args = parser.parse_args()
    try:
        if args.attributions:
            report = resolve_attributions(args.name)
        elif args.equation:
            report = resolve_equation(args.name)
        elif args.calls:
            report = resolve_calls(args.name, depth=args.depth)
        else:
            report = resolve(args.name, audit=args.audit)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
