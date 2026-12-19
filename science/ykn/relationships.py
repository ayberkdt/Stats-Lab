"""Join equation roles and static calls to exact Uncertis definitions."""

from __future__ import annotations

from collections import defaultdict, deque

if __package__:
    from .call_graph import CallGraph, Location, dotted_name
else:
    from call_graph import CallGraph, Location, dotted_name

ROLES = frozenset({"computes", "uses", "displays"})
RENDER_OPERATIONS = frozenset(
    {
        "bar",
        "barh",
        "contour",
        "contourf",
        "errorbar",
        "fill_between",
        "hist",
        "imshow",
        "line",
        "plot",
        "points",
        "scatter",
        "step",
        "svg_chart",
        "trisurf",
        "vlines",
    }
)


def relationship_index(
    definitions: dict[str, list[dict]],
    equations: dict[str, dict],
    graph: CallGraph,
    reviewed: dict[str, dict[str, list[str]]],
) -> dict:
    """Record reviewed and inferred roles, leaving undecided links unclassified."""
    outgoing, unresolved = graph.edges(definitions)
    incoming: dict[Location, list[Location]] = defaultdict(list)
    for caller, targets in outgoing.items():
        for callee in targets:
            incoming[callee].append(caller)

    links: dict[str, dict[Location, dict]] = defaultdict(dict)
    for symbol, records in definitions.items():
        for record in records:
            declared = {
                item["args"][0]
                for item in record["declarations"]
                if item["decorator"] == "equation"
            }
            documented = record["documented_citations"].keys() & equations.keys()
            for equation in declared | documented:
                links[equation][symbol, record["line"]] = {
                    "declared": equation in declared,
                    "documented": equation in documented,
                    "roles": [],
                }

    for equation, assignments in reviewed.items():
        if equation not in equations:
            raise ValueError(f"unknown equation in reviewed roles: {equation}")
        for symbol, roles in assignments.items():
            bodies = [
                item
                for item in definitions.get(symbol, ())
                if item["role"] != "overload"
            ]
            if len(bodies) != 1 or not roles or set(roles) - ROLES:
                raise ValueError(f"invalid reviewed roles for {equation} at {symbol}")
            link = links[equation].setdefault(
                (symbol, bodies[0]["line"]),
                {"declared": False, "documented": False, "roles": []},
            )
            link["roles"] = [
                {"role": role, "basis": "reviewed"} for role in sorted(set(roles))
            ]

    rendered = set()
    for location, sites in graph.call_sites.items():
        symbol, _ = location
        if not symbol.startswith("uncertis.visualization."):
            continue
        if any(
            (dotted_name(site.func) or "").rsplit(".", 1)[-1] in RENDER_OPERATIONS
            for _, site in sites
        ):
            rendered.add(location)

    by_equation = {}
    for equation, linked in sorted(links.items()):
        registry_symbols = {
            graph.canonical(
                name if name.startswith("uncertis.") else f"uncertis.{name}"
            )
            for name in equations[equation]["code_symbols"]
        }
        for location, link in linked.items():
            if link["roles"] or not link["declared"]:
                continue
            symbol, _ = location
            if location in rendered:
                link["roles"].append({"role": "displays", "basis": "render_call"})
            elif (
                symbol in registry_symbols
                and location in graph.arithmetic
                and not outgoing.get(location, {}).keys() & linked.keys()
            ):
                link["roles"].append(
                    {"role": "computes", "basis": "registry_code_and_arithmetic"}
                )

        delegates = deque(
            location
            for location, link in sorted(linked.items())
            if any(item["role"] == "computes" for item in link["roles"])
        )
        reached = set(delegates)
        while delegates:
            callee = delegates.popleft()
            for caller in sorted(incoming[callee]):
                if caller in reached:
                    continue
                link = linked.get(caller)
                basis = "static_call"
                if link is None:
                    if (caller, callee) not in graph.delegated_returns:
                        continue
                    link = {"declared": False, "documented": False, "roles": []}
                    linked[caller] = link
                    basis = "static_return"
                roles = link["roles"]
                if roles:
                    role = next(
                        (item for item in roles if item["role"] == "uses"), None
                    )
                    if role is None:
                        continue
                else:
                    role = {"role": "uses", "basis": basis}
                    roles.append(role)
                role["via"] = {"symbol": callee[0], "line": callee[1]}
                reached.add(caller)
                delegates.append(caller)

        by_equation[equation] = [
            {"symbol": symbol, "line": line, **link}
            for (symbol, line), link in sorted(linked.items())
        ]

    return {
        "schema_version": "1.0",
        "equation_links": by_equation,
        "calls": [
            {
                "caller": {"symbol": caller[0], "line": caller[1]},
                "callee": {"symbol": callee[0], "line": callee[1]},
                "call_sites": sorted(sites),
            }
            for caller, targets in sorted(outgoing.items())
            for callee, sites in sorted(targets.items())
        ],
        "other_call_sites": [
            {"symbol": symbol, "line": line, "count": count}
            for (symbol, line), count in sorted(unresolved.items())
        ],
    }
