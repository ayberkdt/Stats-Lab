"""Join equation roles and static calls to exact Uncertis definitions."""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque

if __package__:
    from .call_graph import CallGraph, Location, dotted_name
    from .equation_evidence import arithmetic_result_lines, documented_formula_lines
else:
    from call_graph import CallGraph, Location, dotted_name
    from equation_evidence import arithmetic_result_lines, documented_formula_lines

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
CONTEXT_ONLY = re.compile(
    r"\bNo (?:mathematical |numerical )?equations? (?:is|are) "
    r"(?:evaluated|computed)(?: here)?\.",
    re.IGNORECASE,
)
DOC_OPERATION = re.compile(
    r"\b(implements?|evaluates?|computes?|solves?|applies?|uses?|reads?) "
    r"(?:the )?(?:equations? )?"
    r"((?:\[EQ-[A-Z0-9-]+\](?:\s*(?:,\s*(?:and\s+)?|and\s+))?)+)",
    re.IGNORECASE,
)
DOC_COMPUTATION = re.compile(r"^(?:Compute|Evaluate|Solve|Integrate|Differentiate)\b")
EQ_ID = re.compile(r"\[(EQ-[A-Z0-9-]+)\]")
NUMERIC_CALLS = frozenset(
    {
        "acos",
        "asin",
        "atan",
        "atan2",
        "comb",
        "cos",
        "cosh",
        "det",
        "dot",
        "erf",
        "erfc",
        "exp",
        "expm1",
        "factorial",
        "floor",
        "fsum",
        "gamma",
        "hypot",
        "lgamma",
        "log",
        "log1p",
        "log2",
        "matmul",
        "mean",
        "median",
        "prod",
        "sin",
        "sinh",
        "solve",
        "sqrt",
        "std",
        "tan",
        "tanh",
        "var",
    }
)


def _documented_operations(docstring: str) -> dict[str, set[str]]:
    operations: dict[str, set[str]] = defaultdict(set)
    for match in DOC_OPERATION.finditer(docstring):
        verb = match[1].lower()
        if verb.startswith("read") and not docstring[match.end() :].lstrip().startswith(
            ("estimate", "result")
        ):
            continue
        role = "uses" if verb.startswith(("appl", "use", "read")) else "computes"
        for equation in EQ_ID.findall(match[2]):
            operations[equation].add(role)
    return operations


def _returned_calculators(
    linked: dict[Location, dict],
    registry_symbols: set[str | None],
    returned: dict[Location, set[Location]],
    equation_counts: Counter,
    context_only: set[Location],
    graph: CallGraph,
) -> None:
    roots = deque(
        (location, location)
        for location in sorted(linked)
        if location[0] in registry_symbols
        and not any(role["role"] == "displays" for role in linked[location]["roles"])
    )
    visited = set()
    while roots:
        caller, root = roots.popleft()
        if caller in visited:
            continue
        visited.add(caller)
        candidates = returned.get(caller, set())
        if len(candidates) != 1:
            continue
        callee = next(iter(candidates))
        link = linked.get(callee)
        if link is None or callee in context_only:
            continue
        if not link["roles"] and equation_counts[callee] == 1:
            lines = arithmetic_result_lines(graph.bodies[callee])
            if lines:
                link["roles"].append(
                    {
                        "role": "computes",
                        "basis": "registry_returned_calculation",
                        "arithmetic_lines": lines,
                        "registry_delegate": {
                            "symbol": caller[0],
                            "line": caller[1],
                            "registered_symbol": root[0],
                            "registered_line": root[1],
                        },
                    }
                )
        roots.append((callee, root))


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
    overloads = set()
    for symbol, records in definitions.items():
        for record in records:
            location = symbol, record["line"]
            if record["role"] == "overload":
                overloads.add(location)
            declared = {
                item["args"][0]
                for item in record["declarations"]
                if item["decorator"] == "equation"
            }
            documented = record["documented_citations"].keys() & equations.keys()
            for equation in declared | documented:
                links[equation][location] = {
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
    numeric = set()
    for location, sites in graph.call_sites.items():
        symbol, _ = location
        for scope, site in sites:
            expression = dotted_name(site.func)
            if not expression:
                continue
            first, _, tail = expression.partition(".")
            operation = (tail or first).rsplit(".", 1)[-1]
            if (
                symbol.startswith("uncertis.visualization.")
                and operation in RENDER_OPERATIONS
            ):
                rendered.add(location)
            _, binding = scope.lookup(first)
            if isinstance(binding, str):
                module = binding.split(".", 1)[0]
                if module in {"math", "cmath", "numpy", "scipy", "statistics"} and (
                    operation in NUMERIC_CALLS
                    or binding.rsplit(".", 1)[-1] in NUMERIC_CALLS
                ):
                    numeric.add(location)
    documentation = {
        location: " ".join(doc.split()) for location, doc in graph.docstrings.items()
    }
    context_only = {
        location for location, doc in documentation.items() if CONTEXT_ONLY.search(doc)
    }
    operations = {
        location: _documented_operations(doc) for location, doc in documentation.items()
    }
    direct_computations = graph.arithmetic | numeric
    equation_counts = Counter(
        location for linked in links.values() for location in linked
    )
    returned: dict[Location, set[Location]] = defaultdict(set)
    for caller, callee in graph.delegated_returns:
        returned[caller].add(callee)
    context_or_signature = context_only | overloads

    by_equation = {}
    for equation, linked in sorted(links.items()):
        registry_symbols = {
            graph.canonical(
                name if name.startswith("uncertis.") else f"uncertis.{name}"
            )
            for name in equations[equation]["code_symbols"]
        }
        reviewed_calculators = {
            location
            for location, link in linked.items()
            if any(role["role"] == "computes" for role in link["roles"])
        }
        for location, link in linked.items():
            if link["roles"] or location in overloads or location in context_only:
                continue
            symbol, _ = location
            mentioned_roles = operations.get(location, {}).get(equation, set())
            delegates_equation = any(
                callee in reviewed_calculators
                or "direct" in graph.call_resolution[location, callee]
                for callee in outgoing.get(location, {}).keys() & linked.keys()
            )
            if location in rendered:
                link["roles"].append({"role": "displays", "basis": "render_call"})
            elif "uses" in mentioned_roles:
                link["roles"].append({"role": "uses", "basis": "documented_operation"})
            elif location in direct_computations and not delegates_equation:
                doc = documentation.get(location, "")
                formula_lines = (
                    documented_formula_lines(graph.bodies[location], doc)
                    if equation_counts[location] == 1
                    and set(EQ_ID.findall(doc)) == {equation}
                    else ()
                )
                if "computes" in mentioned_roles:
                    basis = "documented_operation_and_arithmetic"
                elif formula_lines:
                    basis = "documented_formula_in_body"
                elif symbol in registry_symbols:
                    basis = (
                        "registry_code_and_arithmetic"
                        if location in graph.arithmetic
                        else "registry_code_and_numeric_call"
                    )
                elif (
                    symbol.rpartition(".")[0] in registry_symbols
                    and DOC_COMPUTATION.match(doc)
                    and set(EQ_ID.findall(doc)) == {equation}
                ):
                    basis = "registry_class_and_documented_computation"
                else:
                    continue
                role = {"role": "computes", "basis": basis}
                if basis == "documented_formula_in_body":
                    role["formula_lines"] = formula_lines
                link["roles"].append(role)

        _returned_calculators(
            linked,
            registry_symbols,
            returned,
            equation_counts,
            context_or_signature,
            graph,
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
                role = next((item for item in roles if item["role"] == "uses"), None)
                if role is None:
                    role = {"role": "uses", "basis": basis}
                    roles.append(role)
                role["via"] = {"symbol": callee[0], "line": callee[1]}
                methods = graph.call_resolution[caller, callee]
                if set(methods) - {"direct"}:
                    role["via"]["resolution"] = sorted(methods)
                reached.add(caller)
                delegates.append(caller)

        displays = deque(
            location
            for location, link in sorted(linked.items())
            if any(role["role"] == "displays" for role in link["roles"])
        )
        display_reached = set(displays)
        while displays:
            callee = displays.popleft()
            for caller in sorted(incoming[callee]):
                if (
                    caller not in linked
                    or caller in display_reached
                    or not caller[0].startswith("uncertis.visualization.")
                    or not re.match(
                        r"^(?:plot|draw|render|show)\b",
                        documentation.get(caller, ""),
                        re.IGNORECASE,
                    )
                ):
                    continue
                linked[caller]["roles"].append(
                    {
                        "role": "displays",
                        "basis": "render_delegation",
                        "via": {"symbol": callee[0], "line": callee[1]},
                    }
                )
                display_reached.add(caller)
                displays.append(caller)

        for location, link in linked.items():
            if not link["roles"] and (
                location in overloads or location in context_only
            ):
                link["classification"] = "context_only"
                link["classification_basis"] = (
                    "overload_signature"
                    if location in overloads
                    else "function_docstring"
                )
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
                "resolution": {
                    method: sorted(lines)
                    for method, lines in sorted(
                        graph.call_resolution[caller, callee].items()
                    )
                },
                **(
                    {
                        "callback_arguments": [
                            {
                                "symbol": origin[0],
                                "line": origin[1],
                                "call_site": site,
                                "parameter": {
                                    "symbol": parameter[0][0],
                                    "line": parameter[0][1],
                                    "name": parameter[1],
                                },
                            }
                            for origin, site, parameter in sorted(
                                graph.callback_origins[caller, callee]
                            )
                        ]
                    }
                    if (caller, callee) in graph.callback_origins
                    else {}
                ),
            }
            for caller, targets in sorted(outgoing.items())
            for callee, sites in sorted(targets.items())
        ],
        "other_call_sites": [
            {"symbol": symbol, "line": line, "count": count}
            for (symbol, line), count in sorted(unresolved.items())
            if count
        ],
    }
