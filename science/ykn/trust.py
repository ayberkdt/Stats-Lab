"""Grade how far an equation of Uncertis is supported, and what it rests on.

``python science/ykn/trust.py EQ-INF-CI-WILSON-001 --depth 3``

An equation's support has two independent parts:

- **source**: how far the link from its implementations to the cited works was
  checked (the ``review`` state of their ``@source`` declarations);
- **tests**: what the method contracts of its implementations claim, how those
  claims were reviewed, and what the recorded evidence says.

The profile then follows the equation dependency graph upstream. An equation
is only as well supported as the equations it certainly rests on, so the
report names the weakest certain upstream link. Uncertain edges are listed
separately and do not lower the grade.

The grades are ordinal summaries of recorded facts, not probabilities. Every
grade carries the records it was computed from.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

#: Review states of a source declaration, weakest first (docs: science/ykn/README.md).
SOURCE_LEVELS = (
    "none",
    "pending",
    "locator_checked",
    "equation_read",
    "mapping_reviewed",
)
#: Test support of an equation, weakest first.
TEST_LEVELS = ("none", "code_test", "independent", "independent_passing")
#: Project and language references; they document conventions, not the science.
_OWN_REFERENCES = ("REF-UNCERTIS", "REF-PYTHON")
#: Relations through which an equation rests on another one. A
#: ``registry_mention`` is a "see also" and carries no dependency.
_DEPENDS = frozenset({"registry_reference", "uses_result"})


def _strip(node: str) -> str:
    return node.split(":", 1)[1]


def latest_outcomes(events: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return the outcomes of the live evidence records of each claim.

    A record replaced, revoked or disputed by a later event no longer counts.
    """
    live: dict[str, dict[str, Any]] = {}
    dead: set[str] = set()
    for event in sorted(events, key=lambda e: e.get("recorded_at", "")):
        evidence_id = event.get("evidence_id")
        if event.get("action") == "created" and event.get("evidence"):
            live[evidence_id] = event["evidence"]
        else:
            dead.add(evidence_id)
        if event.get("replaced_by"):
            dead.add(evidence_id)
    outcomes: dict[str, list[str]] = defaultdict(list)
    for evidence_id, evidence in live.items():
        if evidence_id not in dead:
            outcomes[evidence["claim_id"]].append(evidence["outcome"])
    return outcomes


class TrustIndex:
    """Join the generated YKN inputs into per-equation support profiles."""

    def __init__(
        self,
        graph: dict[str, Any],
        attributions: dict[str, Any],
        contracts: dict[str, Any],
        cases: list[dict[str, Any]],
        outcomes: dict[str, list[str]],
    ) -> None:
        """Index the graph edges by equation and keep the other inputs."""
        self.labels = {
            node["id"]: node.get("label", node["id"]) for node in graph["nodes"]
        }
        self.implementations: dict[str, set[str]] = defaultdict(set)
        self.upstream: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.references: dict[str, set[str]] = defaultdict(set)
        for edge in graph["edges"]:
            source, target = edge["from"], edge["to"]
            if edge["relation"] == "computes":
                self.implementations[_strip(source)].add(_strip(target))
            elif edge["relation"] == "source":
                self.references[_strip(target)].add(_strip(source))
            elif edge["relation"] in _DEPENDS and source.startswith("equation:"):
                self.upstream[_strip(target)].append(edge)
        self.declarations = attributions["definitions"]
        self.contracts = contracts
        self.cases = {record["claim_id"]: record for record in cases}
        self.outcomes = outcomes

    def _declarations(self, symbol: str, decorator: str) -> list[dict[str, Any]]:
        return [
            declaration
            for definition in self.declarations.get(symbol, ())
            for declaration in definition["declarations"]
            if declaration["decorator"] == decorator
        ]

    def source_support(self, equation: str) -> dict[str, Any]:
        """Best checked link from an implementation of ``equation`` to a cited work."""
        links = []
        for symbol in sorted(self.implementations.get(equation, ())):
            for declaration in self._declarations(symbol, "source"):
                reference = declaration["args"][0]
                if reference.startswith(_OWN_REFERENCES):
                    continue
                kwargs = declaration["kwargs"]
                links.append(
                    {
                        "symbol": symbol,
                        "reference": reference,
                        "where": kwargs.get("where"),
                        "review": kwargs.get("review", "pending"),
                        "register_source": reference
                        in self.references.get(equation, ()),
                    }
                )
        disputed = [link for link in links if link["review"] == "disputed"]
        ranked = [link for link in links if link["review"] in SOURCE_LEVELS]
        level = max(
            (link["review"] for link in ranked), key=SOURCE_LEVELS.index, default="none"
        )
        return {
            "level": level,
            "register_references": sorted(self.references.get(equation, ())),
            "links": links,
            "disputed": disputed,
        }

    def test_support(self, equation: str) -> dict[str, Any]:
        """Collect the contract claims about the implementations of ``equation``."""
        methods = []
        for symbol in sorted(self.implementations.get(equation, ())):
            for declaration in self._declarations(symbol, "scientific_method"):
                method_id = declaration["args"][0] if declaration["args"] else None
                contract = self.contracts.get(method_id)
                if contract is None:
                    continue
                spec = contract["spec"]
                claims = []
                for required in spec["required_claims"]:
                    record = self.cases.get(required["claim_id"], {})
                    outcomes = self.outcomes.get(required["claim_id"], [])
                    claims.append(
                        {
                            "claim_id": required["claim_id"],
                            "kind": record.get("kind", required["requirement"]["kind"]),
                            "oracle": record.get("oracle", {}).get("kind"),
                            "outcomes": sorted(outcomes),
                            "passing": bool(outcomes)
                            and all(o == "pass" for o in outcomes),
                            "failing": "fail" in outcomes,
                        }
                    )
                methods.append(
                    {
                        "method_id": method_id,
                        "symbol": symbol,
                        "review": spec.get("x_review", "reviewed"),
                        "claims": claims,
                    }
                )
        claims = [claim for method in methods for claim in method["claims"]]
        independent = [claim for claim in claims if claim["kind"] != "code_test"]
        if any(claim["passing"] for claim in independent):
            level = "independent_passing"
        elif independent:
            level = "independent"
        elif claims:
            level = "code_test"
        else:
            level = "none"
        return {
            "level": level,
            "methods": methods,
            "claims": len(claims),
            "independent": len(independent),
            "passing": sum(claim["passing"] for claim in claims),
            "failing": [claim["claim_id"] for claim in claims if claim["failing"]],
        }

    def local(self, equation: str) -> dict[str, Any]:
        """Return the support of ``equation`` itself, without what it rests on."""
        return {
            "equation": equation,
            "label": self.labels.get(f"equation:{equation}", equation),
            "implementations": sorted(self.implementations.get(equation, ())),
            "source": self.source_support(equation),
            "tests": self.test_support(equation),
        }

    def profile(self, equation: str, depth: int = 3) -> dict[str, Any]:
        """Return the support of ``equation`` and what it rests on, ``depth`` deep."""
        if f"equation:{equation}" not in self.labels:
            raise ValueError(f"unknown equation: {equation}")
        own = self.local(equation)
        chain = []
        seen = {equation}
        frontier = deque([(equation, 0, True)])
        while frontier:
            node, distance, certain_path = frontier.popleft()
            if distance == depth:
                continue
            for edge in self.upstream.get(node, ()):
                parent = _strip(edge["from"])
                if parent in seen:
                    continue
                seen.add(parent)
                certain = certain_path and bool(edge.get("certain"))
                support = self.local(parent)
                chain.append(
                    {
                        "equation": parent,
                        "label": support["label"],
                        "distance": distance + 1,
                        "via": node,
                        "relation": edge["relation"],
                        "certain": certain,
                        "source": support["source"]["level"],
                        "tests": support["tests"]["level"],
                    }
                )
                frontier.append((parent, distance + 1, certain))
        certain_chain = [link for link in chain if link["certain"]]
        return {
            "subject": equation,
            **own,
            "upstream": chain,
            "weakest_source": min(
                certain_chain,
                key=lambda link: SOURCE_LEVELS.index(link["source"]),
                default=None,
            ),
            "weakest_tests": min(
                certain_chain,
                key=lambda link: TEST_LEVELS.index(link["tests"]),
                default=None,
            ),
            "summary": self.summary(own, chain),
        }

    @staticmethod
    def summary(own: dict[str, Any], chain: list[dict[str, Any]]) -> list[str]:
        """Plain sentences that state the grades and the records behind them."""
        source, tests = own["source"], own["tests"]
        lines = []
        checked = [
            link for link in source["links"] if link["review"] == source["level"]
        ]
        if source["level"] == "none":
            lines.append("Source: no implementation cites an external work.")
        else:
            cited = ", ".join(sorted({link["reference"] for link in checked}))
            lines.append(f"Source: best link is {source['level']} ({cited}).")
        if source["disputed"]:
            lines.append(
                f"Source: {len(source['disputed'])} link(s) disputed; read their notes."
            )
        if tests["level"] == "none":
            lines.append(
                "Tests: no method contract states a claim about this equation."
            )
        else:
            reviews = sorted({method["review"] for method in tests["methods"]})
            lines.append(
                f"Tests: {tests['claims']} claim(s), {tests['independent']} with an "
                f"independent reference, {tests['passing']} passing in recorded "
                f"evidence (contracts: {', '.join(reviews)})."
            )
        if tests["failing"]:
            lines.append(f"Tests: failing evidence for {', '.join(tests['failing'])}.")
        certain = [link for link in chain if link["certain"]]
        if certain:
            weakest = min(certain, key=lambda link: SOURCE_LEVELS.index(link["source"]))
            untested = [link["equation"] for link in certain if link["tests"] == "none"]
            lines.append(
                f"Rests on {len(certain)} equation(s) for certain; weakest source is "
                f"{weakest['equation']} ({weakest['source']})."
            )
            if untested:
                lines.append(f"Upstream without any test claim: {', '.join(untested)}.")
        uncertain = len(chain) - len(certain)
        if uncertain:
            lines.append(
                f"{uncertain} further upstream link(s) are uncertain and not graded."
            )
        return lines


def load(output: Path, registers: Path) -> TrustIndex:
    """Build the index from ``prepare.py`` output and the tracked registers."""

    def read(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    events_dir = output / "evidence" / "events"
    events = (
        [read(path) for path in sorted(events_dir.glob("*.json"))]
        if events_dir.is_dir()
        else []
    )
    return TrustIndex(
        read(output / "equation_graph.json"),
        read(output / "attributions.json"),
        read(registers / "contracts.json"),
        read(registers / "cases.json"),
        latest_outcomes(events),
    )


def main() -> None:
    """Print the support profile of one equation."""
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("equation", help="equation ID, e.g. EQ-INF-CI-WILSON-001")
    parser.add_argument("--depth", type=int, default=3, help="upstream steps to follow")
    parser.add_argument(
        "--summary", action="store_true", help="print only the summary lines"
    )
    args = parser.parse_args()
    index = load(here.parents[1] / ".science" / "uncertis-pilot", here)
    try:
        report = index.profile(args.equation, depth=args.depth)
    except ValueError as exc:
        parser.error(str(exc))
    if args.summary:
        print("\n".join(report["summary"]))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
