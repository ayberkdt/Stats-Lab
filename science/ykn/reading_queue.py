"""Rank the cited works by what reading them would settle.

``python -X utf8 -B science/ykn/reading_queue.py --limit 20``

``trust.py`` grades one equation. This query looks at all of them and answers
the planning question behind the grades: which work should be opened next?

An equation *waits* for a work when no link from its implementations to any
work was checked yet (source level ``none`` or ``pending``) and either

- an implementation declares the work with ``@source`` and the link is
  pending, or
- no implementation declares an external work, and the equation registry names
  this one as its source.

Works are ordered by ``reach``: the number of waiting equations plus the
equations that certainly rest on one of them, each counted once. Reading a
work does not raise a grade by itself. It lets a reader check a locator or an
equation there, and only that changes ``review`` (science/ykn/README.md).

``copy`` comes from ``literature/manifest.json``: ``archived`` (a digest is
recorded), ``open`` (an open copy is known), or ``none known``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from pathlib import Path
from typing import Any

if __package__:
    from .trust import _OWN_REFERENCES, SOURCE_LEVELS, TrustIndex, load
else:
    from trust import _OWN_REFERENCES, SOURCE_LEVELS, TrustIndex, load

#: Source levels at which an equation still waits for a reader.
UNCHECKED = frozenset({"none", "pending"})


def dependents(index: TrustIndex) -> dict[str, set[str]]:
    """Return, for each equation, the ones that directly and certainly rest on it."""
    downstream: dict[str, set[str]] = defaultdict(set)
    for equation, edges in index.upstream.items():
        for edge in edges:
            if edge.get("certain"):
                downstream[edge["from"].split(":", 1)[1]].add(equation)
    return downstream


def closure(start: Iterable[str], downstream: dict[str, set[str]]) -> set[str]:
    """Return ``start`` and everything reachable from it."""
    seen = set(start)
    frontier = deque(seen)
    while frontier:
        for node in downstream.get(frontier.popleft(), ()):
            if node not in seen:
                seen.add(node)
                frontier.append(node)
    return seen


def copy_state(record: dict[str, Any] | None) -> str:
    """Name what the literature manifest knows about a copy of the work."""
    if record is None:
        return "none known"
    if "sha256" in record:
        return "archived"
    return "open" if "copy" in record else "none known"


def reading_queue(
    index: TrustIndex, manifest: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Return the ranked works and the source levels of all equations."""
    equations = [
        node.split(":", 1)[1] for node in index.labels if node.startswith("equation:")
    ]
    waiting: dict[str, set[str]] = defaultdict(set)
    links: Counter[str] = Counter()
    levels: Counter[str] = Counter()
    unnamed = []
    for equation in equations:
        support = index.source_support(equation)
        levels[support["level"]] += 1
        if support["level"] not in UNCHECKED:
            continue
        works = {link["reference"] for link in support["links"]}
        if not works:
            works = {
                reference
                for reference in support["register_references"]
                if not reference.startswith(_OWN_REFERENCES)
            }
        if not works:
            unnamed.append(equation)
        for work in works:
            waiting[work].add(equation)
        links.update(link["reference"] for link in support["links"])
    downstream = dependents(index)
    rows = [
        {
            "reference": work,
            "reach": len(closure(found, downstream)),
            "waiting": len(found),
            "pending_links": links[work],
            "copy": copy_state(manifest.get(work)),
            "equations": sorted(found),
        }
        for work, found in waiting.items()
    ]
    rows.sort(key=lambda row: (-row["reach"], -row["waiting"], row["reference"]))
    return {
        "levels": {level: levels[level] for level in SOURCE_LEVELS},
        "without_external_source": sorted(unnamed),
        "works": rows,
    }


def render(queue: dict[str, Any], limit: int, *, readable: bool = False) -> str:
    """Return the queue as a Markdown table of at most ``limit`` works."""
    works = [
        row for row in queue["works"] if not readable or row["copy"] != "none known"
    ]
    total = sum(queue["levels"].values())
    counts = ", ".join(f"{level} {count}" for level, count in queue["levels"].items())
    lines = [
        f"{total} equations by best source link: {counts}.",
        f"{len(queue['without_external_source'])} unchecked equations name no "
        "external work.",
        "",
        "| Work | Reach | Waiting equations | Pending links | Copy |",
        "|---|---:|---:|---:|---|",
    ]
    lines += [
        f"| {row['reference']} | {row['reach']} | {row['waiting']} "
        f"| {row['pending_links']} | {row['copy']} |"
        for row in works[:limit]
    ]
    if len(works) > limit:
        lines += ["", f"{len(works) - limit} further works not shown."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the queue; ``prepare.py`` has to have run before."""
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=20, help="works to print")
    parser.add_argument(
        "--readable", action="store_true", help="only works with a known copy"
    )
    parser.add_argument("--json", action="store_true", help="print every record")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be at least one")
    output = root / ".science" / "uncertis-pilot"
    if not (output / "attributions.json").exists():
        parser.error("run science/ykn/prepare.py first")
    manifest = json.loads(
        (root / "literature" / "manifest.json").read_text(encoding="utf-8")
    )
    queue = reading_queue(load(output, here), manifest["references"])
    if args.json:
        print(json.dumps(queue, ensure_ascii=False, indent=2))
    else:
        print(render(queue, args.limit, readable=args.readable))
    return 0


if __name__ == "__main__":
    sys.exit(main())
