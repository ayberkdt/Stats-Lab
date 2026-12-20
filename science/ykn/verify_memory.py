"""Check the pilot's actual retrieval output before spending model tokens."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from blind_questions import QUESTIONS
from prepare import OUTPUT, REGISTERS
from ykn.catalog.build import load_catalog
from ykn.catalog.query import find_methods, show_method


def verify(path: Path) -> dict:
    """Compare each retrieved condition and endpoint to the original register."""
    tasks = json.loads(path.read_text(encoding="utf-8"))
    contracts = json.loads((REGISTERS / "contracts.json").read_text(encoding="utf-8"))
    catalog = load_catalog(OUTPUT / "catalog.json")
    total = 0
    checks = 0
    visible = 0
    memories = 0
    for method, contract in contracts.items():
        spec = contract["spec"]
        controls = spec.get("x_controls", {})
        total += len(controls)
        declaration = catalog.method(method)
        if declaration is None:
            raise ValueError(f"missing catalog method {method}")
        page = find_methods(
            catalog, operation=declaration["operation"], include_conditional=True
        )
        row = next(match for match in page.matches if match["method_id"] == method)
        if row["validity"]["controls"] != controls:
            raise ValueError(f"discovery lost constraints for {method}")
        for cid, rule in controls.items():
            intervals = rule.get("integer_ranges", {})
            if "integer_range" in rule:
                intervals = {None: rule["integer_range"]}
            for selector, (low, high) in intervals.items():
                inputs = {} if selector is None else {rule["by"]: int(selector)}
                for value, expected in (
                    (low - 1, "fail"),
                    (low, "pass"),
                    (high, "pass"),
                    (high + 1, "fail"),
                ):
                    facts = {**inputs, rule["field"]: value}
                    view = show_method(catalog, method, ["validity"], facts=facts)
                    actual = view["sections"]["validity"]["checks"][cid]
                    if actual != expected:
                        raise ValueError(f"{method} {cid} {facts} returned {actual}")
                    checks += 1

    for task, (key, route, facets, question) in zip(tasks, QUESTIONS, strict=True):
        if (task["id"], task["question"]) != (key, question):
            raise ValueError(f"wrong question for {key}")
        native = task["contexts"]["ykn"]
        expected_ids = {
            entry["method_id"]
            for entry in catalog.methods()
            if entry["operation"] == route
        }
        if set(native["methods"]) != expected_ids:
            raise ValueError(f"candidate mismatch for {key}")
        for method, view in native["methods"].items():
            spec = contracts[method]["spec"]
            validity = view["validity"]
            for name in ("inputs", "outputs", "conditions", "limitations", "controls"):
                field = "x_controls" if name == "controls" else name
                if validity[name] != spec[field]:
                    raise ValueError(f"{key} lost {method} {name}")
            visible += len(validity["controls"])
            if "notes" in facets.split():
                memory = native["memory"][method]
                if memory["missing"] or set(memory["roots"]) != set(spec["x_notes"]):
                    raise ValueError(f"incomplete research pins for {method}")
                memories += len(memory["records"])
    return {
        "catalog_digest": catalog.digest,
        "methods": len(contracts),
        "controls": total,
        "boundary_checks": checks,
        "questions": len(tasks),
        "control_occurrences": visible,
        "research_record_occurrences": memories,
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
