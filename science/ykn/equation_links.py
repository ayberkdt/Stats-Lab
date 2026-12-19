"""Resolve a native catalog method or Python symbol against the equation register."""

from __future__ import annotations

import argparse
import json

if __package__:
    from .prepare import OUTPUT, ROOT
else:
    from prepare import OUTPUT, ROOT


def resolve_attributions(symbol: str) -> dict:
    """Locate the bibliography and equations for every definition of a symbol."""
    index = json.loads((OUTPUT / "attributions.json").read_text(encoding="utf-8"))
    equations = json.loads((OUTPUT / "equations.json").read_text(encoding="utf-8"))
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
    linked_equations = {key: equations[key] for key in sorted(keys & equations.keys())}
    reference_ids = keys & index["references"].keys()
    for equation in linked_equations.values():
        reference_ids.update(equation["source_references"])
    return {
        "subject": symbol,
        "definitions": definitions,
        "equations": linked_equations,
        "references": {key: index["references"][key] for key in sorted(reference_ids)},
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
    declared = set(target["equations"])
    documented = set(target["documented_equations"])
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
    args = parser.parse_args()
    if args.attributions:
        report = resolve_attributions(args.name)
    else:
        report = resolve(args.name, audit=args.audit)
    print(json.dumps(report, ensure_ascii=False, indent=2))
