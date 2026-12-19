"""Check the published function surface for declarative provenance."""

from __future__ import annotations

import json
import re
from importlib import import_module
from pathlib import Path

from uncertis._scimeta import metadata_of

_ROOT = Path(__file__).resolve().parents[1]
_KEY = re.compile(r"\b(?:EQ|REF)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")


def test_public_functions_declare_existing_attributions() -> None:
    """Check coverage, local key resolution, and parity with public docstrings."""
    api = json.loads((_ROOT / "docs/api-signatures.json").read_text(encoding="utf-8"))
    entries = {
        line.lstrip("# ").split(maxsplit=1)[0]
        for name in ("equation-registry", "references")
        for line in (_ROOT / f"docs/{name}.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("#") and _KEY.match(line.lstrip("# "))
    }
    failures = []
    for module_name, symbols in api["modules"].items():
        module = import_module(module_name)
        for name, entry in symbols.items():
            if entry["kind"] != "function":
                continue
            function = getattr(module, name)
            meta = metadata_of(function) or {}
            direct = {source[0] for source in meta.get("sources", ())}
            equations = set(meta.get("equations", ()))
            declared = direct | equations
            documented = set(_KEY.findall(function.__doc__ or ""))
            if not declared or documented - declared or declared - entries:
                failures.append(
                    {
                        "symbol": f"{module_name}.{name}",
                        "has_declaration": bool(declared),
                        "unrepresented": sorted(documented - declared),
                        "unregistered": sorted(declared - entries),
                    }
                )
    assert not failures
