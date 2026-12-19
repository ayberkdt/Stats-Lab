"""Bind the existing Uncertis case register to the native YKN pytest recorder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from science.ykn.prepare import pytest_nodeid as registered_nodeid


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Give each selected case the registered claim, scope and oracle."""
    registry = Path(__file__).with_name("cases.json")
    records = json.loads(registry.read_text(encoding="utf-8"))
    by_case: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        for case in record["cases"]:
            by_case.setdefault(registered_nodeid(case), []).append(record)
    for item in items:
        for record in by_case.get(item.nodeid, ()):
            item.add_marker(
                pytest.mark.ykn_claim(
                    record["claim_id"],
                    kind=record["kind"],
                    scope=record["scope"],
                    oracle=record["oracle"],
                )
            )
