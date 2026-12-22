"""Tests for the ranking of works in ``reading_queue.py``."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reading_queue import copy_state, reading_queue, render  # noqa: E402
from trust import TrustIndex  # noqa: E402


def _edge(source: str, target: str, relation: str, certain: bool = True) -> dict:
    return {"from": source, "to": target, "relation": relation, "certain": certain}


def _declares(reference: str, review: str | None) -> list[dict]:
    kwargs = {"where": "Section 1"} | ({"review": review} if review else {})
    source = {"decorator": "source", "args": [reference], "kwargs": kwargs}
    return [{"declarations": [source]}]


def _index() -> TrustIndex:
    """Five equations: E2 rests on E1, E3 on E2; E5 rests on E4 only perhaps."""
    names = ("EQ-1", "EQ-2", "EQ-3", "EQ-4", "EQ-5")
    edges = [
        _edge("equation:EQ-1", "python:f1", "computes"),
        _edge("equation:EQ-2", "python:f2", "computes"),
        _edge("equation:EQ-3", "python:f3", "computes"),
        _edge("source:REF-B", "equation:EQ-4", "source"),
        _edge("source:REF-UNCERTIS-API", "equation:EQ-5", "source"),
        _edge("equation:EQ-1", "equation:EQ-2", "registry_reference"),
        _edge("equation:EQ-2", "equation:EQ-3", "uses_result"),
        _edge("equation:EQ-4", "equation:EQ-5", "uses_result", certain=False),
    ]
    definitions = {
        "f1": _declares("REF-A", None),
        "f2": _declares("REF-A", "equation_read"),
        "f3": _declares("REF-A", "pending"),
    }
    return TrustIndex(
        {"nodes": [{"id": f"equation:{name}"} for name in names], "edges": edges},
        {"definitions": definitions},
        {},
        [],
        {},
    )


def test_reach_counts_each_certain_dependent_once() -> None:
    """EQ-1 waits and carries EQ-2 and EQ-3; EQ-3 also waits and is not doubled."""
    queue = reading_queue(_index(), {"REF-A": {"sha256": "0"}})
    first = queue["works"][0]
    assert first["reference"] == "REF-A"
    assert first["equations"] == ["EQ-1", "EQ-3"]
    assert (first["reach"], first["waiting"], first["pending_links"]) == (3, 2, 2)
    assert first["copy"] == "archived"


def test_registry_source_is_used_when_no_implementation_declares_one() -> None:
    """An uncertain edge does not extend the reach of EQ-4."""
    queue = reading_queue(_index(), {})
    second = queue["works"][1]
    assert (second["reference"], second["reach"]) == ("REF-B", 1)
    assert second["pending_links"] == 0


def test_levels_and_equations_without_an_external_work() -> None:
    """Project references do not count as an external source."""
    queue = reading_queue(_index(), {})
    assert queue["levels"] == {
        "none": 2,
        "pending": 2,
        "locator_checked": 0,
        "equation_read": 1,
        "mapping_reviewed": 0,
    }
    assert queue["without_external_source"] == ["EQ-5"]


def test_copy_state_and_the_readable_filter() -> None:
    """A work without a known copy is hidden on request, not dropped."""
    assert copy_state(None) == copy_state({}) == "none known"
    assert copy_state({"copy": {}}) == "open"
    queue = reading_queue(_index(), {"REF-B": {"copy": {}}})
    assert "REF-A" in render(queue, 5)
    text = render(queue, 5, readable=True)
    assert "REF-A" not in text and "| REF-B | 1 | 1 | 0 | open |" in text
    assert "1 further works not shown." in render(queue, 1)
