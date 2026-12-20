"""Regression tests for the equation support profile in ``trust.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trust import TrustIndex, latest_outcomes  # noqa: E402


def _edge(source: str, target: str, relation: str, certain: bool = True) -> dict:
    return {"from": source, "to": target, "relation": relation, "certain": certain}


def _source(reference: str, review: str = "pending") -> dict:
    return {
        "decorator": "source",
        "args": [reference],
        "kwargs": {"where": "Section 1", "review": review, "relation": "implements"},
    }


def _method(method_id: str) -> dict:
    return {"decorator": "scientific_method", "args": [method_id], "kwargs": {}}


def _index(outcomes: dict[str, list[str]] | None = None) -> TrustIndex:
    graph = {
        "nodes": [{"id": f"equation:EQ-{n}", "label": f"EQ-{n}"} for n in "ABCD"],
        "edges": [
            _edge("equation:EQ-A", "implementation:pkg.a", "computes"),
            _edge("equation:EQ-B", "implementation:pkg.b", "computes"),
            _edge("reference:REF-X", "equation:EQ-A", "source"),
            _edge("equation:EQ-B", "equation:EQ-A", "uses_result"),
            _edge("equation:EQ-C", "equation:EQ-B", "registry_reference"),
            _edge(
                "equation:EQ-D", "equation:EQ-A", "registry_reference", certain=False
            ),
            _edge("equation:EQ-C", "equation:EQ-D", "registry_mention", certain=False),
        ],
    }
    attributions = {
        "definitions": {
            "pkg.a": [
                {
                    "declarations": [
                        _source("REF-X", "equation_read"),
                        _source("REF-UNCERTIS-NOTE", "mapping_reviewed"),
                        _method("m.a"),
                    ]
                }
            ],
            "pkg.b": [{"declarations": [_source("REF-Y"), _method("m.b")]}],
        }
    }
    contracts = {
        "m.a": {
            "spec": {
                "x_review": "model_reviewed",
                "required_claims": [
                    {
                        "claim_id": "m.a#ind",
                        "requirement": {"kind": "independent_numerical_test"},
                    },
                    {"claim_id": "m.a#code", "requirement": {"kind": "code_test"}},
                ],
            }
        },
        "m.b": {
            "spec": {
                "required_claims": [
                    {"claim_id": "m.b#code", "requirement": {"kind": "code_test"}}
                ]
            }
        },
    }
    cases = [
        {
            "claim_id": "m.a#ind",
            "kind": "independent_numerical_test",
            "oracle": {"kind": "hand_derivation"},
        },
        {"claim_id": "m.a#code", "kind": "code_test", "oracle": {"kind": "none"}},
        {"claim_id": "m.b#code", "kind": "code_test", "oracle": {"kind": "none"}},
    ]
    return TrustIndex(graph, attributions, contracts, cases, outcomes or {})


def test_source_level_ignores_project_references() -> None:
    """Project references never raise the source level."""
    support = _index().source_support("EQ-A")
    assert support["level"] == "equation_read"
    assert [link["reference"] for link in support["links"]] == ["REF-X"]
    assert support["links"][0]["register_source"] is True


def test_test_level_needs_passing_independent_evidence() -> None:
    """Only passing evidence for an independent claim reaches the top level."""
    assert _index().test_support("EQ-A")["level"] == "independent"
    passing = _index({"m.a#ind": ["pass"], "m.a#code": ["pass"]})
    assert passing.test_support("EQ-A")["level"] == "independent_passing"
    failing = _index({"m.a#ind": ["pass", "fail"]}).test_support("EQ-A")
    assert failing["level"] == "independent"
    assert failing["failing"] == ["m.a#ind"]
    assert _index().test_support("EQ-B")["level"] == "code_test"
    assert _index().test_support("EQ-C")["level"] == "none"


def test_profile_grades_only_certain_upstream_links() -> None:
    """Uncertain upstream links are listed but never graded."""
    profile = _index().profile("EQ-A", depth=3)
    chain = {link["equation"]: link for link in profile["upstream"]}
    assert chain["EQ-B"]["certain"] and chain["EQ-B"]["distance"] == 1
    assert chain["EQ-C"]["certain"] and chain["EQ-C"]["via"] == "EQ-B"
    assert not chain["EQ-D"]["certain"]
    assert profile["weakest_source"]["equation"] == "EQ-C"
    assert profile["weakest_tests"]["equation"] == "EQ-C"
    assert any("uncertain" in line for line in profile["summary"])


def test_profile_respects_depth_and_unknown_equations() -> None:
    """The walk stops at the depth and refuses unknown equations."""
    assert [
        link["equation"] for link in _index().profile("EQ-A", depth=1)["upstream"]
    ] == [
        "EQ-B",
        "EQ-D",
    ]
    with pytest.raises(ValueError, match="unknown equation"):
        _index().profile("EQ-Z")


def test_latest_outcomes_drop_replaced_and_revoked_records() -> None:
    """Replaced and revoked records no longer count."""
    events = [
        {
            "action": "created",
            "evidence_id": "E1",
            "recorded_at": "1",
            "evidence": {"claim_id": "c", "outcome": "fail"},
            "replaced_by": "E2",
        },
        {
            "action": "created",
            "evidence_id": "E2",
            "recorded_at": "2",
            "evidence": {"claim_id": "c", "outcome": "pass"},
        },
        {
            "action": "created",
            "evidence_id": "E3",
            "recorded_at": "3",
            "evidence": {"claim_id": "d", "outcome": "pass"},
        },
        {"action": "revoked", "evidence_id": "E3", "recorded_at": "4"},
    ]
    assert latest_outcomes(events) == {"c": ["pass"]}
