"""The bibliography and the ``@source`` links reach YKN in its own format."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare import author_list, method_citations, reference_records  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def manifest() -> dict:
    """Return the committed manifest of the bibliography."""
    path = ROOT / "literature" / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))["references"]


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Odd Aalen", ["Odd Aalen"]),
        (
            "Guy L. Steele Jr., Doug Lea, and Christine H. Flood",
            ["Guy L. Steele Jr.", "Doug Lea", "Christine H. Flood"],
        ),
        (
            "Armido R. DiDonato and Alfred H. Morris, Jr",
            ["Armido R. DiDonato", "Alfred H. Morris Jr"],
        ),
        (
            "Samuel Kotz and Johan René van Dorp",
            ["Samuel Kotz", "Johan René van Dorp"],
        ),
        (
            "Per Christian Hansen and Dianne Prost O'Leary",
            ["Per Christian Hansen", "Dianne Prost O'Leary"],
        ),
        ("NASA", ["NASA"]),
        (
            "Joint Committee for Guides in Metrology, BIPM and IEC",
            ["Joint Committee for Guides in Metrology, BIPM and IEC"],
        ),
        ("", []),
    ],
)
def test_author_text_is_split_only_into_personal_names(
    text: str, names: list[str]
) -> None:
    """A part that is not a personal name keeps the whole text together."""
    assert author_list(text) == names


def test_every_bibliography_entry_becomes_a_reference(manifest: dict) -> None:
    """No work is lost, and one without a title keeps its description."""
    records = reference_records(manifest)
    assert [record["reference_id"] for record in records] == sorted(manifest)
    for record in records:
        assert 1 <= len(record["title"]) <= 500, record["reference_id"]


def test_references_satisfy_the_schema_of_ykn(manifest: dict) -> None:
    """YKN validates every record; skipped when YKN is not installed."""
    store = pytest.importorskip("ykn.citations.store")
    problems = {
        record["reference_id"]: found
        for record in reference_records(manifest)
        if (found := store.validate_reference(record))
    }
    assert problems == {}


def test_citations_come_from_the_definition_that_owns_the_method() -> None:
    """Links keep their locator, review state, relation and note, once each."""
    source = {
        "decorator": "source",
        "args": ["REF-A-2000"],
        "kwargs": {
            "where": "Section 2",
            "review": "equation_read",
            "relation": "background",
            "note": "Same formula.",
        },
    }
    bare = {
        "decorator": "source",
        "args": ["REF-B-2001"],
        "kwargs": {"where": None, "relation": "background"},
    }
    owner = {"decorator": "scientific_method", "args": ["uncertis.f"], "kwargs": {}}
    other = {"decorator": "scientific_method", "args": ["uncertis.g"], "kwargs": {}}
    definitions = [
        {"declarations": [owner, source, source, bare]},
        {"declarations": [other, bare]},
    ]
    assert method_citations("uncertis.f", definitions) == [
        {
            "reference_id": "REF-A-2000",
            "locator": "Section 2",
            "review": "equation_read",
            "relation": "background",
            "note": "Same formula.",
        },
        {
            "reference_id": "REF-B-2001",
            "locator": None,
            "review": "pending",
            "relation": "background",
        },
    ]
    assert method_citations("uncertis.h", definitions) == []


def test_ci_installs_the_documented_revision_of_ykn() -> None:
    """The README and the CI job name the same pinned commit."""
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    readme = (ROOT / "science" / "ykn" / "README.md").read_text(encoding="utf-8")
    pin = re.search(r"/YKN@([0-9a-f]{40})", workflow)
    assert pin is not None
    assert f"revision `{pin.group(1)}`" in readme
