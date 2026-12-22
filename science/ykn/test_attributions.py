"""Docstring locators must agree with the locators that were looked up."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from attributions import (  # noqa: E402
    attribution_index,
    contradicting_locators,
    locator_numbers,
    locators_agree,
)

ROOT = Path(__file__).resolve().parents[2]


def _record(written: str | None, where: str | None, review: str | None) -> dict:
    kwargs = {"where": where, "relation": "background"}
    if review is not None:
        kwargs["review"] = review
    return {
        "declarations": [
            {"decorator": "source", "args": ["REF-A-2000"], "kwargs": kwargs}
        ],
        "documented_citations": {"REF-A-2000": [written]},
    }


@pytest.mark.parametrize(
    ("locator", "numbers"),
    [
        ("Section 2.4, pp. 76-80; Section 5.5, p. 288", {"2.4", "5.5"}),
        ("arXiv:1406.5823, Section 2.3", {"2.3"}),
        ("Eq. (2.42), p. 34, arXiv v4", {"2.42"}),
        ("Appendix A.2, Eqs. (A.5)-(A.6)", {"A.2", "A.5", "A.6"}),
        ("Handbook Glossary, correlation", set()),
    ],
)
def test_numbers_exclude_pages_and_identifiers(locator: str, numbers: set[str]) -> None:
    """Only numbers of parts of the work are compared."""
    assert locator_numbers(locator) == numbers


@pytest.mark.parametrize(
    ("written", "checked", "agree"),
    [
        ("Chapter 2", "Section 2.4, Theorem 2.4.8", True),
        ("Section 5.2", "Section 6.1, pp. 304-309", False),
        ("Section 2.2", "Appendix A.2, Eqs. (A.5)-(A.6)", False),
        ("Section 1", "Section 15.5", False),
        ("Section 7.4; Section 7.1.1", "Section 7.1.1, Eq. (4)", True),
        ("Glossary", "Section 1.3", True),
    ],
)
def test_agreement_is_equality_or_subdivision(
    written: str, checked: str, agree: bool
) -> None:
    """A chapter agrees with its section, and 1 does not match 15."""
    assert locators_agree(written, checked) is agree


def test_only_checked_declarations_are_compared() -> None:
    """A pending link was not looked up, so it cannot contradict a docstring."""
    where, written = "Section 6.1", "Section 5.2"
    for review, count in (("equation_read", 1), ("locator_checked", 1), (None, 0)):
        found = contradicting_locators({"f": [_record(written, where, review)]})
        assert len(found) == count, review
    assert not contradicting_locators(
        {"f": [_record(None, "Section 6.1", "equation_read")]}
    )


def test_every_docstring_agrees_with_its_checked_locator() -> None:
    """Correct the docstring, or the ``@source`` declaration if that one is wrong."""
    index = attribution_index(ROOT, Path("src"), _Everything())
    assert contradicting_locators(index["definitions"]) == []


class _Everything(dict):
    """Accept every equation ID; other tests check that they are registered."""

    def __contains__(self, key: object) -> bool:
        return True
