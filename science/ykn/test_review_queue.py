"""Regression tests for the review queue and its stamps in ``review_queue.py``."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import review_queue as rq  # noqa: E402

SOURCE = '''
from uncertis._scimeta import source as _source


@_source("REF-X", where="p. 1", review="pending")
def mean(values):
    """Return the mean of ``values``."""
    return sum(values) / len(values)
'''

TESTS = """
import unittest

from uncertis.pkg import mean, total


class MeanTests(unittest.TestCase):
    def test_pair(self):
        self.assertEqual(mean([1, 3]), 2)

    def test_against_total(self):
        self.assertEqual(mean([1, 3]), total([1, 3]) / 2)

    def test_empty(self):
        with self.assertRaises(ZeroDivisionError):
            mean([])
"""


def _claim(name: str, case: str, kind: str, oracle: str, proposition: str) -> dict:
    return {
        "claim_id": f"uncertis.mean#{name}",
        "kind": kind,
        "cases": [f"tests.test_pkg.MeanTests::{case}"],
        "oracle": {"kind": oracle},
        "basis": "self.assertEqual(",
        "proposition": proposition,
    }


CLAIMS = [
    _claim(
        "pair",
        "test_pair",
        "independent_numerical_test",
        "hand_derivation",
        "The mean of 1 and 3 is 2.",
    ),
    _claim(
        "total",
        "test_against_total",
        "independent_numerical_test",
        "hand_derivation",
        "The mean equals the total over the count.",
    ),
    _claim(
        "empty",
        "test_empty",
        "code_test",
        "none",
        "Every empty input raises ZeroDivisionError.",
    ),
]


class FakeRepo:
    """Files of a tiny repository, readable like ``worktree_reader``."""

    def __init__(self) -> None:
        """Start from one contract with three claims, all reviewed as is."""
        self.files = {"src/uncertis/pkg.py": SOURCE, "tests/test_pkg.py": TESTS}
        self.contract: dict[str, Any] = {
            "public_symbol": "uncertis.pkg.mean",
            "spec": {
                "summary": "Return the mean.",
                "conditions": [],
                "limitations": [],
                "required_claims": [
                    {"claim_id": c["claim_id"], "proposition": c["proposition"]}
                    for c in CLAIMS
                ],
            },
        }
        self.cases = {c["claim_id"]: dict(c) for c in CLAIMS}

    def read(self, path: str) -> str | None:
        """Return a file of the repository, or ``None``."""
        return self.files.get(path)

    def register(self) -> rq.Register:
        """Return the current registers."""
        return rq.Register({"uncertis.mean": self.contract}, self.cases)

    def edit(self, path: str, old: str, new: str) -> None:
        """Replace text that must be present in a file."""
        assert old in self.files[path]
        self.files[path] = self.files[path].replace(old, new)


@pytest.fixture()
def repo(monkeypatch: pytest.MonkeyPatch) -> FakeRepo:
    """Return a fake repository whose contract resolves without an import."""
    monkeypatch.setattr(rq, "locate", lambda symbol: ("src/uncertis/pkg.py", "mean"))
    return FakeRepo()


def _stamped(repo: FakeRepo) -> dict[str, Any]:
    data: dict[str, Any] = {"stamps": {}}
    missing = rq.stamp(
        data,
        ["uncertis.mean"],
        reviewer="model",
        round_name="test",
        revision="HEAD",
        register=repo.register(),
        read=repo.read,
    )
    assert missing == []
    return data["stamps"]["uncertis.mean"]


def _queue(repo: FakeRepo, stamp: dict[str, Any] | None) -> rq.QueueItem | None:
    return rq.queue_item("uncertis.mean", repo.register(), stamp, repo.read)


def test_unchanged_contract_is_not_queued(repo: FakeRepo) -> None:
    """A reviewed contract that did not change never comes back."""
    assert _queue(repo, _stamped(repo)) is None


def test_layout_comments_and_citations_do_not_queue(repo: FakeRepo) -> None:
    """Layout, comments and a raised citation review are not changes."""
    stamp = _stamped(repo)
    repo.edit("src/uncertis/pkg.py", 'review="pending"', 'review="equation_read"')
    repo.edit("src/uncertis/pkg.py", "    return sum", "    # mean\n    return  sum")
    repo.edit("tests/test_pkg.py", "mean([1, 3]), 2)", "mean([1,3]),  2)  # pair")
    assert _queue(repo, stamp) is None


def test_source_change_queues_summary_and_risky_claims(repo: FakeRepo) -> None:
    """New code sends the summary and the risky claims back to a reviewer."""
    stamp = _stamped(repo)
    repo.edit("src/uncertis/pkg.py", "/ len(values)", "/ max(len(values), 1)")
    item = _queue(repo, stamp)
    assert item is not None
    assert item.reasons == ["source_changed"]
    assert item.review_summary
    assert item.claims == {
        "uncertis.mean#total": ["shared_code_reference"],
        "uncertis.mean#empty": ["quantifier"],
    }
    assert item.accepted == ["uncertis.mean#pair"]


def test_changed_test_queues_only_its_claim(repo: FakeRepo) -> None:
    """An edited test reopens only the claims that cite it."""
    stamp = _stamped(repo)
    repo.edit("tests/test_pkg.py", "mean([1, 3]), 2)", "mean([1, 5]), 3)")
    item = _queue(repo, stamp)
    assert item is not None
    assert item.reasons == ["claims_changed"]
    assert not item.review_summary
    assert item.claims == {"uncertis.mean#pair": ["tests_changed"]}


def test_reworded_and_new_claims_are_queued(repo: FakeRepo) -> None:
    """A reworded claim and a claim added after the stamp are queued."""
    stamp = _stamped(repo)
    repo.cases["uncertis.mean#pair"]["basis"] = "self.assertAlmostEqual("
    del stamp["claims"]["uncertis.mean#empty"]
    item = _queue(repo, stamp)
    assert item is not None
    assert item.claims["uncertis.mean#pair"] == ["wording_changed"]
    assert item.claims["uncertis.mean#empty"] == ["new_claim", "quantifier"]


def test_unreviewed_contract_sends_only_risky_claims(repo: FakeRepo) -> None:
    """Without a stamp, flagged claims go to a reviewer, the rest to the rule."""
    item = _queue(repo, None)
    assert item is not None
    assert item.reasons == ["not_reviewed"]
    assert set(item.claims) == {"uncertis.mean#total", "uncertis.mean#empty"}
    assert item.accepted == ["uncertis.mean#pair"]
    assert item.needs_reviewer


def test_unflagged_contract_needs_no_reviewer(repo: FakeRepo) -> None:
    """A contract with no risky claim is left to the rule."""
    repo.contract["spec"]["required_claims"] = repo.contract["spec"]["required_claims"][
        :1
    ]
    item = _queue(repo, None)
    assert item is not None
    assert not item.needs_reviewer
    assert item.accepted == ["uncertis.mean#pair"]


@pytest.mark.parametrize(
    ("label", "flags"),
    [
        ("independent_implementation", ["external_reference"]),
        ("published_value", ["external_reference"]),
        ("closed_form", []),
    ],
)
def test_external_reference_flag(repo: FakeRepo, label: str, flags: list) -> None:
    """Only external references raise ``external_reference``."""
    record = dict(repo.cases["uncertis.mean#pair"], x_oracle=label)
    claim = {"proposition": "The mean of 1 and 3 is 2."}
    assert rq.risk_flags(claim, record, "mean", repo.read) == flags


def test_stamps_round_trip(tmp_path: Path, repo: FakeRepo) -> None:
    """The stamp file reads back unchanged and keeps one contract per line."""
    data = {"schema_version": 1, "risk_rule": rq.RISK_RULE, "stamps": {}}
    data["stamps"]["uncertis.mean"] = _stamped(repo)
    data["stamps"]["uncertis.a"] = {"reviewer": "person", "claims": {}}
    path = tmp_path / "stamps.json"
    rq.save_stamps(data, path)
    assert rq.load_stamps(path) == data
    assert path.read_text(encoding="utf-8").count("\n") == 4


def test_stamp_refuses_an_unknown_reviewer(repo: FakeRepo) -> None:
    """A stamp names one of the known reviewers."""
    with pytest.raises(ValueError, match="reviewer"):
        rq.stamp(
            {"stamps": {}},
            ["uncertis.mean"],
            reviewer="anyone",
            round_name="test",
            revision="HEAD",
            register=repo.register(),
            read=repo.read,
        )


def test_missing_contract_is_reported(repo: FakeRepo) -> None:
    """Stamping an unknown method ID records nothing and reports it."""
    data: dict[str, Any] = {"stamps": {}}
    missing = rq.stamp(
        data,
        ["uncertis.unknown"],
        reviewer="model",
        round_name="test",
        revision="HEAD",
        register=repo.register(),
        read=repo.read,
    )
    assert missing == ["uncertis.unknown"]
    assert data["stamps"] == {}


def test_registered_oracles_have_the_keys_that_the_recorder_accepts() -> None:
    """A further key in ``oracle`` makes the evidence plugin refuse the test."""
    path = Path(__file__).with_name("cases.json")
    allowed = {"kind", "revision", "shared_dependencies"}
    extra = [
        record["claim_id"]
        for record in json.loads(path.read_text("utf-8"))
        if set(record["oracle"]) - allowed
    ]
    assert extra == []


def test_stored_digests_do_not_depend_on_the_python_version() -> None:
    """The text is that of ``ast.dump`` on Python 3.12, empty lists included."""
    tree = ast.parse("def f(a, b=None):\n    return g(a)")
    assert rq.canonical_dump(tree.body[0]) == (
        "FunctionDef(name='f', args=arguments(posonlyargs=[], args=[arg(arg='a'), "
        "arg(arg='b')], kwonlyargs=[], kw_defaults=[], defaults=[Constant(value=None)]"
        "), body=[Return(value=Call(func=Name(id='g', ctx=Load()), args=[Name(id='a', "
        "ctx=Load())], keywords=[]))], decorator_list=[], type_params=[])"
    )


def test_a_recorded_stamp_matches_the_unchanged_source() -> None:
    """A stamp made on Python 3.12 is recognised by the running version."""
    register = rq.Register.read(rq.worktree_reader())
    prints = rq.fingerprint(
        "uncertis.package_stability", register, rq.worktree_reader()
    )
    stored = rq.load_stamps()["stamps"]["uncertis.package_stability"]
    assert prints is not None
    assert {key: stored[key] for key in prints} == prints
