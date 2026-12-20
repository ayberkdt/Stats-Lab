"""Regression tests for the static call graph and the equation role index."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from attributions import attribution_index  # noqa: E402
from call_graph import CallGraph, _merge_mro  # noqa: E402
from relationships import relationship_index  # noqa: E402

REFERENCES = "# Bibliography\n\n## REF-T\n\nA test source.\n"


def _index(
    tmp_path: Path,
    modules: dict[str, str],
    equations: dict[str, dict] | None = None,
    reviewed: dict[str, dict[str, list[str]]] | None = None,
) -> dict:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "references.md").write_text(REFERENCES, encoding="utf-8")
    package = tmp_path / "src" / "uncertis"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Test package."""\n', encoding="utf-8")
    for name, source in modules.items():
        path = package / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    equations = {
        key: {"code_symbols": [], "code_members": [], **value}
        for key, value in (equations or {}).items()
    }
    graph = CallGraph()
    attributions = attribution_index(tmp_path, Path("src"), equations, calls=graph)
    return relationship_index(
        attributions["definitions"], equations, graph, reviewed or {}
    )


def _edges(index: dict) -> dict[tuple[str, str], dict]:
    return {
        (edge["caller"]["symbol"], edge["callee"]["symbol"]): edge
        for edge in index["calls"]
    }


def _roles(index: dict, equation: str) -> dict[str, list[dict]]:
    return {link["symbol"]: link["roles"] for link in index["equation_links"][equation]}


def test_merge_mro_follows_c3_and_rejects_inconsistent_orders() -> None:
    """Merge base orders as Python does and refuse an inconsistent hierarchy."""
    assert _merge_mro([("L", "B"), ("R", "B"), ("L", "R")]) == ("L", "R", "B")
    assert _merge_mro([("A", "B"), ("B", "A")]) is None


def test_multiple_inheritance_resolves_members_in_c3_order(tmp_path: Path) -> None:
    """Resolve a method from the second base when the first lacks it."""
    index = _index(
        tmp_path,
        {
            "mro": '''
            class Base:
                def run(self):
                    """Base step [REF-T]."""
                    return 0

            class Left(Base):
                pass

            class Right(Base):
                def run(self):
                    """Right step [REF-T]."""
                    return 2

            class Child(Left, Right):
                def go(self):
                    """Start [REF-T]."""
                    return self.run()
            '''
        },
    )
    edges = _edges(index)
    assert ("uncertis.mro.Child.go", "uncertis.mro.Right.run") in edges
    assert ("uncertis.mro.Child.go", "uncertis.mro.Base.run") not in edges


def test_metaclass_keyword_leaves_the_order_unknown(tmp_path: Path) -> None:
    """Treat a metaclass as able to change the order and add no edge."""
    index = _index(
        tmp_path,
        {
            "meta": '''
            class Base:
                def run(self):
                    """Base step [REF-T]."""
                    return 0

            class Child(Base, metaclass=type):
                def go(self):
                    """Start [REF-T]."""
                    return self.run()
            '''
        },
    )
    assert ("uncertis.meta.Child.go", "uncertis.meta.Base.run") not in _edges(index)


def test_literal_mapping_dispatch_selects_reachable_entries(tmp_path: Path) -> None:
    """Follow a literal table only while no code can modify it."""
    index = _index(
        tmp_path,
        {
            "table": '''
            def alpha():
                """First [REF-T]."""
                return 1

            def beta():
                """Second [REF-T]."""
                return 2

            def pick(name):
                """Any entry [REF-T]."""
                table = {"a": alpha, "b": beta}
                return table[name]()

            def pick_literal():
                """One entry [REF-T]."""
                table = {"a": alpha, "b": beta}
                key = "a"
                return table[key]()

            def escaped(name):
                """Mutated table [REF-T]."""
                table = {"a": alpha}
                table["b"] = beta
                return table[name]()
            '''
        },
    )
    edges = _edges(index)
    for target in ("alpha", "beta"):
        edge = edges["uncertis.table.pick", f"uncertis.table.{target}"]
        assert "mapping_dispatch" in edge["resolution"]
    assert ("uncertis.table.pick_literal", "uncertis.table.alpha") in edges
    assert ("uncertis.table.pick_literal", "uncertis.table.beta") not in edges
    assert edges["uncertis.table.pick_literal", "uncertis.table.alpha"][
        "dispatch_selectors"
    ] == [{"call_site": 19, "selector": "a"}]
    assert not any(caller == "uncertis.table.escaped" for caller, _ in edges)


def test_named_dispatch_records_the_forwarded_selector(tmp_path: Path) -> None:
    """Link a getattr selector to the caller that supplied the string."""
    index = _index(
        tmp_path,
        {
            "named": '''
            class Engine:
                def fast(self):
                    """Fast path [REF-T]."""
                    return 1

                def slow(self):
                    """Slow path [REF-T]."""
                    return 2

                def run(self, mode):
                    """Dispatch [REF-T]."""
                    return getattr(self, mode)()

            def drive(engine: Engine):
                """Caller [REF-T]."""
                return engine.run("fast")
            '''
        },
    )
    edges = _edges(index)
    edge = edges["uncertis.named.Engine.run", "uncertis.named.Engine.fast"]
    assert "named_dispatch" in edge["resolution"]
    assert edge["dispatch_arguments"] == [
        {
            "dispatch_site": 13,
            "selector": "fast",
            "symbol": "uncertis.named.drive",
            "line": 15,
            "call_site": 17,
            "parameter": {
                "symbol": "uncertis.named.Engine.run",
                "line": 11,
                "name": "mode",
            },
        }
    ]
    assert ("uncertis.named.Engine.run", "uncertis.named.Engine.slow") not in edges


def test_zip_items_keep_their_receiver_types(tmp_path: Path) -> None:
    """Carry element types through zip into an unpacked loop target."""
    index = _index(
        tmp_path,
        {
            "pairs": '''
            class Item:
                def value(self):
                    """Item value [REF-T]."""
                    return 1

            def total(items: list[Item], weights: list[float]):
                """Weighted total [REF-T]."""
                result = 0.0
                for item, weight in zip(items, weights):
                    result += item.value() * weight
                return result
            '''
        },
    )
    edge = _edges(index)["uncertis.pairs.total", "uncertis.pairs.Item.value"]
    assert "receiver_type" in edge["resolution"]


@pytest.mark.parametrize("members", [["evaluate"], []])
def test_short_registry_member_resolves_next_to_a_qualified_symbol(
    tmp_path: Path, members: list[str]
) -> None:
    """Resolve a short Code name only next to a qualified registry symbol."""
    index = _index(
        tmp_path,
        {
            "model": '''
            from uncertis._scimeta import equation

            class Model:
                @equation("EQ-T-001")
                def evaluate(self, x):
                    """Return twice the input [EQ-T-001]."""
                    return 2.0 * x

            @equation("EQ-T-001")
            def build():
                """Build a model for [EQ-T-001]."""
                return Model()
            '''
        },
        equations={
            "EQ-T-001": {
                "code_symbols": ["model.Model"],
                "code_members": members,
            }
        },
    )
    roles = _roles(index, "EQ-T-001")["uncertis.model.Model.evaluate"]
    if members:
        assert roles == [{"role": "computes", "basis": "registry_code_and_arithmetic"}]
    else:
        assert roles == []


def test_reviewed_roles_reject_unknown_values(tmp_path: Path) -> None:
    """Reject reviewed roles outside computes, uses and displays."""
    with pytest.raises(ValueError, match="invalid reviewed roles"):
        _index(
            tmp_path,
            {
                "bad": '''
                def f():
                    """Function [EQ-T-001]."""
                    return 1
                '''
            },
            equations={"EQ-T-001": {}},
            reviewed={"EQ-T-001": {"uncertis.bad.f": ["implements"]}},
        )


CALL_TREE = '''
from uncertis._scimeta import equation


@equation("EQ-T-001")
def _core(x):
    """Return the scaled value [EQ-T-001]."""
    return 3.0 * x + 1.0


def _mixed(x):
    """Shared helper [EQ-T-001] [EQ-T-002]."""
    return x * x


def _apply(function, x):
    """Call a supplied function [REF-T]."""
    return function(x)


@equation("EQ-T-001")
def solve(x):
    """Return the model value [EQ-T-001]."""
    if x < 0:
        raise ValueError("x must be non-negative")

    def step(value):
        """One step of [EQ-T-001]."""
        return value / 2.0

    return _core(x) + _apply(step, x) + _mixed(x)
'''


def test_registry_entry_locates_arithmetic_in_linked_helpers(tmp_path: Path) -> None:
    """Mark linked helpers that do arithmetic and let the entry point use them."""
    index = _index(
        tmp_path,
        {"tree": CALL_TREE},
        equations={"EQ-T-001": {"code_symbols": ["tree.solve"]}, "EQ-T-002": {}},
    )
    roles = _roles(index, "EQ-T-001")
    entry = {"symbol": "uncertis.tree.solve", "line": 22}
    assert roles["uncertis.tree._core"] == [
        {"role": "computes", "basis": "registry_call_tree", "registry_entry": entry}
    ]
    assert roles["uncertis.tree.solve.<locals>.step"] == [
        {"role": "computes", "basis": "registry_call_tree", "registry_entry": entry}
    ]
    assert roles["uncertis.tree._mixed"] == []
    (uses,) = roles["uncertis.tree.solve"]
    assert uses["role"] == "uses"
    assert uses["basis"] in {"static_call", "lexical_scope"}


def test_entry_point_without_linked_arithmetic_stays_unclassified(
    tmp_path: Path,
) -> None:
    """Leave an entry point open when no linked definition does arithmetic."""
    index = _index(
        tmp_path,
        {
            "plain": '''
            from uncertis._scimeta import equation

            @equation("EQ-T-001")
            def check(values):
                """Report whether the condition of [EQ-T-001] holds."""
                return all(value is not None for value in values)
            '''
        },
        equations={"EQ-T-001": {"code_symbols": ["plain.check"]}},
    )
    assert _roles(index, "EQ-T-001")["uncertis.plain.check"] == []


def test_local_computation_gives_its_enclosing_function_a_use(tmp_path: Path) -> None:
    """Credit the enclosing definition when only a nested function computes."""
    index = _index(
        tmp_path,
        {
            "nested": '''
            def outer(x):
                """Prepare the evaluation of [EQ-T-001]."""

                def inner(value):
                    """Evaluate [EQ-T-001] for one value."""
                    return value * 2.0

                return [inner]
            '''
        },
        equations={"EQ-T-001": {}},
    )
    roles = _roles(index, "EQ-T-001")
    assert roles["uncertis.nested.outer.<locals>.inner"][0]["role"] == "computes"
    (uses,) = roles["uncertis.nested.outer"]
    assert uses["role"] == "uses" and uses["basis"] == "lexical_scope"
    assert uses["via"] == {
        "symbol": "uncertis.nested.outer.<locals>.inner",
        "line": 5,
        "resolution": ["lexical_scope"],
    }


@pytest.mark.parametrize(
    ("sentence", "context_only"),
    [
        ("No named equation is evaluated.", True),
        ("No registered equation is evaluated.", True),
        ("No other equation is evaluated.", False),
    ],
)
def test_docstring_marks_a_helper_as_background(
    tmp_path: Path, sentence: str, context_only: bool
) -> None:
    """Exclude a helper from the call tree only when it disclaims any equation."""
    index = _index(
        tmp_path,
        {
            "background": f'''
            from uncertis._scimeta import equation

            def helper(x):
                """Scale the residual for [EQ-T-001]. {sentence}"""
                return 2.0 * x

            @equation("EQ-T-001")
            def entry(x):
                """Return the value [EQ-T-001]."""
                return helper(x)
            '''
        },
        equations={"EQ-T-001": {"code_symbols": ["background.entry"]}},
    )
    (link,) = [
        item
        for item in index["equation_links"]["EQ-T-001"]
        if item["symbol"] == "uncertis.background.helper"
    ]
    if context_only:
        assert link["roles"] == [] and link["classification"] == "context_only"
    else:
        assert [role["role"] for role in link["roles"]] == ["computes"]


def test_dataclass_construction_calls_its_post_init(tmp_path: Path) -> None:
    """Link a dataclass construction to ``__post_init__``, own or inherited."""
    index = _index(
        tmp_path,
        {
            "records": '''
            import dataclasses
            from dataclasses import dataclass

            @dataclass(frozen=True)
            class Interval:
                lower: float
                upper: float

                def __post_init__(self):
                    """Check the order [REF-T]."""
                    return None

            @dataclass
            class Named(Interval):
                name: str = ""

            @dataclasses.dataclass(init=False)
            class Manual:
                def __post_init__(self):
                    """Never called by a generated init [REF-T]."""
                    return None

            class Plain:
                def __post_init__(self):
                    """Not a dataclass [REF-T]."""
                    return None

            def build():
                """Build records [REF-T]."""
                Interval(0.0, 1.0)
                Named(0.0, 1.0, "x")
                Manual()
                return Plain()
            '''
        },
    )
    edges = _edges(index)
    edge = edges["uncertis.records.build", "uncertis.records.Interval.__post_init__"]
    assert edge["resolution"] == {"dataclass_post_init": [31, 32]}
    assert (
        "uncertis.records.build",
        "uncertis.records.Manual.__post_init__",
    ) not in edges
    assert (
        "uncertis.records.build",
        "uncertis.records.Plain.__post_init__",
    ) not in edges
