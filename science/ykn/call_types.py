"""Trace the declared or assigned type of a receiver without importing Uncertis."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    if __package__:
        from .call_graph import CallGraph, _Scope
    else:
        from call_graph import CallGraph, _Scope


@dataclass(frozen=True)
class _Items:
    item: Type


Type = str | tuple["Type", ...] | _Items | None
NONE = "builtins.NoneType"


@dataclass(frozen=True)
class Value:
    """An expression with how it reached a binding (annotation, item, element)."""

    node: ast.expr
    annotation: bool = False
    element: int | None = None
    iterated: bool = False


def _item_type(kind: Type) -> Type:
    if isinstance(kind, _Items):
        return kind.item
    if isinstance(kind, tuple):
        return _compatible(list(kind))
    return None


def _compatible(candidates: list[Type]) -> Type:
    """Join assignments only when their concrete types agree."""
    non_null = {kind for kind in candidates if kind != NONE}
    if len(non_null) == 1:
        return next(iter(non_null))
    return NONE if candidates and not non_null else None


class ReceiverTypes:
    """Infer the concrete class of call receivers from annotations and bindings."""

    def __init__(self, graph: CallGraph) -> None:
        """Bind the inference to the graph whose namespaces it reads."""
        self.graph = graph
        self.fields: dict[tuple[str, str], list[tuple[_Scope, Value]]] = defaultdict(
            list
        )
        self.unknown_fields: set[tuple[str, str]] = set()
        self.returns: dict[str, list[tuple[_Scope, Value]]] = defaultdict(list)
        self.properties: set[str] = set()
        self.comprehensions: dict[ast.expr, _Scope] = {}
        self.guards: dict[ast.Name, tuple[_Scope, ast.expr]] = {}
        self._cache: dict[tuple[int, Value], Type] = {}
        self._active: set[tuple[int, Value]] = set()

    def type_of(self, scope: _Scope, value: Value) -> Type:
        """Return the inferred type of an expression, or ``None`` if unknown."""
        cache_key = id(scope), value
        if cache_key in self._active:
            return None
        if cache_key not in self._cache:
            self._active.add(cache_key)
            kind = (
                self._annotation(scope, value.node)
                if value.annotation
                else self._assigned(scope, value.node)
            )
            if value.iterated:
                if (
                    isinstance(kind, str)
                    and kind in self.graph.namespaces
                    and kind not in self.graph.modules
                ):
                    kind = self._member_return(kind, "__iter__")
                kind = _item_type(kind)
            if value.element is not None:
                kind = (
                    kind[value.element]
                    if isinstance(kind, tuple) and value.element < len(kind)
                    else None
                )
            self._cache[cache_key] = kind
            self._active.remove(cache_key)
        return self._cache[cache_key]

    def _annotation(self, scope: _Scope, node: ast.expr) -> Type:
        if isinstance(node, ast.Constant):
            if node.value is None:
                return NONE
            if isinstance(node.value, str):
                try:
                    expression = ast.parse(node.value, mode="eval").body
                except SyntaxError:
                    return None
                return self.type_of(scope, Value(expression, annotation=True))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self._join_annotations(scope, [node.left, node.right])
        if isinstance(node, ast.Subscript):
            name = self.graph.expression_name(node.value)
            name = name.rsplit(".", 1)[-1] if name else ""
            items = (
                node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            )
            if name in {"tuple", "Tuple"}:
                if (
                    len(items) == 2
                    and isinstance(items[1], ast.Constant)
                    and items[1].value is Ellipsis
                ):
                    return _Items(self.type_of(scope, Value(items[0], annotation=True)))
                return tuple(
                    self.type_of(scope, Value(item, annotation=True)) for item in items
                )
            if (
                name
                in {"list", "List", "Sequence", "Iterable", "Iterator", "set", "Set"}
                and len(items) == 1
            ):
                return _Items(self.type_of(scope, Value(items[0], annotation=True)))
            if name in {"Optional", "Annotated"} and items:
                return self.type_of(scope, Value(items[0], annotation=True))
            if name == "Union":
                return self._join_annotations(scope, items)
        path = self.graph.named_target(scope, node)
        if path in self.graph.namespaces and path not in self.graph.modules:
            return path
        return None

    def _join_annotations(self, scope: _Scope, nodes: list[ast.expr]) -> Type:
        return _compatible(
            [self.type_of(scope, Value(node, annotation=True)) for node in nodes]
        )

    def _assigned(self, scope: _Scope, node: ast.expr) -> Type:
        if isinstance(node, ast.Name):
            binding_scope, target = scope.lookup(node.id)
            if node in self.guards and node.id not in binding_scope.rebound:
                origin, annotation = self.guards[node]
                if (
                    origin.lookup(node.id)[0] is binding_scope
                    and "isinstance" not in origin.lookup("isinstance")[0].bindings
                ):
                    narrowed = self.type_of(origin, Value(annotation, annotation=True))
                    if isinstance(narrowed, str):
                        return narrowed
            if target is not None and target == binding_scope.receiver:
                return None if binding_scope.class_receiver else binding_scope.receiver
            if node.id in binding_scope.unknown_values:
                return None
            return _compatible(
                [
                    self.type_of(binding_scope, item)
                    for item in binding_scope.values.get(node.id, ())
                ]
            )
        if isinstance(node, ast.Constant) and node.value is None:
            return NONE
        if isinstance(node, ast.IfExp):
            return _compatible(
                [self.type_of(scope, Value(item)) for item in (node.body, node.orelse)]
            )
        if isinstance(node, ast.Tuple):
            return tuple(self.type_of(scope, Value(item)) for item in node.elts)
        if isinstance(node, (ast.List, ast.Set)):
            return _Items(
                _compatible([self.type_of(scope, Value(item)) for item in node.elts])
            )
        if (
            isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp))
            and node in self.comprehensions
        ):
            return _Items(self.type_of(self.comprehensions[node], Value(node.elt)))
        if isinstance(node, ast.Subscript):
            source = self.type_of(scope, Value(node.value))
            if (
                isinstance(source, tuple)
                and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
                and 0 <= node.slice.value < len(source)
            ):
                return source[node.slice.value]
            if (
                isinstance(source, _Items)
                and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
            ):
                return source.item
            if (
                isinstance(source, str)
                and source in self.graph.namespaces
                and source not in self.graph.modules
            ):
                return self._member_return(source, "__getitem__")
        if isinstance(node, ast.Await):
            return self.type_of(scope, Value(node.value))
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "zip"
                and node.func.id not in scope.lookup(node.func.id)[0].bindings
                and node.args
                and not any(isinstance(argument, ast.Starred) for argument in node.args)
            ):
                return _Items(
                    tuple(
                        _item_type(self.type_of(scope, Value(argument)))
                        for argument in node.args
                    )
                )
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in {"tuple", "list", "set"}
                and node.func.id not in scope.lookup(node.func.id)[0].bindings
                and len(node.args) == 1
                and not node.keywords
            ):
                return _Items(_item_type(self.type_of(scope, Value(node.args[0]))))
            target, _ = self.graph.resolve_callee(scope, node.func)
            if target in self.graph.namespaces and target not in self.graph.modules:
                return target
            if target in self.returns:
                return self._return_type(target)
        if isinstance(node, ast.Attribute):
            receiver = self.type_of(scope, Value(node.value))
            if isinstance(receiver, str) and receiver in self.graph.namespaces:
                return self._field_type(receiver, node.attr)
        return None

    def _return_type(self, target: str) -> Type:
        return _compatible(
            [self.type_of(scope, item) for scope, item in self.returns[target]]
        )

    def _member_return(self, receiver: str, member: str) -> Type:
        symbol = self.graph.canonical(f"{receiver}.{member}")
        return self._return_type(symbol) if symbol in self.returns else None

    def _field_type(self, receiver: str, name: str) -> Type:
        for owner in (receiver, *self.graph.ancestors(receiver)):
            field = owner, name
            if field in self.unknown_fields:
                break
            if field in self.fields:
                return _compatible(
                    [self.type_of(scope, value) for scope, value in self.fields[field]]
                )
            if f"{owner}.{name}" in self.properties:
                return self._return_type(f"{owner}.{name}")
            if name in self.graph.namespaces[owner].bindings:
                break
        return None
