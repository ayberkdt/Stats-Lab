"""Read finite dispatch selectors and named candidates from source expressions."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    if __package__:
        from .call_graph import _Scope
    else:
        from call_graph import _Scope


def literal_string(scope: _Scope, node: ast.expr) -> str | None:
    """Return the string a name or constant always holds, else ``None``."""
    visited = set()
    while isinstance(node, ast.Name) and node.id not in visited:
        binding, _ = scope.lookup(node.id)
        values = binding.values.get(node.id, ())
        if node.id in binding.unknown_values or len(values) != 1:
            return None
        value = values[0]
        if value.annotation or value.iterated or value.element is not None:
            return None
        visited.add(node.id)
        scope, node = binding, value.node
    return (
        node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        else None
    )


def literal_mapping(
    scope: _Scope, node: ast.Subscript
) -> list[tuple[_Scope, str, ast.expr]]:
    """Return the entries of an unmodified literal table this lookup can select."""
    table = node.value
    table_scope = scope
    if isinstance(table, ast.Name):
        table_scope, _ = scope.lookup(table.id)
        if table.id in table_scope.rebound or table.id in table_scope.escaped_tables:
            return []
        table = table_scope.literal_tables.get(table.id)
    if not isinstance(table, ast.Dict) or not all(
        isinstance(key, ast.Constant) and isinstance(key.value, str)
        for key in table.keys
    ):
        return []
    entries = {
        key.value: value for key, value in zip(table.keys, table.values, strict=True)
    }
    selector = literal_string(scope, node.slice)
    return [
        (table_scope, key, value)
        for key, value in entries.items()
        if selector is None or key == selector
    ]


def callback_expression(node: ast.expr) -> ast.expr:
    """Return the target expression of a zero-argument forwarding lambda."""
    if isinstance(node, ast.Lambda) and isinstance(node.body, ast.Call):
        args = node.args
        if not (
            args.posonlyargs
            or args.args
            or args.kwonlyargs
            or args.vararg
            or args.kwarg
        ):
            return node.body.func
    return node
