"""Map Python syntax to the relevant special method candidates."""

from __future__ import annotations

import ast
from dataclasses import dataclass

BINARY = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.MatMult: "matmul",
    ast.Div: "truediv",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
    ast.Pow: "pow",
    ast.LShift: "lshift",
    ast.RShift: "rshift",
    ast.BitOr: "or",
    ast.BitXor: "xor",
    ast.BitAnd: "and",
}
COMPARISON = {
    ast.Eq: ("__eq__", "__eq__"),
    ast.NotEq: ("__ne__", "__ne__"),
    ast.Lt: ("__lt__", "__gt__"),
    ast.LtE: ("__le__", "__ge__"),
    ast.Gt: ("__gt__", "__lt__"),
    ast.GtE: ("__ge__", "__le__"),
}
UNARY = {
    ast.UAdd: ("__pos__",),
    ast.USub: ("__neg__",),
    ast.Invert: ("__invert__",),
    ast.Not: ("__bool__", "__len__"),
}
SUBSCRIPT = {ast.Load: "__getitem__", ast.Store: "__setitem__", ast.Del: "__delitem__"}
BUILTINS = {
    "abs": ("__abs__",),
    "bool": ("__bool__", "__len__"),
    "float": ("__float__", "__index__"),
    "int": ("__int__", "__index__"),
    "iter": ("__iter__",),
    "len": ("__len__",),
    "next": ("__next__",),
    "reversed": ("__reversed__",),
    "round": ("__round__",),
}
BUILTIN_ITERABLES = frozenset(
    {
        "all",
        "any",
        "enumerate",
        "frozenset",
        "list",
        "max",
        "min",
        "set",
        "sorted",
        "sum",
        "tuple",
    }
)


@dataclass(frozen=True)
class ProtocolSite:
    """A syntax node that Python may evaluate through a special method."""

    receiver: ast.expr
    methods: tuple[str, ...]
    line: int
    resolution: str
    left_operand: ast.expr | None = None


def binary_sites(node: ast.BinOp | ast.AugAssign) -> tuple[ProtocolSite, ...]:
    """Return the operand methods and reflected candidates of an operator."""
    name = BINARY.get(type(node.op))
    if name is None:
        return ()
    if isinstance(node, ast.BinOp):
        left, right = node.left, node.right
        methods = (f"__{name}__",)
    else:
        left, right = node.target, node.value
        methods = (f"__i{name}__", f"__{name}__")
    return (
        ProtocolSite(left, methods, node.lineno, "operator"),
        ProtocolSite(right, (f"__r{name}__",), node.lineno, "reflected_operator", left),
    )


def comparison_sites(node: ast.Compare) -> list[ProtocolSite]:
    """Return the rich comparison and membership methods of a comparison chain."""
    sites = []
    for left, operator, right in zip(
        (node.left, *node.comparators[:-1]), node.ops, node.comparators, strict=True
    ):
        methods = COMPARISON.get(type(operator))
        if methods:
            sites.append(ProtocolSite(left, methods[:1], node.lineno, "comparison"))
            sites.append(
                ProtocolSite(
                    right, methods[1:], node.lineno, "reflected_comparison", left
                )
            )
        elif isinstance(operator, (ast.In, ast.NotIn)):
            sites.append(
                ProtocolSite(right, ("__contains__",), node.lineno, "membership")
            )
    return sites
