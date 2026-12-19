"""Resolve named calls within Uncertis from its Python source."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from importlib.util import resolve_name

Definition = ast.FunctionDef | ast.AsyncFunctionDef
Location = tuple[str, int]


@dataclass(frozen=True)
class _Constructed:
    expression: str


@dataclass
class _Scope:
    prefix: str
    parent: _Scope | None = None
    owner: Location | None = None
    comprehension: bool = False
    receiver: str | None = None
    bindings: dict[str, set[str | _Constructed | None]] = field(default_factory=dict)

    def bind(self, name: str, target: str | _Constructed | None = None) -> None:
        self.bindings.setdefault(name, set()).add(target)

    def lookup(self, name: str) -> tuple[_Scope, str | _Constructed | None]:
        scope: _Scope | None = self
        while scope is not None:
            if name in scope.bindings:
                choices = scope.bindings[name]
                return scope, next(iter(choices)) if len(choices) == 1 else None
            scope = scope.parent
        return self, None


def dotted_name(node: ast.AST) -> str | None:
    """Read a chain of names and attributes without evaluating the expression."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


class _Collect(ast.NodeVisitor):
    """Collect lexical bindings and calls owned by each named definition."""

    def __init__(self, graph: CallGraph, module: str, package: str) -> None:
        self.graph = graph
        self.scope = _Scope(module)
        self.package = package
        self.receiver_class: str | None = None
        graph.namespaces[module] = self.scope
        graph.modules.add(module)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            first = alias.name.split(".", 1)[0]
            self.scope.bind(
                alias.asname or first, alias.name if alias.asname else first
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if node.level:
            module = resolve_name("." * node.level + module, self.package)
        for alias in node.names:
            if alias.name != "*":
                self.scope.bind(alias.asname or alias.name, f"{module}.{alias.name}")

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.bind(node.id)

    def _assignment(self, targets: list[ast.expr], value: ast.expr | None) -> None:
        constructor = dotted_name(value.func) if isinstance(value, ast.Call) else None
        for target in targets:
            if (
                self.scope.owner is not None
                and constructor
                and isinstance(target, ast.Name)
            ):
                self.scope.bind(target.id, _Constructed(constructor))
            else:
                self.visit(target)
        if value is not None:
            self.visit(value)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._assignment(node.targets, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._assignment([node.target], node.value)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        scope = self.scope
        while scope.comprehension and scope.parent is not None:
            scope = scope.parent
        scope.bind(node.target.id)
        self.visit(node.value)

    def visit_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        for name in node.names:
            self.scope.bind(name)

    visit_Nonlocal = visit_Global

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.scope.bind(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs | ast.MatchStar) -> None:
        if node.name:
            self.scope.bind(node.name)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest:
            self.scope.bind(node.rest)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        outer, receiver = self.scope, self.receiver_class
        symbol = f"{outer.prefix}.{node.name}"
        outer.bind(node.name, symbol)
        parent = outer.parent if receiver else outer
        self.scope = _Scope(symbol, parent)
        self.receiver_class = symbol
        self.graph.namespaces[symbol] = self.scope
        if len(node.bases) == 1 and (base := dotted_name(node.bases[0])):
            self.graph.bases[symbol] = outer, base
        for statement in node.body:
            self.visit(statement)
        self.scope, self.receiver_class = outer, receiver

    def visit_FunctionDef(self, node: Definition) -> None:
        outer, receiver = self.scope, self.receiver_class
        symbol = f"{outer.prefix}.{node.name}"
        location = symbol, node.lineno
        outer.bind(node.name, symbol)
        parent = outer.parent if receiver else outer
        self.scope = _Scope(f"{symbol}.<locals>", parent, location)
        self.receiver_class = None
        arguments = node.args
        positional = [*arguments.posonlyargs, *arguments.args]
        decorators = {dotted_name(item) for item in node.decorator_list}
        if positional and not decorators & {"staticmethod", "builtins.staticmethod"}:
            self.scope.receiver = receiver
        for argument in [*positional, *arguments.kwonlyargs]:
            receiver_binding = (
                self.scope.receiver
                if positional and argument is positional[0]
                else None
            )
            self.scope.bind(argument.arg, receiver_binding)
        for argument in (arguments.vararg, arguments.kwarg):
            if argument is not None:
                self.scope.bind(argument.arg)
        for statement in node.body:
            self.visit(statement)
        self.scope, self.receiver_class = outer, receiver

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        # Anonymous callbacks have no matching definition in the attribution index.
        return

    def visit_ListComp(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> None:
        outer = self.scope
        self.visit(node.generators[0].iter)
        self.scope = _Scope(
            outer.prefix,
            outer,
            outer.owner,
            comprehension=True,
            receiver=outer.receiver,
        )
        for index, part in enumerate(node.generators):
            if index:
                self.visit(part.iter)
            self.visit(part.target)
            for condition in part.ifs:
                self.visit(condition)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.scope = outer

    visit_SetComp = visit_ListComp
    visit_DictComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_Call(self, node: ast.Call) -> None:
        if self.scope.owner is not None:
            self.graph.call_sites[self.scope.owner].append((self.scope, node))
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        value = node.value.value if isinstance(node.value, ast.Await) else node.value
        if self.scope.owner is not None and isinstance(value, ast.Call):
            self.graph.returned_calls.add(value)
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if self.scope.owner is not None and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.MatMult, ast.Div, ast.Pow)
        ):
            self.graph.arithmetic.add(self.scope.owner)
        self.generic_visit(node)


class CallGraph:
    def __init__(self) -> None:
        self.modules: set[str] = set()
        self.namespaces: dict[str, _Scope] = {}
        self.bases: dict[str, tuple[_Scope, str]] = {}
        self.arithmetic: set[Location] = set()
        self.call_sites: dict[Location, list[tuple[_Scope, ast.Call]]] = defaultdict(
            list
        )
        self.returned_calls: set[ast.Call] = set()
        self.delegated_returns: set[tuple[Location, Location]] = set()
        self._resolved: dict[str, str | None] = {}
        self._resolving: set[str] = set()

    def collect(self, tree: ast.Module, module: str, package: str) -> None:
        _Collect(self, module, package).visit(tree)

    def canonical(self, path: str) -> str | None:
        """Follow imports and re-exports to their defining namespace and name."""
        if path in self.modules or path.rpartition(".")[0].endswith(".<locals>"):
            return path
        if path in self._resolving:
            return None
        if path not in self._resolved:
            self._resolving.add(path)
            prefix, _, name = path.rpartition(".")
            parent = (
                self.namespaces.get(self.canonical(prefix) or "") if prefix else None
            )
            self._resolved[path] = self._member(parent, name) if parent else None
            self._resolving.remove(path)
        return self._resolved[path]

    def _member(self, parent: _Scope, name: str) -> str | None:
        if name in parent.bindings:
            _, target = parent.lookup(name)
            if isinstance(target, str):
                return (
                    target
                    if target == f"{parent.prefix}.{name}"
                    else self.canonical(target)
                )
            return None
        base = self._base(parent.prefix)
        return self.canonical(f"{base}.{name}") if base else None

    def _base(self, owner: str | None) -> str | None:
        declaration = self.bases.get(owner) if owner is not None else None
        return (
            self._expression(*declaration, instance_members=False)
            if declaration
            else None
        )

    def _expression(
        self, scope: _Scope, expression: str, *, instance_members: bool = True
    ) -> str | None:
        first, dot, rest = expression.partition(".")
        binding_scope, bound = scope.lookup(first)
        if isinstance(bound, _Constructed):
            if not dot or not instance_members:
                return None
            bound = self._expression(
                binding_scope, bound.expression, instance_members=False
            )
            if bound not in self.namespaces or bound in self.modules:
                return None
        return self.canonical(f"{bound}{dot}{rest}") if bound else None

    def _callee(self, scope: _Scope, node: ast.expr) -> str | None:
        expression = dotted_name(node)
        if expression is not None:
            return self._expression(scope, expression)
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "super"
            and not (node.value.args or node.value.keywords)
            and "super" not in scope.lookup("super")[0].bindings
        ):
            base = self._base(scope.receiver)
            return self.canonical(f"{base}.{node.attr}") if base else None
        return None

    def edges(
        self, definitions: dict[str, list[dict]]
    ) -> tuple[dict[Location, dict[Location, set[int]]], dict[Location, int]]:
        """Return resolved targets and the number of other call sites per definition."""
        executable: dict[str, Location] = {}
        for symbol, records in definitions.items():
            bodies = [record for record in records if record["role"] == "definition"]
            if len(bodies) == 1:
                executable[symbol] = symbol, bodies[0]["line"]

        outgoing: dict[Location, dict[Location, set[int]]] = {}
        unresolved: dict[Location, int] = {}
        for caller, sites in self.call_sites.items():
            targets: dict[Location, set[int]] = defaultdict(set)
            missed = 0
            for scope, node in sites:
                path = self._callee(scope, node.func)
                if path in self.namespaces and path not in self.modules:
                    path = self.canonical(f"{path}.__init__")
                if path in executable:
                    callee = executable[path]
                    targets[callee].add(node.lineno)
                    if node in self.returned_calls:
                        self.delegated_returns.add((caller, callee))
                    continue
                missed += 1
            if targets:
                outgoing[caller] = dict(targets)
            if missed:
                unresolved[caller] = missed
        return outgoing, unresolved
