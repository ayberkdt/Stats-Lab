"""Resolve named calls within Uncertis from its Python source."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field
from importlib.util import resolve_name

if __package__:
    from .call_dispatch import callback_expression, literal_mapping, literal_string
    from .call_protocols import (
        BUILTIN_ITERABLES,
        BUILTINS,
        SUBSCRIPT,
        UNARY,
        ProtocolSite,
        binary_sites,
        comparison_sites,
    )
    from .call_types import ReceiverTypes, Value
else:
    from call_dispatch import callback_expression, literal_mapping, literal_string
    from call_protocols import (
        BUILTIN_ITERABLES,
        BUILTINS,
        SUBSCRIPT,
        UNARY,
        ProtocolSite,
        binary_sites,
        comparison_sites,
    )
    from call_types import ReceiverTypes, Value

Definition = ast.FunctionDef | ast.AsyncFunctionDef
Location = tuple[str, int]
Parameter = tuple[Location, str]
OBJECT = "builtins.object"


def _has_implementation(body: list[ast.stmt]) -> bool:
    return any(
        not isinstance(statement, ast.Pass | ast.Raise)
        and not (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
        )
        for statement in body
    )


def _merge_mro(sequences: list[tuple[str, ...]]) -> tuple[str, ...] | None:
    """Merge complete base orders using Python's C3 precedence rule."""
    pending = [sequence for sequence in sequences if sequence]
    order = []
    while pending:
        head = next(
            (
                sequence[0]
                for sequence in pending
                if all(sequence[0] not in other[1:] for other in pending)
            ),
            None,
        )
        if head is None:
            return None
        order.append(head)
        pending = [
            rest
            for sequence in pending
            if (rest := sequence[1:] if sequence[0] == head else sequence)
        ]
    return tuple(order)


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
    class_receiver: bool = False
    bindings: dict[str, set[str | _Constructed | None]] = field(default_factory=dict)
    values: dict[str, list[Value]] = field(default_factory=dict)
    unknown_values: set[str] = field(default_factory=set)
    rebound: set[str] = field(default_factory=set)
    literal_tables: dict[str, ast.Dict] = field(default_factory=dict)
    escaped_tables: set[str] = field(default_factory=set)

    def bind(
        self,
        name: str,
        target: str | _Constructed | None = None,
        value: Value | None = None,
    ) -> None:
        if name in self.bindings:
            self.rebound.add(name)
        self.bindings.setdefault(name, set()).add(target)
        if value is not None:
            self.values.setdefault(name, []).append(value)
        else:
            self.unknown_values.add(name)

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
        self.guards: dict[tuple[Location | None, str], tuple[_Scope, ast.expr]] = {}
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
        elif isinstance(node.ctx, ast.Load) and (
            guard := self.guards.get((self.scope.owner, node.id))
        ):
            self.graph.types.guards[node] = guard

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        guard = node.test
        inverted = isinstance(guard, ast.UnaryOp) and isinstance(guard.op, ast.Not)
        if inverted:
            guard = guard.operand
        if (
            isinstance(guard, ast.Call)
            and isinstance(guard.func, ast.Name)
            and guard.func.id == "isinstance"
            and len(guard.args) == 2
            and not guard.keywords
            and isinstance(guard.args[0], ast.Name)
            and dotted_name(guard.args[1])
        ):
            guarded_branch, other_branch = (
                (node.orelse, node.body) if inverted else (node.body, node.orelse)
            )
            key = self.scope.owner, guard.args[0].id
            previous = self.guards.get(key)
            self.guards[key] = self.scope, guard.args[1]
            for statement in guarded_branch:
                self.visit(statement)
            if previous is None:
                del self.guards[key]
            else:
                self.guards[key] = previous
            for statement in other_branch:
                self.visit(statement)
        else:
            for statement in [*node.body, *node.orelse]:
                self.visit(statement)

    def _assignment(
        self,
        targets: list[ast.expr],
        value: ast.expr | None,
        annotation: ast.expr | None = None,
    ) -> None:
        constructor = dotted_name(value.func) if isinstance(value, ast.Call) else None
        evidence = (
            Value(annotation, annotation=True)
            if annotation is not None
            else (Value(value) if value is not None else None)
        )
        for target in targets:
            self._assign_target(target, evidence, constructor)
            if isinstance(target, ast.Name) and isinstance(value, ast.Dict):
                self.scope.literal_tables[target.id] = value
        if isinstance(value, ast.Name):
            self.scope.lookup(value.id)[0].escaped_tables.add(value.id)
        if value is not None:
            self.visit(value)

    def _assign_target(
        self, target: ast.expr, evidence: Value | None, constructor: str | None
    ) -> None:
        if isinstance(target, ast.Name):
            reference = (
                _Constructed(constructor)
                if self.scope.owner is not None and constructor
                else None
            )
            self.scope.bind(target.id, reference, evidence)
            if self.receiver_class and evidence is not None:
                self.graph.types.fields[self.receiver_class, target.id].append(
                    (self.scope, evidence)
                )
            return
        if isinstance(target, (ast.Tuple, ast.List)) and evidence is not None:
            if all(isinstance(item, ast.Name) for item in target.elts):
                for index, item in enumerate(target.elts):
                    self.scope.bind(
                        item.id,
                        value=Value(
                            evidence.node, evidence.annotation, index, evidence.iterated
                        ),
                    )
                return
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and self.scope.receiver
            and self.scope.lookup(target.value.id)[1] == self.scope.receiver
        ):
            field = self.scope.receiver, target.attr
            if evidence is not None:
                self.graph.types.fields[field].append((self.scope, evidence))
            else:
                self.graph.types.unknown_fields.add(field)
        self.visit(target)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._assignment(node.targets, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._assignment([node.target], node.value, node.annotation)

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
        bases = tuple(dotted_name(base) for base in node.bases)
        metaclass_override = any(
            keyword.arg in {"metaclass", None} for keyword in node.keywords
        )
        self.graph.bases[symbol] = (outer, bases) if not metaclass_override else None
        if any(self._generates_init(item) for item in node.decorator_list):
            self.graph.dataclasses.add(symbol)
        for statement in node.body:
            self.visit(statement)
        self.scope, self.receiver_class = outer, receiver

    def _generates_init(self, decorator: ast.expr) -> bool:
        """Return whether a decorator is a ``dataclass`` that writes ``__init__``."""
        call = decorator if isinstance(decorator, ast.Call) else None
        name = dotted_name(call.func if call else decorator)
        if name is None:
            return False
        first, dot, rest = name.partition(".")
        _, bound = self.scope.lookup(first)
        if (
            not isinstance(bound, str)
            or f"{bound}{dot}{rest}" != "dataclasses.dataclass"
        ):
            return False
        return not any(
            keyword.arg == "init"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False
            for keyword in (call.keywords if call else ())
        )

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
        self.graph.docstrings[location] = ast.get_docstring(node) or ""
        self.graph.bodies[location] = node.body
        if node.name == "__call__" and not decorators & {
            "abstractmethod",
            "abc.abstractmethod",
        }:
            body = node.body[1:] if ast.get_docstring(node) is not None else node.body
            if _has_implementation(body):
                self.graph.implemented_calls.add(symbol)
        if node.returns is not None:
            self.graph.types.returns[symbol].append(
                (outer, Value(node.returns, annotation=True))
            )
            if decorators & {
                "property",
                "builtins.property",
                "cached_property",
                "functools.cached_property",
            }:
                self.graph.types.properties.add(symbol)
        if positional and not decorators & {"staticmethod", "builtins.staticmethod"}:
            self.scope.receiver = receiver
            self.scope.class_receiver = bool(
                decorators & {"classmethod", "builtins.classmethod"}
            )
        self.graph.parameters[location] = (
            self.scope,
            tuple(argument.arg for argument in positional),
            {argument.arg for argument in [*arguments.args, *arguments.kwonlyargs]},
        )
        for argument in [*positional, *arguments.kwonlyargs]:
            receiver_binding = (
                self.scope.receiver
                if positional and argument is positional[0]
                else None
            )
            evidence = (
                Value(argument.annotation, annotation=True)
                if argument.annotation is not None
                else None
            )
            self.scope.bind(argument.arg, receiver_binding, evidence)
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
        first = node.generators[0]
        self.visit(first.iter)
        self._protocols(
            [
                ProtocolSite(
                    first.iter,
                    ("__aiter__",) if first.is_async else ("__iter__",),
                    first.iter.lineno,
                    "iteration",
                )
            ]
        )
        self.scope = _Scope(
            outer.prefix,
            outer,
            outer.owner,
            comprehension=True,
            receiver=outer.receiver,
            class_receiver=outer.class_receiver,
        )
        self.graph.types.comprehensions[node] = self.scope
        for index, part in enumerate(node.generators):
            if index:
                self.visit(part.iter)
                self._protocols(
                    [
                        ProtocolSite(
                            part.iter,
                            ("__aiter__",) if part.is_async else ("__iter__",),
                            part.iter.lineno,
                            "iteration",
                        )
                    ]
                )
            self._assign_target(
                part.target,
                None if part.is_async else Value(part.iter, iterated=True),
                None,
            )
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

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        asynchronous = isinstance(node, ast.AsyncFor)
        methods = ("__aiter__",) if asynchronous else ("__iter__",)
        self._protocols([ProtocolSite(node.iter, methods, node.lineno, "iteration")])
        self._assign_target(
            node.target, None if asynchronous else Value(node.iter, iterated=True), None
        )
        for statement in [*node.body, *node.orelse]:
            self.visit(statement)

    visit_AsyncFor = visit_For

    def visit_Call(self, node: ast.Call) -> None:
        if self.scope.owner is not None:
            self.graph.call_sites[self.scope.owner].append((self.scope, node))
        for argument in [*node.args, *(keyword.value for keyword in node.keywords)]:
            if isinstance(argument, ast.Name):
                self.scope.lookup(argument.id)[0].escaped_tables.add(argument.id)
        if isinstance(node.func, ast.Attribute) and isinstance(
            node.func.value, ast.Name
        ):
            name = node.func.value.id
            self.scope.lookup(name)[0].escaped_tables.add(name)
        self.generic_visit(node)

    def _protocols(self, sites: list[ProtocolSite] | tuple[ProtocolSite, ...]) -> None:
        if self.scope.owner is not None:
            self.graph.protocol_sites[self.scope.owner].extend(
                (self.scope, site) for site in sites
            )

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name):
            name = node.value.id
            self.scope.lookup(name)[0].escaped_tables.add(name)
        method = SUBSCRIPT.get(type(node.ctx))
        if method:
            self._protocols(
                [ProtocolSite(node.value, (method,), node.lineno, "subscript")]
            )
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if methods := UNARY.get(type(node.op)):
            self._protocols(
                [ProtocolSite(node.operand, methods, node.lineno, "operator")]
            )
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        self._protocols(comparison_sites(node))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.scope.owner is not None:
            role = {ast.Load: "getter", ast.Store: "setter", ast.Del: "deleter"}.get(
                type(node.ctx)
            )
            if role:
                self.graph.attribute_sites[self.scope.owner].append(
                    (self.scope, node, role)
                )
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._protocols(binary_sites(node))
        if self.scope.owner is not None and isinstance(node.target, ast.Attribute):
            self.graph.attribute_sites[self.scope.owner].append(
                (self.scope, node.target, "getter")
            )
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        value = node.value.value if isinstance(node.value, ast.Await) else node.value
        if self.scope.owner is not None and isinstance(
            value, (ast.Call, ast.Attribute)
        ):
            self.graph.returned_calls.add(value)
        elif self.scope.owner is not None and isinstance(value, ast.Name):
            self.graph.returned_names.append((self.scope, value))
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self._protocols(binary_sites(node))
        if self.scope.owner is not None and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.MatMult, ast.Div, ast.Pow)
        ):
            self.graph.arithmetic.add(self.scope.owner)
        self.generic_visit(node)


class CallGraph:
    """Resolve possible call targets between definitions of one source tree."""

    def __init__(self) -> None:
        """Start an empty graph; ``collect`` adds one module at a time."""
        self.modules: set[str] = set()
        self.dataclasses: set[str] = set()
        self.namespaces: dict[str, _Scope] = {}
        self.bases: dict[str, tuple[_Scope, tuple[str | None, ...]] | None] = {}
        self._mro_cache: dict[str, tuple[tuple[str, ...], bool]] = {}
        self._resolving_mro: set[str] = set()
        self.arithmetic: set[Location] = set()
        self.call_sites: dict[Location, list[tuple[_Scope, ast.Call]]] = defaultdict(
            list
        )
        self.attribute_sites: dict[
            Location, list[tuple[_Scope, ast.Attribute, str]]
        ] = defaultdict(list)
        self.protocol_sites: dict[Location, list[tuple[_Scope, ProtocolSite]]] = (
            defaultdict(list)
        )
        self.returned_calls: set[ast.Call | ast.Attribute] = set()
        self.returned_names: list[tuple[_Scope, ast.Name]] = []
        self.delegated_returns: set[tuple[Location, Location]] = set()
        self.docstrings: dict[Location, str] = {}
        self.bodies: dict[Location, list[ast.stmt]] = {}
        self.implemented_calls: set[str] = set()
        self.call_resolution: dict[tuple[Location, Location], dict[str, set[int]]] = (
            defaultdict(lambda: defaultdict(set))
        )
        self.parameters: dict[Location, tuple[_Scope, tuple[str, ...], set[str]]] = {}
        self.callback_origins: dict[
            tuple[Location, Location], set[tuple[Location, int, Parameter]]
        ] = defaultdict(set)
        self.dispatch_selectors: dict[
            tuple[Location, Location], set[tuple[int, str]]
        ] = defaultdict(set)
        self.dispatch_origins: dict[
            tuple[Location, Location], set[tuple[int, str, Location, int, Parameter]]
        ] = defaultdict(set)
        self.types = ReceiverTypes(self)
        self._resolved: dict[str, str | None] = {}
        self._resolving: set[str] = set()

    def collect(self, tree: ast.Module, module: str, package: str) -> None:
        """Record the bindings, definitions and call sites of one module."""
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
        return self._member_in((parent.prefix, *self.ancestors(parent.prefix)), name)

    def _member_in(self, owners: tuple[str, ...], name: str) -> str | None:
        for owner in owners:
            scope = self.namespaces[owner]
            if name not in scope.bindings:
                continue
            _, target = scope.lookup(name)
            if isinstance(target, str):
                return target if target == f"{owner}.{name}" else self.canonical(target)
            break
        return None

    def ancestors(self, owner: str | None) -> tuple[str, ...]:
        """Return the known part of the instance method resolution order."""
        if owner is None or owner not in self.bases:
            return ()
        order, _ = self._mro(owner)
        return tuple(base for base in order[1:] if base != OBJECT)

    def _mro(self, owner: str) -> tuple[tuple[str, ...], bool]:
        if owner == OBJECT:
            return (owner,), True
        if owner in self._resolving_mro:
            return (owner,), False
        if owner not in self._mro_cache:
            self._resolving_mro.add(owner)
            self._mro_cache[owner] = self._compute_mro(owner)
            self._resolving_mro.remove(owner)
        return self._mro_cache[owner]

    def _compute_mro(self, owner: str) -> tuple[tuple[str, ...], bool]:
        definition = self.bases.get(owner)
        if definition is None:
            return (owner,), False
        scope, expressions = definition
        if not expressions:
            return (owner, OBJECT), True
        bases: list[str] = []
        for expression in expressions:
            if expression is None:
                return (owner,), False
            binding, value = scope.lookup("object")
            if expression == "object" and (
                "object" not in binding.bindings or value == OBJECT
            ):
                bases.append(OBJECT)
                continue
            parent = self._expression(scope, expression, instance_members=False)
            if parent not in self.bases:
                return (owner,), False
            bases.append(parent)
        paths = [self._mro(base) for base in bases]
        if any(owner in path for path, _ in paths):
            return (owner,), False
        if len(paths) == 1:
            path, complete = paths[0]
            return (owner, *path), complete
        if all(complete for _, complete in paths):
            merged = _merge_mro([*[path for path, _ in paths], tuple(bases)])
            if merged is not None:
                return (owner, *merged), True
        return (owner,), False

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
            return self._member_in(self.ancestors(scope.receiver), node.attr)
        return None

    expression_name = staticmethod(dotted_name)
    named_target = _callee

    def resolve_callee(self, scope: _Scope, node: ast.expr) -> tuple[str | None, str]:
        """Return a call target and how it was resolved, or ``None``."""
        target = self._callee(scope, node)
        if target and target not in self.types.properties:
            return target, "direct"
        if isinstance(node, ast.Attribute):
            receiver = self.types.type_of(scope, Value(node.value))
            if isinstance(receiver, str):
                member = self.canonical(f"{receiver}.{node.attr}")
                if member and member not in self.types.properties:
                    return member, "receiver_type"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and "getattr" not in scope.lookup("getattr")[0].bindings
            and len(node.args) == 2
            and not node.keywords
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value.isidentifier()
        ):
            receiver = self._callee(scope, node.args[0]) or self.types.type_of(
                scope, Value(node.args[0])
            )
            if isinstance(receiver, str):
                return self.canonical(
                    f"{receiver}.{node.args[1].value}"
                ), "literal_getattr"
        if isinstance(node, ast.Name):
            binding_scope, _ = scope.lookup(node.id)
            if node.id not in binding_scope.unknown_values:
                choices = {
                    (
                        self._callee(binding_scope, value.node)
                        if not value.annotation
                        and value.element is None
                        and not value.iterated
                        else None
                    )
                    for value in binding_scope.values.get(node.id, ())
                }
                if len(choices) == 1 and None not in choices:
                    return choices.pop(), "callable_alias"
        if isinstance(node, (ast.Attribute, ast.Name, ast.Subscript)):
            receiver = self.types.type_of(scope, Value(node))
            if isinstance(receiver, str) and receiver in self.namespaces:
                method = self.canonical(f"{receiver}.__call__")
                if method in self.implemented_calls:
                    return method, "callable_instance"
        return None, "unresolved"

    def _callback_arguments(
        self,
        scope: _Scope,
        call: ast.Call,
        callee: Location,
    ) -> list[tuple[str, ast.expr]]:
        signature, positionals, keywords = self.parameters[callee]
        if signature.receiver:
            if not isinstance(call.func, ast.Attribute):
                return []
            receiver = self.types.type_of(scope, Value(call.func.value))
            owner = self._callee(scope, call.func.value)
            if not isinstance(receiver, str) and not (
                signature.class_receiver and owner in self.namespaces
            ):
                return []
            positionals = positionals[1:]
        arguments = []
        if not any(isinstance(value, ast.Starred) for value in call.args):
            arguments.extend(zip(positionals, call.args, strict=False))
        arguments.extend(
            (item.arg, item.value) for item in call.keywords if item.arg in keywords
        )
        return arguments

    def _callback_parameter(self, scope: _Scope, name: str) -> Parameter | None:
        binding, _ = scope.lookup(name)
        if binding.owner is None or binding.owner not in self.parameters:
            return None
        signature, positionals, keywords = self.parameters[binding.owner]
        if (
            binding is signature
            and name not in signature.rebound
            and (name in positionals or name in keywords)
        ):
            return binding.owner, name
        return None

    def _dataclass_post_init(self, owner: str) -> str | None:
        """Return the ``__post_init__`` a generated dataclass ``__init__`` calls.

        The class has no ``__init__`` written in source, its whole method
        resolution order is known, and it or an ancestor is a dataclass whose
        decorator generates ``__init__``; that generated method ends by calling
        ``self.__post_init__()``.
        """
        order, complete = self._mro(owner)
        if not complete or not any(base in self.dataclasses for base in order):
            return None
        return self.canonical(f"{owner}.__post_init__")

    def edges(
        self, definitions: dict[str, list[dict]]
    ) -> tuple[dict[Location, dict[Location, set[int]]], dict[Location, int]]:
        """Return resolved targets and the number of other call sites per definition."""
        self._trace_return_aliases()
        executable: dict[str, Location] = {}
        for symbol, records in definitions.items():
            bodies = [record for record in records if record["role"] == "definition"]
            if len(bodies) == 1:
                executable[symbol] = symbol, bodies[0]["line"]

        outgoing: dict[Location, dict[Location, set[int]]] = {}
        unresolved: dict[Location, int] = {}
        callbacks: dict[Parameter, dict[Location, set[tuple[Location, int]]]] = (
            defaultdict(lambda: defaultdict(set))
        )
        forwarding: dict[Parameter, set[tuple[Parameter, Location, int]]] = defaultdict(
            set
        )
        selectors: dict[Parameter, dict[str, set[tuple[Location, int]]]] = defaultdict(
            lambda: defaultdict(set)
        )
        dispatch_calls: list[tuple[Location, _Scope, ast.Call]] = []
        callback_calls: list[tuple[Location, Parameter, ast.Call]] = []
        for caller, sites in self.call_sites.items():
            targets: dict[Location, set[int]] = defaultdict(set)
            missed = 0
            for scope, node in sites:
                path, evidence = self.resolve_callee(scope, node.func)
                constructor = path in self.namespaces and path not in self.modules
                if constructor:
                    initializer = self.canonical(f"{path}.__init__")
                    if initializer is None and (
                        post_init := self._dataclass_post_init(path)
                    ):
                        initializer, evidence = post_init, "dataclass_post_init"
                    path = initializer
                if path in executable:
                    callee = executable[path]
                    targets[callee].add(node.lineno)
                    self.call_resolution[caller, callee][evidence].add(node.lineno)
                    if node in self.returned_calls:
                        self.delegated_returns.add((caller, callee))
                    if not constructor:
                        for name, value in self._callback_arguments(
                            scope, node, callee
                        ):
                            if (
                                selector := literal_string(scope, value)
                            ) and selector.isidentifier():
                                selectors[callee, name][selector].add(
                                    (caller, node.lineno)
                                )
                            if not isinstance(value, (ast.Name, ast.Attribute)):
                                continue
                            target, _ = self.resolve_callee(scope, value)
                            if target in executable:
                                callbacks[callee, name][executable[target]].add(
                                    (caller, node.lineno)
                                )
                            elif isinstance(value, ast.Name) and (
                                parameter := self._callback_parameter(scope, value.id)
                            ):
                                forwarding[parameter].add(
                                    ((callee, name), caller, node.lineno)
                                )
                    continue
                if isinstance(node.func, ast.Name) and (
                    parameter := self._callback_parameter(scope, node.func.id)
                ):
                    callback_calls.append((caller, parameter, node))
                elif isinstance(node.func, ast.Subscript | ast.Call):
                    dispatch_calls.append((caller, scope, node))
                missed += 1
            if targets:
                outgoing[caller] = dict(targets)
            if missed:
                unresolved[caller] = missed
        discovered = deque(
            (parameter, target)
            for parameter, targets in callbacks.items()
            for target in targets
        )
        while discovered:
            source, target = discovered.popleft()
            for destination, origin, line in forwarding[source]:
                if target not in callbacks[destination]:
                    discovered.append((destination, target))
                callbacks[destination][target].add((origin, line))
        for caller, parameter, call in callback_calls:
            possible_targets = callbacks.get(parameter)
            if not possible_targets:
                continue
            unresolved[caller] -= 1
            for callee, origins in possible_targets.items():
                outgoing.setdefault(caller, {}).setdefault(callee, set()).add(
                    call.lineno
                )
                self.call_resolution[caller, callee]["callback_argument"].add(
                    call.lineno
                )
                self.callback_origins[caller, callee].update(
                    (origin, site, parameter) for origin, site in origins
                )
        self._dispatch_edges(
            executable, selectors, forwarding, dispatch_calls, outgoing, unresolved
        )
        self._property_edges(definitions, outgoing)
        self._protocol_edges(executable, outgoing)
        return outgoing, unresolved

    def _dispatch_edges(
        self,
        executable: dict[str, Location],
        selectors: dict[Parameter, dict[str, set[tuple[Location, int]]]],
        forwarding: dict[Parameter, set[tuple[Parameter, Location, int]]],
        calls: list[tuple[Location, _Scope, ast.Call]],
        outgoing: dict[Location, dict[Location, set[int]]],
        unresolved: dict[Location, int],
    ) -> None:
        work = deque(
            (parameter, key) for parameter, keys in selectors.items() for key in keys
        )
        while work:
            parameter, key = work.popleft()
            for destination, origin, site in forwarding[parameter]:
                if key not in selectors[destination]:
                    work.append((destination, key))
                selectors[destination][key].add((origin, site))
        descendants: dict[str, set[str]] = defaultdict(set)
        for owner in self.bases:
            for base in self.ancestors(owner):
                descendants[base].add(owner)
        for caller, scope, call in calls:
            selected = self._dispatch_targets(scope, call.func, selectors, descendants)
            attached = False
            for evidence, key, symbol in selected:
                if symbol not in executable:
                    continue
                callee = executable[symbol]
                if not _has_implementation(self.bodies[callee]):
                    continue
                attached = True
                outgoing.setdefault(caller, {}).setdefault(callee, set()).add(
                    call.lineno
                )
                self.call_resolution[caller, callee][evidence].add(call.lineno)
                self.dispatch_selectors[caller, callee].add((call.lineno, key))
                if evidence == "named_dispatch" and isinstance(call.func, ast.Call):
                    attribute = call.func.args[1]
                    if isinstance(attribute, ast.Name) and (
                        parameter := self._callback_parameter(scope, attribute.id)
                    ):
                        self.dispatch_origins[caller, callee].update(
                            (call.lineno, key, origin, site, parameter)
                            for origin, site in selectors[parameter].get(key, ())
                        )
            if attached:
                unresolved[caller] -= 1

    def _dispatch_targets(
        self,
        scope: _Scope,
        expression: ast.expr,
        selectors: dict[Parameter, dict[str, set[tuple[Location, int]]]],
        descendants: dict[str, set[str]],
    ) -> list[tuple[str, str, str]]:
        if isinstance(expression, ast.Subscript):
            return [
                ("mapping_dispatch", key, target)
                for binding, key, value in literal_mapping(scope, expression)
                if (
                    target := self.resolve_callee(binding, callback_expression(value))[
                        0
                    ]
                )
            ]
        if not (
            isinstance(expression, ast.Call)
            and isinstance(expression.func, ast.Name)
            and expression.func.id == "getattr"
            and "getattr" not in scope.lookup("getattr")[0].bindings
            and len(expression.args) == 2
            and not expression.keywords
        ):
            return []
        receiver, attribute = expression.args
        key = literal_string(scope, attribute)
        if key and key.isidentifier():
            keys = {key}
        elif isinstance(attribute, ast.Name) and (
            parameter := self._callback_parameter(scope, attribute.id)
        ):
            keys = set(selectors.get(parameter, ()))
        else:
            return []
        owner = self._callee(scope, receiver) or self.types.type_of(
            scope, Value(receiver)
        )
        if not isinstance(owner, str) or owner not in self.namespaces:
            return []
        return [
            ("named_dispatch", key, target)
            for key in sorted(keys)
            if self.canonical(f"{owner}.{key}")
            for candidate in [owner, *sorted(descendants[owner])]
            if (target := self.canonical(f"{candidate}.{key}"))
        ]

    def _trace_return_aliases(self) -> None:
        for scope, name in self.returned_names:
            node: ast.expr = name
            visited = set()
            while isinstance(node, ast.Name) and node.id not in visited:
                binding, _ = scope.lookup(node.id)
                values = binding.values.get(node.id, ())
                if (
                    binding.owner != scope.owner
                    or len(values) != 1
                    or node.id in binding.unknown_values
                ):
                    break
                value = values[0]
                if value.annotation or value.element is not None or value.iterated:
                    break
                visited.add(node.id)
                node = value.node
            if isinstance(node, (ast.Call, ast.Attribute)):
                self.returned_calls.add(node)

    def _protocol_edges(
        self,
        executable: dict[str, Location],
        outgoing: dict[Location, dict[Location, set[int]]],
    ) -> None:
        # The built-in forms are ordinary AST calls. Check name shadowing only
        # after all of each function's lexical bindings have been collected.
        for caller, calls in self.call_sites.items():
            for scope, call in calls:
                if not isinstance(call.func, ast.Name) or not call.args:
                    continue
                name = call.func.id
                binding, imported = scope.lookup(name)
                if isinstance(imported, str) and imported.startswith("builtins."):
                    name = imported.split(".", 1)[1]
                elif name in binding.bindings:
                    continue
                methods = BUILTINS.get(name, ())
                if name in BUILTIN_ITERABLES and len(call.args) == 1:
                    methods = ("__iter__",)
                if (
                    methods
                    and not isinstance(call.args[0], ast.Starred)
                    and (
                        len(call.args) == 1
                        or name in {"next", "round"}
                        and len(call.args) == 2
                    )
                ):
                    self.protocol_sites[caller].append(
                        (
                            scope,
                            ProtocolSite(
                                call.args[0], methods, call.lineno, "builtin_protocol"
                            ),
                        )
                    )
        for caller, sites in self.protocol_sites.items():
            for scope, site in sites:
                receiver = self.types.type_of(scope, Value(site.receiver))
                if not isinstance(receiver, str) or receiver not in self.namespaces:
                    continue
                if (
                    site.left_operand is not None
                    and self.types.type_of(scope, Value(site.left_operand)) == receiver
                ):
                    continue
                for method in site.methods:
                    symbol = self.canonical(f"{receiver}.{method}")
                    if symbol not in executable:
                        continue
                    callee = executable[symbol]
                    if not _has_implementation(self.bodies[callee]):
                        break
                    outgoing.setdefault(caller, {}).setdefault(callee, set()).add(
                        site.line
                    )
                    self.call_resolution[caller, callee][site.resolution].add(site.line)
                    break

    def _property_edges(
        self,
        definitions: dict[str, list[dict]],
        outgoing: dict[Location, dict[Location, set[int]]],
    ) -> None:
        accessors: dict[tuple[str, str], Location] = {}
        by_attribute = set()
        for symbol, records in definitions.items():
            for role in ("getter", "setter", "deleter"):
                lines = [record["line"] for record in records if record["role"] == role]
                if len(lines) == 1:
                    accessors[symbol, role] = symbol, lines[0]
                    by_attribute.add((symbol.rsplit(".", 1)[-1], role))
        for caller, sites in self.attribute_sites.items():
            for scope, node, role in sites:
                if (node.attr, role) not in by_attribute:
                    continue
                receiver = self.types.type_of(scope, Value(node.value))
                if not isinstance(receiver, str) or receiver not in self.namespaces:
                    continue
                symbol = self.canonical(f"{receiver}.{node.attr}")
                callee = accessors.get((symbol, role))
                if callee is None:
                    continue
                outgoing.setdefault(caller, {}).setdefault(callee, set()).add(
                    node.lineno
                )
                self.call_resolution[caller, callee][f"property_{role}"].add(
                    node.lineno
                )
                if role == "getter" and node in self.returned_calls:
                    self.delegated_returns.add((caller, callee))
