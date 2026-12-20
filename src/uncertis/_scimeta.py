"""Metadata-only decorators: the vendorable shim of integration mode M1.

Executable specification, not the SDK. A project may copy this single file
(as ``_scimeta.py``) to annotate methods without a runtime dependency.
Decorators return the *same* callable; nothing is wrapped, imported, read
from disk or sent over the network. See provenance/01_citations.md.

Trust boundary: ``metadata_of`` returns an independent copy, but the
``_scimeta`` attribute itself is ordinary Python state and any code in the
process can overwrite it. Runtime metadata is a convenience for introspection,
never evidence; the authoritative record is the static catalog built from source.

Type checking: mypy (2.1) types a method decorated with a call such as
``@source(...)`` only when it reaches the method. Calling a class whose
decorated ``__init__`` comes later in the module therefore gives ``Any``, and
a comparison method whose decorated reflection comes later cannot be checked
(``has-type``). mypy 2.5 no longer has the second problem. The callers
annotate such results, and those comparison methods carry
``# type: ignore[has-type, unused-ignore]``, which every supported mypy
accepts: 2.1 needs the ignore, and 2.5 would report it as unused without the
``unused-ignore`` code.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

ATTR = "_scimeta"
PROTOCOL_VERSION = "1.1"

# The shim defines the decorators themselves, so these infrastructure
# declarations are read statically without importing the shim into itself.
_SCIMETA_INFRASTRUCTURE = {
    "equation": "Attach a registry identifier to a callable.",
    "infrastructure": "Declare a non-computational public helper.",
    "metadata_of": "Copy metadata for introspection.",
    "scientific_method": "Attach method identity and operation metadata.",
    "source": "Attach bibliographic source metadata.",
}

REVIEW_STATUSES = frozenset(
    {"pending", "locator_checked", "equation_read", "mapping_reviewed", "disputed"}
)
RELATIONS = frozenset(
    {"implements", "approximates", "adapts", "uses_constants", "background"}
)

SourceLink = tuple[str, str | None, str, str, str]


def _meta(fn: Callable[..., Any]) -> dict[str, Any]:
    """Read the callable's existing metadata or create the empty record.

    References:
        [REF-PYTHON-DATAMODEL].

    """
    current = getattr(fn, ATTR, None)
    if current is None:
        return {
            "protocol": PROTOCOL_VERSION,
            "method": None,
            "sources": (),
            "infrastructure": None,
        }
    return dict(current)


def _store(fn: F, meta: dict[str, Any]) -> F:
    """Attach the metadata and return the same callable.

    References:
        [REF-PYTHON-DATAMODEL].

    """
    try:
        setattr(fn, ATTR, meta)
    except (AttributeError, TypeError) as exc:
        raise TypeError(
            f"cannot attach metadata to {fn!r}; "
            "declare it in a sidecar manifest (mode M0)"
        ) from exc
    return fn


def _nonempty(name: str, value: str) -> str:
    """Validate and normalize one declaration string.

    References:
        [REF-PYTHON-DATAMODEL].

    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def source(
    reference_id: str,
    *,
    where: str | None,
    review: str = "pending",
    relation: str = "implements",
    note: str = "",
) -> Callable[[F], F]:
    """Link a callable to a reference. Repeatable; order-independent.

    References:
        [REF-PYTHON-DATAMODEL].

    """
    reference_id = _nonempty("reference_id", reference_id)
    if where is not None:
        where = _nonempty("where", where)
    if review not in REVIEW_STATUSES:
        raise ValueError(f"invalid review status: {review!r}")
    if relation not in RELATIONS:
        raise ValueError(f"invalid relation: {relation!r}")
    if where is None and review != "pending":
        raise ValueError("a link without a locator can only be 'pending'")
    link: SourceLink = (reference_id, where, review, relation, note)

    def decorate(fn: F) -> F:
        """Add the declaration to the callable without wrapping it.

        References:
            [REF-PYTHON-DATAMODEL].

        """
        meta = _meta(fn)
        if meta["infrastructure"] is not None:
            raise ValueError("an infrastructure exemption cannot carry sources")
        links: tuple[SourceLink, ...] = meta["sources"]
        for other in links:
            if other == link:
                return fn  # exact duplicate is idempotent
            if other[:2] == link[:2]:
                raise ValueError(f"conflicting links for {reference_id!r} at {where!r}")
        meta["sources"] = tuple(sorted((*links, link), key=repr))
        return _store(fn, meta)

    return decorate


def equation(equation_id: str) -> Callable[[F], F]:
    """Link a callable to an existing equation-registry record.

    References:
        [REF-PYTHON-DATAMODEL].

    """
    equation_id = _nonempty("equation_id", equation_id)

    def decorate(fn: F) -> F:
        """Attach the equation ID to the callable.

        References:
            [REF-PYTHON-DATAMODEL].

        """
        meta = _meta(fn)
        if meta["infrastructure"] is not None:
            raise ValueError("an infrastructure exemption cannot carry equations")
        meta["equations"] = tuple(sorted({*meta.get("equations", ()), equation_id}))
        return _store(fn, meta)

    return decorate


def scientific_method(
    method_id: str, *, operation: str, **spec: Any
) -> Callable[[F], F]:
    """Declare the method identity. Exactly one per callable.

    References:
        [REF-PYTHON-DATAMODEL].

    """
    method_id = _nonempty("method_id", method_id)
    operation = _nonempty("operation", operation)

    def decorate(fn: F) -> F:
        """Add the declaration to the callable without wrapping it.

        References:
            [REF-PYTHON-DATAMODEL].

        """
        meta = _meta(fn)
        if meta["method"] is not None:
            raise ValueError("a callable declares exactly one method_id")
        if meta["infrastructure"] is not None:
            raise ValueError(
                "an infrastructure exemption cannot be a scientific method"
            )
        meta["method"] = {
            "method_id": method_id,
            "operation": operation,
            **deepcopy(spec),
        }
        return _store(fn, meta)

    return decorate


def infrastructure(reason: str) -> Callable[[F], F]:
    """Exempt a public symbol that performs no scientific computation.

    References:
        [REF-PYTHON-DATAMODEL].

    """
    reason = _nonempty("reason", reason)

    def decorate(fn: F) -> F:
        """Add the declaration to the callable without wrapping it.

        References:
            [REF-PYTHON-DATAMODEL].

        """
        meta = _meta(fn)
        if meta["method"] is not None or meta["sources"] or meta.get("equations"):
            raise ValueError("a scientific method cannot be exempted as infrastructure")
        meta["infrastructure"] = reason
        return _store(fn, meta)

    return decorate


def metadata_of(fn: Callable[..., Any]) -> dict[str, Any] | None:
    """Return an independent deep copy of the attached metadata, or None.

    References:
        [REF-PYTHON-DATAMODEL].

    """
    current = getattr(fn, ATTR, None)
    return None if current is None else deepcopy(current)
