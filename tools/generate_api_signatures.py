"""Generate ``docs/api-signatures.json``, the public signature snapshot.

For every name in the ``__all__`` of every package (and of the public
subpackages such as ``inference.survival``) the snapshot records the kind
(class, function, module, constant), the stability label that applies to the
name, and for classes and functions the call signature rendered as text.
Run from the repository root::

    PYTHONPATH=src python tools/generate_api_signatures.py

``tests/test_release_evidence.py`` fails when a stable or provisional entry no
longer matches the code, so a signature change has to be committed together
with the regenerated file. Entries of experimental packages and modules are
recorded as well, but adding, changing or removing one does not fail a test;
the file is refreshed the next time it is regenerated. A name defined in a
module that ``MODULE_STABILITY`` labels experimental is experimental even
when its package is not.

The rendering does not depend on the Python version or the platform:

- Parameter names, kinds (positional-only, keyword-only, ``*args``,
  ``**kwargs``) and the presence of a default are recorded. Annotations are
  not, because the text of an annotation differs between interpreter
  versions.
- A default is written as its ``repr`` when it is ``None``, a ``bool``, an
  ``int``, a ``str``, a ``bytes``, an ``Ellipsis`` or a tuple, list,
  frozenset or dict of such values. A ``float`` is written with ten
  significant digits (``format(x, ".10g")``, ``.0`` appended to an integral
  value): a default such as ``erf(1/sqrt(2))`` is evaluated when the module
  is imported and differs in the last bit between C libraries, so a
  shortest-repr rendering would differ between Windows and Linux. A change
  of a float default below that resolution is therefore not detected. A
  member of an enumeration is written ``Type.NAME``. Every other default is
  written ``<TypeName>``, because the ``repr`` of an arbitrary object can
  carry a memory address or a version-dependent form.
- The signature of an enumeration class is written ``(value)``: Python 3.11
  and 3.12 report different parameter lists for the same ``Enum`` class.
- A callable wrapped by ``functools.cache`` or ``lru_cache`` is recorded as
  a function with the signature of the wrapped function.

Not detected: the value behind an object default (only its type name is
recorded, for example ``<GaussianProcessRegularization>``, and the marker of a
dataclass default factory), the value of a constant (only its type), a float
default below ten significant digits, methods and attributes of classes,
annotations, and behaviour behind an unchanged signature. The text was
checked on Python 3.11 to 3.13; Python 3.14 is untested, and a constant that
holds a ``typing`` alias records a private class name that may differ there.

References:
    [REF-PROBSTAT-API].

"""

from __future__ import annotations

import argparse
import enum
import importlib
import importlib.util
import inspect
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "api-signatures.json"
SCHEMA = 1


def _load_reference_generator() -> ModuleType:
    """Import ``tools/generate_api_reference.py`` for its listing helpers.

    Returns:
        The imported module; its package grouping, kind labelling and
        public-module discovery are reused so that both generated files
        always cover the same names.

    References:
        Project documentation tooling [REF-PROBSTAT-API]. No mathematical
        equation is evaluated.

    """
    path = Path(__file__).resolve().with_name("generate_api_reference.py")
    spec = importlib.util.spec_from_file_location("generate_api_reference", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_default(value: object) -> str:
    """Return a platform-independent text for a default value.

    Args:
        value: The default of a parameter.

    Returns:
        ``repr(value)`` for the literal types listed in the module
        docstring, ``Type.NAME`` for an enumeration member and
        ``<TypeName>`` for every other object.

    References:
        Project API policy [REF-PROBSTAT-API]. No mathematical equation is
        evaluated.

    """
    if value is None or value is Ellipsis:
        return repr(value)
    if isinstance(value, bool | int | str | bytes):
        if isinstance(value, enum.Enum):
            return f"{type(value).__name__}.{value.name}"
        return repr(value)
    if isinstance(value, float):
        text = format(value, ".10g")
        return text + ".0" if text.lstrip("-").isdigit() else text
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, tuple | list | frozenset):
        if isinstance(value, frozenset):
            parts = sorted(render_default(item) for item in value)
        else:
            parts = [render_default(item) for item in value]
        inner = ", ".join(parts)
        if isinstance(value, tuple):
            return f"({inner},)" if len(parts) == 1 else f"({inner})"
        if isinstance(value, list):
            return f"[{inner}]"
        return f"frozenset({{{inner}}})"
    if isinstance(value, dict):
        items = ", ".join(
            f"{render_default(key)}: {render_default(item)}"
            for key, item in value.items()
        )
        return f"{{{items}}}"
    return f"<{type(value).__name__}>"


def render_signature(signature: inspect.Signature) -> str:
    """Return the signature as text without annotations.

    Args:
        signature: Result of :func:`inspect.signature`.

    Returns:
        A string such as ``"(a, b=0.5, /, *args, c=None, **kw)"``: names in
        order, ``/`` and ``*`` markers where Python requires them, ``=`` and
        the rendered default for each parameter that has one.

    References:
        Project API policy [REF-PROBSTAT-API]. No
        mathematical equation is evaluated.

    """
    parts: list[str] = []
    seen_positional_only = False
    seen_keyword_only_marker = False
    parameters = list(signature.parameters.values())
    for index, parameter in enumerate(parameters):
        kind = parameter.kind
        if seen_positional_only and kind is not inspect.Parameter.POSITIONAL_ONLY:
            parts.append("/")
            seen_positional_only = False
        if kind is inspect.Parameter.POSITIONAL_ONLY:
            seen_positional_only = True
        if kind is inspect.Parameter.KEYWORD_ONLY and not seen_keyword_only_marker:
            seen_keyword_only_marker = True
            if not any(
                p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters[:index]
            ):
                parts.append("*")
        text = parameter.name
        if kind is inspect.Parameter.VAR_POSITIONAL:
            text = "*" + text
            seen_keyword_only_marker = True
        elif kind is inspect.Parameter.VAR_KEYWORD:
            text = "**" + text
        if parameter.default is not inspect.Parameter.empty:
            text += "=" + render_default(parameter.default)
        parts.append(text)
    if seen_positional_only:
        parts.append("/")
    return "(" + ", ".join(parts) + ")"


def describe(value: object, kind: str) -> dict[str, Any]:
    """Return the snapshot fields of one public object.

    Args:
        value: The exported object.
        kind: Its kind label (``class``, ``function``, ``module``,
            ``constant``). A constant that is a cached function (it has a
            ``__wrapped__`` function) is recorded as a function.

    Returns:
        ``{"kind": kind}`` plus ``"signature"`` for a class or function (the
        text ``"unavailable"`` when :mod:`inspect` cannot provide one) or
        ``"type"`` for a constant.

    References:
        Project API policy [REF-PROBSTAT-API]. No mathematical equation is
        evaluated.

    """
    if kind == "constant" and callable(value) and hasattr(value, "__wrapped__"):
        unwrapped = inspect.unwrap(value)
        if inspect.isfunction(unwrapped):
            kind, value = "function", unwrapped
    entry: dict[str, Any] = {"kind": kind}
    if inspect.isclass(value) and issubclass(value, enum.Enum):
        entry["signature"] = "(value)"
    elif kind in ("class", "function"):
        try:
            entry["signature"] = render_signature(inspect.signature(value))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            entry["signature"] = "unavailable"
    elif kind == "constant":
        entry["type"] = type(value).__name__
    return entry


def build_snapshot() -> dict[str, Any]:
    """Return the public signature snapshot of the installed ``probstat``.

    Returns:
        A dictionary with the schema number, the count of public names and
        ``modules``: for each public module (dotted name) a mapping from
        exported name to ``kind``, ``stability`` and ``signature`` or
        ``type``. Names are sorted case-insensitively as in the API
        reference.

    Raises:
        ValueError: If a package is missing from, or listed twice in, the
            grouping of the API reference generator, or has no stability
            label.

    References:
        Project API policy [REF-PROBSTAT-API]. No mathematical equation is
        evaluated.

    """
    import pkgutil

    import probstat
    from probstat.foundations.stability import PACKAGE_STABILITY

    reference = _load_reference_generator()
    packages = sorted(
        info.name
        for info in pkgutil.iter_modules(probstat.__path__)
        if info.ispkg and not info.name.startswith("_")
    )
    grouped = [name for _, _, names in reference.GROUPS for name in names]
    if sorted(grouped) != packages:
        missing = sorted(set(packages) - set(grouped))
        extra = sorted(set(grouped) - set(packages))
        raise ValueError(f"GROUPS out of date: missing {missing}, unknown {extra}")
    unlabelled = sorted(set(packages) - set(PACKAGE_STABILITY))
    if unlabelled:
        raise ValueError(f"packages without a stability label: {unlabelled}")
    modules: dict[str, dict[str, Any]] = {}
    total = 0
    for name in sorted(grouped):
        for module in reference._public_modules(name):
            dotted = module.__name__
            label = PACKAGE_STABILITY[dotted.split(".")[1]]
            overrides = reference._module_labels(dotted, label)
            entries: dict[str, Any] = {}
            for item in sorted(module.__all__, key=str.lower):
                value = getattr(module, item)
                entry = describe(value, reference._kind(value))
                entry["stability"] = overrides.get(item, label)
                entries[item] = entry
            total += len(entries)
            modules[dotted] = entries
    return {"schema": SCHEMA, "public_names": total, "modules": modules}


def render(snapshot: dict[str, Any] | None = None) -> str:
    """Return the JSON text of the snapshot (one line per name, LF line ends).

    Args:
        snapshot: A snapshot from :func:`build_snapshot`; built when omitted.

    Returns:
        JSON with sorted keys, one exported name per line so that a change of
        one signature is a one-line change in a diff, and a final newline.

    References:
        Project API policy [REF-PROBSTAT-API]. No mathematical equation is
        evaluated.

    """
    data = build_snapshot() if snapshot is None else snapshot
    lines = ["{", ' "modules": {']
    modules = data["modules"]
    for index, dotted in enumerate(sorted(modules)):
        lines.append(f"  {json.dumps(dotted)}: {{")
        names = sorted(modules[dotted])
        for position, name in enumerate(names):
            entry = json.dumps(modules[dotted][name], sort_keys=True)
            comma = "," if position + 1 < len(names) else ""
            lines.append(f"   {json.dumps(name)}: {entry}{comma}")
        lines.append("  }" + ("," if index + 1 < len(modules) else ""))
    lines.append(" },")
    lines.append(f' "public_names": {int(data["public_names"])},')
    lines.append(f' "schema": {int(data["schema"])}')
    lines.append("}")
    return "\n".join(lines) + "\n"


DEPRECATION_RULE = (
    "A stable name is removed, renamed or changed only after a deprecation "
    "period of at least one minor release: keep the old name working, wrap "
    "it with probstat.foundations.deprecated(since=..., removal=..., "
    "alternative=...) and record the change in CHANGELOG.md (CONTRIBUTING.md "
    "section 2, ADR-0048). A provisional name is deprecated first wherever a "
    "shim is practical."
)
REGENERATE = "PYTHONPATH=src python tools/generate_api_signatures.py"


def compare_snapshots(
    committed: Mapping[str, Any], fresh: Mapping[str, Any]
) -> list[str]:
    """List the differences between two snapshots that must not go unrecorded.

    A name is compared when it is stable or provisional in either snapshot.
    A name that is experimental in both snapshots, and a module whose names
    are all experimental, may change without a difference being reported:
    experimental names carry no compatibility promise (ADR-0048).

    Args:
        committed: The snapshot stored in ``docs/api-signatures.json``.
        fresh: A snapshot of the code, from :func:`build_snapshot`.

    Returns:
        One message per removed, added or changed name (empty when the two
        agree). A removal or change of a stable or provisional name cites the
        deprecation rule; an addition or a change of label asks for the
        snapshot to be regenerated.

    References:
        Project API policy [REF-PROBSTAT-API]. No mathematical equation is
        evaluated.

    """
    old: Mapping[str, Any] = committed["modules"]
    new: Mapping[str, Any] = fresh["modules"]
    problems: list[str] = []
    for module in sorted(set(old) | set(new)):
        before: Mapping[str, Any] = old.get(module, {})
        after: Mapping[str, Any] = new.get(module, {})
        for name in sorted(set(before) | set(after)):
            a: Mapping[str, Any] | None = before.get(name)
            b: Mapping[str, Any] | None = after.get(name)
            labels = {entry["stability"] for entry in (a, b) if entry is not None}
            if labels <= {"experimental"}:
                continue
            where = f"{module}.{name}"
            if a is None and b is None:
                continue
            if a is not None and b is None:
                problems.append(
                    f"{where} ({a['stability']}) is no longer exported. "
                    f"{DEPRECATION_RULE} If the removal is intended and "
                    f"recorded, regenerate with: {REGENERATE}"
                )
            elif a is None and b is not None:
                problems.append(
                    f"{where} ({b['stability']}) is new and not in the "
                    f"snapshot; regenerate with: {REGENERATE}"
                )
            elif a is None or b is None:
                continue
            elif a["stability"] != b["stability"]:
                problems.append(
                    f"{where} changed its stability label from {a['stability']} "
                    f"to {b['stability']}; regenerate with: {REGENERATE}"
                )
            elif a != b:
                problems.append(
                    f"{where} ({a['stability']}) changed from "
                    f"{a.get('signature', a.get('type', a['kind']))} to "
                    f"{b.get('signature', b.get('type', b['kind']))}. "
                    f"{DEPRECATION_RULE} If the change is intended and "
                    f"recorded, regenerate with: {REGENERATE}"
                )
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``docs/api-signatures.json``, or with ``--check`` compare it.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` when omitted.

    Returns:
        0 on success; with ``--check`` 1 when :func:`compare_snapshots`
        reports a difference.

    References:
        Project API policy [REF-PROBSTAT-API]. No mathematical equation is
        evaluated.

    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare the committed file with the code instead of writing it",
    )
    args = parser.parse_args(argv)
    if args.check:
        committed = json.loads(TARGET.read_text(encoding="utf-8"))
        problems = compare_snapshots(committed, build_snapshot())
        for problem in problems:
            print(problem)
        return 1 if problems else 0
    TARGET.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
