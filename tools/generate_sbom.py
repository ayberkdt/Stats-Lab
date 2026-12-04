"""Write a software bill of materials for the package, offline and reproducibly.

The record follows the CycloneDX 1.6 JSON field names (``bomFormat``,
``specVersion``, ``version``, ``metadata``, ``components``, ``dependencies``;
a component has ``type``, ``name``, ``version``, ``bom-ref``, ``purl``,
``scope``, ``licenses``, ``hashes`` and ``properties``). It was written from
the published CycloneDX 1.6 JSON schema, and it is not validated against that
schema by this tool.

What it lists, all read from ``pyproject.toml``:

* the package itself, as ``metadata.component``;
* each runtime dependency (``project.dependencies``) as a component with scope
  ``required`` that the package depends on (none while the core is standard
  library only);
* each requirement of each optional extra (``project.optional-dependencies``)
  as a component with scope ``optional``, which the package does not depend
  on. CycloneDX ``version`` holds one version identifier, so the version
  constraint of a requirement is recorded in the property
  ``probstat:version-constraint`` and the extra in ``probstat:extra``;
* when the paths of a built wheel and sdist are given, one component of type
  ``file`` for each, named by its base file name and carrying its SHA-256.

The output is a function of ``pyproject.toml`` and of the bytes of the given
files. There is no serial number and no time stamp unless ``--timestamp`` is
passed (the text is then that of the caller), keys are sorted, components are
sorted by ``bom-ref`` and the file ends with one LF. The tool does not use the
network, does not import ``probstat`` and records no path, user name or host
name.

Not covered: vulnerability scanning, lock files and transitive dependencies of
the optional extras, signing and provenance attestation. A digest shows that
bytes are unchanged, not who produced them.

Usage::

    python tools/generate_sbom.py --wheel dist/x.whl --sdist dist/x.tar.gz
    python tools/generate_sbom.py --check docs/sbom.cdx.json
    python tools/generate_sbom.py --out docs/sbom.cdx.json

References:
    [REF-CYCLONEDX-BOM-1-6], [REF-NIST-FIPS-180-4], [REF-PYPA-CORE-METADATA].

"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SPEC_VERSION = "1.6"
STORED = Path("docs") / "sbom.cdx.json"
_REQUIREMENT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[(?P<extras>[^\]]*)\])?\s*(?P<spec>[^;]*?)\s*(?:;\s*(?P<marker>.*))?$"
)
_CLAUSE = re.compile(r"^(?:~=|===|==|!=|<=|>=|<|>)\s*[A-Za-z0-9.*+!_-]+$")


def normalise_name(name: str) -> str:
    """Return a project name in its normalised form (lower case, ``-``).

    Args:
        name: Project name as written in ``pyproject.toml``.

    Returns:
        ``name`` in lower case with each run of ``-``, ``_`` and ``.``
        replaced by one ``-``.

    References:
        [REF-PYPA-CORE-METADATA]. No mathematical equation is evaluated.

    """
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirement(text: str) -> dict[str, str]:
    """Split one requirement string into name, constraint and marker.

    Only the simple forms the project uses are accepted: a name, optional
    extras in brackets, a comma-separated list of comparison clauses and an
    optional environment marker (kept as text, not evaluated). A URL
    requirement or any other form is refused.

    Args:
        text: A requirement such as ``"numpy>=1.26"``.

    Returns:
        ``name`` (as written), ``constraint`` (clauses without spaces, may
        be empty) and ``marker`` (text, may be empty).

    Raises:
        ValueError: If the text is not of the accepted form.

    References:
        [REF-PYPA-CORE-METADATA]. No mathematical equation is evaluated.

    """
    found = _REQUIREMENT.match(text)
    if found is None:
        raise ValueError(f"cannot read the requirement {text!r}")
    spec = found.group("spec").strip()
    if spec.startswith("(") and spec.endswith(")"):
        spec = spec[1:-1].strip()
    clauses = [c.strip() for c in spec.split(",")] if spec else []
    if not all(_CLAUSE.match(c) for c in clauses):
        raise ValueError(f"unsupported requirement form {text!r}")
    return {
        "name": found.group("name"),
        "constraint": ",".join(re.sub(r"\s+", "", c) for c in clauses),
        "marker": (found.group("marker") or "").strip(),
    }


def sha256_hex(path: Path) -> str:
    """Return the SHA-256 digest of a file's bytes as lower-case hex.

    Args:
        path: File to read.

    Returns:
        The 64-character hexadecimal digest.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _property(name: str, value: str) -> dict[str, str]:
    """Return a CycloneDX property record.

    References:
        [REF-CYCLONEDX-BOM-1-6]. No mathematical equation is evaluated.

    """
    return {"name": name, "value": value}


def _requirement_component(text: str, scope: str, extra: str | None) -> dict[str, Any]:
    """Return the component record of one requirement string.

    References:
        [REF-CYCLONEDX-BOM-1-6]. No mathematical equation is evaluated.

    """
    parsed = parse_requirement(text)
    norm = normalise_name(parsed["name"])
    where = "runtime" if extra is None else f"extra:{extra}"
    properties = [_property("probstat:declared", text.strip())]
    if parsed["constraint"]:
        properties.append(
            _property("probstat:version-constraint", parsed["constraint"])
        )
    if extra is not None:
        properties.append(_property("probstat:extra", extra))
    if parsed["marker"]:
        properties.append(_property("probstat:marker", parsed["marker"]))
    return {
        "bom-ref": f"dependency:{where}:{norm}",
        "name": norm,
        "properties": sorted(properties, key=lambda p: p["name"]),
        "purl": f"pkg:pypi/{norm}",
        "scope": scope,
        "type": "library",
    }


def _artifact_component(path: Path, version: str, kind: str) -> dict[str, Any]:
    """Return the ``file`` component of a built artifact.

    Raises:
        FileNotFoundError: If ``path`` is not an existing regular file.
        ValueError: If the base file name does not contain ``version``.

    References:
        [REF-CYCLONEDX-BOM-1-6], [REF-NIST-FIPS-180-4]. No mathematical
        equation is evaluated.

    """
    if not path.is_file():
        raise FileNotFoundError(f"the {kind} path is not a file: {path.name!r}")
    if version not in path.name:
        raise ValueError(
            f"the {kind} file name {path.name!r} does not contain the package "
            f"version {version!r}"
        )
    return {
        "bom-ref": f"file:{path.name}",
        "hashes": [{"alg": "SHA-256", "content": sha256_hex(path)}],
        "name": path.name,
        "properties": [_property("probstat:artifact-kind", kind)],
        "type": "file",
    }


def build_sbom(
    root: Path = ROOT,
    *,
    wheel: Path | None = None,
    sdist: Path | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Build the bill of materials from ``pyproject.toml`` and built artifacts.

    Args:
        root: Repository root holding ``pyproject.toml``.
        wheel: Path of the built wheel, or ``None``.
        sdist: Path of the built sdist, or ``None``.
        timestamp: Text to record as ``metadata.timestamp``; omitted when
            ``None``.

    Returns:
        A JSON-serialisable dictionary with the CycloneDX 1.6 keys
        ``bomFormat``, ``specVersion``, ``version``, ``metadata``,
        ``components`` and ``dependencies``.

    Raises:
        FileNotFoundError: If an artifact path is not an existing file.
        ValueError: If a requirement or an artifact name cannot be read.

    References:
        [REF-CYCLONEDX-BOM-1-6], [REF-NIST-FIPS-180-4]. No mathematical
        equation is evaluated.

    """
    with (root / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    name = normalise_name(project["name"])
    version = str(project["version"])
    ref = f"pkg:pypi/{name}@{version}"
    own: dict[str, Any] = {
        "bom-ref": ref,
        "description": project.get("description", ""),
        "name": project["name"],
        "properties": [
            _property("probstat:requires-python", project.get("requires-python", ""))
        ],
        "purl": ref,
        "type": "library",
        "version": version,
    }
    if "license" in project and isinstance(project["license"], str):
        own["licenses"] = [{"license": {"id": project["license"]}}]
    components = [
        _requirement_component(text, "required", None)
        for text in project.get("dependencies", [])
    ]
    for extra, texts in sorted(project.get("optional-dependencies", {}).items()):
        components += [_requirement_component(t, "optional", extra) for t in texts]
    if wheel is not None:
        components.append(_artifact_component(wheel, version, "wheel"))
    if sdist is not None:
        components.append(_artifact_component(sdist, version, "sdist"))
    components.sort(key=lambda c: str(c["bom-ref"]))
    refs = [c["bom-ref"] for c in components]
    if len(set(refs)) != len(refs):
        raise ValueError("two components have the same bom-ref")
    required = [c["bom-ref"] for c in components if c.get("scope") == "required"]
    metadata: dict[str, Any] = {"component": own}
    if timestamp is not None:
        metadata["timestamp"] = timestamp
    return {
        "bomFormat": "CycloneDX",
        "components": components,
        "dependencies": [{"dependsOn": required, "ref": ref}],
        "metadata": metadata,
        "specVersion": SPEC_VERSION,
        "version": 1,
    }


def render_json(sbom: Mapping[str, Any]) -> str:
    """Return the record as indented JSON with sorted keys and one final LF.

    Args:
        sbom: Result of :func:`build_sbom`.

    Returns:
        ASCII JSON text.

    References:
        [REF-CYCLONEDX-BOM-1-6]. No mathematical equation is evaluated.

    """
    return json.dumps(sbom, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def check_stored(root: Path = ROOT, stored: Path = STORED) -> list[str]:
    """Compare the stored record with what the generator builds now.

    The stored file is built without artifacts and without a time stamp, so
    it depends on ``pyproject.toml`` only. A ``CRLF`` in the stored file
    (a Windows checkout) is read as ``LF``.

    Args:
        root: Repository root.
        stored: Stored file, relative to ``root``.

    Returns:
        Messages; empty when the two texts are equal.

    References:
        [REF-CYCLONEDX-BOM-1-6]. No mathematical equation is evaluated.

    """
    path = root / stored
    if not path.is_file():
        return [f"{stored.as_posix()} is missing; run tools/generate_sbom.py --write"]
    have = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    want = render_json(build_sbom(root))
    if have == want:
        return []
    return [
        f"{stored.as_posix()} differs from the record built from pyproject.toml; "
        "regenerate it with: python tools/generate_sbom.py --write"
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Print or write the record, or check the stored one.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` when omitted.

    Returns:
        0 on success, 1 when ``--check`` finds a difference, 2 on a refused
        input.

    References:
        [REF-CYCLONEDX-BOM-1-6]. No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wheel", type=Path, help="built wheel to hash")
    parser.add_argument("--sdist", type=Path, help="built sdist to hash")
    parser.add_argument("--timestamp", help="text for metadata.timestamp")
    parser.add_argument("--out", type=Path, help="write here instead of stdout")
    parser.add_argument(
        "--write", action="store_true", help=f"write {STORED.as_posix()}"
    )
    parser.add_argument(
        "--check", action="store_true", help="compare the stored record"
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = check_stored()
        for line in problems:
            print(line)
        return 1 if problems else 0
    try:
        text = render_json(
            build_sbom(
                ROOT, wheel=args.wheel, sdist=args.sdist, timestamp=args.timestamp
            )
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    target = ROOT / STORED if args.write else args.out
    if target is None:
        sys.stdout.write(text)
    else:
        target.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {target.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
