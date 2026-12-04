"""Write a software bill of materials for the package, offline and reproducibly.

The record follows the CycloneDX 1.6 JSON field names (``bomFormat``,
``specVersion``, ``version``, ``metadata``, ``components``, ``dependencies``;
a component has ``type``, ``name``, ``version``, ``bom-ref``, ``purl``,
``scope``, ``licenses``, ``hashes`` and ``properties``). It was written from
the published CycloneDX 1.6 JSON schema, and it is not validated against that
schema by this tool. The package URL form (``pkg:pypi/<name>@<version>``) and
the name normalisation were not read from their specifications; they are used
as commonly written.

What it lists, all read from ``pyproject.toml``:

* the package itself, as ``metadata.component`` (name, version, description,
  ``requires-python`` and the licence: a single SPDX-style identifier goes to
  ``license.id``, any other string, one with a space or a parenthesis or a
  ``LicenseRef-`` prefix, to ``expression``; a ``license`` table is not
  recorded);
* each runtime dependency (``project.dependencies``) as a component with scope
  ``required`` that the package depends on (none while the core is standard
  library only);
* each requirement of each optional extra (``project.optional-dependencies``)
  as a component with scope ``optional``, which the package does not depend
  on. CycloneDX ``version`` holds one version identifier, so the version
  constraint of a requirement is recorded in the property
  ``probstat:version-constraint`` and the extra in ``probstat:extra``;
* when the paths of a built wheel and sdist are given, one component of type
  ``file`` for each, named by its base file name and carrying its SHA-256. The
  version in the file name (second field of a wheel name, the part after the
  last ``-`` of an sdist name) must equal the package version after a
  normalisation of the simple forms of PEP 440 (release numbers, pre, post and
  dev segments, local part; an epoch is refused). A file component has no
  ``scope``: an artifact is not a dependency.

The output is a function of the fields named above (not of the rest of
``pyproject.toml``: keywords, URLs, authors and the build-system requirements
are not recorded) and of the bytes of the given files. There is no serial
number and no time stamp unless ``--timestamp`` is passed (it must be an
RFC 3339 date-time and is recorded as given). Keys are sorted, components are
sorted by ``bom-ref`` and the text ends with one LF; every output route
(stdout, ``--out``, ``--write``) writes those exact bytes. The tool does not
use the network, does not import ``probstat`` and records no path, user name
or host name.

Not covered: vulnerability scanning, lock files and transitive dependencies of
the optional extras, build-system requirements, the extras requested inside a
requirement (``name[extra]``, kept only in ``probstat:declared``), signing and
provenance attestation. A digest shows that bytes are unchanged, not who
produced them.

Usage::

    python tools/generate_sbom.py --wheel dist/x.whl --sdist dist/x.tar.gz
    python tools/generate_sbom.py --check
    python tools/generate_sbom.py --write
    python tools/generate_sbom.py --out record.json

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
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SPEC_VERSION = "1.6"
STORED = Path("docs") / "sbom.cdx.json"
_VERSION = (
    r"(?:\d+!)?\d+(?:\.\d+)*"
    r"(?:[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview)[-_.]?\d*)?"
    r"(?:-\d+|[-_.]?(?:post|rev|r)[-_.]?\d*)?"
    r"(?:[-_.]?dev[-_.]?\d*)?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?"
)
_REQUIREMENT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[(?P<extras>[^\]]*)\])?\s*(?P<spec>[^;]*?)\s*(?:;(?P<marker>.*))?$"
)
_EXTRAS = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
    r"(?:\s*,\s*[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)*$"
)
_CLAUSE = re.compile(
    rf"^(?P<op>~=|===|==|!=|<=|>=|<|>)\s*(?P<version>{_VERSION})(?P<star>\.\*)?$",
    flags=re.IGNORECASE,
)
_ARBITRARY = re.compile(r"^===\s*[A-Za-z0-9][A-Za-z0-9._+!-]*$")
_VERSION_PARTS = re.compile(
    r"^(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre>a|b|c|rc|alpha|beta|pre|preview)[-_.]?(?P<pren>\d*))?"
    r"(?:-(?P<postn1>\d+)|[-_.]?(?P<postw>post|rev|r)[-_.]?(?P<postn2>\d*))?"
    r"(?:[-_.]?(?P<devw>dev)[-_.]?(?P<devn>\d*))?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?$"
)
_RFC3339 = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)$")
_SINGLE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")


def normalise_name(name: str) -> str:
    """Return a project name in its normalised form (lower case, ``-``).

    The rule (runs of ``-``, ``_`` and ``.`` become one ``-``; lower case) was
    not read from its specification; it is used as commonly written.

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

    Accepted: a name, optional non-empty extras in brackets (names separated by
    commas), a comma-separated list of comparison clauses (``~=``, ``==``,
    ``===``, ``!=``, ``<=``, ``>=``, ``<``, ``>``) whose version is a simple
    PEP 440 form (``.*`` only after ``==`` and ``!=``; ``~=`` needs at least
    two release numbers), and an optional environment marker. The marker must
    be non-empty and contain no ``;``; its content is kept as text and is not
    validated or evaluated. A URL requirement and every other form is refused.
    The full requirement grammar was not read, so a form this reader refuses
    may still be valid, and a malformed marker is not detected.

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
    extras = found.group("extras")
    if extras is not None and not _EXTRAS.match(extras.strip()):
        raise ValueError(f"unsupported extras in the requirement {text!r}")
    marker = found.group("marker")
    if marker is not None and (not marker.strip() or ";" in marker):
        raise ValueError(f"unsupported marker in the requirement {text!r}")
    spec = found.group("spec").strip()
    if spec.startswith("(") and spec.endswith(")"):
        spec = spec[1:-1].strip()
    clauses = [c.strip() for c in spec.split(",")] if spec else []
    for clause in clauses:
        match = _CLAUSE.match(clause)
        if _ARBITRARY.match(clause):
            continue
        if match is None:
            raise ValueError(f"unsupported requirement form {text!r}")
        op, star = match.group("op"), match.group("star")
        release = re.match(r"(?:\d+!)?(\d+(?:\.\d+)*)", match.group("version"))
        assert release is not None
        if (star and op not in ("==", "!=")) or (
            op == "~=" and release.group(1).count(".") < 1
        ):
            raise ValueError(f"unsupported requirement form {text!r}")
    return {
        "name": found.group("name"),
        "constraint": ",".join(re.sub(r"\s+", "", c) for c in clauses),
        "marker": (marker or "").strip(),
    }


def _version_key(text: str) -> tuple[Any, ...]:
    """Return a comparison key of a simple PEP 440 version text.

    The text is lower-cased, a leading ``v`` is dropped, and the spellings of
    pre, post and dev segments are brought to one form; release numbers are
    compared as integers without trailing zero segments. An epoch and any form
    outside the simple ones are refused.

    Raises:
        ValueError: If the text is not a supported simple form.

    References:
        [REF-PYPA-CORE-METADATA]. No mathematical equation is evaluated.

    """
    low = text.strip().lower()
    low = low[1:] if low.startswith("v") else low
    found = _VERSION_PARTS.match(low)
    if found is None or found.group("epoch") is not None:
        raise ValueError(f"unsupported version form {text!r}")
    release = [int(part) for part in found.group("release").split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    pre = found.group("pre")
    pre_key = None
    if pre is not None:
        letter = {"alpha": "a", "beta": "b"}.get(pre, pre)
        letter = "rc" if letter in ("c", "pre", "preview") else letter
        pre_key = (letter, int(found.group("pren") or 0))
    post = None
    if found.group("postn1") is not None:
        post = int(found.group("postn1"))
    elif found.group("postw") is not None:
        post = int(found.group("postn2") or 0)
    dev = int(found.group("devn") or 0) if found.group("devw") else None
    local = found.group("local")
    local_key = None if local is None else re.sub(r"[-_]", ".", local)
    return (tuple(release), pre_key, post, dev, local_key)


def _artifact_version(name: str, kind: str) -> str:
    """Return the version field of a wheel or sdist file name.

    A wheel name is ``<distribution>-<version>[-<build>]-<tags>.whl`` and its
    version is the second dash-separated field; an sdist name is
    ``<distribution>-<version>.tar.gz`` and the version is the part after the
    last ``-``.

    Raises:
        ValueError: If the name does not have the expected shape.

    References:
        [REF-PYPA-CORE-METADATA]. No mathematical equation is evaluated.

    """
    if kind == "wheel":
        fields = name[: -len(".whl")].split("-") if name.endswith(".whl") else []
        if len(fields) not in (5, 6):
            raise ValueError(f"the wheel file name {name!r} has an unexpected shape")
        return fields[1]
    if not name.endswith(".tar.gz") or "-" not in name[: -len(".tar.gz")]:
        raise ValueError(f"the sdist file name {name!r} has an unexpected shape")
    return name[: -len(".tar.gz")].rsplit("-", 1)[1]


def _licence_record(text: str) -> dict[str, Any]:
    """Return one CycloneDX licence choice for a licence string.

    A string that is one identifier (letters, digits, ``.`` and ``-``, not a
    ``LicenseRef-`` or ``DocumentRef-`` name) is written as ``license.id``;
    any other string (a space, a parenthesis, ``+``, or a ``LicenseRef``) as an
    ``expression``. Whether the identifier is on the SPDX list is not checked.

    References:
        [REF-CYCLONEDX-BOM-1-6]. No mathematical equation is evaluated.

    """
    text = text.strip()
    plain = _SINGLE_ID.match(text) and not text.startswith(
        ("LicenseRef-", "DocumentRef-")
    )
    return {"license": {"id": text}} if plain else {"expression": text}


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

    The ``bom-ref`` is ``dependency:runtime:<name>`` or
    ``dependency:extra:<extra>:<name>``, followed by ``#`` and the first eight
    hexadecimal digits of the SHA-256 of the marker text when the requirement
    has a marker, so one name split over several markers gives several
    components.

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
    ref = f"dependency:{where}:{norm}"
    if parsed["marker"]:
        digest = hashlib.sha256(parsed["marker"].encode("utf-8")).hexdigest()
        ref += f"#{digest[:8]}"
    return {
        "bom-ref": ref,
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
        ValueError: If the version in the file name differs from ``version``
            after normalisation, or either is not a supported simple form.

    References:
        [REF-CYCLONEDX-BOM-1-6], [REF-NIST-FIPS-180-4]. No mathematical
        equation is evaluated.

    """
    if not path.is_file():
        raise FileNotFoundError(f"the {kind} path is not a file: {path.name!r}")
    named = _artifact_version(path.name, kind)
    if _version_key(named) != _version_key(version):
        raise ValueError(
            f"the {kind} file name {path.name!r} carries version {named!r}, "
            f"not the package version {version!r}"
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
        timestamp: RFC 3339 date-time (for example ``2026-12-04T00:00:00Z``)
            to record as given in ``metadata.timestamp``; omitted when
            ``None``.

    Returns:
        A JSON-serialisable dictionary with the CycloneDX 1.6 keys
        ``bomFormat``, ``specVersion``, ``version``, ``metadata``,
        ``components`` and ``dependencies``.

    Raises:
        FileNotFoundError: If an artifact path is not an existing file.
        ValueError: If a requirement, an artifact name or the time stamp
            cannot be read.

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
    if isinstance(project.get("license"), str):
        own["licenses"] = [_licence_record(project["license"])]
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
        try:
            if _RFC3339.match(timestamp) is None:
                raise ValueError("not in the form YYYY-MM-DDThh:mm:ss[.f]Z/+hh:mm")
            datetime.fromisoformat(timestamp)
        except ValueError as error:
            raise ValueError(
                f"the time stamp {timestamp!r} is not an RFC 3339 date-time"
            ) from error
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
        input. The record is written as its exact ASCII bytes on every route.

    References:
        [REF-CYCLONEDX-BOM-1-6]. No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wheel", type=Path, help="built wheel to hash")
    parser.add_argument("--sdist", type=Path, help="built sdist to hash")
    parser.add_argument("--timestamp", help="RFC 3339 date-time for the record")
    parser.add_argument("--out", type=Path, help="write here instead of stdout")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument(
        "--write", action="store_true", help=f"write {STORED.as_posix()}"
    )
    parser.add_argument(
        "--check", action="store_true", help="compare the stored record"
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = check_stored(args.root)
        for line in problems:
            print(line)
        return 1 if problems else 0
    try:
        text = render_json(
            build_sbom(
                args.root,
                wheel=args.wheel,
                sdist=args.sdist,
                timestamp=args.timestamp,
            )
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    data = text.encode("ascii")
    target = args.root / STORED if args.write else args.out
    if target is None:
        sys.stdout.flush()
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print(f"wrote {target.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
