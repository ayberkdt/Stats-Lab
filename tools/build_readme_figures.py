"""Build the package-layer diagram of the README (ADR-0099).

``docs/images/readme-package-layers{,-dark}.png`` shows the package layers,
read from the ``LAYER`` dictionary of ``tests/test_architecture.py`` (the map
the architecture test enforces), so the picture cannot list a package in a
layer the test does not. Blocks are coloured by domain.

The diagram is drawn with the datawiz diagram toolkit
(``datawiz.diyagram.Diyagram``): it lays the blocks on a grid, compiles them
with LaTeX, and audits the compiled page (overlapping words, text crossing a
line or a box edge, overflow, text under 6 pt, contrast). The build fails on
any audit error. ``docs/images/readme-diagrams.json`` records what was drawn
(the layers) so that ``tests/test_documentation_examples.py``
can check the drawing against the code without LaTeX.

Usage::

    PYTHONPATH=src python tools/build_readme_figures.py

Needs a LaTeX installation and the datawiz toolkit, which are not library
dependencies; the README test needs neither.

References:
    [REF-UNCERTIS-REPORTING], [REF-PYTHON-AST].

"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
ARCHITECTURE_TEST = ROOT / "tests" / "test_architecture.py"
MANIFEST = IMAGES / "readme-diagrams.json"
LAYERS_NAME = "readme-package-layers"
THEME = "derin"
PACKAGES_PER_ROW = 6

# Colour index of each domain in the layer map. The theme has six hues, so the
# orchestration packages (workflow, methodlab, visualization) share the first
# hue with the foundations; they sit at the top of the map, the foundations at
# the bottom.
DOMAIN_COLOUR = {
    "core": 1,
    "numerics": 1,
    "stats": 2,
    "uq": 3,
    "inverse": 4,
    "measurement": 5,
    "engineering": 6,
}


def architecture_layers(path: Path = ARCHITECTURE_TEST) -> dict[int, list[str]]:
    """Read the package layers from the architecture test.

    Args:
        path: ``tests/test_architecture.py``.

    Returns:
        Layer number to subpackage names (without the ``uncertis.`` prefix),
        in the order of the ``LAYER`` dictionary. The root package
        ``uncertis`` (version metadata only) is left out.

    Raises:
        ValueError: If the file has no literal ``LAYER`` dictionary.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "LAYER"
        ):
            table = ast.literal_eval(node.value)
            layers: dict[int, list[str]] = {}
            for module, layer in table.items():
                if module == "uncertis":
                    continue
                layers.setdefault(int(layer), []).append(module.split(".", 1)[1])
            return dict(sorted(layers.items()))
    raise ValueError(f"no LAYER dictionary in {path}")


def _diagram_class() -> Any:
    """Import the datawiz diagram class.

    Returns:
        ``datawiz.diyagram.Diyagram``.

    Raises:
        SystemExit: If datawiz is not importable.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    try:
        module = importlib.import_module("datawiz.diyagram")
    except ImportError as error:  # pragma: no cover - depends on the machine
        raise SystemExit(f"the datawiz toolkit is required: {error}") from error
    return module.Diyagram


def layer_diagram(layers: dict[int, list[str]], dark: bool) -> Any:
    """Lay out the package-layer map, highest layer on top.

    Args:
        layers: Layer number to package names, from
            :func:`architecture_layers`.
        dark: Draw the dark-background variant.

    Returns:
        An unsaved ``Diyagram``.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    diagram = _diagram_class()(
        "Packages form layers; imports point down only",
        alt="Read from the layer map that tests/test_architecture.py enforces; "
        "each block names a package over its domain, coloured by domain; filled "
        "block: uq.modeling, home of ProbabilisticModel",
        tema=THEME,
        koyu=dark,
        blok_genislik_mm=30,
        punto="normalsize",
        satir_araligi_mm=3.0,
        sutun_araligi_mm=4.0,
    )
    row = 0
    for layer in sorted(layers, reverse=True):
        names = layers[layer]
        diagram.not_(f"layer{layer}", f"Layer {layer}", row, 0)
        for index, name in enumerate(names):
            domain, _, leaf = name.rpartition(".")
            diagram.blok(
                name.replace(".", "_"),
                leaf,
                row + index // PACKAGES_PER_ROW,
                index % PACKAGES_PER_ROW + 1,
                alt=domain,
                renk=DOMAIN_COLOUR.get(name.split(".", 1)[0], 1),
                vurgu=name == "uq.modeling",
            )
        row += (len(names) - 1) // PACKAGES_PER_ROW + 1
    return diagram


def manifest(layers: dict[int, list[str]]) -> dict[str, Any]:
    """Describe what the layer diagram draws.

    Args:
        layers: Layer number to package names.

    Returns:
        JSON-ready record of the
        layers, checked by ``tests/test_documentation_examples.py``.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    return {
        "source": "tools/build_readme_figures.py",
        "layers": {
            "images": [f"{LAYERS_NAME}.png", f"{LAYERS_NAME}-dark.png"],
            "from": "tests/test_architecture.py",
            "packages": {str(layer): names for layer, names in layers.items()},
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Draw, audit, and write the diagram in light and dark.

    Args:
        argv: Command-line arguments (``--out`` overrides ``docs/images``).

    Returns:
        ``0`` when every audit reports no error, ``1`` otherwise.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, default=IMAGES)
    args = parser.parse_args(argv)
    layers = architecture_layers()
    builders = {
        LAYERS_NAME: lambda dark: layer_diagram(layers, dark),
    }
    failed = False
    with tempfile.TemporaryDirectory() as scratch:
        for name, build in builders.items():
            for dark in (False, True):
                stem = f"{name}-dark" if dark else name
                _, report = build(dark).kaydet(str(Path(scratch) / stem), svg=False)
                print(f"{stem}: {report.strip()}")
                failed = failed or " 0 HATA" not in report
                shutil.copyfile(Path(scratch) / f"{stem}.png", args.out / f"{stem}.png")
    (args.out / MANIFEST.name).write_text(
        json.dumps(manifest(layers), indent=2) + "\n", encoding="utf-8"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
