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

The build uses a LaTeX installation and the datawiz toolkit, which are not
library dependencies. Where the toolkit is missing, the same map is drawn with
Matplotlib and checked for text that does not fit into its block. The README test
needs neither.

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
PLAIN_PER_ROW = 7

# Colour index of each domain in the layer map. The theme has six hues, so the
# orchestration packages (workflow, methodlab, visualization) share the first
# hue with the foundations; they sit at the top of the map, the foundations at
# the bottom. Dynamics is a part of computational mathematics and shares it too.
DOMAIN_COLOUR = {
    "core": 1,
    "numerics": 1,
    "dynamics": 1,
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


def _diagram_class() -> Any | None:
    """Import the datawiz diagram class.

    Returns:
        ``datawiz.diyagram.Diyagram``, or ``None`` if datawiz is not installed.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    try:
        return importlib.import_module("datawiz.diyagram").Diyagram
    except ImportError:  # pragma: no cover - depends on the machine
        return None


# Colours of the plain drawing: border and fill of every domain, then canvas, ink
# and muted ink. They are those of the datawiz theme.
PLAIN_COLOURS: dict[bool, tuple[dict[int, tuple[str, str]], str, str, str]] = {
    False: (
        {
            1: ("#25458e", "#dce3f3"),
            2: ("#aa2c37", "#f8dfdf"),
            3: ("#067a7b", "#dcecec"),
            4: ("#bb7a20", "#f7ebdc"),
            5: ("#643e64", "#e9e1e9"),
            6: ("#707d40", "#e9ece0"),
        },
        "#ffffff",
        "#191919",
        "#666666",
    ),
    True: (
        {
            1: ("#659eff", "#19253f"),
            2: ("#ff8586", "#2f212f"),
            3: ("#70e4de", "#1b2e3b"),
            4: ("#fdca8e", "#2e2b30"),
            5: ("#cc92c7", "#272337"),
            6: ("#c1d55f", "#252c2b"),
        },
        "#0c111f",
        "#e9ebef",
        "#8c8e9a",
    ),
}


# Fill of the block that is singled out; white text on it passes 4.5:1.
PLAIN_FOCUS = {False: "#067a7b", True: "#13847f"}


def plain_diagram(layers: dict[int, list[str]], dark: bool, path: Path) -> list[str]:
    """Draw the package-layer map with Matplotlib.

    Args:
        layers: Layer number to package names.
        dark: Draw the dark-background variant.
        path: The PNG file to write.

    Returns:
        The names of all blocks whose text does not fit.

    References:
        [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB]. No mathematical equation is
        evaluated.

    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch

    colours, canvas, ink, muted = PLAIN_COLOURS[dark]
    # A family counts only with a real bold face; some files hold one light weight.
    bold = {
        font.name
        for font in font_manager.fontManager.ttflist
        if str(font.weight) in ("bold", "700") and font.style == "normal"
    }
    family = next((f for f in ("Source Sans 3", "Inter") if f in bold), "DejaVu Sans")
    rows = [
        (layer, names[k : k + PLAIN_PER_ROW])
        for layer, names in sorted(layers.items(), reverse=True)
        for k in range(0, len(names), PLAIN_PER_ROW)
    ]
    width, step_x, step_y, top = 11.2, 1.45, 0.575, 0.85
    block = 1.3
    height = top + step_y * len(rows) + 0.15
    figure = Figure(figsize=(width, height), dpi=200, facecolor=canvas)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_xlim(0.0, width)
    axes.set_ylim(height, 0.0)
    axes.axis("off")
    text = {"family": family, "va": "center"}
    axes.text(
        0.26,
        0.33,
        "Packages form layers; imports point down only",
        fontsize=13,
        fontweight="bold",
        color=ink,
        **text,
    )
    axes.text(
        0.26,
        0.55,
        "Read from the layer map that tests/test_architecture.py enforces; each block "
        "names a package over its domain; filled block: home of ProbabilisticModel",
        fontsize=8.5,
        color=muted,
        **text,
    )
    checked = []
    for number, (layer, names) in enumerate(rows):
        y = top + step_y * number
        # A layer with many packages has two rows, and both carry its number.
        axes.text(0.32, y + 0.22, f"Layer {layer}", fontsize=8.5, color=muted, **text)
        for column, name in enumerate(names):
            domain, _, leaf = name.rpartition(".")
            border, fill = colours[DOMAIN_COLOUR.get(name.split(".", 1)[0], 1)]
            focus = name == "uq.modeling"
            x = 0.98 + step_x * column
            axes.add_patch(
                FancyBboxPatch(
                    (x, y),
                    block,
                    0.44,
                    boxstyle="round,pad=0,rounding_size=0.04",
                    facecolor=PLAIN_FOCUS[dark] if focus else fill,
                    edgecolor=PLAIN_FOCUS[dark] if focus else border,
                    linewidth=1.0,
                )
            )
            strong = "#ffffff" if focus else ink
            soft = "#ffffff" if focus else (muted if not dark else "#abadb5")
            label = axes.text(
                x + block / 2,
                y + (0.15 if domain else 0.22),
                leaf,
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color=strong,
                **text,
            )
            checked.append((name, label))
            if domain:
                axes.text(
                    x + block / 2,
                    y + 0.32,
                    domain,
                    ha="center",
                    fontsize=8,
                    color=soft,
                    **text,
                )
    figure.canvas.draw()
    figure.savefig(path, facecolor=canvas)
    limit = (block - 0.06) * figure.dpi
    return [name for name, label in checked if label.get_window_extent().width > limit]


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
    maker = _diagram_class()
    if maker is None:  # pragma: no cover - depends on the machine
        raise SystemExit("the datawiz toolkit is required")
    diagram = maker(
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
    if _diagram_class() is None:
        print("the datawiz toolkit is not installed; drawing with Matplotlib")
        for dark in (False, True):
            stem = f"{LAYERS_NAME}-dark" if dark else LAYERS_NAME
            wide = plain_diagram(layers, dark, args.out / f"{stem}.png")
            print(f"{stem}: {len(wide)} blocks with text that does not fit {wide}")
            failed = failed or bool(wide)
        builders = {}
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
