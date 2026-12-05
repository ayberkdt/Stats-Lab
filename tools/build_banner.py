"""Build the README banner of uncertis in a light and a dark variant.

Usage::

    python tools/build_banner.py --fonts DIR          # write both SVG files
    python tools/build_banner.py --fonts DIR --check  # exit 1 when one is stale

``DIR`` must hold ``Montserrat-Bold.otf``, ``Montserrat-Medium.otf`` and
``SourceSans3-Semibold.otf`` (both families are under the SIL Open Font
License 1.1; TeX distributions ship them). The script needs ``fontTools``,
which is a tool dependency, not a dependency of the library.

The text is converted to outlines, so the banner looks the same on every
machine and no font file is embedded or redistributed. The mark is an icon
tile holding a fan chart: a few observations, then a central curve whose
nested bands widen as it leaves the data. Text colours are checked against
the GitHub page backgrounds for WCAG 2.2 contrast (4.5:1 for normal text) and
the script refuses to write a variant that fails.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
WIDTH, HEIGHT = 1280, 320
NAME = "uncertis"
SLOGAN = "Propagate uncertainty. Infer from data. Certify reliability."
DOMAINS = (
    "numerics",
    "statistics",
    "uq",
    "inverse problems",
    "measurement",
    "engineering",
)
FONT_FILES = {
    "name": "Montserrat-Bold.otf",
    "slogan": "Montserrat-Medium.otf",
    "domains": "SourceSans3-Semibold.otf",
}

THEMES = {
    "light": {
        "page": "#ffffff",
        "ink": "#121826",
        "slogan": "#3e4b63",
        "domains": "#5f6b80",
        "tile": "#eef1fb",
        "bands": ("#c9d2f5", "#98a8ea", "#5a70d6"),
        "mean": "#1b2a6b",
    },
    "dark": {
        "page": "#0d1117",
        "ink": "#eef1f6",
        "slogan": "#b6c2d4",
        "domains": "#8a97ab",
        "tile": "#161d2b",
        "bands": ("#25325a", "#34488a", "#4f67c4"),
        "mean": "#c9d5ff",
    },
}
TEXT_KEYS = ("ink", "slogan", "domains")


def _luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    """Return the WCAG 2.2 contrast ratio of two sRGB colours."""
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _number(value: float) -> str:
    """Write a coordinate with at most two decimals."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


class Outliner:
    """Turn a string into SVG path data with the glyphs of one font file."""

    def __init__(self, path: Path) -> None:
        """Load the font file at ``path``."""
        from fontTools.ttLib import TTFont

        self._font = TTFont(str(path))
        self._glyphs = self._font.getGlyphSet()
        self._cmap = self._font.getBestCmap()
        self._upm = self._font["head"].unitsPerEm

    def path(
        self, text: str, size: float, x: float, y: float, tracking: float = 0.0
    ) -> str:
        """Return the outline of ``text`` with its baseline starting at (x, y)."""
        from fontTools.pens.svgPathPen import SVGPathPen
        from fontTools.pens.transformPen import TransformPen

        scale = size / self._upm
        pen = SVGPathPen(self._glyphs, ntos=_number)
        advance = 0.0
        for char in text:
            glyph = self._glyphs[self._cmap[ord(char)]]
            glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x + advance, y)))
            advance += glyph.width * scale + tracking * size
        return pen.getCommands()

    def width(self, text: str, size: float, tracking: float = 0.0) -> float:
        """Return the advance width of ``text``."""
        scale = size / self._upm
        total = sum(self._glyphs[self._cmap[ord(c)]].width * scale for c in text)
        return total + tracking * size * (len(text) - 1)


def _mark(c: dict) -> str:
    """Return the icon tile: observations, then a widening fan."""
    tx, ty, ts = 70, 70, 180
    x0, x1, xm = tx + 28, tx + ts - 22, tx + 70

    def centre(x: float) -> float:
        return ty + ts * 0.5 - 14 * math.sin((x - x0) / 30)

    parts = [
        f'<rect x="{tx}" y="{ty}" width="{ts}" height="{ts}" rx="40" '
        f'fill="{c["tile"]}"/>'
    ]
    for k, colour in zip((3, 2, 1), c["bands"], strict=True):
        upper, lower = [], []
        for i in range(41):
            x = xm + (x1 - xm) * i / 40
            half = k * 21 * ((x - xm) / (x1 - xm)) ** 1.05 + 2.5
            upper.append(f"{x:.1f},{centre(x) - half:.1f}")
            lower.append(f"{x:.1f},{centre(x) + half:.1f}")
        outline = " ".join(upper + lower[::-1])
        parts.append(f'<polygon points="{outline}" fill="{colour}"/>')
    line = " ".join(
        f"{x0 + (x1 - x0) * i / 60:.1f},{centre(x0 + (x1 - x0) * i / 60):.1f}"
        for i in range(61)
    )
    parts.append(
        f'<polyline points="{line}" fill="none" stroke="{c["mean"]}" '
        'stroke-width="4" stroke-linecap="round"/>'
    )
    for x in (x0 + 4, x0 + 23, xm):
        parts.append(
            f'<circle cx="{x:.1f}" cy="{centre(x):.1f}" r="5.5" fill="{c["mean"]}"/>'
        )
    return "".join(parts)


def build(theme: str, fonts: dict[str, Outliner]) -> str:
    """Return the SVG text of one variant."""
    c = THEMES[theme]
    for key in TEXT_KEYS:
        ratio = contrast(c[key], c["page"])
        if ratio < 4.5:
            raise ValueError(f"{theme} {key} contrast {ratio:.2f} < 4.5")
    domains = "  ·  ".join(DOMAINS).upper()
    if fonts["slogan"].width(SLOGAN, 30, -0.005) > WIDTH - 304 - 60:
        raise ValueError("slogan does not fit the banner")
    texts = (
        (fonts["name"].path(NAME, 96, 300, 178, -0.025), c["ink"]),
        (fonts["slogan"].path(SLOGAN, 30, 304, 228, -0.005), c["slogan"]),
        (fonts["domains"].path(domains, 14, 305, 270, 0.16), c["domains"]),
    )
    body = _mark(c) + "".join(f'<path d="{d}" fill="{fill}"/>' for d, fill in texts)
    label = f"{NAME}: {SLOGAN} Domains: {', '.join(DOMAINS)}."
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{NAME}</title>\n'
        f'<desc id="desc">{label} The mark shows observations followed by a forecast '
        "whose uncertainty bands widen away from the data.</desc>\n"
        f"{body}\n</svg>\n"
    )


def main(argv: list[str]) -> int:
    """Write or check both variants."""
    if "--fonts" not in argv or argv.index("--fonts") + 1 >= len(argv):
        print(__doc__)
        return 2
    font_dir = Path(argv[argv.index("--fonts") + 1])
    missing = [f for f in FONT_FILES.values() if not (font_dir / f).is_file()]
    if missing:
        print("missing font files:", ", ".join(missing))
        return 2
    fonts = {role: Outliner(font_dir / f) for role, f in FONT_FILES.items()}
    check = "--check" in argv
    stale = []
    variants = (("light", "uncertis-banner.svg"), ("dark", "uncertis-banner-dark.svg"))
    for theme, name in variants:
        text = build(theme, fonts)
        path = OUT / name
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(ROOT)}")
        for key in TEXT_KEYS:
            ratio = contrast(THEMES[theme][key], THEMES[theme]["page"])
            print(f"  {theme} {key}: {ratio:.2f}:1")
    if stale:
        print("stale:", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
