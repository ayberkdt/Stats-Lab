"""Build the README banner of uncertis in a light and a dark variant.

Usage: ``python tools/build_banner.py`` (writes ``docs/images/uncertis-banner.svg``
and ``docs/images/uncertis-banner-dark.svg``) or ``--check`` (exit 1 when a
stored file differs from what this script writes).

The motif is a forecast fan: a few observations, then a central curve whose
nested bands widen as the curve leaves the data. It carries the idea of the
library (every result comes with its uncertainty) and shows no data. Colours
come from the measured "okyanus" theme of the figure tooling; text colours
are checked against the GitHub page backgrounds for WCAG 2.2 contrast
(4.5:1 for normal text) by ``contrast`` below, and the script refuses to
write a variant that fails.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
WIDTH, HEIGHT = 1280, 320
FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
TAGLINE = "Scientific computing that reports its uncertainty"
DOMAINS = (
    "numerics",
    "stats",
    "uq",
    "inverse",
    "measurement",
    "engineering",
)

THEMES = {
    "light": {
        "page": "#ffffff",
        "ink": "#1a1a1a",
        "tagline": "#124159",
        "domains": "#3d6680",
        "bands": ("#dee3fd", "#bfc9ef", "#9fafe3"),
        "points": "#4a7791",
        "mean": "#0a469a",
        "forecast": "#c4515a",
    },
    "dark": {
        "page": "#0d1117",
        "ink": "#e9ebef",
        "tagline": "#b0d8e9",
        "domains": "#84c3dd",
        "bands": ("#22344a", "#2d4c72", "#3d6699"),
        "points": "#84c3dd",
        "mean": "#93c0ff",
        "forecast": "#fd9d91",
    },
}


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


def _mean(t: float) -> float:
    return 0.52 + 0.15 * math.sin(5.2 * t) + 0.05 * math.sin(13.0 * t + 0.7)


def _spread(t: float) -> float:
    return 0.010 + 0.42 * max(0.0, t - 0.42) ** 1.5


def _xy(t: float, v: float) -> tuple[float, float]:
    x0, x1, y0, y1 = 760.0, 1216.0, 44.0, 252.0
    return x0 + (x1 - x0) * t, y1 - (y1 - y0) * v


def _path(points: list[tuple[float, float]]) -> str:
    head, *tail = points
    return f"M{head[0]:.1f} {head[1]:.1f}" + "".join(
        f" L{x:.1f} {y:.1f}" for x, y in tail
    )


def _band(k: float, grid: list[float]) -> str:
    upper = [_xy(t, _mean(t) + k * _spread(t)) for t in grid]
    lower = [_xy(t, _mean(t) - k * _spread(t)) for t in reversed(grid)]
    return _path(upper + lower) + " Z"


def build(theme: str) -> str:
    """Return the SVG text of one variant."""
    c = THEMES[theme]
    for key in ("ink", "tagline", "domains"):
        ratio = contrast(c[key], c["page"])
        if ratio < 4.5:
            raise ValueError(f"{theme} {key} contrast {ratio:.2f} < 4.5")
    grid = [i / 120 for i in range(121)]
    future = [t for t in grid if t >= 0.42]
    past = [t for t in grid if t <= 0.42]
    offsets = (0.012, -0.010, 0.006, -0.014, 0.009, -0.004, 0.013, -0.008)
    observations = [
        _xy(0.03 + 0.055 * i, _mean(0.03 + 0.055 * i) + d)
        for i, d in enumerate(offsets)
    ]
    bands = "\n".join(
        f'  <path d="{_band(k, grid)}" fill="{colour}"/>'
        for k, colour in zip((3.0, 2.0, 1.0), c["bands"], strict=True)
    )
    dots = "\n".join(
        f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c["points"]}"/>'
        for x, y in observations
    )
    domains = "  ·  ".join(DOMAINS)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" \
width="{WIDTH}" height="{HEIGHT}" role="img" aria-labelledby="title desc">
  <title id="title">uncertis</title>
  <desc id="desc">uncertis: {TAGLINE}. Domains: {", ".join(DOMAINS)}. \
The picture shows observations followed by a forecast whose uncertainty bands \
widen away from the data.</desc>
{bands}
  <path d="{_path([_xy(t, _mean(t)) for t in past])}" fill="none" \
stroke="{c["mean"]}" stroke-width="3" stroke-linecap="round"/>
  <path d="{_path([_xy(t, _mean(t)) for t in future])}" fill="none" \
stroke="{c["forecast"]}" stroke-width="3" stroke-linecap="round" \
stroke-dasharray="10 7"/>
{dots}
  <text x="72" y="150" font-family="{FONT}" font-size="88" font-weight="700" \
letter-spacing="-2" fill="{c["ink"]}">uncertis</text>
  <text x="76" y="202" font-family="{FONT}" font-size="26" \
fill="{c["tagline"]}">{TAGLINE}</text>
  <text x="76" y="270" font-family="{FONT}" font-size="18" \
letter-spacing="0.5" fill="{c["domains"]}">{domains}</text>
</svg>
"""


def main(argv: list[str]) -> int:
    """Write or check both variants."""
    check = "--check" in argv
    stale = []
    variants = (("light", "uncertis-banner.svg"), ("dark", "uncertis-banner-dark.svg"))
    for theme, name in variants:
        text = build(theme)
        path = OUT / name
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(ROOT)}")
        for key in ("ink", "tagline", "domains"):
            ratio = contrast(THEMES[theme][key], THEMES[theme]["page"])
            print(f"  {theme} {key}: {ratio:.2f}:1")
    if stale:
        print("stale:", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
