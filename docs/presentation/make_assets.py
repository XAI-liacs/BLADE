"""Images for the BLADE talk, drawn with the code of the video cutscenes.

Needs ``docs/videos`` (branch ``tutorial-videos``) and Playwright for node::

    uv run python docs/presentation/make_assets.py [path/to/docs/videos]

The results are committed in ``assets/``; rerun only to change them.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEOS = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "videos").resolve()
sys.path.insert(0, str(VIDEOS / "cutscenes"))

import make_cutscenes as C  # noqa: E402

M, L = C.M, C.L
OUT = HERE / "assets"
NAVY = "#001158"  # Leiden navy

ICONS = [
    "openai",
    "claude-color",
    "gemini-color",
    "deepseek-color",
    "ollama",
    "vllm-color",
    "lmstudio",
    "qwen-color",
]

RENDER = """
const { chromium } = require("playwright");
(async () => {
  const b = await chromium.launch();
  await Promise.all(JSON.parse(process.argv[2]).map(async ([svg, png, w, h]) => {
    const p = await b.newPage({ viewport: { width: w, height: h } });
    await p.goto("file://" + svg);
    await p.screenshot({ path: png, omitBackground: true });
  }));
  await b.close();
})();
"""


def wrap(frame, w, h, view=None):
    """The frame's shapes and gradients on a transparent background."""
    svg = frame.svg()
    defs = svg[svg.index("<defs>") : svg.index("</defs>") + 7]
    view = view or (0, 0, w, h)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="{" ".join(map(str, view))}">{defs}'
        + "\n".join(frame.parts)
        + "</svg>"
    )


def background(base, navy_opacity):
    """BLADE's violet and pink glow over a base tinted with Leiden navy."""
    f = C.Frame()
    f.add(
        f'<defs><radialGradient id="navy" cx="60%" cy="60%" r="90%">'
        f'<stop offset="0" stop-color="{NAVY}" stop-opacity="{navy_opacity}"/>'
        f'<stop offset="1" stop-color="{NAVY}" stop-opacity="{navy_opacity / 3}"/>'
        f"</radialGradient></defs>"
        f'<rect width="1920" height="1080" fill="{base}"/>'
        f'<rect width="1920" height="1080" fill="url(#navy)"/>'
        f'<rect width="1920" height="1080" fill="url(#glowV)"/>'
        f'<rect width="1920" height="1080" fill="url(#glowP)"/>'
    )
    return wrap(f, 1920, 1080)


def curves():
    """The intro's four best-so-far curves meeting in the leaf."""
    f = C.Frame()
    for seed, color in zip((1, 2, 3, 4), (C.VIOLET, C.PINK, C.AMBER, C.MINT)):
        d = "M" + " L".join(
            f"{x:.1f},{y:.1f}" for x, y in M.curve(seed, 1, (1560, 330))
        )
        for width, extra in ((10, 'opacity=".25" filter="url(#blur8)"'), (4, "")):
            f.add(
                f'<path d="{d}" fill="none" stroke="{color}" '
                f'stroke-width="{width}" {extra}/>'
            )
    f.add(
        f'<circle cx="1560" cy="330" r="130" fill="{C.VIOLET}" opacity=".3" '
        f'filter="url(#blur8)"/>'
    )
    f.leaf(1560 - 95 * M.LEAF.width / M.LEAF.height, 235, 190)
    return wrap(f, 1920, 1080)


def leaf():
    f = C.Frame()
    w = f.leaf(0, 0, 400)
    return wrap(f, math.ceil(w), 400), math.ceil(w), 400


def tile(draw):
    f = C.Frame()
    f.add('<rect width="700" height="700" fill="#12151d"/>')
    draw(f, 45, 45, 610)
    f.parts = [p for p in f.parts if "<text" not in p]  # too small on a slide
    return wrap(f, 700, 700)


def ceg(w=1500, h=860):
    """The code evolution graph without labels (added as text on the slide)."""
    f = C.Frame()
    nodes = C.evolution()
    toks = [n["tok"] for n in nodes]
    lo, hi = min(toks), max(toks)

    def pos(i):
        return (
            40 + i / (len(nodes) - 1) * (w - 80),
            h - 40 - (nodes[i]["tok"] - lo) / (hi - lo) * (h - 80),
        )

    scored = [i for i, n in enumerate(nodes) if n["fit"] is not None]
    best = max(scored, key=lambda i: nodes[i]["fit"])
    lineage, i = set(), best
    while i is not None:
        lineage.add(i)
        i = nodes[i]["parent"]
    f.line(5, h - 5, w, h - 5, "#ffffff", 3, 0.3)
    f.line(5, 0, 5, h - 5, "#ffffff", 3, 0.3)
    for i, n in enumerate(nodes[1:], 1):
        (ax, ay), (bx, by) = pos(n["parent"]), pos(i)
        on, mid = i in lineage, (ax + bx) / 2
        f.add(
            f'<path d="M{ax:.1f},{ay:.1f} C{mid:.1f},{ay:.1f} {mid:.1f},{by:.1f} '
            f'{bx:.1f},{by:.1f}" fill="none" stroke="{C.PINK if on else C.SOFT}" '
            f'stroke-width="{6 if on else 1.8}" opacity="{0.95 if on else 0.35}"/>'
        )
    for i, n in enumerate(nodes):
        x, y = pos(i)
        r = 8 + 3.5 * math.sqrt(n["kids"])
        if n["fit"] is None:
            f.add(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="none" '
                f'stroke="{C.MUTED}" stroke-width="2.5" opacity=".7"/>'
            )
        else:
            f.glow_dot(x, y, r, C.colour_at(n["fit"]))
    x, y = pos(best)
    f.add(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="30" fill="none" stroke="#ffffff" '
        f'stroke-width="5"/>'
    )
    print("best algorithm at", round(x / w, 3), round(y / h, 3))
    return wrap(f, w, h)


def icon(name):
    """A provider logo in a white circle (see figure/icons/ATTRIBUTION.md)."""
    f = C.Frame()
    f.add('<circle cx="150" cy="150" r="148" fill="#ffffff"/>')
    f.add(f'<image href="{C.icon_uri(name)}" x="65" y="65" width="170" height="170"/>')
    return wrap(f, 300, 300), 300, 300


def landscape(uri, w, h):
    """A landscape cropped to w x h."""
    f = C.Frame()
    C.image(f, 0, 0, w, h, uri)
    return wrap(f, w, h)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    bbob = lambda k: L.bbob(k, px=1200, n=420, contours=9, mark=False)  # noqa: E731
    jobs = {
        "bg-content": (background("#090b14", 0.45), 1920, 1080),
        "bg-title": (background("#050a24", 1.0), 1920, 1080),
        "curves": (curves(), 1920, 1080),
        "leaf": leaf(),
        "ceg": (ceg(), 1500, 860),
        "tile-continuous": (tile(C.v_ma_bbob), 700, 700),
        "tile-packing": (tile(C.v_packing), 700, 700),
        "tile-spheres": (tile(C.v_spheres), 700, 700),
        "tile-routing": (tile(C.v_routing), 700, 700),
        "tile-kernels": (tile(C.v_kernels), 700, 700),
        "arc-roadmap": (
            landscape(L.ma_bbob(21, px=1200, n=420, contours=8), 504, 1080),
            504,
            1080,
        ),
        "arc-f16": (landscape(bbob(16), 953, 1080), 953, 1080),
        "arc-f22": (landscape(bbob(22), 953, 1080), 953, 1080),
        "arc-f8": (landscape(bbob(8), 953, 1080), 953, 1080),
        "arc-f3": (landscape(bbob(3), 953, 1080), 953, 1080),
    }
    for name in ICONS:
        jobs[f"icon-{name}"] = icon(name)
    with tempfile.TemporaryDirectory() as tmp:
        spec = []
        for name, (svg, w, h) in jobs.items():
            path = Path(tmp) / f"{name}.svg"
            path.write_text(svg, encoding="utf-8")
            spec.append([str(path), str(OUT / f"{name}.png"), w, h])
        script = Path(tmp) / "render.js"
        script.write_text(RENDER, encoding="utf-8")
        subprocess.run(["node", str(script), json.dumps(spec)], check=True)
    from PIL import Image

    for name in jobs:  # opaque images as JPEG keep the deck small
        if name.startswith(("arc-", "tile-", "bg-")):
            png = OUT / f"{name}.png"
            Image.open(png).convert("RGB").save(png.with_suffix(".jpg"), quality=93)
            png.unlink()

    import segno  # uv run --with segno

    segno.make("https://xai-liacs.github.io/BLADE/", error="m").save(
        str(OUT / "qr-docs.png"), scale=12, border=2, dark="#001158"
    )


if __name__ == "__main__":
    main()
