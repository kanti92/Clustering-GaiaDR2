"""Shared look of the README animations, for the light and the dark themes of GitHub.

Every ``make_*.py`` script in this folder draws its pictures with the helpers below on a
rounded card, writes a GIF with one colour palette for all its pictures, and exists in
a light variant and a ``_dark`` variant made from the same function.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, FancyBboxPatch
from PIL import Image
from scipy.spatial import cKDTree

FIGURES = Path(__file__).resolve().parent / "figures"
WIDTH, HEIGHT, DPI = 12.6, 6.3, 100  # inches and dots per inch, 1260 x 630 pixels

# The three algorithms take the first three categorical slots, which stay distinct for
# every kind of colour vision in both themes. ``common`` and ``host`` are only ever drawn
# next to grey, and the rejected sources of the quality cuts only next to grey as well.
THEMES = {
    "light": dict(
        bg="#ffffff",
        card="#f6f8fa",
        border="#d0d7de",
        text="#1f2328",
        sub="#59636e",
        inactive="#a8b0b8",
        field="#b9c1c9",
        other="#6e7781",
        accent="#1f6feb",
        dbscan="#257de0",
        optics="#f47230",
        hdbscan="#00b894",
        common="#6a4ce2",
        host="#f2a600",
        reject="#ec4647",
    ),
    "dark": dict(
        bg="#0d1117",
        card="#161b22",
        border="#30363d",
        text="#e6edf3",
        sub="#8b949e",
        inactive="#484f58",
        field="#4d5660",
        other="#8b949e",
        accent="#58a6ff",
        dbscan="#338ced",
        optics="#e76624",
        hdbscan="#00a888",
        common="#9887ef",
        host="#d28e05",
        reject="#eb6263",
    ),
}
P = dict(THEMES["light"])


def set_theme(name: str) -> None:
    P.clear()
    P.update(THEMES[name])


def suffix(theme: str) -> str:
    return "_dark" if theme == "dark" else ""


def new_figure(height: float = HEIGHT) -> Figure:
    """An empty figure with the card drawn on it, ``height`` in inches."""
    fig = Figure(figsize=(WIDTH, height), dpi=DPI, facecolor=P["bg"])
    FigureCanvasAgg(fig)
    mx, my = 0.08 / WIDTH, 0.08 / height
    fig.add_artist(
        FancyBboxPatch(
            (mx, my),
            1 - 2 * mx,
            1 - 2 * my,
            boxstyle="round,pad=0,rounding_size=0.012",
            transform=fig.transFigure,
            fc=P["card"],
            ec=P["border"],
            lw=1.0,
            zorder=-5,
        )
    )
    return fig


def header(fig: Figure, number: int, title: str, sub: str) -> None:
    """Numbered title at the top left of the card, with one explanatory line below it."""
    h = fig.get_figheight()
    y, y_sub, r = 1 - 0.5985 / h, 1 - 0.945 / h, 0.11 / h
    fig.add_artist(
        Ellipse(
            (0.048, y),
            2 * r * h / WIDTH,
            2 * r,
            transform=fig.transFigure,
            color=P["accent"],
            zorder=5,
        )
    )
    fig.text(
        0.048,
        y,
        str(number),
        fontsize=15,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        zorder=6,
    )
    fig.text(0.075, y, title, fontsize=19, fontweight="bold", color=P["text"], va="center")
    fig.text(0.075, y_sub, sub, fontsize=12.5, color=P["sub"], va="center")


def footer(fig: Figure, text: str) -> None:
    y = 0.2205 / fig.get_figheight()
    fig.text(0.5, y, text, fontsize=11, color=P["sub"], ha="center", va="center")


def panel(
    fig: Figure,
    rect,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
):
    """Axes with the colours of the theme and recessive grid and spines."""
    ax = fig.add_axes(rect)
    ax.set_facecolor(P["card"])
    for spine in ax.spines.values():
        spine.set_color(P["border"])
    ax.tick_params(colors=P["sub"], labelsize=10, length=3)
    ax.grid(color=P["border"], lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12, color=P["text"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, color=P["text"])
    if title:
        ax.set_title(title, fontsize=12.5, color=P["text"], loc="left", pad=6)
    return ax


def note(ax, x, y, text, colour=None, size=11.5, **kw):
    """Text in axes fractions."""
    kw.setdefault("ha", "left")
    kw.setdefault("va", "top")
    return ax.text(
        x, y, text, transform=ax.transAxes, fontsize=size, color=colour or P["text"], **kw
    )


def to_image(fig: Figure) -> Image.Image:
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def save_gif(frames: list[Image.Image], durations: list[int], out: Path) -> None:
    """One palette for every picture, built from a few of them plus the theme colours."""
    picks = (frames[0], frames[len(frames) // 3], frames[2 * len(frames) // 3], frames[-1])
    sheet = Image.new("RGB", (frames[0].width, len(picks) * frames[0].height))
    for i, f in enumerate(picks):
        sheet.paste(f, (0, i * f.height))
    theme = [int(round(255 * v)) for key in P for v in to_rgb(P[key])]
    greys = [int(v) for v in np.linspace(0, 255, 16) for _ in range(3)]
    n = 256 - len(P) - 16
    base = sheet.quantize(colors=n, method=Image.Quantize.MEDIANCUT).getpalette()[: 3 * n]
    colours = base + greys + theme
    tree = cKDTree(np.array(colours, dtype=float).reshape(-1, 3))
    quantised = []
    for f in frames:
        idx = tree.query(np.asarray(f).reshape(-1, 3).astype(float))[1].astype(np.uint8)
        im = Image.fromarray(idx.reshape(f.height, f.width), mode="P")
        im.putpalette(colours)
        quantised.append(im)
    out.parent.mkdir(parents=True, exist_ok=True)
    quantised[0].save(
        out, save_all=True, append_images=quantised[1:], duration=durations, loop=0, optimize=True
    )
    print(
        f"{out}  {len(frames)} pictures, {sum(durations) / 1000:.0f} s, "
        f"{out.stat().st_size / 1e6:.2f} MB"
    )


def run(make, name: str, themes=("light", "dark"), out_dir: Path | None = None) -> None:
    """Call ``make() -> (frames, durations)`` for every theme and write the GIFs."""
    for theme in themes:
        set_theme(theme)
        frames, durations = make()
        save_gif(frames, durations, (out_dir or FIGURES) / f"{name}{suffix(theme)}.gif")


def cli(doc: str, make, name: str) -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--theme", default="both", choices=("light", "dark", "both"))
    ap.add_argument("--out-dir", default=None, help="docs/figures when not given")
    args = ap.parse_args()
    themes = ("light", "dark") if args.theme == "both" else (args.theme,)
    run(make, name, themes, Path(args.out_dir) if args.out_dir else None)
