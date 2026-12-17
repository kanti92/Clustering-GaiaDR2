"""Diagnostic figure for a selected group.

The figure is built with the object-oriented Matplotlib API, so importing this module
never changes the global backend.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

LABELS = {
    "ra": r"$\alpha$ [deg]",
    "dec": r"$\delta$ [deg]",
    "pmra": r"$\mu_{\alpha^*}$ [mas yr$^{-1}$]",
    "pmdec": r"$\mu_\delta$ [mas yr$^{-1}$]",
    "parallax": r"$\varpi$ [mas]",
    "pm": r"$\mu$ [mas yr$^{-1}$]",
    "Bp_Rp": r"$G_{BP} - G_{RP}$ [mag]",
    "G_abs": r"$M_G$ [mag]",
    "H": r"$H_G$ [mag]",
}

# (x, y, invert y) for the six panels.
PANELS = (
    ("pmra", "pmdec", False),
    ("ra", "dec", False),
    ("pm", "parallax", False),
    ("Bp_Rp", "H", True),
    ("Bp_Rp", "G_abs", True),
    ("Bp_Rp", "parallax", False),
)


def plot_diagnostics(
    field: pd.DataFrame,
    groups: Mapping[str, pd.DataFrame],
    host: Mapping[str, float] | None = None,
    title: str | None = None,
    path: str | os.PathLike[str] | None = None,
) -> Figure:
    """Six-panel figure of the field and one or more member lists.

    Panels show proper motions, sky positions, total proper motion against parallax, the
    reduced-proper-motion diagram, the colour-absolute magnitude diagram and colour
    against parallax. ``field`` and every frame of ``groups`` need the columns produced
    by :func:`herbigclust.features.add_features`. Panels whose columns are missing are
    left empty. ``groups`` are drawn in order, so put the most selective list last.
    """
    fig = Figure(figsize=(15, 9.5))
    axes = fig.subplots(2, 3)
    colours = ["#4C9BE8", "#F28E2B", "#2CA02C", "#9467BD"]
    for ax, (x, y, invert) in zip(axes.flat, PANELS, strict=True):
        if x not in field.columns or y not in field.columns:
            ax.set_axis_off()
            continue
        ax.scatter(field[x], field[y], s=4, c="0.75", lw=0, label=f"Gaia sources ({len(field)})")
        for (name, members), colour in zip(groups.items(), colours, strict=False):
            ax.scatter(
                members[x],
                members[y],
                s=18,
                c=colour,
                edgecolors="k",
                linewidths=0.3,
                label=f"{name} ({len(members)})",
            )
        if host is not None and x in host and y in host:
            ax.scatter(
                host[x], host[y], marker="*", s=260, c="#D62728", edgecolors="k", label="host star"
            )
        if x == "pmra" and len(groups):
            _zoom_on(ax, pd.concat(list(groups.values())), x, y)
        ax.set_xlabel(LABELS.get(x, x), fontsize=12)
        ax.set_ylabel(LABELS.get(y, y), fontsize=12)
        if x == "ra":
            ax.invert_xaxis()
        if invert:
            ax.invert_yaxis()
        ax.tick_params(labelsize=10)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=10, loc="best", framealpha=0.9)
    if title:
        fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=130)
    return fig


def _zoom_on(ax: Axes, members: pd.DataFrame, x: str, y: str, pad: float = 4.0) -> None:
    """Centre the proper-motion panel on the members, where the structure is."""
    cx, cy = np.nanmedian(members[x]), np.nanmedian(members[y])
    half = pad * max(np.nanstd(members[x]), np.nanstd(members[y]), 0.5) + 3.0
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
