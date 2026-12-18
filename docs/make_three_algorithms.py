"""Figure 3 of the README, the three algorithms (three_algorithms_side_by_side.gif).

The filtered synthetic cone of ``gaiaclust demo`` in the standardised (X, Y, Z, pmra,
pmdec) space, and how each algorithm finds the young group, one row per algorithm and
the three at the same time. DBSCAN reads its ``eps`` from the knee of the sorted
k-distance curve, OPTICS cuts the main valley of its reachability plot, and HDBSCAN keeps
the members of its cluster with a membership probability above the threshold. Each row
ends with the proper-motion projection coloured by the clusters it found. Everything
comes from the package (``run_pipeline``, ``k_distances``, ``run_hdbscan``), nothing is
reimplemented here.

    python docs/make_three_algorithms.py --theme dark
"""

from __future__ import annotations

import textwrap

import numpy as np
from readme_style import P, cli, footer, header, new_figure, note, panel, to_image

from gaiaclust import run_pipeline
from gaiaclust.clustering import k_distances, run_hdbscan
from gaiaclust.features import MEMBERSHIP_FEATURES, standardize
from gaiaclust.synthetic import make_synthetic_region

FIG_HEIGHT = 11.3  # inches, 1260 x 1130 pixels
ROW_H, PANEL_H = 3.05, 1.6  # inches, one row per algorithm and its panels
METHODS = ("dbscan", "optics", "hdbscan")
TITLE = {
    "dbscan": "DBSCAN  ·  neighbours within a radius",
    "optics": "OPTICS  ·  an ordering by reachability",
    "hdbscan": "HDBSCAN  ·  a hierarchy over all densities",
}
EXPLAIN = {
    "dbscan": "joins points with at least min_samples neighbours within eps, and eps is read "
    "at the knee of the sorted k-distance curve, where the dense group ends and the field begins",
    "optics": "orders the points by reachability distance, so a dense cluster is a valley in "
    "the plot, and cuts the valleys at the eps given by the knee of the sorted reachabilities",
    "hdbscan": "builds a hierarchy of clusters over all densities, keeps the most stable ones "
    "and gives each point a membership probability, of which only members above the threshold stay",
}


def make():
    region = make_synthetic_region(seed=0)
    result = run_pipeline(region.catalogue, host=region.host)
    cfg = result.config
    X, _ = standardize(result.catalogue)
    col = {name: i for i, name in enumerate(MEMBERSHIP_FEATURES)}
    pma, pmd = X[:, col["pmra"]], X[:, col["pmdec"]]
    kd = k_distances(X, cfg.dbscan_min_samples)
    optics = result.results["optics"]
    reach = np.where(np.isfinite(optics.reachability), optics.reachability, 2.2)
    loose = run_hdbscan(X, cfg.hdbscan_min_cluster_size, cfg.hdbscan_min_samples, 0.0)
    probs = loose.probabilities[loose.labels == result.selection["hdbscan"][0]]
    n_common = len(result.comparison.common)

    # Rows between the header and the footer, each with its title, its explanation on two
    # lines, the diagnostic panel on the left and the proper-motion projection on the right.
    def frac(inches):
        return inches / FIG_HEIGHT

    def row_top(i):
        return 1 - frac(1.35 + i * ROW_H)

    panel_h = frac(PANEL_H)
    explain = {m: textwrap.fill(t, 132) for m, t in EXPLAIN.items()}

    def projection(fig, i, method, show):
        y0 = row_top(i) - frac(0.85) - panel_h
        ax = panel(
            fig, (0.735, y0, 0.225, panel_h), r"$\mu_{\alpha^*}$ (std.)", r"$\mu_\delta$ (std.)"
        )
        if not show:
            ax.scatter(pma, pmd, s=4, c=P["field"], lw=0)
            if i == 0:
                note(ax, 0.97, 0.05, "all sources", colour=P["sub"], ha="right", va="bottom")
        else:
            labels = result.results[method].labels
            sel = result.selection[method][0]
            noise, other, mine = labels == -1, (labels != -1) & (labels != sel), labels == sel
            ax.scatter(pma[noise], pmd[noise], s=4, c=P["field"], lw=0)
            ax.scatter(pma[other], pmd[other], s=6, c=P["other"], lw=0)
            ax.scatter(pma[mine], pmd[mine], s=14, c=P[method], lw=0, zorder=4)
            if i == 0:
                for k, (text, colour) in enumerate(
                    (
                        ("noise", P["sub"]),
                        ("other clusters", P["other"]),
                        ("host's cluster", P[method]),
                    )
                ):
                    note(
                        ax,
                        0.97,
                        0.05 + 0.13 * k,
                        text,
                        colour=colour,
                        ha="right",
                        va="bottom",
                        size=10.5,
                    )
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-3.1, 1.8)
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0])

    def diagnostic(fig, i, method, progress, cut):
        y0 = row_top(i) - frac(0.85) - panel_h
        rect = (0.085, y0, 0.56, panel_h)
        colour = P[method]
        if method == "dbscan":
            ax = panel(
                fig,
                rect,
                f"sources, sorted by distance to the {cfg.dbscan_min_samples}th neighbour",
                "k-distance",
            )
            n = int(progress * len(kd))
            ax.plot(np.arange(n), kd[:n], color=colour, lw=2.0)
            ax.set_xlim(0, len(kd))
            ax.set_ylim(0, 2.2)
            if cut:
                eps = result.results["dbscan"].params["eps"]
                knee = int(np.searchsorted(kd, eps))
                ax.axhline(eps, color=P["text"], lw=1.2, ls=(0, (4, 2)))
                ax.scatter([knee], [eps], s=50, color=P["text"], zorder=5)
                ax.annotate(
                    f"knee, eps = {eps:.3f}",
                    (knee, eps),
                    (knee + 120, eps + 0.7),
                    fontsize=11,
                    color=P["text"],
                    arrowprops=dict(arrowstyle="-", color=P["sub"], lw=0.9),
                )
                note(
                    ax,
                    0.02,
                    0.94,
                    "the dense group, a short low plateau",
                    colour=P["sub"],
                    size=10.5,
                )
        elif method == "optics":
            ax = panel(fig, rect, "sources, in the OPTICS order", "reachability")
            n = int(progress * len(reach))
            ax.fill_between(np.arange(n), 0, reach[:n], color=colour, lw=0, step="mid")
            ax.set_xlim(0, len(reach))
            ax.set_ylim(0, 2.2)
            if cut:
                eps = optics.params["eps"]
                ax.axhline(eps, color=P["text"], lw=1.2, ls=(0, (4, 2)))
                pos = np.flatnonzero(
                    optics.labels[optics.ordering] == result.selection["optics"][0]
                )
                ax.axvspan(pos.min() - 3, pos.max() + 3, color=P["text"], alpha=0.1, lw=0)
                ax.annotate(
                    f"the main valley, cut at eps = {eps:.3f}",
                    (pos.mean(), eps),
                    (pos.mean() + 150, 1.45),
                    fontsize=11,
                    color=P["text"],
                    arrowprops=dict(arrowstyle="-", color=P["sub"], lw=0.9),
                )
        else:
            ax = panel(fig, rect, "membership probability in the host's cluster", "members")
            bins = np.linspace(0, 1, 21)
            shown = probs[: int(progress * len(probs))]
            kept = shown >= cfg.hdbscan_min_probability
            ax.hist(shown[kept], bins=bins, color=colour, lw=0)
            ax.hist(shown[~kept], bins=bins, color=P["other"], lw=0)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 36)
            if cut:
                ax.axvline(cfg.hdbscan_min_probability, color=P["text"], lw=1.2, ls=(0, (4, 2)))
                note(
                    ax,
                    0.02,
                    0.94,
                    f"threshold {cfg.hdbscan_min_probability:g}, members below it become noise",
                    colour=P["text"],
                    size=10.5,
                )

    def row_text(fig, i, method, progress, cut, show):
        y = row_top(i)
        fig.text(
            0.05, y, TITLE[method], fontsize=13.5, fontweight="bold", color=P[method], va="center"
        )
        fig.text(
            0.05,
            y - frac(0.26),
            explain[method],
            fontsize=10.5,
            color=P["sub"],
            va="top",
            linespacing=1.4,
        )
        if show:
            res = result.results[method]
            status, colour = (
                f"{res.n_clusters} clusters, {res.n_noise} noise, "
                f"{len(result.members[method])} members in the host's cluster",
                P[method],
            )
        elif cut:
            status, colour = "clusters cut from the curve", P["text"]
        else:
            status, colour = f"computing, {int(100 * progress)} %", P["sub"]
        fig.text(0.96, y, status, fontsize=11.5, color=colour, va="center", ha="right")

    def picture(progress, cut, show, final=False):
        fig = new_figure(FIG_HEIGHT)
        header(
            fig,
            3,
            "Three density-based algorithms",
            "the same standardised space, three ways to pick out the dense group from the "
            "field, run side by side",
        )
        for i, method in enumerate(METHODS):
            row_text(fig, i, method, progress, cut, show)
            diagnostic(fig, i, method, progress, cut)
            projection(fig, i, method, show)
        if final:
            counts = "  ·  ".join(f"{m.upper()} {len(result.members[m])}" for m in METHODS)
            fig.text(
                0.5,
                frac(0.52),
                f"members of the group found, {counts}  ·  found by all three, {n_common} (Fig. 4)",
                fontsize=12,
                color=P["text"],
                va="center",
                ha="center",
                fontweight="bold",
            )
        footer(
            fig,
            f"Synthetic cone of gaiaclust demo, {len(X)} sources after the quality cuts, "
            "pipeline defaults",
        )
        return to_image(fig)

    frames, durations = [], []
    for p in np.linspace(0, 1, 9):
        frames.append(picture(p, False, False))
        durations.append(1200 if p == 0 else 300)
    frames.append(picture(1.0, True, False))
    durations.append(3000)
    frames.append(picture(1.0, True, True))
    durations.append(3500)
    frames.append(picture(1.0, True, True, final=True))
    durations.append(4500)
    return frames, durations


if __name__ == "__main__":
    cli(__doc__, make, "three_algorithms_side_by_side")
