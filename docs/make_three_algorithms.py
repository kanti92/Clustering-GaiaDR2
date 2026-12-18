"""Figure 3 of the README, the three algorithms (three_algorithms.gif).

The filtered synthetic cone of ``gaiaclust demo`` in the standardised (X, Y, Z, pmra,
pmdec) space, two projections of it, and how each algorithm finds the young group.
DBSCAN reads its ``eps`` from the knee of the sorted k-distance curve, OPTICS cuts the
main valley of its reachability plot, and HDBSCAN keeps the members of its cluster with a
membership probability above the threshold. Everything comes from the package
(``run_pipeline``, ``k_distances``, ``run_hdbscan``), nothing is reimplemented here.

    python docs/make_three_algorithms.py --theme dark
"""

from __future__ import annotations

import numpy as np
from readme_style import P, cli, footer, header, new_figure, note, panel, to_image

from gaiaclust import run_pipeline
from gaiaclust.clustering import k_distances, run_hdbscan
from gaiaclust.features import MEMBERSHIP_FEATURES, standardize
from gaiaclust.synthetic import make_synthetic_region

PROJECTIONS = (("Y", "pmra"), ("pmra", "pmdec"))
AXIS = {"X": "X", "Y": "Y", "pmra": r"$\mu_{\alpha^*}$", "pmdec": r"$\mu_\delta$"}
EXPLAIN = {
    "dbscan": "DBSCAN joins points that have at least min_samples neighbours within eps.\n"
    "The sorted distance to the 19th neighbour has a low plateau, the dense group, and a knee\n"
    "where the field begins. eps is read at that knee.",
    "optics": "OPTICS orders the points by reachability distance, and a dense cluster is a "
    "valley in\nthat order. Cutting the plot at eps, the knee of the sorted reachability "
    "distances,\nextracts the valleys as clusters.",
    "hdbscan": "HDBSCAN builds a hierarchy of clusters over all densities and keeps the most "
    "stable ones.\nEvery point gets a membership probability, and only members above the "
    "threshold\nare kept.",
}


def make():
    region = make_synthetic_region(seed=0)
    result = run_pipeline(region.catalogue, host=region.host)
    cfg = result.config
    X, _ = standardize(result.catalogue)
    col = {name: i for i, name in enumerate(MEMBERSHIP_FEATURES)}
    kd = k_distances(X, cfg.dbscan_min_samples)
    optics = result.results["optics"]
    reach = np.where(np.isfinite(optics.reachability), optics.reachability, 2.2)
    loose = run_hdbscan(X, cfg.hdbscan_min_cluster_size, cfg.hdbscan_min_samples, 0.0)
    probs = loose.probabilities[loose.labels == result.selection["hdbscan"][0]]
    colours = {"dbscan": P["dbscan"], "optics": P["optics"], "hdbscan": P["hdbscan"]}

    def projections(fig, method, show):
        """The two projections, grey, or coloured by the labels of ``method``."""
        for j, (a, b) in enumerate(PROJECTIONS):
            ax = panel(
                fig,
                (0.065, 0.49 - 0.35 * j, 0.255, 0.27),
                AXIS[a] + " (standardised)",
                AXIS[b] + " (standardised)",
            )
            xa, xb = X[:, col[a]], X[:, col[b]]
            if not show:
                ax.scatter(xa, xb, s=5, c=P["field"], lw=0)
            else:
                labels = result.results[method].labels
                sel = result.selection[method][0]
                noise, other, mine = labels == -1, (labels != -1) & (labels != sel), labels == sel
                ax.scatter(xa[noise], xb[noise], s=5, c=P["field"], lw=0)
                ax.scatter(xa[other], xb[other], s=7, c=P["other"], lw=0)
                ax.scatter(xa[mine], xb[mine], s=16, c=colours[method], lw=0, zorder=4)
                if j == 0:
                    note(ax, 0.97, 0.97, "selected cluster", colour=colours[method], ha="right")
                    note(ax, 0.97, 0.89, "other clusters", colour=P["other"], ha="right")
                    note(ax, 0.97, 0.81, "noise", colour=P["sub"], ha="right")
            if j == 1:
                ax.set_xlim(-2.2, 2.2)
                ax.set_ylim(-2.6, 1.8)
            else:
                ax.set_xlim(-2.5, 3.5)
                ax.set_ylim(-2.6, 2.6)
        fig.text(
            0.065,
            0.79,
            "Standardised space, two of its ten projections",
            fontsize=12.5,
            color=P["text"],
            va="center",
        )

    def diagnostic(fig, method, progress, cut):
        """The curve of ``method``, drawn up to ``progress`` (0 to 1), with its cut if ``cut``."""
        colour = colours[method]
        rect = (0.42, 0.40, 0.55, 0.39)
        if method == "dbscan":
            ax = panel(
                fig,
                rect,
                "sources, sorted",
                f"distance to the {cfg.dbscan_min_samples}th neighbour",
                "DBSCAN  ·  sorted k-distance curve",
            )
            n = int(progress * len(kd))
            ax.plot(np.arange(n), kd[:n], color=colour, lw=2.0)
            ax.set_xlim(0, len(kd))
            ax.set_ylim(0, 2.2)
            if cut:
                eps = result.results["dbscan"].params["eps"]
                knee = int(np.searchsorted(kd, eps))
                ax.axhline(eps, color=P["text"], lw=1.2, ls=(0, (4, 2)))
                ax.scatter([knee], [eps], s=60, color=P["text"], zorder=5)
                ax.annotate(
                    f"knee of the lower half, eps = {eps:.3f}",
                    (knee, eps),
                    (knee + 120, eps + 0.6),
                    fontsize=11.5,
                    color=P["text"],
                    arrowprops=dict(arrowstyle="-", color=P["sub"], lw=0.9),
                )
                note(ax, 0.03, 0.95, "the dense group, a short low plateau", colour=P["sub"])
        elif method == "optics":
            ax = panel(
                fig,
                rect,
                "sources, in the OPTICS order",
                "reachability distance",
                "OPTICS  ·  reachability plot",
            )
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
                    (pos.mean() + 150, 1.3),
                    fontsize=11.5,
                    color=P["text"],
                    arrowprops=dict(arrowstyle="-", color=P["sub"], lw=0.9),
                )
        else:
            ax = panel(
                fig,
                rect,
                "membership probability",
                "members",
                "HDBSCAN  ·  membership probabilities in the group's cluster",
            )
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
                    0.03,
                    0.95,
                    f"threshold {cfg.hdbscan_min_probability:g}, members below it become noise",
                    colour=P["text"],
                )

    def picture(method, progress, cut, show, final=False):
        fig = new_figure()
        header(
            fig,
            3,
            "Three density-based algorithms",
            "the same standardised space, three ways to pick out the dense group from the field",
        )
        projections(fig, method, show)
        diagnostic(fig, method, progress, cut)
        fig.text(
            0.42, 0.30, EXPLAIN[method], fontsize=11, color=P["sub"], va="top", linespacing=1.45
        )
        if final:
            counts = "  ·  ".join(f"{m.upper()} {len(result.members[m])}" for m in colours)
            fig.text(
                0.42,
                0.13,
                "members of the group found, " + counts,
                fontsize=12,
                color=P["text"],
                va="center",
                fontweight="bold",
            )
        elif show:
            res = result.results[method]
            fig.text(
                0.42,
                0.13,
                f"{res.n_clusters} clusters, {res.n_noise} noise points, "
                f"{len(result.members[method])} members in the cluster of the host star",
                fontsize=12,
                color=colours[method],
                va="center",
                fontweight="bold",
            )
        footer(
            fig,
            f"Synthetic cone of gaiaclust demo, {len(X)} sources after the quality "
            "cuts, pipeline defaults",
        )
        return to_image(fig)

    frames, durations = [], []
    for method in ("dbscan", "optics", "hdbscan"):
        for p in np.linspace(0, 1, 7):
            frames.append(picture(method, p, False, False))
            durations.append(1000 if p == 0 else 260)
        frames.append(picture(method, 1.0, True, False))
        durations.append(2200)
        frames.append(picture(method, 1.0, True, True))
        durations.append(2800)
    frames.append(picture("hdbscan", 1.0, True, True, final=True))
    durations.append(3500)
    return frames, durations


if __name__ == "__main__":
    cli(__doc__, make, "three_algorithms")
