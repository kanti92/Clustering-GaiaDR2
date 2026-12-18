"""Figure 2 of the README, the quality cuts (quality_cuts.gif).

The synthetic cone of ``gaiaclust demo`` loses its sources step by step, duplicates, few
visibility periods, poor parallaxes and a high RUWE, with the counter, the distribution
behind each criterion and one line on why the cut matters. The masks are those of
``gaiaclust.quality`` and the counts are checked against ``apply_quality_cuts``.

    python docs/make_quality_cuts.py --theme dark
"""

from __future__ import annotations

import numpy as np
from readme_style import P, cli, footer, header, new_figure, note, panel, to_image

from gaiaclust.quality import (
    apply_quality_cuts,
    mask_parallax_snr,
    mask_ruwe,
    mask_unique_source,
    mask_visibility_periods,
)
from gaiaclust.synthetic import make_synthetic_region

STEPS = (
    (
        "unique source_id",
        mask_unique_source,
        "a tiled or joined archive query can return the same source twice",
    ),
    (
        "visibility periods > 7",
        mask_visibility_periods,
        "few independent scans leave the five-parameter solution poorly constrained",
    ),
    (
        "parallax S/N > 10",
        mask_parallax_snr,
        "distances come from 1 / parallax, which is only safe for precise parallaxes",
    ),
    (
        "RUWE < 1.4",
        mask_ruwe,
        "a poor single-star fit, as for unresolved binaries and variable young stars",
    ),
)


def make():
    region = make_synthetic_region(seed=0)
    full = region.catalogue
    # The cut-by-cut tables, the mask of the sources that each step removes
    stages, removed = [full], []
    for _, mask, _ in STEPS:
        keep = mask(stages[-1]).fillna(False).astype(bool).to_numpy()
        removed.append(stages[-1].loc[~keep])
        stages.append(stages[-1].loc[keep])
    _, report = apply_quality_cuts(full)
    assert [n for _, n in report.steps] == [len(s) for s in stages[1:]], "counts differ"

    def histogram(ax, step, table):
        """The distribution behind the criterion of ``step``, kept and rejected parts."""
        name = STEPS[step][0]
        kept, lost = P["other"], P["reject"]
        if step == 0:
            dup = table["source_id"].duplicated(keep="first")
            ax.barh([1, 0], [int((~dup).sum()), int(dup.sum())], color=[kept, lost], height=0.55)
            ax.set_yticks([1, 0], ["unique", "repeated"])
            ax.set_xlabel("rows", fontsize=12, color=P["text"])
            ax.text(
                int(dup.sum()) + 40,
                0,
                f"{int(dup.sum())} rows repeat a source_id",
                fontsize=11,
                color=P["text"],
                va="center",
            )
            ax.set_xlim(0, len(table) * 1.1)
            return
        if step == 1:
            x, cut, bins = table["visibility_periods_used"], 7.5, np.arange(2.5, 22.5, 1.0)
            ax.set_xlabel("visibility periods used", fontsize=12, color=P["text"])
            passing = x > 7
        elif step == 2:
            snr = (table["parallax"] / table["parallax_error"]).to_numpy()
            x = np.log10(np.clip(snr, 1e-2, None))
            cut, bins = 1.0, np.linspace(-1.5, 3.0, 46)
            ax.set_xlabel(r"$\varpi / \sigma_\varpi$", fontsize=12, color=P["text"])
            ax.set_xticks([-1, 0, 1, 2, 3], ["0.1", "1", "10", "100", "1000"])
            passing = snr > 10
        else:
            x, cut, bins = table["ruwe"], 1.4, np.linspace(0.6, 4.2, 46)
            ax.set_xlabel("RUWE", fontsize=12, color=P["text"])
            passing = x < 1.4
        counts, _, _ = ax.hist(np.asarray(x)[np.asarray(passing)], bins=bins, color=kept, lw=0)
        ax.hist(np.asarray(x)[~np.asarray(passing)], bins=bins, color=lost, lw=0)
        ax.set_ylim(0, 1.3 * counts.max())
        ax.axvline(cut, color=P["text"], lw=1.2, ls=(0, (4, 2)))
        ax.set_ylabel("sources", fontsize=12, color=P["text"])
        ax.text(
            cut,
            ax.get_ylim()[1] * 0.97,
            " " + name.split(" ", 1)[-1] if step > 0 else "",
            fontsize=11,
            color=P["text"],
            va="top",
            ha="left" if step == 1 else "right" if step == 3 else "left",
        )

    def picture(step, highlight):
        """After ``step`` cuts, with the sources removed by the next one shown if ``highlight``."""
        fig = new_figure()
        header(
            fig,
            2,
            "Quality cuts",
            "only sources whose five-parameter solution can be trusted go on to the clustering",
        )
        table = stages[step]
        ax = panel(
            fig,
            (0.075, 0.13, 0.34, 0.64),
            r"$\alpha$ [deg]",
            r"$\delta$ [deg]",
            "The cone on the sky",
        )
        ax.scatter(table["ra"], table["dec"], s=5, c=P["field"], lw=0)
        if highlight:
            lost = removed[step]
            ax.scatter(lost["ra"], lost["dec"], s=16, c=P["reject"], lw=0, zorder=4)
            note(ax, 0.97, 0.97, f"{len(lost)} removed", colour=P["reject"], size=13, ha="right")
        ax.set_xlim(region.host["ra"] + 1.15, region.host["ra"] - 1.15)
        ax.set_ylim(region.host["dec"] - 1.15, region.host["dec"] + 1.15)
        ax.set_aspect("equal")
        note(ax, 0.03, 0.97, f"{len(table)} sources", size=15, colour=P["text"])
        # The criterion
        ax = panel(fig, (0.52, 0.50, 0.45, 0.27))
        shown = step if highlight else step - 1
        if shown >= 0:
            ax.set_title(
                f"Criterion  ·  {STEPS[shown][0]}",
                fontsize=12.5,
                color=P["text"],
                loc="left",
                pad=6,
            )
            histogram(ax, shown, stages[shown])
        else:
            ax.set_title("Criterion", fontsize=12.5, color=P["text"], loc="left", pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            note(
                ax,
                0.5,
                0.5,
                "the synthetic cone, before any cut",
                colour=P["sub"],
                ha="center",
                va="center",
                size=12,
            )
        # The table of cuts
        fig.text(0.52, 0.405, "cut", fontsize=11, color=P["sub"], va="center")
        fig.text(0.735, 0.405, "left", fontsize=11, color=P["sub"], va="center", ha="right")
        fig.text(
            0.52,
            0.375,
            f"{'input':<26s}",
            fontsize=11.5,
            color=P["text"],
            va="center",
            family="monospace",
        )
        fig.text(
            0.735,
            0.375,
            f"{len(full)}",
            fontsize=11.5,
            color=P["text"],
            va="center",
            ha="right",
            family="monospace",
        )
        for i in range(step):
            y = 0.375 - 0.07 * (i + 1)
            bold = i == step - 1 and not highlight
            colour = P["text"] if bold else P["sub"]
            fig.text(
                0.52,
                y,
                STEPS[i][0],
                fontsize=11.5,
                color=colour,
                va="center",
                family="monospace",
                fontweight="bold" if bold else "normal",
            )
            fig.text(
                0.735,
                y,
                f"{len(stages[i + 1])}",
                fontsize=11.5,
                color=colour,
                va="center",
                ha="right",
                family="monospace",
                fontweight="bold" if bold else "normal",
            )
            fig.text(0.52, y - 0.031, STEPS[i][2], fontsize=10.5, color=colour, va="center")
        footer(fig, "Synthetic cone of gaiaclust demo, 8 % of its rows deliberately degraded")
        return to_image(fig)

    frames, durations = [picture(0, False)], [1800]
    for step in range(len(STEPS)):
        frames.append(picture(step, True))
        durations.append(2200)
        frames.append(picture(step + 1, False))
        durations.append(1800)
    durations[-1] = 4500
    return frames, durations


if __name__ == "__main__":
    cli(__doc__, make, "quality_cuts")
