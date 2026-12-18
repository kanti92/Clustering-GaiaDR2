"""Figure 4 of the README, the consensus of the three algorithms (consensus.gif).

The members found by DBSCAN, OPTICS and HDBSCAN in the synthetic cone of ``gaiaclust
demo``, the DOH flag of every star (Y or N per algorithm), the combined sample (found by
any) and the common sample (found by all three, ``YYY``), with their purity and
completeness against the injected group. The flags come from ``compare_members``.

    python docs/make_consensus.py --theme dark
"""

from __future__ import annotations

import numpy as np
from readme_style import P, cli, footer, header, new_figure, note, panel, to_image

from gaiaclust import run_pipeline
from gaiaclust.synthetic import make_synthetic_region

METHODS = ("dbscan", "optics", "hdbscan")
NAMES = {"dbscan": "DBSCAN", "optics": "OPTICS", "hdbscan": "HDBSCAN"}
COLUMNS = 16  # the flag grid has this many columns


def make():
    region = make_synthetic_region(seed=0)
    result = run_pipeline(region.catalogue, host=region.host)
    cat = result.catalogue
    truth = cat.set_index("source_id")["is_member"]
    n_true = int(truth.sum())
    combined = result.comparison.combined.sort_values("flags", ascending=False)
    combined = combined.reset_index(drop=True)  # YYY first, then the partial flags
    common = result.comparison.common
    colours = {m: P[m] for m in METHODS}

    def scores(sample):
        hit = truth.reindex(sample["source_id"]).to_numpy()
        return hit.mean(), hit.sum() / n_true

    def members_panel(fig, rect, title, frame, colour, hollow=None, labels=(True, True)):
        ax = panel(
            fig,
            rect,
            r"$\mu_{\alpha^*}$ [mas yr$^{-1}$]" if labels[0] else None,
            r"$\mu_\delta$ [mas yr$^{-1}$]" if labels[1] else None,
            title,
        )
        ax.scatter(cat["pmra"], cat["pmdec"], s=5, c=P["field"], lw=0)
        if frame is not None:
            ax.scatter(frame["pmra"], frame["pmdec"], s=22, c=colour, lw=0, zorder=4)
        if hollow is not None:
            ax.scatter(
                hollow["pmra"],
                hollow["pmdec"],
                s=34,
                facecolors="none",
                edgecolors=P["text"],
                lw=1.1,
                zorder=5,
            )
        ax.set_xlim(-16, -5.5)
        ax.set_ylim(-26, -15.5)
        return ax

    def picture(shown, flags, stage):
        """``shown`` member panels, ``flags`` stars of the grid, ``stage`` 1 combined, 2 common."""
        fig = new_figure()
        header(
            fig,
            4,
            "Consensus of the three algorithms",
            "every star gets a Y or N per algorithm, and the stars found by all three are the "
            "robust core",
        )
        for i, m in enumerate(METHODS):
            frame = result.members[m] if i < shown else None
            n = f"  ·  {len(result.members[m])} members" if i < shown else ""
            members_panel(
                fig,
                (0.065 + 0.235 * i, 0.50, 0.19, 0.28),
                NAMES[m] + n,
                frame,
                colours[m],
                labels=(False, i == 0),
            )
        # The grid of flags, one square per star of the combined sample
        ax = panel(fig, (0.065, 0.12, 0.41, 0.29))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(
            "DOH flags, found by DBSCAN / OPTICS / HDBSCAN",
            fontsize=12.5,
            color=P["text"],
            loc="left",
            pad=6,
        )
        rows = int(np.ceil(len(combined) / COLUMNS))
        ax.set_xlim(-0.6, COLUMNS - 0.4)
        ax.set_ylim(rows - 0.4, -1.6)
        for k in range(min(flags, len(combined))):
            r, c = divmod(k, COLUMNS)
            flag = combined.loc[k, "flags"]
            full = flag == "Y" * len(METHODS)
            ax.scatter(
                c,
                r,
                s=340,
                marker="s",
                c=P["common"] if full else P["card"],
                edgecolors=P["common"] if full else P["text"],
                lw=1.0,
            )
            for j, ch in enumerate(flag):
                ax.text(
                    c + 0.28 * (j - 1),
                    r,
                    ch,
                    fontsize=8,
                    ha="center",
                    va="center",
                    color="white" if full else colours[METHODS[j]],
                    fontweight="bold",
                )
        if 0 < flags < len(combined):
            k = flags - 1
            r, c = divmod(k, COLUMNS)
            ax.scatter(c, r, s=470, marker="s", facecolors="none", edgecolors=P["accent"], lw=1.6)
            note(
                ax,
                0.0,
                0.99,
                f"source {combined.loc[k, 'source_id']}  ·  {combined.loc[k, 'flags']}",
                colour=P["accent"],
                size=11,
                va="top",
            )
        if flags >= len(combined):
            counts = combined["flags"].value_counts()
            text = "   ".join(f"{f} {n}" for f, n in counts.items())
            note(ax, 0.0, 0.99, text, colour=P["text"], size=11.5, va="top")
        # The consensus
        rect = (0.555, 0.12, 0.27, 0.29)
        if stage == 0:
            members_panel(fig, rect, "Consensus", None, None)
        elif stage == 1:
            members_panel(
                fig,
                rect,
                f"Combined sample, found by any  ·  {len(combined)}",
                combined,
                P["common"],
            )
        else:
            members_panel(
                fig,
                rect,
                f"Common sample, found by all (YYY)  ·  {len(common)}",
                common,
                P["common"],
                hollow=result.comparison.uncommon,
            )
        if stage >= 1:
            pur, com = scores(combined)
            fig.text(
                0.845,
                0.40,
                "against the\ninjected group",
                fontsize=10.5,
                color=P["sub"],
                va="top",
                linespacing=1.3,
            )
            fig.text(
                0.845,
                0.32,
                f"combined\npurity {pur:.2f}\ncompleteness {com:.2f}",
                fontsize=10.5,
                color=P["common"],
                va="top",
                linespacing=1.3,
            )
        if stage >= 2:
            pur, com = scores(common)
            fig.text(
                0.845,
                0.22,
                f"common\npurity {pur:.2f}\ncompleteness {com:.2f}",
                fontsize=10.5,
                color=P["common"],
                va="top",
                linespacing=1.3,
                fontweight="bold",
            )
        footer(
            fig,
            "Synthetic cone of gaiaclust demo, the hollow rings are the stars found by "
            "only some of the algorithms",
        )
        return to_image(fig)

    frames, durations = [picture(0, 0, 0)], [1200]
    for i in range(1, 4):
        frames.append(picture(i, 0, 0))
        durations.append(1500)
    n = len(combined)
    for k in list(range(1, 12)) + list(range(13, n - 12, 6)) + list(range(n - 11, n + 1)):
        frames.append(picture(3, k, 0))
        durations.append(260 if 12 < k < n - 11 else 420)
    durations[-1] = 1800
    frames.append(picture(3, n, 1))
    durations.append(2600)
    frames.append(picture(3, n, 2))
    durations.append(4500)
    return frames, durations


if __name__ == "__main__":
    cli(__doc__, make, "consensus")
