"""Figure 1 of the README, what Gaia measures (what_gaia_measures.gif).

A synthetic field of stars moves on the sky for five years. Every star drifts with its
proper motion and wobbles on its yearly parallax ellipse, the stars of a young group in
parallel and the field stars in all directions. The track of one star is followed in a
zoomed panel, where the five astrometric parameters are named, and the last panel shows
that the group shares its parallax and proper motion while the field stars scatter.

    python docs/make_what_gaia_measures.py --theme dark
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import FancyArrowPatch
from readme_style import P, cli, footer, header, new_figure, note, panel, to_image

from gaiaclust.features import total_proper_motion
from gaiaclust.synthetic import astrometric_track, make_synthetic_region

YEARS = np.linspace(0.0, 5.0, 26)  # the epochs of the animation, in years from the start
EXAGGERATION = 9000.0  # the motions on the sky panel are this much larger than they are
N_SKY_FIELD = 90  # field stars drawn on the sky panel (all of them go in the last panel)


def make():
    region = make_synthetic_region(n_field=400, n_members=40, seed=3, n_duplicates=0)
    cat = region.catalogue
    members = cat["is_member"].to_numpy()
    sky = np.r_[np.flatnonzero(members), np.flatnonzero(~members)[:N_SKY_FIELD]]
    dra, ddec = astrometric_track(
        cat["ra"],
        cat["dec"],
        cat["parallax"],
        cat["pmra"],
        cat["pmdec"],
        2015.0 + YEARS,
        ref_epoch_yr=2015.0,
    )
    cosd = np.cos(np.deg2rad(cat["dec"].to_numpy()))[:, None]
    ra_t = cat["ra"].to_numpy()[:, None] + EXAGGERATION * dra / 3.6e6 / cosd
    dec_t = cat["dec"].to_numpy()[:, None] + EXAGGERATION * ddec / 3.6e6
    star = 0  # the followed star, the host star at the centre of the cone, a member
    plx, pmra, pmdec = (float(cat.loc[star, k]) for k in ("parallax", "pmra", "pmdec"))
    ellipse = (dra[star] - pmra * YEARS, ddec[star] - pmdec * YEARS)  # parallax alone
    mu = total_proper_motion(cat["pmra"], cat["pmdec"])

    def picture(k, labels=0, group=False, scatter=0):
        fig = new_figure()
        header(
            fig,
            1,
            "What does Gaia measure?",
            "the path of every star on the sky over the years, summarised by five astrometric "
            "parameters",
        )
        # The sky, every star with its trail
        ax = panel(
            fig,
            (0.075, 0.13, 0.25, 0.64),
            r"$\alpha$ [deg]",
            r"$\delta$ [deg]",
            "The sky, a field of stars (motions exaggerated)",
        )
        colours = np.where(members[sky], P["accent"] if group else P["sub"], P["sub"])
        for i, c in zip(sky, colours, strict=True):
            ax.plot(ra_t[i, : k + 1], dec_t[i, : k + 1], color=c, lw=0.9, alpha=0.8)
        ax.scatter(ra_t[sky, k], dec_t[sky, k], s=14, c=colours, lw=0, zorder=3)
        ax.scatter(
            ra_t[star, k],
            dec_t[star, k],
            s=140,
            facecolors="none",
            edgecolors=P["accent"],
            lw=1.6,
            zorder=4,
        )
        ax.set_xlim(region.host["ra"] + 1.15, region.host["ra"] - 1.15)
        ax.set_ylim(region.host["dec"] - 1.15, region.host["dec"] + 1.15)
        ax.set_aspect("equal")
        note(ax, 0.03, 0.97, f"t = {YEARS[k]:.1f} yr", size=13, colour=P["text"])
        if group:
            note(
                ax,
                0.03,
                0.08,
                "the young group drifts in parallel",
                colour=P["accent"],
                size=11.5,
                va="bottom",
            )
        # The track of one star
        ax = panel(
            fig,
            (0.385, 0.13, 0.33, 0.64),
            r"$\Delta\alpha^*$ [mas]",
            r"$\Delta\delta$ [mas]",
            "One star's track, what Gaia fits",
        )
        ax.plot(dra[star, : k + 1], ddec[star, : k + 1], color=P["accent"], lw=1.6)
        ax.scatter(dra[star, k], ddec[star, k], s=40, color=P["accent"], zorder=4)
        ax.set_xlim(-100, 30)
        ax.set_ylim(-125, 20)
        ax.set_aspect("equal")
        if labels >= 1:
            ax.scatter(0, 0, s=70, facecolors="none", edgecolors=P["text"], lw=1.4, zorder=5)
            ax.annotate(
                r"$\alpha,\ \delta$  position at the reference epoch",
                (0, 0),
                (-96, 13),
                fontsize=11.5,
                color=P["text"],
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="-", color=P["sub"], lw=0.9, shrinkB=6),
            )
        if labels >= 2:
            ax.plot(*ellipse, color=P["text"], lw=1.0, ls=(0, (3, 2)), zorder=5)
            ax.annotate(
                "",
                (0, 0),
                (0, plx),
                arrowprops=dict(arrowstyle="<->", color=P["text"], lw=1.1, shrinkA=0, shrinkB=0),
            )
            ax.text(
                -96,
                -28,
                r"$\varpi$  parallax, the half-size" + "\nof the yearly ellipse",
                fontsize=11.5,
                color=P["text"],
                ha="left",
                va="top",
                linespacing=1.3,
            )
            ax.text(
                -96,
                -50,
                f"here {plx:.1f} mas, {1000 / plx:.0f} pc away",
                fontsize=10.5,
                color=P["sub"],
                ha="left",
                va="top",
                linespacing=1.3,
            )
        if labels >= 3:
            ax.add_patch(
                FancyArrowPatch(
                    (0, 0),
                    (pmra * 3, pmdec * 3),
                    arrowstyle="-|>",
                    mutation_scale=16,
                    lw=1.4,
                    color=P["text"],
                    shrinkA=0,
                    shrinkB=0,
                    zorder=6,
                )
            )
            ax.text(
                -44,
                -88,
                r"$\mu_{\alpha^*},\ \mu_\delta$  proper motion," + "\nthe drift per year",
                fontsize=11.5,
                color=P["text"],
                ha="left",
                va="top",
                linespacing=1.3,
            )
            ax.text(
                -44,
                -109,
                f"here ({pmra:.1f}, {pmdec:.1f}) mas/yr",
                fontsize=10.5,
                color=P["sub"],
                ha="left",
                va="top",
            )
        # Parallax against proper motion
        ax = panel(
            fig,
            (0.775, 0.13, 0.2, 0.64),
            r"$\mu$ [mas yr$^{-1}$]",
            r"$\varpi$ [mas]",
            "The whole field in two of them",
        )
        ax.set_xlim(0, 40)
        ax.set_ylim(0, 9)
        if scatter >= 1:
            ax.scatter(mu[~members], cat["parallax"][~members], s=9, c=P["field"], lw=0)
            note(ax, 0.04, 0.96, f"{int((~members).sum())} field stars scatter", colour=P["sub"])
        if scatter >= 2:
            ax.scatter(mu[members], cat["parallax"][members], s=20, c=P["accent"], lw=0, zorder=4)
            note(
                ax,
                0.04,
                0.88,
                f"{int(members.sum())} stars of a young group\nshare their "
                r"$\varpi$ and $\mu$",
                colour=P["accent"],
            )
        footer(fig, "Synthetic field from gaiaclust.synthetic, a toy model, not Gaia data")
        return to_image(fig)

    frames, durations = [], []
    for k in range(len(YEARS)):
        frames.append(picture(k))
        durations.append(900 if k == 0 else 220)
    durations[-1] = 1200
    last = len(YEARS) - 1
    for n in (1, 2, 3):
        frames.append(picture(last, labels=n))
        durations.append(2000)
    frames.append(picture(last, labels=3, scatter=1))
    durations.append(1600)
    frames.append(picture(last, labels=3, group=True, scatter=2))
    durations.append(4500)
    return frames, durations


if __name__ == "__main__":
    cli(__doc__, make, "what_gaia_measures")
