"""Figure 5 of the README, kinematic groups in velocity space (kinematic_groups.gif).

The U-V plane of a synthetic disc population with three injected substreams, the
selection box of the Hercules analysis, and HDBSCAN in the five-dimensional space
(U, V, Vpec, VToomre, VdE) splitting the overdensity into its substreams. The velocities
and the search are those of ``gaiaclust.kinematics``.

    python docs/make_kinematic_groups.py --theme dark
"""

from __future__ import annotations

from matplotlib.patches import Rectangle
from readme_style import P, cli, footer, header, new_figure, note, panel, to_image

from gaiaclust.kinematics import (
    HERCULES_BOX_CENTER,
    HERCULES_BOX_SIZE,
    add_kinematics,
    find_kinematic_groups,
)
from gaiaclust.synthetic import make_synthetic_kinematics

GROUP_COLOURS = ("dbscan", "optics", "hdbscan")  # the three categorical slots of the theme


def make():
    sample = make_synthetic_kinematics(seed=0)
    everything = add_kinematics(sample)  # U, V from the astrometry alone, radial velocity 0
    box, groups = find_kinematic_groups(sample)
    (u0, v0), (du, dv) = HERCULES_BOX_CENTER, HERCULES_BOX_SIZE
    order = groups["label"].tolist()  # largest group first
    colour_of = {lab: P[GROUP_COLOURS[i]] for i, lab in enumerate(order)}

    def coloured(ax, x, y, n_groups, size=20):
        """Box stars in grey, then the first ``n_groups`` groups in colour."""
        noise = ~box["label"].isin(order[:n_groups])
        ax.scatter(x[noise], y[noise], s=9, c=P["other"], lw=0)
        for lab in order[:n_groups]:
            m = (box["label"] == lab).to_numpy()
            ax.scatter(x[m], y[m], s=size, c=colour_of[lab], lw=0, zorder=4)

    def picture(stage, n_groups=0):
        """0 the plane, 1 the box, 2 the box stars, 3 the search with ``n_groups`` coloured."""
        fig = new_figure()
        header(
            fig,
            5,
            "Kinematic groups in velocity space",
            "stars trapped by the same feature of the Galaxy share their velocity, not their "
            "position",
        )
        ax = panel(
            fig,
            (0.075, 0.13, 0.38, 0.64),
            "U [km/s]",
            "V [km/s]",
            "The U–V plane of a synthetic disc population",
        )
        ax.scatter(everything["U"], everything["V"], s=5, c=P["field"], lw=0)
        ax.set_xlim(-150, 130)
        ax.set_ylim(-125, 85)
        if stage >= 1:
            ax.add_patch(
                Rectangle(
                    (u0 - du / 2, v0 - dv / 2),
                    du,
                    dv,
                    fill=False,
                    ec=P["accent"],
                    lw=1.6,
                    ls=(0, (5, 3)),
                    zorder=5,
                )
            )
            ax.annotate(
                f"selection box, {du:.0f} × {dv:.0f} km/s\naround (U, V) = ({u0:.0f}, "
                f"{v0:.0f}), where an\noverdensity of stars sits",
                (u0 - du / 2, v0),
                (-145, 60),
                fontsize=11,
                color=P["accent"],
                va="top",
                arrowprops=dict(arrowstyle="-", color=P["accent"], lw=0.9),
            )
        if stage == 2:
            ax.scatter(box["U"], box["V"], s=10, c=P["text"], lw=0, zorder=4)
            note(
                ax,
                0.97,
                0.05,
                f"{len(box)} stars in the box",
                colour=P["text"],
                ha="right",
                va="bottom",
                size=12,
            )
        if stage >= 3:
            coloured(ax, box["U"], box["V"], n_groups, size=12)
        # The box in two projections of the five-dimensional space
        for j, (a, b, xl, yl) in enumerate(
            (
                ("U", "V", "U [km/s]", "V [km/s]"),
                (
                    "VToomre",
                    "VdE",
                    r"$V_\mathrm{Toomre} = \sqrt{U^2 + W^2}$ [km/s]",
                    r"$V_{\Delta E} = \sqrt{U^2 + 2V^2}$ [km/s]",
                ),
            )
        ):
            ax = panel(
                fig,
                (0.56, 0.49 - 0.36 * j, 0.41, 0.28),
                xl,
                yl,
                "HDBSCAN in (U, V, Vpec, VToomre, VΔE), standardised" if j == 0 else None,
            )
            if stage >= 2:
                if stage == 2:
                    ax.scatter(box[a], box[b], s=12, c=P["text"], lw=0)
                else:
                    coloured(ax, box[a], box[b], n_groups)
            if j == 0:
                ax.set_xlim(u0 - du / 2 - 2, u0 + du / 2 + 2)
                ax.set_ylim(v0 - dv / 2 - 2, v0 + dv / 2 + 22)
            else:
                ax.set_xlim(20, 95)
                ax.set_ylim(40, 130)
            if stage >= 3 and j == 0:
                for i, lab in enumerate(order[:n_groups]):
                    g = groups.set_index("label").loc[lab]
                    ax.text(
                        0.03,
                        0.96 - 0.095 * i,
                        f"group {i + 1}  ·  {int(g['n'])} stars  ·  (U, V) = "
                        f"({g['U_mean']:.0f} ± {g['U_sem']:.0f}, {g['V_mean']:.0f} ± "
                        f"{g['V_sem']:.0f})",
                        transform=ax.transAxes,
                        fontsize=10.5,
                        color=colour_of[lab],
                        va="top",
                        fontweight="bold",
                    )
        footer(
            fig,
            "Synthetic sample from gaiaclust.synthetic, three substreams injected at the "
            "positions of Her a, b and c  ·  members with probability ≥ 0.9, the rest in grey",
        )
        return to_image(fig)

    frames, durations = [picture(0)], [1800]
    frames.append(picture(1))
    durations.append(2400)
    frames.append(picture(2))
    durations.append(2200)
    frames.append(picture(3, 0))
    durations.append(1300)
    for n in range(1, len(order) + 1):
        frames.append(picture(3, n))
        durations.append(1700)
    durations[-1] = 5000
    return frames, durations


if __name__ == "__main__":
    cli(__doc__, make, "kinematic_groups")
