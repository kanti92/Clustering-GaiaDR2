"""Re-run the clustering of Canovas, Cantero et al. (2019) on the public Gaia DR2 data.

Paper: "Census of rho Oph candidate members from Gaia Data Release 2", A&A 626, A80
(arXiv:1902.07600).

The script downloads the Gaia sample of the paper from the ESA Gaia archive (a 3.5 deg
cone around (247, -24) with 5 < parallax < 9 mas and parallax S/N > 10, joined to the
DR2 RUWE table), applies the quality cuts (more than 7 visibility periods, RUWE < 1.4),
runs DBSCAN, OPTICS and HDBSCAN with the hyperparameters of Table 2 in the standardised
(X, Y, Z, pmra, pmdec) space, and builds the combined and common samples from the
DBSCAN mPts = 100, OPTICS mPts = 14 and HDBSCAN mCls = 21 runs, as in Sect. 3.5.

Usage::

    pip install -e ".[query]"
    python examples/reproduce_rho_oph.py --out results/rho_oph [--control control.csv]

The cone is cached in ``<out>/gaia_sample_raw.csv``. ``--control`` takes a CSV with the
``source_id`` of the control sample, which is not distributed here. Without it the main
cluster of each run is the largest one.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from gaiaclust.clustering import (
    compare_members,
    control_recovery,
    run_dbscan,
    run_hdbscan,
    run_optics,
    select_cluster,
)
from gaiaclust.features import MEMBERSHIP_FEATURES, add_features, standardize
from gaiaclust.quality import apply_quality_cuts
from gaiaclust.query import build_cone_query, cone_tiles

CONE = {"ra": 247.0, "dec": -24.0, "radius_deg": 3.5}
PARALLAX_RANGE = (5.0, 9.0)

#: Hyperparameters of Table 2, (mPts, eps) for DBSCAN and OPTICS and mCls for HDBSCAN.
TABLE2: dict[str, list[tuple[int, float | None]]] = {
    "dbscan": [(100, 0.373), (130, 0.418), (160, 0.455)],
    "optics": [(14, 0.245), (16, 0.259), (18, 0.265)],
    "hdbscan": [(21, None), (35, None), (50, None)],
}
#: Runs merged into the combined and common samples (Sect. 3.5).
COMBINATION = {"dbscan": 100, "optics": 14, "hdbscan": 21}

#: Numbers published in the paper.
PUBLISHED = {
    "raw_query": 2814,
    "gaia_sample": 2300,
    "control_sample": 188,
    "table2_elements": {
        "dbscan": {100: 492, 130: 524, 160: 552},
        "optics": {14: 451, 16: 494, 18: 497},
        "hdbscan": {21: 427, 35: 502, 50: 462},
    },
    "combined": 532,
    "common": 391,
}


def paper_queries(tile_deg: float = 1.0) -> list[str]:
    """ADQL queries for the Gaia sample of the paper, one per sky tile."""
    return [
        build_cone_query(
            CONE["ra"],
            CONE["dec"],
            CONE["radius_deg"],
            min_parallax=PARALLAX_RANGE[0],
            max_parallax=PARALLAX_RANGE[1],
            min_parallax_over_error=10,
            ruwe_table="gaiadr2.ruwe",
            tile=tile,
        )
        for tile in cone_tiles(CONE["ra"], CONE["dec"], CONE["radius_deg"], tile_deg)
    ]


def download(tile_deg: float = 1.0, retries: int = 4) -> pd.DataFrame:
    """Run :func:`paper_queries` on the ESA Gaia archive (synchronous jobs, one per tile)."""
    from astroquery.gaia import Gaia

    parts = []
    queries = paper_queries(tile_deg)
    for i, query in enumerate(queries, 1):
        for attempt in range(retries):
            try:
                parts.append(Gaia.launch_job(query).get_results().to_pandas())
                break
            except Exception as exc:  # the archive sometimes times out, so retry
                if attempt == retries - 1:
                    raise
                print(f"tile {i}/{len(queries)} failed ({exc!r}), retrying")
                time.sleep(20)
        print(f"tile {i}/{len(queries)} done, {len(parts[-1])} sources")
    df = pd.concat(parts, ignore_index=True)
    df.columns = [str(c).lower() for c in df.columns]
    return df


def gaia_sample(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Quality cuts of Sect. 2.2, then the (X, Y, Z) features of eqs. 1 to 3."""
    in_range = raw["parallax"].between(*PARALLAX_RANGE, inclusive="neither")
    sample, report = apply_quality_cuts(raw.loc[in_range], min_visibility_periods=7, max_ruwe=1.4)
    sample = add_features(sample).dropna(subset=list(MEMBERSHIP_FEATURES))
    return sample.reset_index(drop=True), report.as_dict()


def run_table2(
    sample: pd.DataFrame,
    table: Mapping[str, Sequence[tuple[int, float | None]]] = TABLE2,
    control_ids: Sequence[int] | None = None,
) -> tuple[dict[str, dict[int, pd.DataFrame]], list[dict[str, object]]]:
    """Run every configuration of ``table`` and keep the main cluster of each run.

    The main cluster is the one with most control members when ``control_ids`` is given,
    otherwise the largest one. HDBSCAN keeps only members with probability 1.
    """
    X, _ = standardize(sample, MEMBERSHIP_FEATURES)
    reference = None
    if control_ids is not None:
        reference = sample["source_id"].isin(pd.unique(np.asarray(control_ids))).to_numpy()
    members: dict[str, dict[int, pd.DataFrame]] = {name: {} for name in table}
    rows = []
    for name, configs in table.items():
        for m_pts, eps in configs:
            if name == "dbscan":
                result = run_dbscan(X, min_samples=m_pts, eps=eps)
            elif name == "optics":
                # pyclustering, used in the paper, also limits the ordering radius to eps.
                max_eps = eps if eps is not None else np.inf
                result = run_optics(X, min_samples=m_pts, eps=eps, max_eps=max_eps)
            else:
                result = run_hdbscan(X, min_cluster_size=m_pts, min_probability=1.0)
            strategy = "reference" if reference is not None else "largest"
            label, _ = select_cluster(result.labels, reference=reference, strategy=strategy)
            mask = result.labels == label if label is not None else np.zeros(len(X), bool)
            members[name][m_pts] = sample.loc[mask].reset_index(drop=True)
            row = {
                "algorithm": name,
                "m_pts": m_pts,
                "eps": eps,
                "n_clusters": result.n_clusters,
                "cluster_sizes": sorted(result.sizes().values(), reverse=True),
                "elements": int(mask.sum()),
                "published_elements": PUBLISHED["table2_elements"].get(name, {}).get(m_pts),
            }
            if control_ids is not None:
                row.update(control_recovery(members[name][m_pts], control_ids))
            rows.append(row)
    return members, rows


def plot_summary(sample: pd.DataFrame, comparison, path: Path) -> None:
    """Proper motions, sky positions and parallaxes of the Gaia, combined and common samples."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 4.8))
    axes = fig.subplots(1, 3)
    layers = [
        (sample, "Gaia sample", dict(s=5, c="0.75", lw=0)),
        (comparison.uncommon, "found by one or two methods", dict(s=12, c="#4C9BE8", lw=0)),
        (comparison.common, "found by all three (common)", dict(s=12, c="#F28E2B", lw=0)),
    ]
    for df, label, style in layers:
        axes[0].scatter(df["pmra"], df["pmdec"], label=f"{label} ({len(df)})", **style)
        axes[1].scatter(df["ra"], df["dec"], **style)
    axes[0].set(xlim=(-22, 4), ylim=(-36, -12))
    axes[0].set_xlabel(r"$\mu_{\alpha^*}$ [mas yr$^{-1}$]", fontsize=12)
    axes[0].set_ylabel(r"$\mu_\delta$ [mas yr$^{-1}$]", fontsize=12)
    axes[0].legend(fontsize=9, loc="lower left", framealpha=0.9)
    axes[1].invert_xaxis()
    axes[1].set_xlabel(r"$\alpha$ [deg]", fontsize=12)
    axes[1].set_ylabel(r"$\delta$ [deg]", fontsize=12)
    bins = np.linspace(*PARALLAX_RANGE, 61)
    axes[2].hist(sample["parallax"], bins=bins, color="0.8", label="Gaia sample")
    axes[2].hist(comparison.combined["parallax"], bins=bins, color="#4C9BE8", label="combined")
    axes[2].hist(comparison.common["parallax"], bins=bins, color="#F28E2B", label="common")
    axes[2].set_xlabel(r"$\varpi$ [mas]", fontsize=12)
    axes[2].set_ylabel("sources", fontsize=12)
    axes[2].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(r"$\rho$ Oph re-analysis with gaiaclust (Gaia DR2)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="results/rho_oph", help="output directory")
    parser.add_argument("--cone", help="cached raw cone (CSV), downloaded if missing")
    parser.add_argument("--control", help="CSV with the source_id of the control sample")
    parser.add_argument("--tile-deg", type=float, default=1.0, help="tile size of the download")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cone_path = Path(args.cone) if args.cone else out / "gaia_sample_raw.csv"
    if cone_path.is_file():
        raw = pd.read_csv(cone_path)
    else:
        raw = download(args.tile_deg)
        raw.to_csv(cone_path, index=False)
    control_ids = pd.read_csv(args.control)["source_id"].to_numpy() if args.control else None

    sample, quality = gaia_sample(raw)
    members, rows = run_table2(sample, control_ids=control_ids)
    chosen = {name: members[name][m_pts] for name, m_pts in COMBINATION.items()}
    comparison = compare_members(chosen)

    summary = {
        "raw_query": len(raw),
        "quality": quality,
        "gaia_sample": len(sample),
        "table2": rows,
        "combination": COMBINATION,
        "comparison": comparison.summary(),
        "published": PUBLISHED,
    }
    if control_ids is not None:
        summary["control_recovery"] = {
            "combined": control_recovery(comparison.combined, control_ids),
            "common": control_recovery(comparison.common, control_ids),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    comparison.combined.to_csv(out / "combined.csv", index=False)
    comparison.common.to_csv(out / "common.csv", index=False)
    plot_summary(sample, comparison, out / "rho_oph.png")

    print(f"raw query {len(raw)} (paper {PUBLISHED['raw_query']})")
    print(f"Gaia sample {len(sample)} (paper {PUBLISHED['gaia_sample']})")
    for row in rows:
        print(
            f"{row['algorithm']:<8s} {row['m_pts']:>4d} eps={row['eps']} "
            f"elements={row['elements']:>4d} (paper {row['published_elements']})"
        )
    s = comparison.summary()
    print(f"combined {s['combined']} (paper {PUBLISHED['combined']})")
    print(f"common   {s['common']} (paper {PUBLISHED['common']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
