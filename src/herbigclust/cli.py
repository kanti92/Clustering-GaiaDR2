"""Command line interface, ``herbigclust {run,demo,query}``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .pipeline import PipelineConfig, run_pipeline, write_outputs


def read_catalogue(path: str | Path) -> pd.DataFrame:
    """Read a CSV, VOTable or FITS table into a DataFrame."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt", ""}:
        return pd.read_csv(path)
    from astropy.table import Table

    fmt = {".vot": "votable", ".xml": "votable", ".fits": "fits", ".fit": "fits"}.get(suffix)
    table = Table.read(path, format=fmt) if fmt else Table.read(path)
    return table.to_pandas()


def _add_pipeline_options(p: argparse.ArgumentParser) -> None:
    q = p.add_argument_group("quality cuts")
    q.add_argument("--min-visibility-periods", type=int, default=7)
    q.add_argument("--min-parallax-snr", type=float, default=10.0)
    q.add_argument("--max-ruwe", type=float, default=1.4)
    q.add_argument("--u0-table", help="u0(G, BP-RP) table, used when there is no ruwe column")
    q.add_argument("--uwe-factor", type=float, default=None, help="enable u < factor * u_max")
    q.add_argument("--photometric-excess", action="store_true", help="enable the BP/RP excess cut")
    c = p.add_argument_group("clustering")
    c.add_argument("--dbscan-min-samples", type=int, default=19)
    c.add_argument("--dbscan-eps", type=float, default=None, help="default is automatic")
    c.add_argument("--optics-min-samples", type=int, default=10)
    c.add_argument("--optics-eps", type=float, default=None, help="default is automatic")
    c.add_argument("--hdbscan-min-cluster-size", type=int, default=9)
    c.add_argument("--hdbscan-min-probability", type=float, default=0.5)
    c.add_argument("--strategy", choices=["auto", "host", "nearest", "largest"], default="auto")


def _config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        min_visibility_periods=args.min_visibility_periods,
        min_parallax_snr=args.min_parallax_snr,
        max_ruwe=args.max_ruwe,
        u0_table=args.u0_table,
        unit_weight_error_factor=args.uwe_factor,
        photometric_excess=args.photometric_excess,
        dbscan_min_samples=args.dbscan_min_samples,
        dbscan_eps=args.dbscan_eps,
        optics_min_samples=args.optics_min_samples,
        optics_eps=args.optics_eps,
        hdbscan_min_cluster_size=args.hdbscan_min_cluster_size,
        hdbscan_min_probability=args.hdbscan_min_probability,
        strategy=args.strategy,
    )


def _print_result(result, paths) -> None:
    print(result.quality)
    print()
    for name, res in result.results.items():
        label, how = result.selection[name]
        print(
            f"{name:<8s} clusters={res.n_clusters:<3d} noise={res.n_noise:<6d} "
            f"selected={label} ({how}) members={len(result.members[name])}"
        )
    s = result.comparison.summary()
    print(f"\ncommon={s['common']} combined={s['combined']} uncommon={s['uncommon']}")
    print(f"outputs written to {paths['summary'].parent}")


def cmd_run(args: argparse.Namespace) -> int:
    catalogue = read_catalogue(args.input)
    host = {"ra": args.ra, "dec": args.dec}
    for k in ("parallax", "pmra", "pmdec"):
        if getattr(args, k) is not None:
            host[k] = getattr(args, k)
    result = run_pipeline(catalogue, host=host, config=_config(args))
    paths = write_outputs(result, args.out, title=args.title)
    _print_result(result, paths)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .synthetic import make_synthetic_region

    region = make_synthetic_region(n_field=args.n_field, n_members=args.n_members, seed=args.seed)
    result = run_pipeline(region.catalogue, host=region.host, config=_config(args))

    truth = result.catalogue["is_member"].to_numpy()
    scores = {}
    for name, members in {**result.members, "common": result.comparison.common}.items():
        found = members["is_member"].to_numpy() if len(members) else np.array([], dtype=bool)
        scores[name] = {
            "purity": float(found.mean()) if found.size else 0.0,
            "completeness": float(found.sum() / truth.sum()) if truth.sum() else 0.0,
        }
    paths = write_outputs(
        result,
        args.out,
        title="Synthetic young group around a host star",
        extra_summary={"synthetic_truth": scores},
    )
    _print_result(result, paths)
    print("\npurity / completeness against the injected group")
    for name, s in scores.items():
        print(f"  {name:<8s} {s['purity']:.2f} / {s['completeness']:.2f}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    from .query import build_cone_query, fetch_cone

    if args.dry_run:
        print(build_cone_query(args.ra, args.dec, args.radius, table=args.table))
        return 0
    df = fetch_cone(args.ra, args.dec, args.radius, table=args.table)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} sources written to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="herbigclust",
        description="Density-based clustering of Gaia DR2 sources around Herbig Ae/Be stars.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="analyse a Gaia cone around a host star")
    run.add_argument("--input", required=True, help="catalogue (CSV, VOTable or FITS)")
    run.add_argument("--ra", type=float, required=True, help="host right ascension [deg]")
    run.add_argument("--dec", type=float, required=True, help="host declination [deg]")
    run.add_argument("--parallax", type=float, help="host parallax [mas], optional")
    run.add_argument("--pmra", type=float, help="host pmra [mas/yr], optional")
    run.add_argument("--pmdec", type=float, help="host pmdec [mas/yr], optional")
    run.add_argument("--out", required=True, help="output directory")
    run.add_argument("--title", default=None, help="figure title")
    _add_pipeline_options(run)
    run.set_defaults(func=cmd_run)

    demo = sub.add_parser("demo", help="run the pipeline on a synthetic field")
    demo.add_argument("--out", default="demo_output", help="output directory")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--n-field", type=int, default=3000)
    demo.add_argument("--n-members", type=int, default=80)
    _add_pipeline_options(demo)
    demo.set_defaults(func=cmd_demo)

    query = sub.add_parser("query", help="download a Gaia DR2 cone (needs astroquery)")
    query.add_argument("--ra", type=float, required=True)
    query.add_argument("--dec", type=float, required=True)
    query.add_argument("--radius", type=float, required=True, help="cone radius [deg]")
    query.add_argument("--table", default="gaiadr2.gaia_source")
    query.add_argument("--out", default="cone.csv")
    query.add_argument("--dry-run", action="store_true", help="only print the ADQL query")
    query.set_defaults(func=cmd_query)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
