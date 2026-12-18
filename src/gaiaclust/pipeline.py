"""End-to-end membership analysis of one field, from a raw Gaia cone to consensus members.

This is the workflow of Canovas et al. (2019). The quality cuts are followed by
clustering in a standardised feature space with DBSCAN, OPTICS and HDBSCAN, the
selection of the cluster of interest for each method, and the comparison of the three
member lists. A host star (the Herbig Ae/Be mode of the 2018 notebooks) or a control
sample of known members can guide the selection of the cluster.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .clustering import (
    ClusteringResult,
    MemberComparison,
    compare_members,
    control_recovery,
    run_dbscan,
    run_hdbscan,
    run_optics,
    select_cluster,
)
from .features import FEATURE_SETS, MEMBERSHIP_FEATURES, add_features, standardize
from .quality import QualityReport, apply_quality_cuts

METHODS = ("dbscan", "optics", "hdbscan")


@dataclass
class PipelineConfig:
    """Parameters of :func:`run_pipeline`.

    The quality cuts default to those of Canovas et al. (2019). The algorithm defaults
    are small values suited to fields of a few thousand sources, and every ``eps`` left
    to None is estimated automatically (see :func:`gaiaclust.clustering.estimate_eps`).
    """

    # Quality cuts
    min_visibility_periods: int | None = 7
    min_parallax_snr: float | None = 10.0
    max_ruwe: float | None = 1.4
    u0_table: str | None = None
    unit_weight_error_factor: float | None = None
    photometric_excess: bool = False
    # Clustering space
    features: tuple[str, ...] | str = MEMBERSHIP_FEATURES
    frame: str = "icrs"
    # Algorithms (eps None means automatic)
    dbscan_min_samples: int = 19
    dbscan_eps: float | None = None
    optics_min_samples: int = 10
    optics_eps: float | None = None
    hdbscan_min_cluster_size: int = 9
    hdbscan_min_samples: int | None = None
    hdbscan_min_probability: float = 0.5
    # Cluster selection
    strategy: str = "auto"
    host_match_arcsec: float = 1.0


@dataclass
class PipelineResult:
    catalogue: pd.DataFrame
    quality: QualityReport
    results: dict[str, ClusteringResult]
    selection: dict[str, tuple[int | None, str]]
    members: dict[str, pd.DataFrame]
    comparison: MemberComparison
    host: dict[str, float] | None = None
    host_index: int | None = None
    config: PipelineConfig = field(default_factory=PipelineConfig)
    control: dict[str, dict[str, float | int]] | None = None

    def summary(self) -> dict[str, object]:
        methods = {}
        for name, res in self.results.items():
            label, how = self.selection[name]
            methods[name] = {
                "params": res.params,
                "n_clusters": res.n_clusters,
                "n_noise": res.n_noise,
                "selected_label": label,
                "selected_by": how,
                "n_members": len(self.members[name]),
            }
        return {
            "quality": self.quality.as_dict(),
            "n_clustered": len(self.catalogue),
            "host": self.host,
            "host_in_catalogue": self.host_index is not None,
            "methods": methods,
            "comparison": self.comparison.summary(),
            "control_recovery": self.control,
            "config": asdict(self.config),
        }


def angular_separation_arcsec(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Great-circle separation in arcsec (haversine), all inputs in degrees."""
    ra1, dec1, ra2, dec2 = (np.deg2rad(np.asarray(v, dtype=float)) for v in (ra1, dec1, ra2, dec2))
    a = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))) * 3600.0


def locate_host(df: pd.DataFrame, ra: float, dec: float, max_sep_arcsec: float = 1.0) -> int | None:
    """Positional index of the source closest to (ra, dec), if within ``max_sep_arcsec``."""
    if df.empty:
        return None
    sep = angular_separation_arcsec(df["ra"], df["dec"], ra, dec)
    i = int(np.argmin(sep))
    return i if sep[i] <= max_sep_arcsec else None


def run_pipeline(
    catalogue: pd.DataFrame,
    host: Mapping[str, float] | None = None,
    config: PipelineConfig | None = None,
    control_ids: Sequence[int] | None = None,
) -> PipelineResult:
    """Quality cuts, features, the three clustering algorithms and the comparison.

    ``host`` (optional) gives at least the ``ra`` and ``dec`` of a host star, such as a
    Herbig Ae/Be star. The star is looked up in the filtered catalogue. If it is absent
    (for example because it failed a cut) and ``host`` also has every clustering
    feature, its position in the standardised space is used to pick the nearest cluster
    instead. ``control_ids`` (optional) are the ``source_id`` of known members. They
    guide the selection when there is no host and give the recovery fractions of the
    summary. Without either, the largest cluster is kept.
    """
    cfg = config or PipelineConfig()
    filtered, report = apply_quality_cuts(
        catalogue,
        min_visibility_periods=cfg.min_visibility_periods,
        min_parallax_snr=cfg.min_parallax_snr,
        max_ruwe=cfg.max_ruwe,
        u0_table=cfg.u0_table,
        unit_weight_error_factor=cfg.unit_weight_error_factor,
        photometric_excess=cfg.photometric_excess,
    )
    features = list(FEATURE_SETS[cfg.features] if isinstance(cfg.features, str) else cfg.features)
    data = add_features(filtered, frame=cfg.frame)
    if {"U", "V", "W"} & set(features):
        from .kinematics import add_kinematics

        data = add_kinematics(data)
    data = data.dropna(subset=features).reset_index(drop=True)
    if len(data) < max(
        cfg.dbscan_min_samples, cfg.optics_min_samples, cfg.hdbscan_min_cluster_size
    ):
        raise ValueError(f"only {len(data)} sources left after the quality cuts")
    X, scaler = standardize(data, features)

    host_dict = dict(host) if host is not None else None
    host_index = None
    host_point = None
    if host_dict is not None:
        host_index = locate_host(data, host_dict["ra"], host_dict["dec"], cfg.host_match_arcsec)
        if host_index is not None:
            host_point = X[host_index]
            for k in ("parallax", "pmra", "pmdec", "pm", "Bp_Rp", "G_abs", "H"):
                if k in data.columns and np.isfinite(data.at[host_index, k]):
                    host_dict.setdefault(k, float(data.at[host_index, k]))
        else:
            host_row = pd.DataFrame([host_dict])
            if {"parallax", "pmra", "pmdec"} <= set(host_row.columns):
                host_row = add_features(host_row, frame=cfg.frame)
                if {"U", "V", "W"} & set(features):
                    from .kinematics import add_kinematics

                    host_row = add_kinematics(host_row)
            if set(features) <= set(host_row.columns):
                host_point = scaler.transform(host_row[features].to_numpy(dtype=float))[0]

    results = {
        "dbscan": run_dbscan(X, cfg.dbscan_min_samples, cfg.dbscan_eps),
        "optics": run_optics(X, cfg.optics_min_samples, cfg.optics_eps),
        "hdbscan": run_hdbscan(
            X, cfg.hdbscan_min_cluster_size, cfg.hdbscan_min_samples, cfg.hdbscan_min_probability
        ),
    }
    reference = None
    if control_ids is not None:
        reference = data["source_id"].isin(pd.unique(np.asarray(control_ids))).to_numpy()
    selection: dict[str, tuple[int | None, str]] = {}
    members: dict[str, pd.DataFrame] = {}
    for name, res in results.items():
        data[f"label_{name}"] = res.labels
        label, how = select_cluster(
            res.labels,
            X,
            host_index=host_index,
            host_point=host_point,
            reference=reference,
            strategy=cfg.strategy,
        )
        selection[name] = (label, how)
        mask = res.labels == label if label is not None else np.zeros(len(data), dtype=bool)
        members[name] = data.loc[mask].reset_index(drop=True)

    key = "source_id" if "source_id" in data.columns else ["ra", "dec"]
    comparison = compare_members(members, key=key)
    control = None
    if control_ids is not None:
        lists = {**members, "combined": comparison.combined, "common": comparison.common}
        control = {name: control_recovery(m, control_ids) for name, m in lists.items()}
    return PipelineResult(
        catalogue=data,
        quality=report,
        results=results,
        selection=selection,
        members=members,
        comparison=comparison,
        host=host_dict,
        host_index=host_index,
        config=cfg,
        control=control,
    )


def write_outputs(
    result: PipelineResult,
    out_dir: str | os.PathLike[str],
    title: str | None = None,
    extra_summary: Mapping[str, object] | None = None,
) -> dict[str, Path]:
    """Write CSV member lists, a JSON summary and the diagnostic figure to ``out_dir``."""
    from .plotting import plot_diagnostics

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {"catalogue": out / "clustered_catalogue.csv"}
    result.catalogue.to_csv(paths["catalogue"], index=False)
    for name, members in result.members.items():
        paths[name] = out / f"members_{name}.csv"
        members.to_csv(paths[name], index=False)
    for name in ("common", "combined", "uncommon"):
        paths[name] = out / f"{name}.csv"
        getattr(result.comparison, name).to_csv(paths[name], index=False)

    summary = result.summary()
    if extra_summary:
        summary.update(extra_summary)
    paths["summary"] = out / "summary.json"
    paths["summary"].write_text(json.dumps(summary, indent=2, default=_json_default) + "\n")

    groups = {
        "found by some methods": result.comparison.uncommon,
        "found by all methods": result.comparison.common,
    }
    paths["figure"] = out / "diagnostics.png"
    plot_diagnostics(result.catalogue, groups, host=result.host, title=title, path=paths["figure"])
    return paths


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialise {type(value).__name__}")
