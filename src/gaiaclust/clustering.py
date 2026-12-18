"""Density-based clustering in standardised astrometric space.

Three algorithms from scikit-learn are wrapped with a common result type, namely
DBSCAN, OPTICS and HDBSCAN. Helpers pick the cluster associated with the host star
and compare the members found by the different methods.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS, cluster_optics_dbscan
from sklearn.neighbors import NearestNeighbors

NOISE = -1


@dataclass
class ClusteringResult:
    """Labels from one clustering run. Noise has label ``-1``.

    OPTICS results also carry ``reachability``, the reachability distances in the OPTICS
    order (the reachability plot), and ``ordering``, the index of the source at every
    position of that plot. HDBSCAN results carry the membership ``probabilities``.
    """

    method: str
    labels: np.ndarray
    params: dict[str, float | int | str | None] = field(default_factory=dict)
    probabilities: np.ndarray | None = None
    reachability: np.ndarray | None = None
    ordering: np.ndarray | None = None

    @property
    def n_clusters(self) -> int:
        return int(np.unique(self.labels[self.labels != NOISE]).size)

    @property
    def n_noise(self) -> int:
        return int(np.sum(self.labels == NOISE))

    def sizes(self) -> dict[int, int]:
        """Number of members of every cluster, noise excluded."""
        values, counts = np.unique(self.labels[self.labels != NOISE], return_counts=True)
        return {int(v): int(c) for v, c in zip(values, counts, strict=True)}


# --------------------------------------------------------------------------------------
# Choice of eps
# --------------------------------------------------------------------------------------
def k_distances(X: np.ndarray, min_samples: int) -> np.ndarray:
    """Distance of every point to its ``min_samples``-th neighbour, the point itself included.

    This matches the meaning of ``min_samples`` in DBSCAN, so a point is a core point for
    any ``eps`` at least as large as its k-distance. The result is sorted in ascending
    order.
    """
    if not 1 < min_samples <= len(X):
        raise ValueError("min_samples must be in (1, number of points]")
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    dist, _ = nn.kneighbors(X)
    return np.sort(dist[:, -1])


def knee_of_lower_half(values: np.ndarray) -> float:
    """Value at the knee of the lower half of a sorted distance curve.

    In a Gaia cone around a young group, the sorted k-distance (or reachability) curve
    starts with a short, low plateau made of the dense group, then rises steeply to the
    level of the field. The original analysis read ``eps`` by eye at that transition.
    This function automates the choice by returning the point of the lower half of the
    curve that lies farthest above the chord joining its two ends.
    """
    v = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    low = v[: max(v.size // 2, 3)]
    span = low[-1] - low[0]
    if span <= 0:
        return float(low[-1])
    x = np.linspace(0.0, 1.0, low.size)
    y = (low - low[0]) / span
    return float(low[np.argmax(y - x)])


def estimate_eps(X: np.ndarray, min_samples: int) -> float:
    """Automatic DBSCAN ``eps`` from the k-distance curve (see :func:`knee_of_lower_half`)."""
    return knee_of_lower_half(k_distances(X, min_samples))


# --------------------------------------------------------------------------------------
# Algorithms
# --------------------------------------------------------------------------------------
def run_dbscan(X: np.ndarray, min_samples: int = 19, eps: float | None = None) -> ClusteringResult:
    """DBSCAN with Euclidean metric. ``eps`` is estimated from the k-distance curve if None."""
    eps_used = estimate_eps(X, min_samples) if eps is None else float(eps)
    labels = DBSCAN(eps=eps_used, min_samples=min_samples).fit_predict(X)
    return ClusteringResult(
        method="dbscan",
        labels=labels,
        params={"min_samples": min_samples, "eps": eps_used, "eps_auto": eps is None},
    )


def run_optics(
    X: np.ndarray,
    min_samples: int = 10,
    eps: float | None = None,
    *,
    max_eps: float = np.inf,
    cluster_method: str = "dbscan",
    xi: float = 0.05,
) -> ClusteringResult:
    """OPTICS ordering followed by a cluster extraction.

    With ``cluster_method="dbscan"`` (the default, as in the original analysis) the
    clusters are cut from the reachability plot at ``eps``. If ``eps`` is None it is the
    knee of the lower half of the sorted reachability distances, the automated version
    of the horizontal line drawn on the reachability plot. ``cluster_method="xi"`` uses
    the steepness-based extraction instead and ignores ``eps``.
    """
    model = OPTICS(min_samples=min_samples, max_eps=max_eps, cluster_method="xi", xi=xi).fit(X)
    params: dict[str, float | int | str | None] = {
        "min_samples": min_samples,
        "cluster_method": cluster_method,
    }
    if cluster_method == "xi":
        labels = model.labels_
        params["xi"] = xi
    elif cluster_method == "dbscan":
        eps_used = knee_of_lower_half(model.reachability_) if eps is None else float(eps)
        labels = cluster_optics_dbscan(
            reachability=model.reachability_,
            core_distances=model.core_distances_,
            ordering=model.ordering_,
            eps=eps_used,
        )
        params.update(eps=eps_used, eps_auto=eps is None)
    else:
        raise ValueError("cluster_method must be 'dbscan' or 'xi'")
    return ClusteringResult(
        method="optics",
        labels=labels,
        params=params,
        reachability=model.reachability_[model.ordering_],
        ordering=model.ordering_,
    )


def run_hdbscan(
    X: np.ndarray,
    min_cluster_size: int = 9,
    min_samples: int | None = None,
    min_probability: float = 0.0,
) -> ClusteringResult:
    """HDBSCAN. Members with membership probability below ``min_probability`` become noise.

    ``min_probability=1.0`` keeps only the members with 100 % probability, the choice of
    Canovas et al. (2019). Torres et al. (2019) used 0.9 and the 2018 notebooks 0.9 as
    well. The default keeps every member.
    """
    model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit(X)
    labels = model.labels_.copy()
    if min_probability > 0:
        labels[model.probabilities_ < min_probability] = NOISE
    return ClusteringResult(
        method="hdbscan",
        labels=labels,
        params={
            "min_cluster_size": min_cluster_size,
            "min_samples": min_samples,
            "min_probability": min_probability,
        },
        probabilities=model.probabilities_,
    )


# --------------------------------------------------------------------------------------
# Cluster selection and comparison
# --------------------------------------------------------------------------------------
def select_cluster(
    labels: np.ndarray,
    X: np.ndarray | None = None,
    *,
    host_index: int | None = None,
    host_point: np.ndarray | None = None,
    reference: np.ndarray | None = None,
    strategy: str = "auto",
) -> tuple[int | None, str]:
    """Pick the cluster that represents the host star's group.

    Strategies are tried in this order with ``strategy="auto"``.

    - ``"host"`` returns the label of the host star itself (``host_index`` is its
      position in ``labels``), if the host is not noise.
    - ``"nearest"`` returns the cluster with the member closest to ``host_point`` in the
      same (standardised) space as ``X``.
    - ``"reference"`` returns the cluster holding most of the sources flagged in the
      boolean array ``reference`` (for example a control sample of known members).
    - ``"largest"`` returns the most populated cluster.

    Returns the chosen label (None if there is no cluster) and the strategy that
    produced it.
    """
    labels = np.asarray(labels)
    valid = labels != NOISE
    if not valid.any():
        return None, "none"
    order = ["host", "nearest", "reference", "largest"] if strategy == "auto" else [strategy]
    for name in order:
        if name == "host":
            if host_index is not None and labels[host_index] != NOISE:
                return int(labels[host_index]), "host"
        elif name == "nearest":
            if host_point is not None and X is not None:
                d = np.linalg.norm(X[valid] - np.asarray(host_point, dtype=float), axis=1)
                return int(labels[valid][np.argmin(d)]), "nearest"
        elif name == "reference":
            if reference is not None and np.asarray(reference, dtype=bool)[valid].any():
                ref = np.asarray(reference, dtype=bool) & valid
                values, counts = np.unique(labels[ref], return_counts=True)
                return int(values[np.argmax(counts)]), "reference"
        elif name == "largest":
            values, counts = np.unique(labels[valid], return_counts=True)
            return int(values[np.argmax(counts)]), "largest"
        else:
            raise ValueError(f"unknown strategy {name!r}")
    return None, "none"


@dataclass
class MemberComparison:
    """Members found by every method (common), by any (combined) and by only some."""

    common: pd.DataFrame
    combined: pd.DataFrame
    uncommon: pd.DataFrame
    methods: tuple[str, ...]

    def summary(self) -> dict[str, object]:
        """Counts, plus how many members carry each DOH-style flag string."""
        return {
            "common": len(self.common),
            "combined": len(self.combined),
            "uncommon": len(self.uncommon),
            "flags": {str(k): int(v) for k, v in self.combined["flags"].value_counts().items()},
        }


def compare_members(
    members: Mapping[str, pd.DataFrame], key: str | list[str] = "source_id"
) -> MemberComparison:
    """Compare the member lists of several methods.

    ``combined`` is the union of all members, ``common`` the members found by every
    method and ``uncommon`` the rest of ``combined``. Rows are identified by ``key``
    (``source_id`` by default, or for example ``["ra", "dec"]``). The returned frames
    carry one boolean column ``in_<method>`` per method, ``n_methods``, and ``flags``, a
    Y/N string in the order of ``members``. With DBSCAN, OPTICS and HDBSCAN in that order
    this is the DOH column of Canovas et al. (2019), and the common sample is ``"YYY"``.
    """
    if not members:
        raise ValueError("compare_members() needs at least one member list")
    keys = [key] if isinstance(key, str) else list(key)
    flag_cols = [f"in_{name}" for name in members]
    frames = [df.assign(**{f"in_{name}": True}) for name, df in members.items()]
    stacked = pd.concat(frames, ignore_index=True)
    for col in flag_cols:
        stacked[col] = stacked[col].eq(True)
    flags = stacked.groupby(keys, sort=False)[flag_cols].any()
    first = stacked.drop(columns=flag_cols).drop_duplicates(subset=keys).set_index(keys)
    combined = first.join(flags).reset_index()
    combined["n_methods"] = combined[flag_cols].sum(axis=1).astype(int)
    combined["flags"] = [
        "".join("Y" if v else "N" for v in row) for row in combined[flag_cols].to_numpy()
    ]
    is_common = combined["n_methods"] == len(members)
    return MemberComparison(
        common=combined.loc[is_common].reset_index(drop=True),
        combined=combined,
        uncommon=combined.loc[~is_common].reset_index(drop=True),
        methods=tuple(members),
    )


def control_recovery(
    members: pd.DataFrame,
    control_ids: Sequence[int] | pd.Series | np.ndarray,
    key: str = "source_id",
) -> dict[str, float | int]:
    """How many sources of a control sample of known members a member list recovers.

    This is the "Control" column of Table 2 in Canovas et al. (2019).
    """
    control = pd.Index(pd.unique(np.asarray(control_ids)))
    found = int(control.isin(members[key]).sum()) if len(members) else 0
    return {
        "n_members": len(members),
        "n_control": len(control),
        "control_found": found,
        "control_fraction": found / len(control) if len(control) else float("nan"),
    }
