import numpy as np
import pandas as pd
import pytest

from herbigclust.clustering import (
    compare_members,
    estimate_eps,
    k_distances,
    knee_of_lower_half,
    run_dbscan,
    run_hdbscan,
    run_optics,
    select_cluster,
)
from herbigclust.features import standardize
from herbigclust.quality import apply_quality_cuts


@pytest.fixture(scope="module")
def prepared(region):
    df, _ = apply_quality_cuts(region.catalogue)
    df = df.reset_index(drop=True)
    X, _ = standardize(df)
    host_index = int(np.flatnonzero(df["source_id"] == region.host_source_id)[0])
    return df, X, host_index


def _scores(labels, truth, host_index):
    label, how = select_cluster(labels, host_index=host_index, strategy="host")
    assert how == "host"
    sel = labels == label
    return truth[sel].mean(), sel[truth].mean()


@pytest.mark.parametrize(
    ("runner", "min_purity", "min_completeness"),
    [
        (lambda X: run_dbscan(X, 19), 0.95, 0.9),
        (lambda X: run_optics(X, 10), 0.95, 0.9),
        (lambda X: run_optics(X, 10, cluster_method="xi"), 0.9, 0.0),
        (lambda X: run_hdbscan(X, 9, min_probability=0.5), 0.95, 0.8),
    ],
    ids=["dbscan", "optics", "optics-xi", "hdbscan"],
)
def test_recovers_synthetic_group(prepared, runner, min_purity, min_completeness):
    df, X, host_index = prepared
    result = runner(X)
    assert result.labels.shape == (len(df),)
    purity, completeness = _scores(result.labels, df["is_member"].to_numpy(), host_index)
    assert purity >= min_purity
    assert completeness >= min_completeness


def test_eps_sits_between_group_and_field(prepared):
    df, X, _ = prepared
    kd = k_distances(X, 19)
    eps = estimate_eps(X, 19)
    assert kd[0] < eps < np.median(kd)


def test_knee_of_lower_half_on_step_curve():
    values = np.concatenate([np.full(50, 0.2), np.linspace(0.9, 1.0, 950)])
    assert knee_of_lower_half(values) == pytest.approx(0.9, abs=0.01)


def test_k_distances_validates_min_samples():
    with pytest.raises(ValueError):
        k_distances(np.zeros((5, 2)), 1)


def test_hdbscan_probability_threshold_only_adds_noise(prepared):
    _, X, _ = prepared
    loose = run_hdbscan(X, 9)
    strict = run_hdbscan(X, 9, min_probability=0.9)
    assert strict.n_noise >= loose.n_noise
    kept = strict.labels != -1
    np.testing.assert_array_equal(strict.labels[kept], loose.labels[kept])


def test_select_cluster_strategies():
    labels = np.array([0, 0, 0, 1, 1, 1, 1, -1])
    X = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2], [5.3], [9.0]])
    assert select_cluster(labels, X, host_index=1) == (0, "host")
    # Host is noise, so fall back to the nearest cluster.
    assert select_cluster(labels, X, host_index=7, host_point=X[7]) == (1, "nearest")
    assert select_cluster(labels, X, host_point=np.array([0.3])) == (0, "nearest")
    assert select_cluster(labels) == (1, "largest")
    assert select_cluster(labels, strategy="largest", host_index=0) == (1, "largest")
    assert select_cluster(np.array([-1, -1])) == (None, "none")
    assert select_cluster(labels, strategy="host", host_index=7) == (None, "none")
    with pytest.raises(ValueError):
        select_cluster(labels, strategy="smallest")


def test_compare_members():
    a = pd.DataFrame({"source_id": [1, 2, 3], "x": [1.0, 2.0, 3.0]})
    b = pd.DataFrame({"source_id": [2, 3, 4], "x": [2.0, 3.0, 4.0]})
    c = pd.DataFrame({"source_id": [3, 2, 5], "x": [3.0, 2.0, 5.0]})
    cmp = compare_members({"a": a, "b": b, "c": c})
    assert sorted(cmp.common["source_id"]) == [2, 3]
    assert sorted(cmp.combined["source_id"]) == [1, 2, 3, 4, 5]
    assert sorted(cmp.uncommon["source_id"]) == [1, 4, 5]
    assert cmp.summary() == {"common": 2, "combined": 5, "uncommon": 3}
    assert cmp.n_methods.to_dict() == {1: 1, 2: 3, 3: 3, 4: 1, 5: 1}
    row4 = cmp.combined.set_index("source_id").loc[4]
    assert (row4["in_a"], row4["in_b"], row4["in_c"], row4["x"]) == (False, True, False, 4.0)


def test_compare_members_with_coordinate_keys_and_empty_list():
    a = pd.DataFrame({"ra": [1.0, 2.0], "dec": [0.0, 0.0]})
    empty = a.iloc[0:0]
    cmp = compare_members({"a": a, "b": empty}, key=["ra", "dec"])
    assert len(cmp.common) == 0 and len(cmp.combined) == 2
