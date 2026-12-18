import json

import numpy as np
import pytest

from gaiaclust.cli import main
from gaiaclust.pipeline import (
    PipelineConfig,
    angular_separation_arcsec,
    locate_host,
    run_pipeline,
)


def test_angular_separation():
    np.testing.assert_allclose(angular_separation_arcsec(10.0, 0.0, 10.0, 1.0), 3600.0)
    np.testing.assert_allclose(angular_separation_arcsec(0.0, 89.0, 180.0, 89.0), 7200.0)


def test_pipeline_finds_host_and_group(region):
    result = run_pipeline(
        region.catalogue, host={"ra": region.host["ra"], "dec": region.host["dec"]}
    )
    assert result.host_index is not None
    assert all(how == "host" for _, how in result.selection.values())
    common = result.comparison.common
    assert len(common) > 0 and common["is_member"].mean() >= 0.95
    assert region.host_source_id in set(common["source_id"])
    # The host's astrometry was filled in from the catalogue.
    assert result.host["parallax"] == pytest.approx(region.host["parallax"])


def test_pipeline_uses_nearest_cluster_when_host_is_missing(region):
    cat = region.catalogue[region.catalogue["source_id"] != region.host_source_id]
    result = run_pipeline(cat, host=region.host, config=PipelineConfig(strategy="auto"))
    assert result.host_index is None
    assert all(how == "nearest" for _, how in result.selection.values())
    assert result.members["dbscan"]["is_member"].mean() >= 0.95
    assert locate_host(cat, region.host["ra"], region.host["dec"], 0.1) is None


def test_cli_demo(tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["demo", "--out", str(out), "--n-field", "1200", "--n-members", "50"]) == 0
    for name in ("summary.json", "diagnostics.png", "common.csv", "members_hdbscan.csv"):
        assert (out / name).is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["synthetic_truth"]["common"]["purity"] >= 0.95
    assert set(summary["methods"]) == {"dbscan", "optics", "hdbscan"}
    assert "common=" in capsys.readouterr().out


def test_cli_run_on_csv(tmp_path, region):
    path = tmp_path / "cone.csv"
    region.catalogue.drop(columns="is_member").to_csv(path, index=False)
    out = tmp_path / "run"
    host = ["--host-ra", str(region.host["ra"]), "--host-dec", str(region.host["dec"])]
    argv = ["run", "--input", str(path), *host, "--features", "sky"]
    assert main([*argv, "--out", str(out), "--dbscan-eps", "0.6"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["host_in_catalogue"] is True
    assert summary["methods"]["dbscan"]["params"]["eps"] == 0.6
    assert summary["config"]["features"] == "sky"


def test_cli_run_with_control_sample(tmp_path, region):
    path = tmp_path / "cone.csv"
    region.catalogue.to_csv(path, index=False)
    members = region.catalogue.loc[region.catalogue["is_member"], ["source_id"]]
    control = tmp_path / "control.csv"
    members.iloc[::2].to_csv(control, index=False)
    out = tmp_path / "run"
    assert main(["run", "--input", str(path), "--control", str(control), "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert {m["selected_by"] for m in summary["methods"].values()} == {"reference"}
    assert summary["control_recovery"]["common"]["control_fraction"] >= 0.5


def test_pipeline_without_host_keeps_largest_cluster(region):
    result = run_pipeline(region.catalogue)
    assert {how for _, how in result.selection.values()} == {"largest"}


def test_cli_kinematics(tmp_path, capsys):
    from gaiaclust.synthetic import make_synthetic_kinematics

    path = tmp_path / "wd.csv"
    make_synthetic_kinematics(seed=1).to_csv(path, index=False)
    out = tmp_path / "kin"
    assert main(["kinematics", "--input", str(path), "--out", str(out)]) == 0
    assert (out / "groups.csv").is_file()
    assert "3 groups" in capsys.readouterr().out


def test_cli_query_dry_run(capsys):
    argv = ["query", "--ra", "10", "--dec", "-5", "--radius", "0.5", "--dry-run"]
    assert main([*argv, "--ruwe-table", "gaiadr2.ruwe", "--max-parallax", "9"]) == 0
    text = capsys.readouterr().out
    assert "CIRCLE('ICRS', 10.000000, -5.000000, 0.500000)" in text
    assert "LEFT OUTER JOIN gaiadr2.ruwe" in text and "g.parallax < 9" in text
