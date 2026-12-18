import importlib.util
from pathlib import Path

import pytest

from gaiaclust.synthetic import make_synthetic_region

PATH = Path(__file__).resolve().parents[1] / "examples" / "reproduce_rho_oph.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("reproduce_rho_oph", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paper_queries(script):
    queries = script.paper_queries()
    assert len(queries) > 20
    assert all("LEFT OUTER JOIN gaiadr2.ruwe" in q for q in queries)
    assert all(
        "g.parallax > 5 AND g.parallax < 9 AND g.parallax_over_error > 10" in q for q in queries
    )
    assert script.TABLE2["dbscan"][0] == (100, 0.373)
    assert script.COMBINATION == {"dbscan": 100, "optics": 14, "hdbscan": 21}


def test_gaia_sample_applies_the_paper_cuts(script):
    region = make_synthetic_region(n_field=1500, n_members=60, seed=4, group_parallax=7.0)
    sample, quality = script.gaia_sample(region.catalogue)
    assert quality["n_output"] == len(sample) > 0
    assert sample["parallax"].between(5, 9, inclusive="neither").all()
    assert (sample["ruwe"] < 1.4).all() and (sample["visibility_periods_used"] > 7).all()
    assert {"X", "Y", "Z"} <= set(sample.columns)


def test_run_table2_and_figure(script, tmp_path):
    from gaiaclust.clustering import compare_members
    from gaiaclust.features import add_features
    from gaiaclust.quality import apply_quality_cuts

    region = make_synthetic_region(n_field=1500, n_members=60, seed=4)
    sample = add_features(apply_quality_cuts(region.catalogue)[0]).reset_index(drop=True)
    control = region.catalogue.loc[region.catalogue["is_member"], "source_id"]
    table = {"dbscan": [(10, None)], "optics": [(10, None)], "hdbscan": [(10, None)]}
    members, rows = script.run_table2(sample, table=table, control_ids=control)
    assert {r["algorithm"] for r in rows} == {"dbscan", "optics", "hdbscan"}
    fraction = {r["algorithm"]: r["control_fraction"] for r in rows}
    assert fraction["dbscan"] > 0.9 and fraction["optics"] > 0.9
    assert fraction["hdbscan"] > 0  # probability 1 keeps only the core of the group
    comparison = compare_members({name: members[name][10] for name in table})
    assert comparison.common["is_member"].mean() > 0.9
    script.plot_summary(sample, comparison, tmp_path / "fig.png")
    assert (tmp_path / "fig.png").stat().st_size > 10_000
