import numpy as np
import pandas as pd
import pytest

from herbigclust.quality import (
    apply_quality_cuts,
    compute_ruwe,
    mask_parallax_snr,
    mask_photometric_excess,
    mask_ruwe,
    mask_unique_source,
    mask_unit_weight_error,
    mask_visibility_periods,
    read_u0_table,
    u_max,
    unit_weight_error,
)


def rows(**columns):
    return pd.DataFrame(columns)


def test_unit_weight_error_formula():
    df = rows(astrometric_chi2_al=[100.0, 400.0], astrometric_n_good_obs_al=[105, 105])
    np.testing.assert_allclose(unit_weight_error(df), [1.0, 2.0])


def test_u_max_is_floored_at_one():
    df = rows(phot_g_mean_mag=[21.0, 19.5, 12.0])
    expected = [1.0, 1.2, 1.2 * np.exp(1.5)]
    np.testing.assert_allclose(u_max(df), expected)


def test_unit_weight_error_cut():
    # At G = 19.5 the threshold is 1.2 * 1.2 = 1.44, at G = 12 it is 1.2 * 1.2 e^1.5.
    n = 105
    df = rows(
        phot_g_mean_mag=[19.5, 19.5, 12.0, 12.0],
        astrometric_chi2_al=np.array([1.40, 1.50, 6.0, 6.6]) ** 2 * (n - 5),
        astrometric_n_good_obs_al=[n] * 4,
    )
    assert mask_unit_weight_error(df).tolist() == [True, False, True, False]


def test_visibility_periods_is_strict():
    df = rows(visibility_periods_used=[6, 7, 8, 15])
    assert mask_visibility_periods(df, 7).tolist() == [False, False, True, True]


def test_parallax_snr_cut():
    df = rows(parallax=[1.0, 1.01, 5.0, -3.0, np.nan], parallax_error=[0.1, 0.1, 1.0, 0.1, 0.1])
    assert mask_parallax_snr(df, 10).tolist() == [False, True, False, False, False]


def test_photometric_excess_band():
    # For BP-RP = 1 the accepted band is 1.015 < E < 1.36.
    df = rows(
        phot_bp_mean_mag=[11.0] * 4,
        phot_rp_mean_mag=[10.0] * 4,
        phot_bp_rp_excess_factor=[1.01, 1.02, 1.35, 1.37],
    )
    assert mask_photometric_excess(df).tolist() == [False, True, True, False]


def test_unique_source_keeps_first():
    df = rows(source_id=[1, 2, 1, 3, 2])
    assert mask_unique_source(df).tolist() == [True, True, False, True, False]


def test_ruwe_cut_and_missing_values():
    df = rows(ruwe=[1.0, 1.39, 1.4, 3.0, np.nan])
    assert mask_ruwe(df, 1.4).tolist() == [True, True, False, False, False]


@pytest.fixture
def u0_table():
    g, c = np.meshgrid([10.0, 15.0, 20.0], [0.0, 1.0, 2.0], indexing="ij")
    return pd.DataFrame(
        {"g_mag": g.ravel(), "bp_rp": c.ravel(), "u0": 1.0 + g.ravel() / 100 + c.ravel()}
    )


def test_compute_ruwe_uses_nearest_grid_point(u0_table):
    n = 105
    df = rows(
        phot_g_mean_mag=[14.6, 19.0, 10.2],
        bp_rp=[1.2, 0.1, np.nan],
        astrometric_chi2_al=np.array([2.3, 1.2, 1.0]) ** 2 * (n - 5),
        astrometric_n_good_obs_al=[n] * 3,
    )
    ruwe = compute_ruwe(df, u0_table)
    np.testing.assert_allclose(ruwe[:2], [2.3 / 2.15, 1.2 / 1.20])
    assert np.isnan(ruwe.iloc[2])


def test_read_u0_table(tmp_path, u0_table):
    path = tmp_path / "u0.txt"
    u0_table.to_csv(path, sep=" ", index=False)
    pd.testing.assert_frame_equal(read_u0_table(path), u0_table)


def _catalogue():
    return rows(
        source_id=[1, 1, 2, 3, 4, 5],
        visibility_periods_used=[10, 10, 5, 10, 10, 10],
        parallax=[5.0, 5.0, 5.0, 0.5, 5.0, 5.0],
        parallax_error=[0.1] * 6,
        ruwe=[1.0, 1.0, 1.0, 1.0, 2.0, 1.1],
    )


def test_apply_quality_cuts_counts():
    out, report = apply_quality_cuts(_catalogue())
    assert out["source_id"].tolist() == [1, 5]
    assert [n for _, n in report.steps] == [5, 4, 3, 2]
    assert report.n_input == 6 and report.n_output == 2


def test_apply_quality_cuts_without_ruwe_warns_and_skips():
    cat = _catalogue().drop(columns="ruwe")
    with pytest.warns(UserWarning, match="RUWE"):
        out, report = apply_quality_cuts(cat)
    assert out["source_id"].tolist() == [1, 4, 5]
    assert report.skipped


def test_apply_quality_cuts_computes_ruwe_from_table(u0_table):
    n = 105
    cat = _catalogue().drop(columns="ruwe")
    cat["phot_g_mean_mag"] = 15.0
    cat["bp_rp"] = 0.0
    cat["astrometric_n_good_obs_al"] = n
    cat["astrometric_chi2_al"] = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 1.2]) ** 2 * (n - 5) * 1.15**2
    out, _ = apply_quality_cuts(cat, u0_table=u0_table)
    assert out["source_id"].tolist() == [1, 5]
    np.testing.assert_allclose(out["ruwe"], [1.0, 1.2])


def test_cuts_can_be_disabled():
    out, report = apply_quality_cuts(
        _catalogue(), min_visibility_periods=None, min_parallax_snr=None, max_ruwe=None
    )
    assert len(out) == 5
    assert len(report.steps) == 1
