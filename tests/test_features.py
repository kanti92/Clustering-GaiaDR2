import numpy as np
import pandas as pd
import pytest

from gaiaclust.features import (
    absolute_g,
    add_features,
    cartesian_xyz,
    distance_pc,
    reduced_proper_motion,
    standardize,
    total_proper_motion,
)


def test_distance():
    np.testing.assert_allclose(distance_pc([10.0, 1.0, 0.0, -1.0]), [100.0, 1000.0, np.nan, np.nan])


def test_cartesian_axes():
    x, y, z = cartesian_xyz([0.0, 90.0, 0.0], [0.0, 0.0, 90.0], [100.0, 100.0, 100.0])
    np.testing.assert_allclose(x, [100.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(y, [0.0, 100.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(z, [0.0, 0.0, 100.0], atol=1e-9)


def test_proper_motion_and_magnitudes():
    np.testing.assert_allclose(total_proper_motion([3.0], [-4.0]), [5.0])
    # G = 10 at 100 pc (10 mas) gives M_G = 5. A proper motion of 0.1 arcsec/yr gives H = G.
    np.testing.assert_allclose(absolute_g([10.0], [10.0]), [5.0])
    np.testing.assert_allclose(reduced_proper_motion([10.0], [100.0]), [10.0])


def test_add_features_columns():
    df = pd.DataFrame(
        {
            "ra": [10.0],
            "dec": [20.0],
            "parallax": [5.0],
            "pmra": [3.0],
            "pmdec": [4.0],
            "phot_g_mean_mag": [12.0],
            "phot_bp_mean_mag": [12.5],
            "phot_rp_mean_mag": [11.3],
        }
    )
    out = add_features(df)
    assert {"distance", "X", "Y", "Z", "pm", "Bp_Rp", "G_abs", "H"} <= set(out.columns)
    assert out.loc[0, "distance"] == pytest.approx(200.0)
    assert out.loc[0, "Bp_Rp"] == pytest.approx(1.2)
    assert np.hypot(np.hypot(out.loc[0, "X"], out.loc[0, "Y"]), out.loc[0, "Z"]) == pytest.approx(
        200.0
    )
    assert "distance" not in df.columns  # input untouched


def test_standardize():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 10.0, 40.0]})
    X, scaler = standardize(df, ["a", "b"])
    np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(X.std(axis=0), 1.0)
    np.testing.assert_allclose(scaler.transform([[2.0, 20.0]])[0], [0.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError, match="NaN"):
        standardize(pd.DataFrame({"a": [1.0, np.nan]}), ["a"])


def test_cartesian_galactic_frame():
    # The Galactic centre direction maps to +X, the north Galactic pole to +Z.
    x, y, z = cartesian_xyz(
        [266.40499, 192.85948], [-28.93617, 27.12825], [100.0, 100.0], "galactic"
    )
    np.testing.assert_allclose(x, [100.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(y, [0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(z, [0.0, 100.0], atol=1e-3)
    with pytest.raises(ValueError):
        cartesian_xyz([0.0], [0.0], [1.0], "ecliptic")


def test_feature_sets():
    from gaiaclust.features import FEATURE_SETS

    assert FEATURE_SETS["membership"] == ("X", "Y", "Z", "pmra", "pmdec")
    assert FEATURE_SETS["sky"] == ("ra", "dec", "parallax", "pmra", "pmdec")
    assert FEATURE_SETS["kinematic"] == ("U", "V", "Vpec", "VToomre", "VdE")
