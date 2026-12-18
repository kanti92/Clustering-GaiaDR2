import numpy as np
import pandas as pd
import pytest

from gaiaclust.kinematics import (
    add_kinematics,
    box_mask,
    delta_e_velocity,
    find_kinematic_groups,
    peculiar_velocity,
    toomre_velocity,
    uvw_from_astrometry,
)
from gaiaclust.synthetic import galactic_velocities_to_astrometry, make_synthetic_kinematics

K = 4.740470463533348  # km/s per (mas/yr) at 1 kpc


def test_derived_speeds():
    U, V, W = np.array([3.0]), np.array([4.0]), np.array([12.0])
    np.testing.assert_allclose(peculiar_velocity(U, V, W), [13.0])
    np.testing.assert_allclose(toomre_velocity(U, W), [np.sqrt(153.0)])
    np.testing.assert_allclose(delta_e_velocity(U, V), [np.sqrt(41.0)])


def test_round_trip_with_radial_velocity():
    rng = np.random.default_rng(0)
    n = 50
    true = rng.normal(0, 40, size=(3, n))
    astro = galactic_velocities_to_astrometry(
        rng.uniform(0, 360, n), rng.uniform(-80, 80, n), rng.uniform(10, 200, n), *true
    )
    U, V, W = uvw_from_astrometry(
        astro["ra"],
        astro["dec"],
        astro["parallax"],
        astro["pmra"],
        astro["pmdec"],
        astro["radial_velocity"],
    )
    np.testing.assert_allclose(np.vstack([U, V, W]), true, atol=1e-8)


def test_zero_radial_velocity_keeps_tangential_speed():
    rng = np.random.default_rng(1)
    n = 20
    ra, dec = rng.uniform(0, 360, n), rng.uniform(-60, 60, n)
    plx, pmra, pmdec = rng.uniform(5, 50, n), rng.normal(0, 50, n), rng.normal(0, 50, n)
    U, V, W = uvw_from_astrometry(ra, dec, plx, pmra, pmdec)
    expected = K * np.hypot(pmra, pmdec) / plx
    np.testing.assert_allclose(peculiar_velocity(U, V, W), expected, rtol=1e-9)


def test_star_at_galactic_pole_keeps_u_and_v():
    # Towards the north Galactic pole the line of sight is W, so RV = 0 only removes W.
    astro = galactic_velocities_to_astrometry(
        np.array([0.0]),
        np.array([90.0]),
        np.array([50.0]),
        np.array([-50.0]),
        np.array([-40.0]),
        np.array([10.0]),
    )
    U, V, W = uvw_from_astrometry(*(astro[c] for c in ("ra", "dec", "parallax", "pmra", "pmdec")))
    np.testing.assert_allclose([U[0], V[0], W[0]], [-50.0, -40.0, 0.0], atol=1e-6)


def test_solar_motion_is_added():
    args = ([10.0], [20.0], [10.0], [5.0], [-3.0])
    U0, V0, W0 = uvw_from_astrometry(*args)
    U1, V1, W1 = uvw_from_astrometry(*args, solar_motion=(11.1, 12.24, 7.25))
    np.testing.assert_allclose([U1 - U0, V1 - V0, W1 - W0], [[11.1], [12.24], [7.25]])


def test_add_kinematics_and_box():
    df = make_synthetic_kinematics(n_field=50, n_per_group=5, seed=0)
    out = add_kinematics(df)
    assert {"U", "V", "W", "Vpec", "VToomre", "VdE"} <= set(out.columns)
    box = pd.DataFrame({"U": [-55.0, -25.0, -86.0, -55.0], "V": [-50.0, -25.0, -50.0, -76.0]})
    assert box_mask(box).tolist() == [True, True, False, False]


def test_find_kinematic_groups_recovers_toy_substreams():
    df = make_synthetic_kinematics(seed=1)
    data, groups = find_kinematic_groups(df)
    assert len(groups) == 3
    assert data["probability"].between(0, 1).all()
    labels = set()
    for g in range(3):
        found = data.loc[data["group"] == g, "label"]
        label = found[found >= 0].mode().iloc[0]
        labels.add(label)
        purity = (data.loc[data["label"] == label, "group"] == g).mean()
        assert purity >= 0.8
    assert len(labels) == 3
    assert groups["n"].is_monotonic_decreasing


def test_find_kinematic_groups_without_box():
    df = make_synthetic_kinematics(n_field=200, seed=3)
    data, _ = find_kinematic_groups(df, center=None, min_cluster_size=15)
    assert len(data) == len(df)
    with pytest.raises(KeyError):
        find_kinematic_groups(df.drop(columns="parallax"))
