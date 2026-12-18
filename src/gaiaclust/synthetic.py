"""Reproducible synthetic Gaia-like cones with an embedded young moving group.

The generator is meant for tests and for the demo. It is a toy model, not a Galaxy
simulation. Field stars are spread uniformly on the sky over a broad range of
distances and velocities, while the young group is compact in position, parallax and
proper motion and sits above the field main sequence in the colour-magnitude diagram.
A fraction of the rows is deliberately degraded so that the quality cuts have
something to remove.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticRegion:
    """A synthetic cone. ``catalogue`` carries a boolean ``is_member`` truth column."""

    catalogue: pd.DataFrame
    host: dict[str, float]
    host_source_id: int


def _apparent_g(abs_g: np.ndarray, parallax_mas: np.ndarray) -> np.ndarray:
    return abs_g - 5.0 - 5.0 * np.log10(parallax_mas / 1000.0)


def _parallax_error(g_mag: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Roughly the DR2 trend, about 0.03 mas when bright and 0.7 mas at G = 20.
    base = 0.03 + 0.7 * 10 ** (0.4 * (g_mag - 20.0))
    return base * rng.uniform(0.8, 1.2, size=g_mag.size)


def make_synthetic_region(
    n_field: int = 3000,
    n_members: int = 80,
    *,
    ra0: float = 239.65,
    dec0: float = -22.95,
    radius_deg: float = 1.0,
    group_parallax: float = 6.0,
    group_pm: tuple[float, float] = (-10.9, -21.0),
    group_sky_sigma_deg: float = 0.15,
    group_parallax_sigma: float = 0.12,
    group_pm_sigma: float = 0.6,
    bad_fraction: float = 0.08,
    n_duplicates: int = 5,
    seed: int = 0,
) -> SyntheticRegion:
    """Draw a synthetic Gaia DR2 cone centred on a host star that belongs to a young group.

    The default group values are loosely inspired by the Upper Scorpius region and are
    purely illustrative. Returned columns follow Gaia DR2 names, plus ``ruwe`` and the
    truth label ``is_member``. The host star is the first row of the catalogue and is
    itself a group member.
    """
    rng = np.random.default_rng(seed)
    cosd = np.cos(np.deg2rad(dec0))

    # Field stars, uniform over the cone.
    r = radius_deg * np.sqrt(rng.uniform(size=n_field))
    phi = rng.uniform(0, 2 * np.pi, size=n_field)
    f_ra = ra0 + r * np.cos(phi) / cosd
    f_dec = dec0 + r * np.sin(phi)
    f_plx = rng.lognormal(mean=np.log(1.5), sigma=0.6, size=n_field)
    f_pmra = rng.normal(-3.0, 6.0, size=n_field)
    f_pmdec = rng.normal(-5.0, 6.0, size=n_field)
    f_col = rng.uniform(0.4, 2.8, size=n_field)
    f_absg = 1.0 + 3.6 * f_col + rng.normal(0, 0.4, size=n_field)

    # Group members, compact in all five astrometric dimensions.
    m_ra = ra0 + rng.normal(0, group_sky_sigma_deg, size=n_members) / cosd
    m_dec = dec0 + rng.normal(0, group_sky_sigma_deg, size=n_members)
    m_plx = rng.normal(group_parallax, group_parallax_sigma, size=n_members)
    m_pmra = rng.normal(group_pm[0], group_pm_sigma, size=n_members)
    m_pmdec = rng.normal(group_pm[1], group_pm_sigma, size=n_members)
    m_col = rng.uniform(0.6, 3.0, size=n_members)
    m_absg = -0.5 + 3.4 * m_col + rng.normal(0, 0.3, size=n_members)  # pre-main sequence

    # The host star, a bright blue member at the centre of the cone.
    m_ra[0], m_dec[0] = ra0, dec0
    m_plx[0], m_pmra[0], m_pmdec[0] = group_parallax, group_pm[0], group_pm[1]
    m_col[0], m_absg[0] = 0.4, 1.0

    ra = np.concatenate([m_ra, f_ra])
    dec = np.concatenate([m_dec, f_dec])
    plx_true = np.concatenate([m_plx, f_plx])
    col = np.concatenate([m_col, f_col])
    g = _apparent_g(np.concatenate([m_absg, f_absg]), plx_true)
    n = ra.size

    plx_err = _parallax_error(g, rng)
    pm_err = 1.5 * plx_err
    df = pd.DataFrame(
        {
            "source_id": rng.choice(np.arange(10**15, 10**15 + 10 * n), size=n, replace=False),
            "ra": ra,
            "dec": dec,
            "parallax": plx_true + rng.normal(0, plx_err),
            "parallax_error": plx_err,
            "pmra": np.concatenate([m_pmra, f_pmra]) + rng.normal(0, pm_err),
            "pmra_error": pm_err,
            "pmdec": np.concatenate([m_pmdec, f_pmdec]) + rng.normal(0, pm_err),
            "pmdec_error": pm_err,
            "phot_g_mean_mag": g,
            "phot_bp_mean_mag": g + 0.35 * col,
            "phot_rp_mean_mag": g - 0.65 * col,
            "bp_rp": col,
            "phot_bp_rp_excess_factor": 1.2 + 0.03 * col**2 + rng.normal(0, 0.01, size=n),
            "visibility_periods_used": rng.integers(8, 21, size=n),
            "astrometric_n_good_obs_al": rng.integers(120, 400, size=n),
        }
    )
    # The host keeps its noise-free astrometry so it is easy to recognise.
    df.loc[0, ["parallax", "pmra", "pmdec"]] = [group_parallax, group_pm[0], group_pm[1]]
    df["parallax_over_error"] = df["parallax"] / df["parallax_error"]

    uwe = rng.normal(1.0, 0.08, size=n).clip(0.7)
    bad = rng.uniform(size=n) < bad_fraction
    bad[0] = False
    kind = rng.integers(0, 3, size=n)
    uwe[bad & (kind == 0)] = rng.uniform(1.6, 4.0, size=int((bad & (kind == 0)).sum()))
    df.loc[bad & (kind == 1), "visibility_periods_used"] = rng.integers(
        4, 8, size=int((bad & (kind == 1)).sum())
    )
    df.loc[bad & (kind == 2), "phot_bp_rp_excess_factor"] += 1.0
    df["astrometric_chi2_al"] = uwe**2 * (df["astrometric_n_good_obs_al"] - 5)
    df["ruwe"] = uwe  # the toy model has u0 = 1 everywhere
    df["is_member"] = np.arange(n) < n_members

    if n_duplicates:
        dup = df.iloc[rng.choice(np.arange(1, n), size=n_duplicates, replace=False)]
        df = pd.concat([df, dup], ignore_index=True)

    host = {k: float(df.loc[0, k]) for k in ("ra", "dec", "parallax", "pmra", "pmdec")}
    return SyntheticRegion(catalogue=df, host=host, host_source_id=int(df.loc[0, "source_id"]))


def astrometric_track(
    ra_deg: np.ndarray | float,
    dec_deg: np.ndarray | float,
    parallax_mas: np.ndarray | float,
    pmra_masyr: np.ndarray | float,
    pmdec_masyr: np.ndarray | float,
    epochs_yr: np.ndarray,
    ref_epoch_yr: float = 2015.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Apparent path of stars on the sky, proper motion plus the yearly parallax ellipse.

    Returns the offsets ``(delta_ra_cosdec, delta_dec)`` in mas from the position at
    ``ref_epoch_yr``, with shape ``(n_stars, n_epochs)``. The parallactic displacement
    uses the barycentric position of the Earth from Astropy's built-in ephemeris, so the
    ellipse has a semi-major axis equal to the parallax and a semi-minor axis set by the
    ecliptic latitude. Radial motion and light-travel effects are neglected, which is
    more than enough for an illustration of the five astrometric parameters.
    """
    from astropy import units as u
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time

    ra = np.deg2rad(np.atleast_1d(np.asarray(ra_deg, dtype=float)))[:, None]
    dec = np.deg2rad(np.atleast_1d(np.asarray(dec_deg, dtype=float)))[:, None]
    plx = np.atleast_1d(np.asarray(parallax_mas, dtype=float))[:, None]
    pmra = np.atleast_1d(np.asarray(pmra_masyr, dtype=float))[:, None]
    pmdec = np.atleast_1d(np.asarray(pmdec_masyr, dtype=float))[:, None]
    t = np.asarray(epochs_yr, dtype=float)[None, :]

    earth = get_body_barycentric("earth", Time(epochs_yr, format="decimalyear"))
    x, y, z = (c.to_value(u.au)[None, :] for c in (earth.x, earth.y, earth.z))
    par_ra = plx * (x * np.sin(ra) - y * np.cos(ra))
    par_dec = plx * (x * np.cos(ra) * np.sin(dec) + y * np.sin(ra) * np.sin(dec) - z * np.cos(dec))
    dt = t - ref_epoch_yr
    return pmra * dt + par_ra, pmdec * dt + par_dec


def galactic_velocities_to_astrometry(
    l_deg: np.ndarray,
    b_deg: np.ndarray,
    distance_pc: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
) -> pd.DataFrame:
    """Gaia-like astrometry (and radial velocity) of stars with given positions and (U, V, W)."""
    from astropy import units as u
    from astropy.coordinates import ICRS, CartesianDifferential, Galactic, SphericalRepresentation

    pos = SphericalRepresentation(
        lon=np.asarray(l_deg) * u.deg, lat=np.asarray(b_deg) * u.deg, distance=distance_pc * u.pc
    ).to_cartesian()
    vel = CartesianDifferential(U * u.km / u.s, V * u.km / u.s, W * u.km / u.s)
    icrs = Galactic(pos.with_differentials(vel)).transform_to(ICRS())
    return pd.DataFrame(
        {
            "ra": icrs.ra.deg,
            "dec": icrs.dec.deg,
            "parallax": 1000.0 / np.asarray(distance_pc),
            "pmra": icrs.pm_ra_cosdec.to_value(u.mas / u.yr),
            "pmdec": icrs.pm_dec.to_value(u.mas / u.yr),
            "radial_velocity": icrs.radial_velocity.to_value(u.km / u.s),
        }
    )


def make_synthetic_kinematics(
    n_field: int = 1000,
    n_per_group: int = 30,
    group_centres: tuple[tuple[float, float], ...] = (
        (-59.0, -55.0),
        (-69.0, -41.0),
        (-30.0, -51.0),
    ),
    group_sigma: float = 1.5,
    seed: int = 0,
) -> pd.DataFrame:
    """Toy solar-neighbourhood sample with compact groups in the UV plane.

    The default group centres are the Her a, b and c positions of Torres et al. (2019),
    used only as placement. Stars lie within 100 pc and towards high Galactic latitude,
    where the line of sight is close to W, so the zero-radial-velocity approximation
    keeps U and V nearly intact. Columns follow Gaia names, plus the true ``U, V, W``,
    the ``radial_velocity`` and the truth label ``group`` (-1 for the field).
    """
    rng = np.random.default_rng(seed)
    n_groups = len(group_centres)
    n = n_field + n_groups * n_per_group
    l_deg = rng.uniform(0.0, 360.0, n)
    b_deg = np.rad2deg(np.arcsin(rng.uniform(np.sin(np.deg2rad(70.0)), 1.0, n)))
    dist = rng.uniform(20.0, 100.0, n)
    U = rng.normal(-10.0, 40.0, n)
    V = rng.normal(-20.0, 30.0, n)
    W = rng.normal(-7.0, 20.0, n)
    group = np.full(n, -1)
    for k, (u0, v0) in enumerate(group_centres):
        sl = slice(n_field + k * n_per_group, n_field + (k + 1) * n_per_group)
        U[sl] = rng.normal(u0, group_sigma, n_per_group)
        V[sl] = rng.normal(v0, group_sigma, n_per_group)
        W[sl] = rng.normal(-5.0, group_sigma, n_per_group)
        group[sl] = k
    df = galactic_velocities_to_astrometry(l_deg, b_deg, dist, U, V, W)
    df.insert(0, "source_id", np.arange(n, dtype=np.int64) + 10**15)
    df["U_true"], df["V_true"], df["W_true"] = U, V, W
    df["group"] = group
    return df
