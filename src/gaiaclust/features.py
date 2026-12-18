"""Derived astrometric and photometric quantities.

All functions take pandas objects with Gaia DR2 column names (parallax and proper
motions in mas and mas/yr, positions in degrees, magnitudes in mag).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

#: Cartesian position plus proper motions, the space of Canovas et al. (2019).
MEMBERSHIP_FEATURES: tuple[str, ...] = ("X", "Y", "Z", "pmra", "pmdec")

#: Sky position, parallax and proper motions, as in the 2018 Herbig Ae/Be notebooks.
SKY_FEATURES: tuple[str, ...] = ("ra", "dec", "parallax", "pmra", "pmdec")

#: Kinematic space of Torres et al. (2019), see :mod:`gaiaclust.kinematics`.
KINEMATIC_FEATURES: tuple[str, ...] = ("U", "V", "Vpec", "VToomre", "VdE")

#: Named feature sets, used by the pipeline and the command line.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "membership": MEMBERSHIP_FEATURES,
    "sky": SKY_FEATURES,
    "kinematic": KINEMATIC_FEATURES,
}

#: Default clustering space.
CLUSTER_FEATURES = MEMBERSHIP_FEATURES


def distance_pc(parallax_mas: pd.Series | np.ndarray) -> np.ndarray:
    """Distance in parsec by parallax inversion, ``d = 1000 / parallax``.

    Non-positive parallaxes give NaN. Inversion is only reasonable for precise
    parallaxes, which is why the quality cuts keep ``parallax_over_error > 10``.
    """
    plx = np.asarray(parallax_mas, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(plx > 0, 1000.0 / plx, np.nan)


def cartesian_xyz(
    ra_deg: pd.Series | np.ndarray,
    dec_deg: pd.Series | np.ndarray,
    distance: pd.Series | np.ndarray,
    frame: str = "icrs",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heliocentric cartesian coordinates, in the unit of ``distance``.

    With ``frame="icrs"`` (the default) the axes are equatorial, ``X = d cos(dec) cos(ra)``,
    ``Y = d cos(dec) sin(ra)`` and ``Z = d sin(dec)``, which are eqs. 1 to 3 of Canovas et
    al. (2019). With ``frame="galactic"`` the same formulas are applied to (l, b), so X
    points to the Galactic centre, Y towards Galactic rotation and Z to the north
    Galactic pole.
    """
    ra = np.asarray(ra_deg, dtype=float)
    dec = np.asarray(dec_deg, dtype=float)
    if frame == "galactic":
        from astropy import units as u
        from astropy.coordinates import SkyCoord

        gal = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").galactic
        ra, dec = gal.l.deg, gal.b.deg
    elif frame != "icrs":
        raise ValueError("frame must be 'icrs' or 'galactic'")
    ra = np.deg2rad(ra)
    dec = np.deg2rad(dec)
    d = np.asarray(distance, dtype=float)
    x = d * np.cos(dec) * np.cos(ra)
    y = d * np.cos(dec) * np.sin(ra)
    z = d * np.sin(dec)
    return x, y, z


def total_proper_motion(pmra: pd.Series | np.ndarray, pmdec: pd.Series | np.ndarray) -> np.ndarray:
    """Total proper motion in mas/yr. Gaia ``pmra`` already includes the cos(dec) factor."""
    return np.hypot(np.asarray(pmra, dtype=float), np.asarray(pmdec, dtype=float))


def reduced_proper_motion(
    g_mag: pd.Series | np.ndarray, pm_masyr: pd.Series | np.ndarray
) -> np.ndarray:
    """Reduced proper motion ``H_G = G + 5 + 5 log10(mu)``, with ``mu`` in arcsec/yr."""
    pm = np.asarray(pm_masyr, dtype=float) / 1000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(g_mag, dtype=float) + 5.0 + 5.0 * np.log10(np.where(pm > 0, pm, np.nan))


def absolute_g(g_mag: pd.Series | np.ndarray, parallax_mas: pd.Series | np.ndarray) -> np.ndarray:
    """Absolute G magnitude ``M_G = G + 5 + 5 log10(parallax)``, with parallax in arcsec.

    No extinction correction is applied.
    """
    plx = np.asarray(parallax_mas, dtype=float) / 1000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(g_mag, dtype=float) + 5.0 + 5.0 * np.log10(np.where(plx > 0, plx, np.nan))


def bp_rp(df: pd.DataFrame) -> np.ndarray:
    """BP-RP colour, taken from ``bp_rp`` when present, else from the mean magnitudes."""
    if "bp_rp" in df.columns:
        return df["bp_rp"].to_numpy(dtype=float)
    return (df["phot_bp_mean_mag"] - df["phot_rp_mean_mag"]).to_numpy(dtype=float)


def add_features(df: pd.DataFrame, frame: str = "icrs") -> pd.DataFrame:
    """Return a copy of ``df`` with derived columns.

    Added columns are ``distance`` (pc), ``X``, ``Y``, ``Z`` (pc, in ``frame``, see
    :func:`cartesian_xyz`), ``pm`` (mas/yr) and, when photometry is available, ``Bp_Rp``,
    ``G_abs`` and ``H``.
    """
    out = df.copy()
    out["distance"] = distance_pc(out["parallax"])
    out["X"], out["Y"], out["Z"] = cartesian_xyz(out["ra"], out["dec"], out["distance"], frame)
    out["pm"] = total_proper_motion(out["pmra"], out["pmdec"])
    has_colour = "bp_rp" in out.columns or {"phot_bp_mean_mag", "phot_rp_mean_mag"} <= set(
        out.columns
    )
    if has_colour:
        out["Bp_Rp"] = bp_rp(out)
    if "phot_g_mean_mag" in out.columns:
        out["G_abs"] = absolute_g(out["phot_g_mean_mag"], out["parallax"])
        out["H"] = reduced_proper_motion(out["phot_g_mean_mag"], out["pm"])
    return out


def standardize(
    df: pd.DataFrame, columns: Sequence[str] = CLUSTER_FEATURES
) -> tuple[np.ndarray, StandardScaler]:
    """Scale ``columns`` to zero mean and unit variance.

    Returns the scaled matrix and the fitted scaler, so that other points (for example
    the host star) can be projected into the same space with ``scaler.transform``.
    """
    values = df.loc[:, list(columns)].to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("standardize() received NaN values; drop incomplete rows first")
    scaler = StandardScaler().fit(values)
    return scaler.transform(values), scaler
