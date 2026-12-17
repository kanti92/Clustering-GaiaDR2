"""Derived astrometric and photometric quantities.

All functions take pandas objects with Gaia DR2 column names (parallax and proper
motions in mas and mas/yr, positions in degrees, magnitudes in mag).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

#: Five-dimensional astrometric space in which the clustering is done.
CLUSTER_FEATURES: tuple[str, ...] = ("ra", "dec", "parallax", "pmra", "pmdec")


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heliocentric equatorial cartesian coordinates, in the unit of ``distance``."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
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


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with derived columns.

    Added columns are ``distance`` (pc), ``X``, ``Y``, ``Z`` (pc), ``pm`` (mas/yr) and,
    when photometry is available, ``Bp_Rp``, ``G_abs`` and ``H``.
    """
    out = df.copy()
    out["distance"] = distance_pc(out["parallax"])
    out["X"], out["Y"], out["Z"] = cartesian_xyz(out["ra"], out["dec"], out["distance"])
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
