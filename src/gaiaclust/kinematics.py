"""Galactic space velocities and the kinematic space of Torres et al. (2019).

White dwarfs have no Gaia radial velocities, so the velocities are computed from the
five-parameter astrometric solution with the radial velocity set to zero, as in that
work. The resulting (U, V, W) only carry the tangential motion.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

#: Centre and full size (km/s) of the UV overdensity box of Torres et al. (2019).
HERCULES_BOX_CENTER: tuple[float, float] = (-55.0, -50.0)
HERCULES_BOX_SIZE: tuple[float, float] = (60.0, 50.0)

ArrayLike = pd.Series | np.ndarray | Sequence[float]


def uvw_from_astrometry(
    ra: ArrayLike,
    dec: ArrayLike,
    parallax: ArrayLike,
    pmra: ArrayLike,
    pmdec: ArrayLike,
    radial_velocity: ArrayLike | float = 0.0,
    solar_motion: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heliocentric Galactic velocities (U, V, W) in km/s.

    U points to the Galactic centre, V in the direction of Galactic rotation and W to the
    north Galactic pole. Inputs use Gaia units (deg, mas, mas/yr, km/s). The distance is
    ``1 / parallax``. ``solar_motion`` (U, V, W of the Sun, for example relative to the
    local standard of rest) is added when given, which turns heliocentric velocities into
    velocities relative to that reference.
    """
    from astropy import units as u
    from astropy.coordinates import ICRS, Distance, Galactic

    plx = np.asarray(parallax, dtype=float)
    n = plx.size
    rv = np.broadcast_to(np.asarray(radial_velocity, dtype=float), (n,))
    coords = ICRS(
        ra=np.asarray(ra, dtype=float) * u.deg,
        dec=np.asarray(dec, dtype=float) * u.deg,
        distance=Distance(parallax=plx * u.mas, allow_negative=True),
        pm_ra_cosdec=np.asarray(pmra, dtype=float) * u.mas / u.yr,
        pm_dec=np.asarray(pmdec, dtype=float) * u.mas / u.yr,
        radial_velocity=rv * u.km / u.s,
    )
    vel = coords.transform_to(Galactic()).velocity
    U, V, W = (c.to_value(u.km / u.s) for c in (vel.d_x, vel.d_y, vel.d_z))
    if solar_motion is not None:
        U, V, W = U + solar_motion[0], V + solar_motion[1], W + solar_motion[2]
    return np.asarray(U), np.asarray(V), np.asarray(W)


def peculiar_velocity(U: ArrayLike, V: ArrayLike, W: ArrayLike) -> np.ndarray:
    """``Vpec = sqrt(U^2 + V^2 + W^2)``."""
    U, V, W = (np.asarray(x, dtype=float) for x in (U, V, W))
    return np.sqrt(U**2 + V**2 + W**2)


def toomre_velocity(U: ArrayLike, W: ArrayLike) -> np.ndarray:
    """``VToomre = sqrt(U^2 + W^2)``, the ordinate of the Toomre diagram."""
    U, W = (np.asarray(x, dtype=float) for x in (U, W))
    return np.sqrt(U**2 + W**2)


def delta_e_velocity(U: ArrayLike, V: ArrayLike) -> np.ndarray:
    """``VdE = sqrt(U^2 + 2 V^2)``, related to the orbital eccentricity."""
    U, V = (np.asarray(x, dtype=float) for x in (U, V))
    return np.sqrt(U**2 + 2.0 * V**2)


def add_kinematics(
    df: pd.DataFrame,
    radial_velocity: str | float = 0.0,
    solar_motion: tuple[float, float, float] | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` with ``U, V, W, Vpec, VToomre, VdE`` (km/s).

    ``radial_velocity`` is either a constant (0 by default) or the name of a column.
    """
    rv = (
        df[radial_velocity].to_numpy(dtype=float)
        if isinstance(radial_velocity, str)
        else radial_velocity
    )
    out = df.copy()
    U, V, W = uvw_from_astrometry(
        out["ra"], out["dec"], out["parallax"], out["pmra"], out["pmdec"], rv, solar_motion
    )
    out["U"], out["V"], out["W"] = U, V, W
    out["Vpec"] = peculiar_velocity(U, V, W)
    out["VToomre"] = toomre_velocity(U, W)
    out["VdE"] = delta_e_velocity(U, V)
    return out


def box_mask(
    df: pd.DataFrame,
    center: tuple[float, float] = HERCULES_BOX_CENTER,
    size: tuple[float, float] = HERCULES_BOX_SIZE,
    columns: tuple[str, str] = ("U", "V"),
) -> pd.Series:
    """Sources inside a rectangle of full ``size`` centred on ``center`` in two columns."""
    x, y = columns
    return (
        ((df[x] - center[0]).abs() <= size[0] / 2) & ((df[y] - center[1]).abs() <= size[1] / 2)
    ).rename("in_box")


def find_kinematic_groups(
    catalogue: pd.DataFrame,
    *,
    center: tuple[float, float] | None = HERCULES_BOX_CENTER,
    size: tuple[float, float] = HERCULES_BOX_SIZE,
    features: Sequence[str] = ("U", "V", "Vpec", "VToomre", "VdE"),
    min_cluster_size: int = 15,
    min_samples: int | None = None,
    min_probability: float = 0.9,
    radial_velocity: str | float = 0.0,
    solar_motion: tuple[float, float, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kinematic substructure search of Torres et al. (2019).

    Velocities are computed with :func:`add_kinematics`, the sources inside the UV box
    are kept (``center=None`` keeps them all), the five kinematic variables are
    standardised and HDBSCAN is run with a membership-probability threshold. Returns the
    sources in the box with a ``label`` column and one row per group with its size and
    the mean U and V with their standard errors, sorted by size.
    """
    from .clustering import run_hdbscan
    from .features import standardize

    data = add_kinematics(catalogue, radial_velocity, solar_motion)
    if center is not None:
        data = data.loc[box_mask(data, center, size)]
    data = data.dropna(subset=list(features)).reset_index(drop=True)
    X, _ = standardize(data, features)
    result = run_hdbscan(X, min_cluster_size, min_samples, min_probability)
    data["label"] = result.labels
    data["probability"] = result.probabilities
    members = data.loc[data["label"] >= 0]
    groups = members.groupby("label").agg(
        n=("U", "size"),
        U_mean=("U", "mean"),
        U_sem=("U", "sem"),
        V_mean=("V", "mean"),
        V_sem=("V", "sem"),
    )
    groups = groups.sort_values("n", ascending=False).reset_index()
    return data, groups
