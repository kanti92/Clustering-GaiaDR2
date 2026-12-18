"""Gaia archive cone searches.

:func:`build_cone_query` only builds an ADQL string and has no dependency beyond the
standard library. :func:`fetch_cone` runs it through ``astroquery``, which is an
optional dependency (``pip install "gaiaclust[query]"``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

#: Gaia DR2 columns needed by the quality cuts, the features and the plots.
DEFAULT_COLUMNS: tuple[str, ...] = (
    "source_id",
    "ra",
    "dec",
    "parallax",
    "parallax_error",
    "parallax_over_error",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "bp_rp",
    "phot_bp_rp_excess_factor",
    "visibility_periods_used",
    "astrometric_chi2_al",
    "astrometric_n_good_obs_al",
)


def build_cone_query(
    ra: float,
    dec: float,
    radius_deg: float,
    *,
    table: str = "gaiadr2.gaia_source",
    columns: Sequence[str] = DEFAULT_COLUMNS,
    min_parallax: float | None = None,
    max_parallax: float | None = None,
    min_parallax_over_error: float | None = None,
    ruwe_table: str | None = None,
    tile: tuple[float, float, float, float] | None = None,
) -> str:
    """ADQL query selecting the sources of ``table`` within ``radius_deg`` of (ra, dec).

    The optional parallax limits (mas, strict inequalities) and the parallax S/N cut are
    applied on the server, which keeps cones in the Galactic plane small. ``ruwe_table``
    (``"gaiadr2.ruwe"`` for DR2) joins the RUWE values published by DPAC on
    ``source_id``, since the DR2 ``gaia_source`` table has no RUWE column. ``tile``
    restricts the query to ``ra_min <= ra < ra_max`` and ``dec_min <= dec < dec_max`` (see
    :func:`cone_tiles`).
    """
    if not 0.0 <= ra < 360.0:
        raise ValueError("ra must be in [0, 360) degrees")
    if not -90.0 <= dec <= 90.0:
        raise ValueError("dec must be in [-90, 90] degrees")
    if not 0.0 < radius_deg <= 180.0:
        raise ValueError("radius_deg must be in (0, 180] degrees")
    if not columns:
        raise ValueError("columns must not be empty")
    for name in (table, *columns, *([ruwe_table] if ruwe_table else [])):
        if not name.replace("_", "").replace(".", "").isalnum():
            raise ValueError(f"invalid identifier {name!r}")

    p = "g." if ruwe_table else ""
    select = ", ".join(f"{p}{c}" for c in columns)
    source = f"{table}"
    if ruwe_table:
        select += ", r.ruwe"
        source = f"{table} AS g LEFT OUTER JOIN {ruwe_table} AS r ON g.source_id = r.source_id"
    where = [
        f"1 = CONTAINS(POINT('ICRS', {p}ra, {p}dec), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.6f}))"
    ]
    if tile is not None:
        ra_min, ra_max, dec_min, dec_max = (float(v) for v in tile)
        where.append(
            f"{p}ra >= {ra_min:.6f} AND {p}ra < {ra_max:.6f} "
            f"AND {p}dec >= {dec_min:.6f} AND {p}dec < {dec_max:.6f}"
        )
    if min_parallax is not None:
        where.append(f"{p}parallax > {float(min_parallax):g}")
    if max_parallax is not None:
        where.append(f"{p}parallax < {float(max_parallax):g}")
    if min_parallax_over_error is not None:
        where.append(f"{p}parallax_over_error > {float(min_parallax_over_error):g}")
    return f"SELECT {select}\nFROM {source}\nWHERE {' AND '.join(where)}"


def cone_tiles(
    ra: float, dec: float, radius_deg: float, tile_deg: float = 1.0
) -> list[tuple[float, float, float, float]]:
    """Split the bounding box of a cone into ``(ra_min, ra_max, dec_min, dec_max)`` tiles.

    Large cones can exceed the time limit of the Gaia archive. Querying them tile by tile
    (with the same cone condition in each query) returns the same sources, since the
    tiles do not overlap. Tiles that cannot touch the cone are dropped. The cone must not
    contain a pole or cross ra = 0.
    """
    dec_min, dec_max = dec - radius_deg, dec + radius_deg
    if dec_min <= -90 or dec_max >= 90:
        raise ValueError("cone_tiles() does not handle cones that contain a pole")
    half_ra = radius_deg / np.cos(np.deg2rad(max(abs(dec_min), abs(dec_max))))
    ra_min, ra_max = ra - half_ra, ra + half_ra
    if ra_min < 0 or ra_max >= 360:
        raise ValueError("cone_tiles() does not handle cones that cross ra = 0")
    ra_edges = np.append(np.arange(ra_min, ra_max, tile_deg), ra_max)
    dec_edges = np.append(np.arange(dec_min, dec_max, tile_deg), dec_max)
    tiles = []
    for d0, d1 in zip(dec_edges[:-1], dec_edges[1:], strict=True):
        for r0, r1 in zip(ra_edges[:-1], ra_edges[1:], strict=True):
            # Closest point of the tile to the centre, in a local flat approximation.
            cd = np.cos(np.deg2rad(np.clip(dec, d0, d1)))
            dx = (np.clip(ra, r0, r1) - ra) * cd
            dy = np.clip(dec, d0, d1) - dec
            if np.hypot(dx, dy) <= radius_deg * 1.01:
                tiles.append((float(r0), float(r1), float(d0), float(d1)))
    # Close the last edges so that no source on the outer boundary is lost.
    return [
        (r0, r1 + (1e-9 if r1 == ra_max else 0.0), d0, d1 + (1e-9 if d1 == dec_max else 0.0))
        for r0, r1, d0, d1 in tiles
    ]


def fetch_cone(ra: float, dec: float, radius_deg: float, **kwargs) -> pd.DataFrame:
    """Run :func:`build_cone_query` on the ESA Gaia archive and return a DataFrame."""
    return fetch_query(build_cone_query(ra, dec, radius_deg, **kwargs))


def fetch_query(query: str) -> pd.DataFrame:
    """Run an ADQL query as an asynchronous job on the ESA Gaia archive."""
    try:
        from astroquery.gaia import Gaia
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "fetch_query() needs astroquery, install it with pip install 'gaiaclust[query]'"
        ) from exc
    job = Gaia.launch_job_async(query)
    df = job.get_results().to_pandas()
    df.columns = [str(c).lower() for c in df.columns]
    return df
