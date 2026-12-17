"""Gaia archive cone searches.

:func:`build_cone_query` only builds an ADQL string and has no dependency beyond the
standard library. :func:`fetch_cone` runs it through ``astroquery``, which is an
optional dependency (``pip install "herbigclust[query]"``).
"""

from __future__ import annotations

from collections.abc import Sequence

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
) -> str:
    """ADQL query selecting every source of ``table`` within ``radius_deg`` of (ra, dec).

    ``min_parallax`` (mas) optionally restricts the query to nearby sources, which keeps
    cones in the Galactic plane small.
    """
    if not 0.0 <= ra < 360.0:
        raise ValueError("ra must be in [0, 360) degrees")
    if not -90.0 <= dec <= 90.0:
        raise ValueError("dec must be in [-90, 90] degrees")
    if not 0.0 < radius_deg <= 180.0:
        raise ValueError("radius_deg must be in (0, 180] degrees")
    if not columns:
        raise ValueError("columns must not be empty")
    for name in (table, *columns):
        if not name.replace("_", "").replace(".", "").isalnum():
            raise ValueError(f"invalid identifier {name!r}")

    where = [
        "1 = CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.6f}))"
    ]
    if min_parallax is not None:
        where.append(f"parallax > {float(min_parallax):g}")
    return f"SELECT {', '.join(columns)}\nFROM {table}\nWHERE {' AND '.join(where)}"


def fetch_cone(ra: float, dec: float, radius_deg: float, **kwargs) -> pd.DataFrame:
    """Run :func:`build_cone_query` on the ESA Gaia archive and return a DataFrame."""
    try:
        from astroquery.gaia import Gaia
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "fetch_cone() needs astroquery, install it with pip install 'herbigclust[query]'"
        ) from exc
    query = build_cone_query(ra, dec, radius_deg, **kwargs)
    job = Gaia.launch_job_async(query)
    df = job.get_results().to_pandas()
    df.columns = [str(c).lower() for c in df.columns]
    return df
