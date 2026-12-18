import numpy as np
import pytest

from gaiaclust.query import DEFAULT_COLUMNS, build_cone_query, cone_tiles


def test_cone_query_text():
    q = build_cone_query(239.65375, -22.95444, 0.5)
    assert q.startswith("SELECT source_id, ra, dec, parallax")
    assert "FROM gaiadr2.gaia_source" in q
    assert "CIRCLE('ICRS', 239.653750, -22.954440, 0.500000)" in q
    assert "1 = CONTAINS(POINT('ICRS', ra, dec)" in q
    assert all(c in q for c in DEFAULT_COLUMNS)


def test_cone_query_options():
    q = build_cone_query(
        10, 20, 1, table="gaiaedr3.gaia_source", columns=["source_id"], min_parallax=2
    )
    assert q == (
        "SELECT source_id\n"
        "FROM gaiaedr3.gaia_source\n"
        "WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
        "CIRCLE('ICRS', 10.000000, 20.000000, 1.000000)) AND parallax > 2"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ra": 360.0, "dec": 0.0, "radius_deg": 1.0},
        {"ra": 0.0, "dec": 91.0, "radius_deg": 1.0},
        {"ra": 0.0, "dec": 0.0, "radius_deg": 0.0},
        {"ra": 0.0, "dec": 0.0, "radius_deg": 1.0, "columns": ["ra; DROP"]},
        {"ra": 0.0, "dec": 0.0, "radius_deg": 1.0, "columns": []},
    ],
)
def test_cone_query_rejects_bad_input(kwargs):
    with pytest.raises(ValueError):
        build_cone_query(**kwargs)


def test_paper_query_with_ruwe_join_and_parallax_window():
    q = build_cone_query(
        247.0,
        -24.0,
        3.5,
        min_parallax=5,
        max_parallax=9,
        min_parallax_over_error=10,
        ruwe_table="gaiadr2.ruwe",
        columns=["source_id", "ra"],
    )
    assert q == (
        "SELECT g.source_id, g.ra, r.ruwe\n"
        "FROM gaiadr2.gaia_source AS g LEFT OUTER JOIN gaiadr2.ruwe AS r "
        "ON g.source_id = r.source_id\n"
        "WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
        "CIRCLE('ICRS', 247.000000, -24.000000, 3.500000)) "
        "AND g.parallax > 5 AND g.parallax < 9 AND g.parallax_over_error > 10"
    )


def test_cone_tiles_cover_the_cone_without_overlap():
    tiles = cone_tiles(247.0, -24.0, 3.5, 1.0)
    rng = np.random.default_rng(0)
    r = 3.5 * np.sqrt(rng.uniform(size=5000))
    phi = rng.uniform(0, 2 * np.pi, 5000)
    dec = -24.0 + r * np.sin(phi)
    ra = 247.0 + r * np.cos(phi) / np.cos(np.deg2rad(dec))
    hits = np.zeros(ra.size, dtype=int)
    for r0, r1, d0, d1 in tiles:
        hits += (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)
    assert np.all(hits == 1)
    assert len(tiles) < 64  # corners of the bounding box are dropped
    q = build_cone_query(247.0, -24.0, 3.5, tile=tiles[0])
    assert f"ra >= {tiles[0][0]:.6f}" in q and f"dec < {tiles[0][3]:.6f}" in q


@pytest.mark.parametrize("centre", [(0.5, 0.0), (10.0, 88.0)])
def test_cone_tiles_rejects_wrapping_cones(centre):
    with pytest.raises(ValueError):
        cone_tiles(*centre, 3.0)
