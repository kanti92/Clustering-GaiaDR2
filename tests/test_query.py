import pytest

from herbigclust.query import DEFAULT_COLUMNS, build_cone_query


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
