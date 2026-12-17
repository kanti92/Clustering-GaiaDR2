import pytest

from herbigclust.synthetic import make_synthetic_region


@pytest.fixture(scope="session")
def region():
    return make_synthetic_region(n_field=2000, n_members=60, seed=1)
