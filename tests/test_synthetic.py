import numpy as np

from gaiaclust.synthetic import astrometric_track


def test_track_at_the_ecliptic_pole_is_a_circle_of_radius_parallax():
    # The north ecliptic pole, where the parallax ellipse is a circle.
    epochs = 2015.0 + np.linspace(0.0, 1.0, 73)
    dra, ddec = astrometric_track(270.0, 66.5607, 10.0, 0.0, 0.0, epochs, ref_epoch_yr=2015.0)
    radius = np.hypot(dra[0], ddec[0])
    # The orbit of the Earth is not exactly circular, so allow its eccentricity.
    np.testing.assert_allclose(radius, 10.0, rtol=0.03)


def test_track_drifts_with_the_proper_motion():
    epochs = 2015.0 + np.arange(0.0, 6.0)
    dra, ddec = astrometric_track(
        [10.0, 200.0], [-30.0, 45.0], [2.0, 2.0], [-10.0, 4.0], [20.0, -8.0], epochs, 2015.0
    )
    assert dra.shape == ddec.shape == (2, 6)
    # Over whole years the parallax term repeats, so the yearly step is the proper motion.
    np.testing.assert_allclose(np.diff(dra, axis=1), [[-10.0] * 5, [4.0] * 5], atol=0.15)
    np.testing.assert_allclose(np.diff(ddec, axis=1), [[20.0] * 5, [-8.0] * 5], atol=0.15)
