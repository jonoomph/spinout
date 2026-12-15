"""The sun's shadow map: where it looks from, and when there is any."""

import numpy as np

from src.sim.shadows import AHEAD, HERO_REACH, HERO_SIZE, REACH, SIZE, hero_matrix, light_matrix, strength


def to_map(matrix, point):
    c = matrix @ np.append(np.asarray(point, dtype=float), 1.0)
    return c[:3] * 0.5 + 0.5


def test_the_map_covers_the_ground_round_the_camera_mostly_ahead():
    sun = np.array([0.4, 0.8, 0.3])
    cam, forward = np.array([120.0, 5.0, 80.0]), np.array([0.0, -0.2, 1.0])
    m = light_matrix(sun, cam, forward)
    middle = to_map(m, cam + np.array([0.0, -5.0, AHEAD]))
    assert np.allclose(middle[:2], 0.5, atol=2.0 / SIZE + 0.02)
    # Ahead of the camera is on the map well past where behind it is.
    for ahead in (0.0, 80.0, 130.0):
        q = to_map(m, cam + np.array([0.0, -5.0, ahead]))
        assert ((q > 0.0) & (q < 1.0)).all(), (ahead, q)
    assert not ((to_map(m, cam + np.array([0.0, -5.0, -2.5 * REACH])) > 0.0)
                & (to_map(m, cam + np.array([0.0, -5.0, -2.5 * REACH])) < 1.0)).all()


def test_nearer_the_sun_is_nearer_in_the_map():
    sun = np.array([0.4, 0.8, 0.3])
    m = light_matrix(sun, np.zeros(3), np.array([0.0, 0.0, 1.0]))
    ground = np.array([10.0, 0.0, 30.0])
    roof = ground + 12.0 * sun / np.linalg.norm(sun)
    a, b = to_map(m, ground), to_map(m, roof)
    assert np.allclose(a[:2], b[:2], atol=1e-5)        # one above the other, as the sun sees them
    assert b[2] < a[2]                                  # and the roof in front


def test_the_map_does_not_crawl_as_the_camera_creeps():
    sun = np.array([0.5, 0.7, -0.2])
    a = light_matrix(sun, np.array([50.0, 0.0, 50.0]), np.array([0.0, 0.0, 1.0]))
    b = light_matrix(sun, np.array([50.0, 0.0, 50.004]), np.array([0.0, 0.0, 1.0]))
    point = np.array([60.0, 0.0, 90.0])
    texel = 1.0 / SIZE
    shift = (to_map(a, point) - to_map(b, point))[:2] / texel
    assert np.allclose(shift, np.round(shift), atol=1e-3)   # whole texels or nothing


def test_shadows_come_with_the_sun_and_go_with_it():
    assert strength([0.0, -0.3, 1.0]) == 0.0                  # night
    assert strength([1.0, 0.03, 0.0]) == 0.0                  # the sun on the horizon
    assert 0.0 < strength([1.0, 0.09, 0.0]) < 1.0             # coming up
    assert strength([0.3, 0.9, 0.2]) == 1.0                   # day


def test_the_car_has_a_map_of_its_own_that_moves_with_it():
    # Low sun and high: the car is in the middle either way, with all of it on the map,
    # and so is the ground its shadow reaches.
    for sun in (np.array([0.9, 0.13, 0.3]), np.array([0.2, 0.95, 0.1])):
        car = np.array([310.0, 4.0, -75.0])
        m = hero_matrix(sun, car)
        assert np.allclose(to_map(m, car)[:2], 0.5, atol=1e-5)
        for corner in ((2.4, 1.5, 1.0), (-2.4, 0.0, -1.0), (2.4, 0.0, -1.0), (-2.4, 1.5, 1.0)):
            q = to_map(m, car + np.array(corner))
            assert ((q > 0.02) & (q < 0.98)).all(), (sun, corner, q)
        # Where its roof's shadow lands is on the map too: straight down the sun's rays.
        roof = car + np.array([0.0, 1.4, 0.0])
        landed = roof - sun / np.linalg.norm(sun) * (1.4 / (sun[1] / np.linalg.norm(sun)))
        q = to_map(m, landed)
        assert ((q > 0.0) & (q < 1.0)).all() and q[2] > to_map(m, roof)[2]
    # Its texels are a small fraction of the big map's, and it keeps still against the car:
    # moved with the car, the car's own points fall on the same texels.
    assert 2.0 * HERO_REACH / HERO_SIZE < 0.1 * (2.0 * REACH / SIZE)
    sun = np.array([0.4, 0.8, 0.3])
    a = to_map(hero_matrix(sun, np.array([10.0, 0.0, 5.0])), np.array([11.0, 0.5, 6.0]))
    b = to_map(hero_matrix(sun, np.array([10.037, 0.0, 5.021])), np.array([11.037, 0.5, 6.021]))
    assert np.allclose(a, b, atol=1e-6)
