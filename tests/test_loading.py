"""The screen while a new world is built: the last scene dimmed, and a ring that keeps turning."""

import pytest
import numpy as np
import pygame

from src.sim import loading


def _pixels(surf):
    return pygame.surfarray.array3d(surf).astype(int)


def test_the_card_sits_over_the_dimmed_scene():
    pygame.font.init()
    still = pygame.Surface((1024, 768))
    still.fill((200, 200, 200))
    picture, where = loading.backdrop((1024, 768), still, "Building a new world", "Seed 482913")
    px = _pixels(picture)
    corner = px[5, 5]
    assert corner.max() < 200 and corner.max() > 60        # the scene shows, dimmed
    assert picture.get_rect().contains(where) and where.width == where.height > 10
    # Without a scene, it is dark.
    blank, _ = loading.backdrop((1024, 768), None, "Building a new world")
    assert _pixels(blank)[5, 5].max() < 20


def test_the_ring_turns():
    a, b = loading.ring(40, 0.0), loading.ring(40, 0.25)
    assert not np.array_equal(pygame.surfarray.array_alpha(a), pygame.surfarray.array_alpha(b)) or \
        not np.array_equal(_pixels(a), _pixels(b))
    # Its bright arc is a part of the ring, not all of it.
    lit = (_pixels(a)[:, :, 2] > 200) & (pygame.surfarray.array_alpha(a) > 200)
    ringed = pygame.surfarray.array_alpha(a) > 20
    assert 0 < lit.sum() < 0.6 * ringed.sum()


@pytest.mark.slow
def test_a_new_world_is_built_while_the_ring_turns(monkeypatch):
    from src.game import DEFAULT_GAME_ENV_CFG, rebuild
    from src.sim.environment import Environment

    env = Environment(dict(DEFAULT_GAME_ENV_CFG, seed=111111, traffic=None), mode="eval")
    env.reset()
    env.init_renderer()
    shown = []
    real = env.show_picture
    monkeypatch.setattr(env, "show_picture", lambda surf, changed=None: (shown.append(1), real(surf, changed)))
    assert rebuild(env, 222222)
    assert env.cfg["seed"] == 222222 and dict(env.stats())["Seed"] == "222222"
    assert len(shown) >= 2                         # it kept drawing while the world was made
    for _ in range(5):
        env.step(None, [])                         # and the new world drives
    assert env.car is not None


def test_only_the_ring_is_drawn_again_and_the_picture_is_the_same():
    base = loading.backdrop((640, 360), None, "Building a new world", "Seed 1")
    whole, partly = pygame.Surface((640, 360), pygame.SRCALPHA), pygame.Surface((640, 360), pygame.SRCALPHA)
    loading.draw_loading(partly, base, 0.1)
    where = loading.draw_loading(partly, base, 0.4, again=True)
    loading.draw_loading(whole, base, 0.4)
    assert np.array_equal(_pixels(whole), _pixels(partly))
    assert where.width * where.height < 0.02 * 640 * 360
