import pygame

from src.sim.hud import Hud, HudInfo, heading_label


def _hud(size=(1024, 768)):
    hud = Hud(size)
    clock = [0.0]
    hud._clock = lambda: clock[0]
    surf = pygame.Surface(size, pygame.SRCALPHA)
    return hud, surf, clock


def _run(hud, surf, clock, info, seconds, step=1 / 30):
    dirty = []
    for _ in range(int(round(seconds / step))):
        clock[0] += step
        dirty = hud.draw(surf, info)
    return dirty


def test_nothing_is_redrawn_when_nothing_changes():
    hud, surf, clock = _hud()
    info = HudInfo(speed_mph=30.0, gear="D3", rpm=2100, clock="08:12", heading_deg=0.0)
    first = hud.draw(surf, info)
    assert first == [surf.get_rect()]
    assert _run(hud, surf, clock, info, 0.5) == []
    # A new speed redraws only the card, in the bottom left.
    clock[0] += 1 / 30
    dirty = hud.draw(surf, HudInfo(speed_mph=31.0, gear="D3", rpm=2100, clock="08:12", heading_deg=0.0))
    assert len(dirty) == 1
    assert dirty[0].left < 100 and dirty[0].bottom > 700


def test_hint_fades_in_only_while_parked():
    hud, surf, clock = _hud()
    _run(hud, surf, clock, HudInfo(parked=True), 0.5)
    assert "hint" not in hud._drawn                       # not at once
    _run(hud, surf, clock, HudInfo(parked=True), 2.0)
    assert hud._drawn["hint"][2] == 255
    _run(hud, surf, clock, HudInfo(speed_mph=10.0), 1.0)
    assert "hint" not in hud._drawn


def test_hint_steps_aside_for_the_keys_panel():
    hud, surf, clock = _hud()
    _run(hud, surf, clock, HudInfo(parked=True), 2.0)
    hud.toggle_keys()
    _run(hud, surf, clock, HudInfo(parked=True), 1.0)
    assert "hint" not in hud._drawn
    rect = hud._drawn["panel"][1]
    assert rect.right == 1024 and rect.height == 768
    assert "keys_chip" not in hud._drawn


def test_a_note_shows_and_goes():
    hud, surf, clock = _hud()
    hud.draw(surf, HudInfo())
    hud.note("Camera", "Follow near")
    _run(hud, surf, clock, HudInfo(), 0.5)
    assert "note" in hud._drawn
    _run(hud, surf, clock, HudInfo(), 2.0)
    assert "note" not in hud._drawn


def test_the_time_shows_only_while_it_is_being_set_and_as_tall_as_the_keys_chip():
    hud, surf, clock = _hud()
    info = HudInfo(clock="08:12", heading_deg=0.0)
    _run(hud, surf, clock, info, 1.0)
    assert "where_chip" not in hud._drawn and "keys_chip" in hud._drawn    # calm: just the keys
    _run(hud, surf, clock, HudInfo(clock="08:22", heading_deg=0.0, setting_clock=True), 0.5)
    where, keys = hud._drawn["where_chip"][1], hud._drawn["keys_chip"][1]
    assert hud._drawn["where_chip"][2] == 255
    assert where.height == keys.height and where.top == keys.top and where.right < keys.left
    _run(hud, surf, clock, HudInfo(clock="08:22", heading_deg=0.0), 1.0)
    assert "where_chip" in hud._drawn                                    # a moment to read it
    _run(hud, surf, clock, HudInfo(clock="08:22", heading_deg=0.0), 1.5)
    assert "where_chip" not in hud._drawn


def test_heading_labels():
    assert heading_label(0.0) == "N"
    assert heading_label(-44.0) == "NW"
    assert heading_label(180.0) == "S"
    assert heading_label(None) == ""
