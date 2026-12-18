"""G records the screen to an mp4: 60 frames a second, laid down by the clock, without the HUD."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from src.sim import recorder as rec
from src.sim.hud import Hud, HudInfo
from tests.test_cinema import _env

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


class Clock:
    """Wall time that moves only when told to."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


def test_g_records_an_mp4_at_sixty_frames_a_second_by_the_clock(tmp_path, monkeypatch):
    import pygame

    monkeypatch.setenv("SPINOUT_VIDEOS", str(tmp_path))
    clock = Clock()
    monkeypatch.setattr(rec.time, "monotonic", clock)
    env = _env()
    env.step(None, [])
    g = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_g, mod=0, unicode="g", scancode=0)
    env.step(None, [g])
    assert env.recorder is not None
    for _ in range(30):                     # half a second, a frame each sixtieth
        clock.now += 1 / 60
        env.step(None, [])
    env.show_paused()                       # the pause screen adds nothing...
    clock.now += 5.0                        # ...and a long wait is cut short, not held
    for _ in range(30):
        clock.now += 1 / 60
        env.step(None, [])
    env.step(None, [g])
    assert env.__dict__.get("recorder") is None
    videos = list(tmp_path.glob("*.mp4"))
    assert len(videos) == 1 and f"seed{env.cfg['seed']}" in videos[0].name
    stream = _probe(videos[0])
    assert stream["r_frame_rate"] == "60/1"
    assert (stream["width"], stream["height"]) == (320, 200)
    assert 60 <= int(stream["nb_read_frames"]) <= 60 + 2 * rec.LONGEST_GAP


def _record(env, clock, frames: int = 10) -> None:
    env.toggle_recording()
    for _ in range(frames):
        clock.now += 1 / 60
        env.step(None, [])


def test_if_ffmpeg_stops_recording_stops_says_so_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setenv("SPINOUT_VIDEOS", str(tmp_path))
    clock = Clock()
    monkeypatch.setattr(rec.time, "monotonic", clock)
    monkeypatch.setattr(rec, "encoder", lambda: ([], ["-c:v", "no_such_encoder"]))     # ffmpeg gives up
    env = _env()
    _record(env, clock, frames=5)              # frames reach ffmpeg a few late
    recorder = env.__dict__.get("recorder")
    if recorder is not None:                   # (on a quick machine ffmpeg has given up, and been noticed, by now)
        recorder._ffmpeg.wait(timeout=10)
    for _ in range(3):
        clock.now += 1 / 60
        env.step(None, [])
    assert env.__dict__.get("recorder") is None
    assert env.hud.last_note[0] == "Recording failed" and "ffmpeg" in env.hud.last_note[1]
    assert not list(tmp_path.iterdir())


def test_if_the_folder_cannot_be_made_recording_fails_without_a_crash(tmp_path, monkeypatch):
    (tmp_path / "a file").write_text("")
    monkeypatch.setenv("SPINOUT_VIDEOS", str(tmp_path / "a file" / "videos"))
    clock = Clock()
    monkeypatch.setattr(rec.time, "monotonic", clock)
    env = _env()
    _record(env, clock)
    assert env.__dict__.get("recorder") is None
    assert env.hud.last_note[0] == "Recording failed"


def test_the_red_dot_shows_while_recording():
    hud = Hud((1280, 720))
    assert "rec" not in hud._layout(HudInfo(), 0.0, 0.0)
    assert "rec" in hud._layout(HudInfo(recording=12.0), 0.0, 0.0)
