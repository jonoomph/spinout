"""G in the game: record what is on screen to an mp4, at 60 frames a second.

    recorder = Recorder()           # the first G
    recorder.capture(ctx, dt)       # every drawn frame, after the scene and before the HUD
    path = recorder.stop()          # the second G

The picture is read from the game's own framebuffer, after the scene is drawn and
before the HUD and the pause card, so the video has the driving line but neither
the HUD nor the red dot that says it is recording.  It is copied back from the
graphics card a few frames late, so the game does not wait for it, and piped on a
thread of its own to ffmpeg, which encodes it on the graphics card where it can
(VAAPI on AMD and Intel) and with x264 at its quickest where not.  Frames are laid down by the clock:
a frame that took two sixtieths of a second fills two, so the video plays at the
speed it was driven, and a pause or a new world being built is cut short rather
than held.  Pictures taller than 1080 are halved (or so) on the graphics card first.

Videos go to ``~/Videos/Spinout`` (``SPINOUT_VIDEOS`` to change it).  If ffmpeg cannot
start, or stops part way, ``error`` says why, the game stops recording, and no broken
file is left behind.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

FPS = 60
MOST_HEIGHT = 1080
LONGEST_GAP = 3             # frames at most that one picture fills (a pause, a hitch, a new world)
QUEUE = 6                   # pictures waiting for ffmpeg before new ones are dropped


def folder() -> Path:
    return Path(os.environ.get("SPINOUT_VIDEOS") or Path.home() / "Videos" / "Spinout")


_ENCODER = None
DEVICE = "/dev/dri/renderD128"


def encoder():
    """ffmpeg's arguments before and after the input: the graphics card's own encoder if it
    has one (VAAPI, as AMD and Intel do), else x264 at its quickest, so the game keeps its pace."""
    global _ENCODER
    if _ENCODER is None:
        vaapi = (["-vaapi_device", DEVICE], ["-vf", "vflip,format=nv12,hwupload", "-c:v", "h264_vaapi", "-qp", "18"])
        cpu = ([], ["-vf", "vflip", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "17", "-pix_fmt", "yuv420p"])
        _ENCODER = cpu
        try:
            probe = subprocess.run(["ffmpeg", "-loglevel", "error"] + vaapi[0]
                                   + ["-f", "lavfi", "-i", "color=size=256x144:rate=60", "-frames:v", "2"]
                                   + vaapi[1] + ["-f", "null", "-"], capture_output=True, timeout=20)
            if probe.returncode == 0:
                _ENCODER = vaapi
        except (OSError, subprocess.TimeoutExpired):
            pass
    return _ENCODER


def available() -> bool:
    return shutil.which("ffmpeg") is not None


class Recorder:
    """One video being recorded."""

    def __init__(self, name: str = "spinout", fps: int = FPS) -> None:
        self.fps = fps
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.path = folder() / f"{name}-{stamp}.mp4"
        self.error: Optional[str] = None    # why it failed, if it did
        self.started = time.monotonic()
        self.frames = 0                 # frames in the video so far
        self.dropped = 0
        self._size = None               # (width, height) the video is made at
        self._small = None              # a framebuffer to halve a large picture into
        self._ffmpeg: Optional[subprocess.Popen] = None
        self._queue: "queue.Queue" = queue.Queue(QUEUE)
        self._thread: Optional[threading.Thread] = None

    @property
    def seconds(self) -> float:
        return time.monotonic() - self.started

    def _start(self, size) -> None:
        w, h = size
        self._size = (w, h)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._ffmpeg = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y"] + encoder()[0]
                + ["-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-"]
                + encoder()[1] + ["-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        except OSError as error:
            self.error = str(error)
            return
        self._buffers = [self._ctx.buffer(reserve=w * h * 4) for _ in range(3)]
        self._next, self._pending = 0, []
        self._thread = threading.Thread(target=self._write, daemon=True)
        self._thread.start()

    def _write(self) -> None:
        while (item := self._queue.get()) is not None:
            data, count = item
            try:
                for _ in range(count):
                    self._ffmpeg.stdin.write(data)
            except (BrokenPipeError, ValueError):
                pass                    # ffmpeg has gone: capture() sees it, and the game stops

    def capture(self, ctx, dt: float) -> None:
        """Keep what the screen shows now (call after the scene is drawn, before the HUD)."""
        if dt <= 0.0 or self.error:
            return                      # the pause screen, or a still frame: nothing moved
        self._ctx = ctx
        screen = ctx.screen
        w, h = screen.viewport[2], screen.viewport[3]
        if self._size is None:
            # Even sizes, as the video wants; large windows are made smaller on the card.
            if h > MOST_HEIGHT:
                scale = MOST_HEIGHT / h
                size = (int(w * scale) // 2 * 2, MOST_HEIGHT)
            else:
                size = (w // 2 * 2, h // 2 * 2)
            self._start(size)
            if size != (w, h) and not self.error:
                self._small = _Shrink(ctx, (w, h), size)
        if self._ffmpeg is None or self._ffmpeg.poll() is not None:
            self.error = self.error or f"ffmpeg stopped (exit code {self._ffmpeg.returncode})"
            return
        # How many sixtieths have passed since the last picture: that many frames of it.
        now = time.monotonic()
        due = int((now - self.started) * self.fps) + 1 - self.frames
        if due <= 0:
            return
        count = min(due, LONGEST_GAP)
        self.frames += due              # a long gap is cut, not held: the clock moves on regardless
        # Copied into a buffer on the card without waiting for it; collected two frames on,
        # when it is long since there, so the game never stands waiting for the picture.
        if len(self._pending) >= len(self._buffers) - 1:
            self._collect()
        buffer = self._buffers[self._next]
        self._next = (self._next + 1) % len(self._buffers)
        source = self._small.draw(screen) if self._small is not None else screen
        source.read_into(buffer, viewport=(0, 0) + self._size, components=4)
        if self._small is not None:
            screen.use()
        self._pending.append((buffer, count))

    def _collect(self) -> None:
        buffer, count = self._pending.pop(0)
        try:
            self._queue.put_nowait((buffer.read(), count))
        except queue.Full:
            self.dropped += 1

    def stop(self) -> Optional[Path]:
        """Finish the video; its path, or None if nothing was recorded or it failed (see ``error``)."""
        if self._ffmpeg is None:
            return None
        while self._pending:
            self._collect()
        for buffer in self._buffers:
            buffer.release()
        self._queue.put(None)
        self._thread.join()
        try:
            self._ffmpeg.stdin.close()
        except BrokenPipeError:
            pass
        if self._ffmpeg.wait() != 0:
            self.error = self.error or f"ffmpeg stopped (exit code {self._ffmpeg.returncode})"
        if self._small is not None:
            self._small.release()
        self._ffmpeg = None
        if self.error:
            self.path.unlink(missing_ok=True)
            return None
        return self.path


class _Shrink:
    """Makes the screen's picture smaller on the graphics card: copied whole into a texture,
    then drawn into a smaller framebuffer with its mipmaps, so it is smooth, not jagged."""

    def __init__(self, ctx, size, small) -> None:
        self.ctx = ctx
        self.texture = ctx.texture(size, 3)
        self.full = ctx.framebuffer(color_attachments=[self.texture])
        self.small = ctx.simple_framebuffer(small, components=4)
        self.prog = ctx.program(
            vertex_shader="""
                #version 330
                in vec2 pos;
                out vec2 uv;
                void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }
            """,
            fragment_shader="""
                #version 330
                uniform sampler2D picture;
                in vec2 uv;
                out vec4 colour;
                void main() { colour = texture(picture, uv); }
            """)
        import numpy as np

        self.vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f", "pos")])

    def draw(self, screen):
        """The screen's picture, made smaller: the framebuffer it is in."""
        import moderngl

        ctx = self.ctx
        ctx.copy_framebuffer(self.full, screen)
        self.texture.build_mipmaps()
        self.texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.texture.use(0)
        self.prog["picture"].value = 0
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.small.use()
        self.vao.render(moderngl.TRIANGLE_STRIP)
        # As the renderer keeps them (render.py).
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        return self.small

    def release(self) -> None:
        for thing in (self.vao, self.vbo, self.prog, self.small, self.full, self.texture):
            thing.release()
