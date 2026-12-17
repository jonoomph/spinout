"""The game's window: fullscreen by default, and F11 to step out to a window and back.

Fullscreen here is the desktop's own: the window covers the whole screen,
the panels included, at the screen's resolution, with no change of mode.
Out of fullscreen the window is 80% of the screen, centred, and can be resized.

The window is changed in place, never made again: making it again would tear
down the OpenGL context, which crashes under Wayland.  pygame's display surface
keeps the size the window was made at, so the size is read from the window
itself (``size``).  Without a real screen (the offscreen and dummy drivers used
by tests and tools) nothing here changes anything.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import pygame

_state = {"fullscreen": True}
WINDOWED_SHARE = 0.8


_held = []     # the one Window object, kept for as long as the program runs


def open_gl(size: Tuple[int, int]) -> pygame.Surface:
    """An OpenGL window of ``size``, its pictures shown in step with the screen (v-sync).

    Without it a picture is swapped in while the screen is part way through showing the last,
    and the top of the screen shows one and the bottom the other: a tear across anything
    moving.  Where v-sync cannot be had (some drivers refuse it), the window is opened without.
    """
    flags = pygame.OPENGL | pygame.DOUBLEBUF
    try:
        return pygame.display.set_mode(size, flags, vsync=1)
    except pygame.error:
        return pygame.display.set_mode(size, flags)


def prefer_native_display() -> None:
    """Under Wayland, open windows natively rather than through XWayland.

    Through XWayland the window can be given a software OpenGL renderer
    (llvmpipe), which draws on the CPU at a few frames a second.  SDL falls
    back to X11 by itself where Wayland is not available.  Call it before the
    display is opened: the game does, and so does every Environment that
    opens a window of its own (watched tests and tools).
    """
    if os.environ.get("SDL_VIDEODRIVER") or pygame.display.get_init():
        return
    if os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland":
        os.environ["SDL_VIDEODRIVER"] = "wayland,x11"


def copy_text(text: str) -> bool:
    """Put ``text`` on the clipboard; True if it is there.

    Through SDL itself (the one pygame has loaded), which has the clipboard
    under Wayland and X11 alike; pygame's own ``scrap`` is X11 only.
    """
    import ctypes

    try:
        path = next(line.split()[-1] for line in open("/proc/self/maps") if "libSDL2-2" in line)
        sdl = ctypes.CDLL(path)
    except (OSError, StopIteration):
        try:
            sdl = ctypes.CDLL("libSDL2-2.0.so.0")
        except OSError:
            return False
    sdl.SDL_SetClipboardText.argtypes = [ctypes.c_char_p]
    sdl.SDL_SetClipboardText.restype = ctypes.c_int
    return sdl.SDL_SetClipboardText(text.encode("utf-8")) == 0


def _window():
    """The game's window, as one Window object made once and kept.

    ``Window.from_display_module()`` hangs a pointer to the new Python object
    on the SDL window, and pygame hands it out with every window event.  An
    object made per call is freed at once, so the first event after the
    window changed size (F11) handed out freed memory: a crash moments later,
    somewhere unrelated.  Kept, the pointer stays good.
    """
    if _held:
        return _held[0]
    if pygame.display.get_driver() in ("offscreen", "dummy") or pygame.display.get_surface() is None:
        return None
    try:
        from pygame._sdl2.video import Window

        _held.append(Window.from_display_module())
    except Exception:   # no SDL2 video module
        return None
    return _held[0]


def is_fullscreen() -> bool:
    return _state["fullscreen"]


def size() -> Optional[Tuple[int, int]]:
    """The window's size now, or None if there is no window."""
    win = _window()
    if win is not None:
        w, h = win.size
        return int(w), int(h)
    surf = pygame.display.get_surface()
    return surf.get_size() if surf is not None else None


def apply() -> None:
    """Put the window in the state chosen (call after the window is made)."""
    win = _window()
    if win is None:
        return
    if _state["fullscreen"]:
        win.set_fullscreen(desktop=True)
        return
    win.set_windowed()
    win.resizable = True
    sizes = pygame.display.get_desktop_sizes()
    screen = sizes[min(win.display_index, len(sizes) - 1)] if sizes else (1280, 800)
    win.size = (int(screen[0] * WINDOWED_SHARE), int(screen[1] * WINDOWED_SHARE))
    from pygame._sdl2.video import WINDOWPOS_CENTERED

    win.position = WINDOWPOS_CENTERED


def toggle() -> bool:
    """Switch between fullscreen and a window; returns whether it is now fullscreen."""
    _state["fullscreen"] = not _state["fullscreen"]
    apply()
    return _state["fullscreen"]


__all__ = ["apply", "copy_text", "is_fullscreen", "prefer_native_display", "size", "toggle"]
