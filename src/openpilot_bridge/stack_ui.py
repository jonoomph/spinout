"""openpilot's own screen, in a window that never takes the keyboard.

Runs under openpilot's Python in place of the ``ui`` its manager would start.
Everything is openpilot's own; only its window is opened differently.  The
window would take the keyboard when it appears, some seconds after the driver
pressed O, and the arrow keys would stop reaching the car.  Here it tells the
desktop, before it is first shown, that it takes no keyboard input, and that
it stays above the simulator's (fullscreen) window.  The mouse works in it as
usual.

    python stack_ui.py <openpilot dir>
"""

from __future__ import annotations

import ctypes
import os
import runpy
import sys


class _WMHints(ctypes.Structure):
    """Xlib's XWMHints."""

    _fields_ = [("flags", ctypes.c_long), ("input", ctypes.c_int), ("initial_state", ctypes.c_int),
                ("icon_pixmap", ctypes.c_ulong), ("icon_window", ctypes.c_ulong), ("icon_x", ctypes.c_int),
                ("icon_y", ctypes.c_int), ("icon_mask", ctypes.c_ulong), ("window_group", ctypes.c_ulong)]


def show_quietly(title: str) -> bool:
    """Show the hidden X11 window called ``title``, taking no keyboard input and
    staying above the others; whether it was found."""
    try:
        x11 = ctypes.CDLL("libX11.so.6")
    except OSError:
        return False
    display_p, xid = ctypes.c_void_p, ctypes.c_ulong
    x11.XOpenDisplay.restype = display_p
    x11.XDefaultRootWindow.argtypes, x11.XDefaultRootWindow.restype = [display_p], xid
    x11.XQueryTree.argtypes = [display_p, xid, ctypes.POINTER(xid), ctypes.POINTER(xid),
                               ctypes.POINTER(ctypes.POINTER(xid)), ctypes.POINTER(ctypes.c_uint)]
    x11.XFetchName.argtypes = [display_p, xid, ctypes.POINTER(ctypes.c_char_p)]
    x11.XSetWMHints.argtypes = [display_p, xid, ctypes.POINTER(_WMHints)]
    x11.XInternAtom.argtypes, x11.XInternAtom.restype = [display_p, ctypes.c_char_p, ctypes.c_int], xid
    x11.XChangeProperty.argtypes = [display_p, xid, xid, xid, ctypes.c_int, ctypes.c_int, ctypes.POINTER(xid), ctypes.c_int]
    x11.XMapWindow.argtypes = [display_p, xid]
    x11.XCloseDisplay.argtypes = [display_p]
    # Other programs' windows may close while they are being looked through: not an error worth ending for.
    handler = ctypes.CFUNCTYPE(ctypes.c_int, display_p, display_p)(lambda *_: 0)
    x11.XSetErrorHandler.argtypes, x11.XSetErrorHandler.restype = [display_p], display_p

    display = x11.XOpenDisplay(None)
    if not display:
        return False
    before = x11.XSetErrorHandler(ctypes.cast(handler, display_p))
    root, parent, count = xid(), xid(), ctypes.c_uint()
    children = ctypes.POINTER(xid)()
    x11.XQueryTree(display, x11.XDefaultRootWindow(display), ctypes.byref(root), ctypes.byref(parent),
                   ctypes.byref(children), ctypes.byref(count))
    window = None
    for k in range(count.value):
        name = ctypes.c_char_p()
        if x11.XFetchName(display, children[k], ctypes.byref(name)) and name.value == title.encode():
            window = children[k]
    if window is not None:
        input_hint, state_hint, normal = 1, 2, 1
        hints = _WMHints(flags=input_hint | state_hint, input=0, initial_state=normal)
        x11.XSetWMHints(display, window, ctypes.byref(hints))
        above = xid(x11.XInternAtom(display, b"_NET_WM_STATE_ABOVE", 0))
        replace = 0
        x11.XChangeProperty(display, window, x11.XInternAtom(display, b"_NET_WM_STATE", 0),
                            x11.XInternAtom(display, b"ATOM", 0), 32, replace, ctypes.byref(above), 1)
        x11.XMapWindow(display, window)
    x11.XCloseDisplay(display)          # sends it all before closing
    x11.XSetErrorHandler(before)
    return window is not None


def main(openpilot_dir: str) -> None:
    sys.path.insert(0, openpilot_dir)
    import raylib_nb as rl

    init_window = rl.init_window

    def init_window_quietly(width: int, height: int, title: str) -> None:
        if width <= 1:          # openpilot first opens a 1 x 1 window to measure the screen
            return init_window(width, height, title)
        title = f"openpilot {os.getpid()}"          # one of a kind, to find it by
        rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
        init_window(width, height, title)
        if not show_quietly(title):
            raise RuntimeError("openpilot's window could not be found to show it")

    rl.init_window = init_window_quietly
    runpy.run_module("openpilot.selfdrive.ui.ui", run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1])
