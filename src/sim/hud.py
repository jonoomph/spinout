"""The HUD: small, calm and readable over any sky or grass.

Always on screen, on dark glass:
  - a card in the bottom left with the speed, gear and rpm, and who is driving
  - a chip in the top right: "H Keys"
Only when it helps:
  - parked with no one driving, "S Auto-steer  or  ↑ Drive" fades in at the bottom
  - a short note at the top when something is switched (camera, terrain, car ...)
  - while the time of day is set (+ / −), the time and heading beside "H Keys", the same size
On demand:
  - H slides in a dark panel of every key, most useful first, with what each is set to
  - F3 shows details for developers: frame rates, the speed plan, wind, steering

Every piece is drawn once to its own surface and kept until what it shows
changes, so most frames redraw nothing; only the parts that changed are cleared
and sent to the graphics card (see ``Hud.draw``).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pygame
import pygame.gfxdraw

FONT_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "fonts"

# colours
GLASS = (12, 14, 18, 178)          # cards and chips
PANEL = (9, 11, 15, 232)           # the keys panel
EDGE = (255, 255, 255, 20)
INK = (242, 244, 247)
DIM = (170, 178, 188)
FAINT = (120, 128, 138)
ACCENT = (108, 200, 255)           # auto-steer, and switches that are on
AMBER = (255, 190, 90)
SIGNAL = (88, 214, 141)
KEYCAP = (255, 255, 255, 30)
KEYCAP_EDGE = (255, 255, 255, 46)

HINT_DELAY = 1.0        # s parked before the hint fades in
FADE = 0.6              # s for the hint to fade in or out
NOTE_HOLD = 1.4         # s a note stays before fading
NOTE_FADE = 0.4
CLOCK_HOLD = 1.6        # s the time stays after + / − is let go, before fading
SLIDE = 0.26            # s for the keys panel to slide in or out

# The keys panel, most useful first: (keys, what they do, name of the state shown beside it).
KEYS: Sequence[Tuple[str, Sequence[Tuple[Tuple[str, ...], str, Optional[str]]]]] = (
    ("Drive", (
        (("↑",), "Accelerate", None),
        (("↓",), "Brake, hold to reverse", None),
        (("←", "→"), "Steer", None),
        (("S",), "Auto-steer", "auto"),
        (("R",), "Start over", None),
        (("J",), "Jump to approach", None),
        (("M",), "Mark a moment to debug", None),
        (("Esc",), "Pause and score", None),
    )),
    ("World", (
        (("T",), "Terrain", "terrain"),
        (("V",), "Wet road", "wet"),
        (("+", "−"), "Time of day", "clock"),
        (("1–6",), "Car", "car"),
    )),
    ("View", (
        (("C",), "Camera", "camera"),
        (("F",), "Free camera", None),
        (("G",), "Record video", "recording"),
        (("F11",), "Fullscreen", "fullscreen"),
        (("H",), "This panel", None),
    )),
    ("More", (
        (("Q", "E"), "Turn signals", "signal"),
        (("O",), "openpilot", "openpilot"),
        (("F1", "F2"), "Wireframe", "render"),
        (("B",), "Car wireframe", "car_wire"),
        (("L",), "Sensors", "sensors"),
        (("W",), "Wind arrows", "wind"),
        (("F3",), "Details", "details"),
    )),
)

COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


@dataclass
class HudInfo:
    """What the HUD shows this frame.

      speed_mph: how fast the car is going
      gear: "R", "D1", "D2" ...
      rpm: engine speed, if the car has an engine model
      driver: who is driving, e.g. "You're driving" or "Auto-steer on"
      auto: a controller is driving (the dot is lit)
      override: the driver is steering over a controller
      signal: "", "left" or "right"
      clock: the time of day, "08:12"
      setting_clock: the player is changing the time of day (+ / − held)
      heading_deg: the car's heading, 0 = north
      parked: the car is stopped and no one else is driving
      free_camera: the camera is flying free of the car
      recording: seconds the screen has been recorded for (G), or None
      states: what each switch in the keys panel is set to
      details: rows for the details box (shown with F3)
    """

    speed_mph: float = 0.0
    gear: str = ""
    rpm: Optional[float] = None
    driver: str = "You're driving"
    auto: bool = False
    override: bool = False
    signal: str = ""
    clock: str = ""
    setting_clock: bool = False
    heading_deg: Optional[float] = None
    parked: bool = False
    free_camera: bool = False
    recording: Optional[float] = None
    states: Dict[str, str] = field(default_factory=dict)
    details: Sequence[Tuple[str, str]] = ()


_fonts: Dict[Tuple[str, int], pygame.font.Font] = {}


def _font(weight: str, size: float) -> pygame.font.Font:
    """Inter at ``weight`` (Light, Regular, Medium), or pygame's own font if it is missing."""
    key = (weight, max(8, int(round(size))))
    if key not in _fonts:
        if not pygame.font.get_init():
            pygame.font.init()
        path = FONT_DIR / f"Inter-{weight}.otf"
        try:
            _fonts[key] = pygame.font.Font(str(path), key[1])
        except (OSError, FileNotFoundError, pygame.error):
            _fonts[key] = pygame.font.SysFont(None, int(key[1] * 1.35))
    return _fonts[key]


def _round_rect(size: Tuple[int, int], radius: float, fill, edge=None, bottom: int = 0) -> pygame.Surface:
    """A smooth rounded rectangle: drawn three times larger and scaled down."""
    s = 3
    w, h = max(1, int(size[0])), max(1, int(size[1]))
    big = pygame.Surface((w * s, h * s), pygame.SRCALPHA)
    r = int(radius * s)
    if edge is not None:
        pygame.draw.rect(big, edge, big.get_rect(), border_radius=r)
        inner = big.get_rect().inflate(-2 * s, -2 * s)
        inner.height -= bottom * s
        inner.y = s
        pygame.draw.rect(big, fill, inner, border_radius=max(0, r - s))
    else:
        pygame.draw.rect(big, fill, big.get_rect(), border_radius=r)
    return pygame.transform.smoothscale(big, (w, h))


def _text(font: pygame.font.Font, text: str, colour) -> pygame.Surface:
    return font.render(text, True, colour)


def keycap(label: str, font: pygame.font.Font, u: float) -> pygame.Surface:
    """A key as it looks on a keyboard: the label on a small raised, rounded cap."""
    text = _text(font, label, INK)
    h = int(font.get_height() * 1.45)
    w = max(h, text.get_width() + int(10 * u))
    lip = max(1, int(u))
    cap = _round_rect((w, h), 5 * u, KEYCAP, KEYCAP_EDGE, bottom=lip)
    cap.blit(text, ((w - text.get_width()) // 2, (h - lip - text.get_height()) // 2))
    return cap


def heading_label(deg: Optional[float]) -> str:
    if deg is None:
        return ""
    return COMPASS[int(((deg % 360.0) + 22.5) // 45.0) % 8]


class Hud:
    """Draws the HUD onto a full-window surface with transparency."""

    def __init__(self, size: Tuple[int, int]):
        self.size = (int(size[0]), int(size[1]))
        w, h = self.size
        # Laid out for a 1024 x 768 window and scaled with the height.
        self.u = u = max(0.75, min(h / 800.0, w / 1100.0))
        self.big = _font("Light", 42 * u)
        self.small = _font("Regular", 13 * u)
        self.medium = _font("Medium", 13 * u)
        self.hint_font = _font("Regular", 15 * u)
        self.key_font = _font("Medium", 11 * u)
        self.title_font = _font("Medium", 17 * u)
        self.row_font = _font("Regular", 12.5 * u)
        self.state_font = _font("Regular", 11.5 * u)
        self.section_font = _font("Medium", 10.5 * u)
        self.detail_font = _font("Regular", 11.5 * u)

        self.show_keys = False
        self.show_details = False
        self._panel = 0.0           # 0 hidden .. 1 fully in
        self._hint = 0.0            # how far the hint has faded in
        self._where = 0.0           # how far the time chip has faded in
        self._clock_set = -1e9      # when the time of day was last being set
        self._parked_for = 0.0
        self._note: Optional[Tuple[pygame.Surface, float]] = None   # (picture, when it was made)
        self.last_note: Tuple[str, str] = ("", "")
        self._clock = time.perf_counter
        self._last = None
        self._surf: Optional[pygame.Surface] = None
        self._drawn: Dict[str, Tuple[object, pygame.Rect, int]] = {}
        self._pieces: Dict[str, Tuple[object, pygame.Surface]] = {}
        self._details: Tuple[float, Sequence[Tuple[str, str]]] = (-1.0, ())

    # -- what the player does ------------------------------------------------

    def toggle_keys(self) -> None:
        self.show_keys = not self.show_keys

    def toggle_details(self) -> None:
        self.show_details = not self.show_details

    def note(self, text: str, detail: str = "") -> None:
        """Show ``text · detail`` at the top for a moment."""
        u = self.u
        a = _text(self.medium, text, INK)
        b = _text(self.small, f"  ·  {detail}", DIM) if detail else None
        tw = a.get_width() + (b.get_width() if b else 0)
        pad_x, pad_y = int(14 * u), int(7 * u)
        hgt = max(a.get_height(), b.get_height() if b else 0) + 2 * pad_y
        surf = _round_rect((tw + 2 * pad_x, hgt), 10 * u, GLASS, EDGE)
        surf.blit(a, (pad_x, (hgt - a.get_height()) // 2))
        if b:
            surf.blit(b, (pad_x + a.get_width(), (hgt - b.get_height()) // 2))
        self._note = (surf, self._clock())
        self.last_note = (text, detail)

    # -- the pieces ------------------------------------------------------------

    def _piece(self, name: str, key: object, build: Callable[[], pygame.Surface]) -> Tuple[object, pygame.Surface]:
        """The picture of ``name`` for ``key``, made again only when ``key`` changes."""
        have = self._pieces.get(name)
        if have is None or have[0] != key:
            have = (key, build())
            self._pieces[name] = have
        return have

    def _card(self, info: HudInfo, blink: bool) -> pygame.Surface:
        u = self.u
        pad_x, pad_top, pad_bottom = int(16 * u), int(10 * u), int(12 * u)
        width = int(176 * u)
        speed = _text(self.big, f"{info.speed_mph:.0f}", INK)
        unit = _text(self.small, "mph", DIM)
        parts = [info.gear] if info.gear else []
        if info.rpm is not None:
            parts.append(f"{int(round(info.rpm / 50.0) * 50):,} rpm")
        sub = _text(self.small, "  ·  ".join(parts), DIM) if parts else None
        driver = _text(self.medium, info.driver, ACCENT if info.auto else (AMBER if info.override else INK))
        width = max(width, driver.get_width() + 2 * pad_x + int(20 * u))
        gap = int(8 * u)
        height = pad_top + speed.get_height() + (sub.get_height() if sub else 0) + 2 * gap + driver.get_height() + pad_bottom
        surf = _round_rect((width, height), 12 * u, GLASS, EDGE)

        y = pad_top
        surf.blit(speed, (pad_x, y))
        base = y + self.big.get_ascent()
        surf.blit(unit, (pad_x + speed.get_width() + int(6 * u), base - self.small.get_ascent()))
        if info.signal and blink:
            # The turn signal: a green arrow at the right of the speed.
            cx, cy, s = width - pad_x - int(8 * u), y + speed.get_height() // 2, 7 * u
            d = -1 if info.signal == "left" else 1
            pts = [(cx + d * s, cy), (cx - d * s * 0.6, cy - s), (cx - d * s * 0.6, cy + s)]
            pygame.gfxdraw.aapolygon(surf, pts, SIGNAL)
            pygame.gfxdraw.filled_polygon(surf, pts, SIGNAL)
        y += speed.get_height()
        if sub:
            surf.blit(sub, (pad_x, y))
            y += sub.get_height()
        y += gap
        surf.fill((255, 255, 255, 30), (pad_x, y, width - 2 * pad_x, max(1, int(u))))
        y += gap
        r = max(3, int(4 * u))
        cx, cy = pad_x + r, y + driver.get_height() // 2 + 1
        if info.auto:
            pygame.gfxdraw.filled_circle(surf, cx, cy, r, ACCENT)
            pygame.gfxdraw.aacircle(surf, cx, cy, r, ACCENT)
        else:
            ring = AMBER if info.override else (140, 148, 158)
            pygame.gfxdraw.aacircle(surf, cx, cy, r, ring)
            pygame.gfxdraw.aacircle(surf, cx, cy, r - 1, ring)
        surf.blit(driver, (pad_x + 2 * r + int(8 * u), y))
        return surf

    def _keycap(self, label: str, font: pygame.font.Font) -> pygame.Surface:
        return keycap(label, font, self.u)

    def _chip(self, parts: Sequence[pygame.Surface]) -> pygame.Surface:
        """A small pill of ``parts``; every chip is as tall as the one with a keycap in it."""
        u = self.u
        pad_x, pad_y, gap = int(10 * u), int(5 * u), int(7 * u)
        tallest = max(self._keycap("H", self.key_font).get_height(), self.small.get_height())
        hgt = max(max(p.get_height() for p in parts), tallest) + 2 * pad_y
        wid = sum(p.get_width() for p in parts) + gap * (len(parts) - 1) + 2 * pad_x
        surf = _round_rect((wid, hgt), 9 * u, GLASS, EDGE)
        x = pad_x
        for p in parts:
            surf.blit(p, (x, (hgt - p.get_height()) // 2))
            x += p.get_width() + gap
        return surf

    def _hint_picture(self) -> pygame.Surface:
        u = self.u
        f = self.hint_font
        parts = [self._keycap("S", self.key_font), _text(f, "Auto-steer", INK),
                 _text(self.small, "or", FAINT), self._keycap("↑", self.key_font), _text(f, "Drive", INK)]
        gaps = [int(10 * u), int(16 * u), int(16 * u), int(10 * u)]
        pad_x, pad_y = int(18 * u), int(11 * u)
        hgt = max(p.get_height() for p in parts) + 2 * pad_y
        wid = sum(p.get_width() for p in parts) + sum(gaps) + 2 * pad_x
        surf = _round_rect((wid, hgt), 14 * u, GLASS, EDGE)
        x = pad_x
        for i, p in enumerate(parts):
            surf.blit(p, (x, (hgt - p.get_height()) // 2))
            x += p.get_width() + (gaps[i] if i < len(gaps) else 0)
        return surf

    def _panel_picture(self, states: Dict[str, str]) -> pygame.Surface:
        u = self.u
        w, h = self.size
        pw = int(272 * u)
        surf = pygame.Surface((pw, h), pygame.SRCALPHA)
        surf.fill(PANEL)
        surf.fill((255, 255, 255, 16), (0, 0, max(1, int(u)), h))
        pad = int(18 * u)
        y = pad
        title = _text(self.title_font, "Keys", INK)
        close = _text(self.state_font, "H to close", FAINT)
        surf.blit(title, (pad, y))
        surf.blit(close, (pw - pad - close.get_width(), y + title.get_height() - close.get_height() - int(2 * u)))
        y += title.get_height() + int(4 * u)
        key_col = int(62 * u)
        for section, rows in KEYS:
            y += int(12 * u)
            label = _text(self.section_font, section, FAINT)
            surf.blit(label, (pad, y))
            y += label.get_height() + int(4 * u)
            for n, (keys, what, state_name) in enumerate(rows):
                caps = [self._keycap(k, self.key_font) for k in keys]
                row_h = max(c.get_height() for c in caps) + int(7 * u)
                x = pad
                for c in caps:
                    surf.blit(c, (x, y + (row_h - c.get_height()) // 2))
                    x += c.get_width() + int(3 * u)
                strong = section == "Drive" and n < 4
                text = _text(self.row_font, what, INK if strong else (196, 202, 210))
                surf.blit(text, (pad + key_col + int(8 * u), y + (row_h - text.get_height()) // 2))
                value = states.get(state_name, "") if state_name else ""
                if value:
                    v = _text(self.state_font, value, ACCENT if value == "On" else (150, 158, 168))
                    surf.blit(v, (pw - pad - v.get_width(), y + (row_h - v.get_height()) // 2))
                y += row_h
        return surf

    def _rec_picture(self, lit: bool, label: str) -> pygame.Surface:
        u = self.u
        text = _text(self.medium, label, INK)
        r = int(7 * u)
        pad_x, pad_y = int(12 * u), int(7 * u)
        hgt = max(text.get_height(), 2 * r) + 2 * pad_y
        surf = _round_rect((pad_x + 2 * r + int(8 * u) + text.get_width() + pad_x, hgt), 10 * u, GLASS, EDGE)
        colour = (235, 40, 40) if lit else (120, 30, 30)
        pygame.draw.circle(surf, colour, (pad_x + r, hgt // 2), r)
        surf.blit(text, (pad_x + 2 * r + int(8 * u), (hgt - text.get_height()) // 2))
        return surf

    def _details_picture(self, rows: Sequence[Tuple[str, str]]) -> pygame.Surface:
        u = self.u
        f = self.detail_font
        label_w = int(62 * u)
        lines = [(_text(f, a, FAINT), _text(f, b, (205, 211, 218))) for a, b in rows]
        pad_x, pad_y = int(12 * u), int(8 * u)
        step = int(f.get_height() * 1.25)
        wid = max((label_w + b.get_width() for _, b in lines), default=0) + 2 * pad_x
        hgt = step * len(lines) + 2 * pad_y
        surf = _round_rect((wid, hgt), 10 * u, GLASS, EDGE)
        y = pad_y
        for a, b in lines:
            surf.blit(a, (pad_x, y))
            surf.blit(b, (pad_x + label_w, y))
            y += step
        return surf

    # -- drawing ---------------------------------------------------------------

    def _layout(self, info: HudInfo, now: float, dt: float) -> Dict[str, Tuple[object, pygame.Surface, Tuple[int, int], int]]:
        """Every piece to show: name -> (key, picture, top-left, alpha)."""
        u = self.u
        w, h = self.size
        out: Dict[str, Tuple[object, pygame.Surface, Tuple[int, int], int]] = {}

        # The keys panel slides in from the right; while it is in, the chips and hint step aside.
        target = 1.0 if self.show_keys else 0.0
        step = dt / SLIDE
        self._panel = min(target, self._panel + step) if target > self._panel else max(target, self._panel - step)
        ease = 1.0 - (1.0 - self._panel) ** 3
        if self._panel > 0.0:
            key, pic = self._piece("panel", tuple(sorted(info.states.items())), lambda: self._panel_picture(info.states))
            x = int(w - pic.get_width() * ease)
            out["panel"] = (key, pic, (x, 0), 255)

        # The card.
        blink = bool(info.signal) and (now % 0.8) < 0.45
        card_key = (round(info.speed_mph), info.gear, None if info.rpm is None else int(round(info.rpm / 50.0)),
                    info.driver, info.auto, info.override, info.signal, blink)
        key, pic = self._piece("card", card_key, lambda: self._card(info, blink))
        m = int(20 * u)
        out["card"] = (key, pic, (m, h - m - pic.get_height()), 255)

        # The chips, top right.
        chips_alpha = int(255 * (1.0 - ease))
        if chips_alpha > 0:
            x = w - int(16 * u)
            key, pic = self._piece("keys_chip", 0, lambda: self._chip([self._keycap("H", self.key_font),
                                                                     _text(self.small, "Keys", (217, 222, 228))]))
            x -= pic.get_width()
            out["keys_chip"] = (key, pic, (x, int(16 * u)), chips_alpha)
            # The time and heading, only while the time of day is being set and a moment after.
            if info.setting_clock:
                self._clock_set = now
            want = now - self._clock_set < CLOCK_HOLD
            self._where = min(1.0, self._where + dt / 0.15) if want else max(0.0, self._where - dt / FADE)
            where = "  ·  ".join(t for t in (info.clock, heading_label(info.heading_deg)) if t)
            if where and self._where > 0.0:
                key, pic = self._piece("where_chip", where, lambda: self._chip([_text(self.small, where, (217, 222, 228))]))
                x -= pic.get_width() + int(8 * u)
                out["where_chip"] = (key, pic, (x, int(16 * u)), int(chips_alpha * self._where))

        # The hint, while parked with no one driving.
        self._parked_for = self._parked_for + dt if info.parked else 0.0
        want = self._parked_for > HINT_DELAY and not self.show_keys and not info.free_camera
        self._hint = min(1.0, self._hint + dt / FADE) if want else max(0.0, self._hint - dt / FADE)
        if self._hint > 0.0:
            key, pic = self._piece("hint", 0, self._hint_picture)
            rise = int(8 * u * (1.0 - self._hint))
            pos = ((w - pic.get_width()) // 2, h - int(34 * u) - pic.get_height() + rise)
            out["hint"] = (key, pic, pos, int(255 * self._hint))

        # A note, top centre.
        if self._note is not None:
            pic, made = self._note
            age = now - made
            if age > NOTE_HOLD + NOTE_FADE:
                self._note = None
            else:
                alpha = 1.0 if age < NOTE_HOLD else 1.0 - (age - NOTE_HOLD) / NOTE_FADE
                alpha = min(alpha, age / 0.15) if age < 0.15 else alpha
                out["note"] = (id(pic), pic, ((w - pic.get_width()) // 2, int(18 * u)), int(255 * max(0.0, alpha)))

        # Recording (G): a red dot, slowly pulsing, and how long, top left.
        if info.recording is not None:
            lit = (now % 1.2) < 0.8
            secs = int(info.recording)
            label = f"REC  {secs // 60}:{secs % 60:02d}"
            key, pic = self._piece("rec", (lit, label), lambda: self._rec_picture(lit, label))
            top = int(16 * u)
            if self.show_details and info.details and "details" in self._drawn:
                top = self._drawn["details"][1].bottom + int(8 * u)
            out["rec"] = (key, pic, (int(16 * u), top), 255)

        # Details, top left, refreshed four times a second.
        if self.show_details and info.details:
            if now - self._details[0] > 0.25:
                self._details = (now, tuple(info.details))
            rows = self._details[1]
            key, pic = self._piece("details", rows, lambda: self._details_picture(rows))
            out["details"] = (key, pic, (int(16 * u), int(16 * u)), 255)
        return out

    def draw(self, surf: pygame.Surface, info: HudInfo) -> List[pygame.Rect]:
        """Bring ``surf`` up to date and return the rectangles that changed."""
        now = self._clock()
        dt = 0.0 if self._last is None else min(0.1, now - self._last)
        self._last = now
        if surf is not self._surf or surf.get_size() != self.size:
            # A new surface: start from nothing and send all of it.
            self._surf = surf
            self._drawn = {}
            surf.fill((0, 0, 0, 0))
            dirty = [surf.get_rect()]
        else:
            dirty = []

        pieces = self._layout(info, now, dt)
        shown: Dict[str, Tuple[object, pygame.Rect, int]] = {}
        for name, (key, pic, pos, alpha) in pieces.items():
            rect = pygame.Rect(pos, pic.get_size())
            shown[name] = (key, rect, alpha)
            if self._drawn.get(name) != shown[name]:
                dirty.append(rect)
                if name in self._drawn:
                    dirty.append(self._drawn[name][1])
        for name, (_, rect, _) in self._drawn.items():
            if name not in shown:
                dirty.append(rect)
        self._drawn = shown
        if not dirty:
            return []

        # Clear what changed and draw again every piece that touches it, in order.
        bounds = surf.get_rect()
        dirty = [r.clip(bounds) for r in _merge(dirty)]
        dirty = [r for r in dirty if r.width > 0 and r.height > 0]
        order = ("details", "rec", "card", "where_chip", "keys_chip", "hint", "note", "panel")
        for r in dirty:
            surf.set_clip(r)
            surf.fill((0, 0, 0, 0), r)
            for name in order:
                if name not in pieces:
                    continue
                _, pic, pos, alpha = pieces[name]
                if not r.colliderect(shown[name][1]):
                    continue
                pic.set_alpha(alpha if alpha < 255 else None)
                surf.blit(pic, pos)
        surf.set_clip(None)
        return dirty


def _merge(rects: List[pygame.Rect]) -> List[pygame.Rect]:
    """Join rectangles that overlap, so nothing is cleared or sent twice."""
    out: List[pygame.Rect] = []
    for r in rects:
        r = pygame.Rect(r)
        merged = True
        while merged:
            merged = False
            for i, o in enumerate(out):
                if o.colliderect(r):
                    r = r.union(out.pop(i))
                    merged = True
                    break
        out.append(r)
    return out


__all__ = ["Hud", "HudInfo", "KEYS", "heading_label", "keycap"]
