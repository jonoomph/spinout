"""Utility to generate speed limit sign images on the fly.

This module used to pre-generate a folder full of PNG files which were then
loaded at runtime.  To keep the repository size small and to avoid shipping a
large number of almost identical assets, the game now generates the sign images
on demand.  The :func:`generate_speed_limit_sign` function returns a Pillow
``Image`` with transparent background that can be uploaded to the GPU as a
texture.

When run as a script it will still output all standard sign PNGs for debugging
purposes.

:func:`generate_sign` draws the other signs of a sign set ("us" for now):
stop, yield, warning diamonds, guide signs and so on.  Every sign is drawn
from a ``(kind, seed)`` pair, so each one in the world is weathered a little
differently while the same seed always gives the same pixels.
"""

import math
import zlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

# Sign dimensions and styles
WIDTH, HEIGHT = 300, 400  # Official ratio close to 3:4
BORDER = 12
RADIUS = 28  # Rounded corner radius
PADDING = int(HEIGHT * 0.07)
BG = (255, 255, 255)
FG = (0, 0, 0)

SPEED_LIMIT_FONT_SIZE = int(HEIGHT * 0.13)
NUMERAL_FONT_SIZE = int(HEIGHT * 0.48)

try:
    SL_FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", SPEED_LIMIT_FONT_SIZE)
    NUM_FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", NUMERAL_FONT_SIZE)
except Exception:
    SL_FONT = ImageFont.load_default()
    NUM_FONT = ImageFont.load_default()


def generate_speed_limit_sign(speed: int) -> Image.Image:
    """Return a Pillow image containing a speed limit sign for *speed* mph."""

    img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded rectangle mask (anti-aliased corners)
    mask = Image.new("L", (WIDTH, HEIGHT), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle([0, 0, WIDTH - 1, HEIGHT - 1], RADIUS, fill=255)
    img.paste(BG, mask=mask)

    # Border (draw on top)
    draw.rounded_rectangle(
        [BORDER // 2, BORDER // 2, WIDTH - BORDER // 2, HEIGHT - BORDER // 2],
        RADIUS,
        outline=FG,
        width=BORDER,
    )

    # "SPEED LIMIT" - stack and center in upper half
    y_offset = PADDING
    bbox1 = draw.textbbox((0, 0), "SPEED", font=SL_FONT)
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    bbox2 = draw.textbbox((0, 0), "LIMIT", font=SL_FONT)
    w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
    label_block_height = h1 + h2 + int(0.10 * h1)
    label_y = y_offset
    draw.text(((WIDTH - w1) // 2, label_y), "SPEED", font=SL_FONT, fill=FG)
    draw.text(
        ((WIDTH - w2) // 2, label_y + h1 + int(0.10 * h1)),
        "LIMIT",
        font=SL_FONT,
        fill=FG,
    )

    # Numeral - centered in remaining space below
    num_str = str(speed)
    bbox_num = draw.textbbox((0, 0), num_str, font=NUM_FONT)
    nw, nh = bbox_num[2] - bbox_num[0], bbox_num[3] - bbox_num[1]
    numeral_y = label_y + label_block_height + int(h1 * 0.5)
    draw.text(((WIDTH - nw) // 2, numeral_y), num_str, font=NUM_FONT, fill=FG)

    return img


# ---------------------------------------------------------------------------
# Procedural sign sets
# ---------------------------------------------------------------------------

_SS = 3  # faces are drawn this many times larger, then downsampled

_STREET_NAMES = (
    "MAIN ST", "OAK AVE", "MAPLE DR", "ELM ST", "CEDAR LN", "PINE ST",
    "LAKE RD", "HILL ST", "PARK AVE", "RIVER RD", "2ND ST", "5TH AVE",
    "SUNSET BLVD", "MILL RD", "CHURCH ST", "WALNUT ST",
)

_SPRAY_COLORS = (
    (15, 15, 18), (240, 240, 240), (170, 175, 180), (30, 70, 200),
    (220, 30, 140), (40, 170, 70), (245, 130, 20), (120, 50, 170),
    (20, 190, 200), (230, 210, 30),
)

_TAG_LETTERS = "BDGJKMPQRTVWXZ"  # consonants only, so tags never spell words


def _crc(value) -> int:
    return zlib.crc32(str(value).encode("utf-8")) & 0xFFFFFFFF


def _rng(*parts) -> np.random.Generator:
    """Generator seeded from the given parts, stable across processes."""
    return np.random.default_rng([_crc(p) for p in parts])


@lru_cache(maxsize=32)
def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except Exception:
        try:
            return ImageFont.load_default(size)
        except TypeError:
            return ImageFont.load_default()


@lru_cache(maxsize=256)
def _text_mask(text: str) -> Image.Image:
    """Greyscale mask of *text*, cropped to its ink."""
    font = _font(220)
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    box = probe.textbbox((0, 0), text, font=font)
    w, h = max(1, box[2] - box[0]), max(1, box[3] - box[1])
    mask = Image.new("L", (w + 8, h + 8), 0)
    ImageDraw.Draw(mask).text((4 - box[0], 4 - box[1]), text, font=font, fill=255)
    ink = mask.getbbox()
    return mask.crop(ink) if ink else mask


def _lerp(a, b, t):
    return tuple(float(x) + (float(y) - float(x)) * t for x, y in zip(a, b))


def _rgb(color) -> Tuple[int, int, int]:
    return tuple(int(min(255, max(0, round(v)))) for v in color[:3])


def _palette(rng: np.random.Generator, wear: float) -> Dict[str, Tuple[int, int, int]]:
    """Sign colours with a small batch-to-batch shift and wear-driven sun fade."""
    fade = wear * float(rng.uniform(0.25, 1.0)) * 0.75
    red_fade_to = (228, 140, 150) if rng.random() < 0.6 else (222, 120, 70)
    bases = {
        "red": ((187, 30, 45), red_fade_to),
        "yellow": ((252, 204, 10), (238, 224, 150)),
        "green": ((0, 108, 72), (96, 152, 128)),
        "white": ((247, 247, 243), (224, 221, 208)),
        "black": ((22, 22, 22), (74, 74, 76)),
        "amber": ((255, 176, 0), (240, 205, 120)),
        "lamp_green": ((0, 168, 90), (120, 190, 150)),
    }
    out = {}
    for name, (base, faded) in bases.items():
        gain = float(rng.uniform(0.94, 1.04))
        shift = rng.normal(0.0, 4.0, 3)
        if name in ("white", "black"):
            gain, shift = 1.0 + (gain - 1.0) * 0.4, shift * 0.3
        col = [c * gain + s for c, s in zip(base, shift)]
        out[name] = _rgb(_lerp(col, faded, fade))
    return out


class _Canvas:
    """High-resolution drawing surface for one sign face."""

    def __init__(self, size_px, palette):
        self.W, self.H = size_px[0] * _SS, size_px[1] * _SS
        self.img = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)
        self.pal = palette

    def mirror(self):
        self.img = ImageOps.mirror(self.img)
        self.d = ImageDraw.Draw(self.img)

    def text(self, text, box, fill, squeeze=0.72):
        """Fit the ink of *text* into *box*, centred.

        The text fills the box height; if it is too wide it is first narrowed
        to ``squeeze`` of its natural width (highway lettering is condensed)
        and then shrunk.
        """
        mask = _text_mask(str(text))
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        h = bh
        w = mask.width * bh / mask.height
        if w > bw:
            w2 = max(w * squeeze, bw)
            if w2 > bw:
                h *= bw / w2
                w2 = bw
            w = w2
        w, h = max(1, int(round(w))), max(1, int(round(h)))
        glyphs = mask.resize((w, h), Image.LANCZOS)
        px = int(round((x0 + x1) / 2 - w / 2))
        py = int(round((y0 + y1) / 2 - h / 2))
        self.img.paste(_rgb(fill) + (255,), (px, py), glyphs)

    def stroke(self, pts, width, fill, round_caps=False):
        pts = [(float(x), float(y)) for x, y in pts]
        self.d.line(pts, fill=fill, width=int(round(width)), joint="curve")
        if round_caps:
            r = width / 2
            for x, y in (pts[0], pts[-1]):
                self.d.ellipse([x - r, y - r, x + r, y + r], fill=fill)

    def arrow_head(self, tip, direction, length, width, fill):
        dx, dy = direction
        n = math.hypot(dx, dy) or 1.0
        dx, dy = dx / n, dy / n
        bx, by = tip[0] - dx * length, tip[1] - dy * length
        px, py = -dy * width / 2, dx * width / 2
        self.d.polygon([tip, (bx + px, by + py), (bx - px, by - py)], fill=fill)

    def rounded_polygon(self, pts, radius, fill):
        """Polygon *pts* grown outwards by *radius* with rounded corners."""
        pts = [(float(x), float(y)) for x, y in pts]
        self.d.polygon(pts, fill=fill)
        if radius > 0:
            self.d.line(pts + [pts[0], pts[1]], fill=fill, width=int(round(radius * 2)), joint="curve")
            for x, y in pts:
                self.d.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill)


def _octagon(cx, cy, apothem):
    r = apothem / math.cos(math.pi / 8)
    return [
        (cx + r * math.cos(math.pi / 8 + k * math.pi / 4), cy + r * math.sin(math.pi / 8 + k * math.pi / 4))
        for k in range(8)
    ]


def _scale_pts(pts, center, k):
    return [(center[0] + (x - center[0]) * k, center[1] + (y - center[1]) * k) for x, y in pts]


def _panel(c, box, fill, border, radius, inset, border_w):
    """Rounded rectangle with an inset border line."""
    x0, y0, x1, y1 = box
    c.d.rounded_rectangle([x0, y0, x1 - 1, y1 - 1], radius, fill=fill)
    c.d.rounded_rectangle(
        [x0 + inset, y0 + inset, x1 - 1 - inset, y1 - 1 - inset],
        max(1, radius - inset),
        outline=border,
        width=max(1, int(round(border_w))),
    )


# -- US faces ---------------------------------------------------------------

def _draw_stop(c, cx, cy, apothem):
    c.d.polygon(_octagon(cx, cy, apothem), fill=c.pal["white"])
    c.d.polygon(_octagon(cx, cy, apothem * 0.935), fill=c.pal["red"])
    c.text(
        "STOP",
        (cx - apothem * 0.80, cy - apothem * 0.33, cx + apothem * 0.80, cy + apothem * 0.33),
        c.pal["white"],
    )


def _face_stop(c, text):
    _draw_stop(c, c.W / 2, c.H / 2, c.W / 2 - 1)


def _face_stop_all_way(c, text):
    a = c.W / 2
    _draw_stop(c, a, a, a - 1)
    top = c.W + 0.02 * c.W
    box = (0.19 * c.W, top, 0.81 * c.W, c.H)
    _panel(c, box, c.pal["red"], c.pal["white"], 0.03 * c.W, 0.008 * c.W, 0.012 * c.W)
    mid = (top + c.H) / 2
    half = (c.H - top) * 0.27
    c.text(text or "ALL WAY", (0.25 * c.W, mid - half, 0.75 * c.W, mid + half), c.pal["white"])


def _face_yield(c, text):
    W, H = c.W, c.H
    center = (W / 2, H / 3)
    tri = [(0, 0), (W, 0), (W / 2, H)]
    inradius = H / 3
    r = 0.05 * W
    c.rounded_polygon(_scale_pts(tri, center, (inradius - r - 1) / inradius), r, c.pal["white"])
    r2 = 0.04 * W
    c.rounded_polygon(_scale_pts(tri, center, (inradius * 0.955 - r2) / inradius), r2, c.pal["red"])
    r3 = 0.015 * W
    c.rounded_polygon(_scale_pts(tri, center, 0.50 - r3 / inradius), r3, c.pal["white"])
    c.text("YIELD", (0.34 * W, 0.215 * H, 0.66 * W, 0.31 * H), c.pal["red"])


def _face_speed_limit(c, text):
    W, H = c.W, c.H
    _panel(c, (0, 0, W, H), c.pal["white"], c.pal["black"], 0.07 * W, 0.022 * W, 0.03 * W)
    c.text("SPEED", (0.17 * W, 0.085 * H, 0.83 * W, 0.195 * H), c.pal["black"])
    c.text("LIMIT", (0.17 * W, 0.235 * H, 0.83 * W, 0.345 * H), c.pal["black"])
    c.text(text, (0.13 * W, 0.435 * H, 0.87 * W, 0.865 * H), c.pal["black"], squeeze=0.8)


def _diamond(c):
    """Yellow warning diamond with its black border line."""
    S = c.W
    a = int(S / math.sqrt(2)) - 2
    tile = Image.new("RGBA", (a, a), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    d.rounded_rectangle([0, 0, a - 1, a - 1], int(a * 0.07), fill=c.pal["yellow"] + (255,))
    inset = int(a * 0.028)
    d.rounded_rectangle(
        [inset, inset, a - 1 - inset, a - 1 - inset],
        int(a * 0.05),
        outline=c.pal["black"] + (255,),
        width=int(a * 0.02),
    )
    rot = tile.rotate(45, resample=Image.BICUBIC, expand=True)
    c.img.alpha_composite(rot, ((S - rot.width) // 2, (S - rot.height) // 2))


def _face_warn_curve_right(c, text):
    _diamond(c)
    S, k = c.W, c.pal["black"]
    x0, radius, width = 0.40, 0.24, 0.075
    pts = [(x0 * S, 0.80 * S), (x0 * S, 0.56 * S)]
    sweep = math.radians(52)
    for i in range(1, 17):
        t = sweep * i / 16
        pts.append(((x0 + radius - radius * math.cos(t)) * S, (0.56 - radius * math.sin(t)) * S))
    c.stroke(pts, width * S, k)
    direction = (math.sin(sweep), -math.cos(sweep))
    end = pts[-1]
    tip = (end[0] + direction[0] * 0.13 * S, end[1] + direction[1] * 0.13 * S)
    c.arrow_head(tip, direction, 0.17 * S, 0.20 * S, k)


def _face_warn_curve_left(c, text):
    _face_warn_curve_right(c, text)
    c.mirror()


def _face_warn_cross(c, text):
    _diamond(c)
    S, k = c.W, c.pal["black"]
    c.d.rectangle([0.455 * S, 0.23 * S, 0.545 * S, 0.77 * S], fill=k)
    c.d.rectangle([0.23 * S, 0.455 * S, 0.77 * S, 0.545 * S], fill=k)


def _face_warn_tee(c, text):
    _diamond(c)
    S, k = c.W, c.pal["black"]
    c.d.rectangle([0.22 * S, 0.36 * S, 0.78 * S, 0.45 * S], fill=k)
    c.d.rectangle([0.455 * S, 0.36 * S, 0.545 * S, 0.80 * S], fill=k)


def _face_warn_signal_ahead(c, text):
    _diamond(c)
    S = c.W
    c.d.rounded_rectangle([0.395 * S, 0.20 * S, 0.605 * S, 0.80 * S], 0.03 * S, fill=c.pal["black"])
    r = 0.072 * S
    for cy, name in ((0.31, "red"), (0.50, "amber"), (0.69, "lamp_green")):
        c.d.ellipse([0.5 * S - r, cy * S - r, 0.5 * S + r, cy * S + r], fill=c.pal[name])


def _face_warn_stop_ahead(c, text):
    _diamond(c)
    S, k = c.W, c.pal["black"]
    c.arrow_head((0.5 * S, 0.14 * S), (0, -1), 0.14 * S, 0.21 * S, k)
    c.d.rectangle([0.462 * S, 0.27 * S, 0.538 * S, 0.385 * S], fill=k)
    c.d.polygon(_octagon(0.5 * S, 0.62 * S, 0.19 * S), fill=c.pal["white"])
    c.d.polygon(_octagon(0.5 * S, 0.62 * S, 0.175 * S), fill=c.pal["red"])


def _face_warn_merge(c, text):
    _diamond(c)
    S, k = c.W, c.pal["black"]
    x = 0.45 * S
    c.d.rectangle([x - 0.042 * S, 0.33 * S, x + 0.042 * S, 0.80 * S], fill=k)
    c.arrow_head((x, 0.17 * S), (0, -1), 0.18 * S, 0.21 * S, k)
    c.stroke([(0.66 * S, 0.80 * S), (0.66 * S, 0.68 * S), (x, 0.47 * S)], 0.062 * S, k)


def _face_warn_hill(c, text):
    _diamond(c)
    S, k = c.W, c.pal["black"]
    a, b = (0.25 * S, 0.47 * S), (0.73 * S, 0.71 * S)
    c.d.polygon([a, b, (0.25 * S, 0.71 * S)], fill=k)
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    # Truck drawn level, then tilted onto the slope.
    tw, th = int(0.34 * S), int(0.17 * S)
    tile = Image.new("RGBA", (tw, tw), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    y0 = (tw - th) // 2
    ink = k + (255,)
    d.rectangle([0, y0, 0.62 * tw, y0 + 0.72 * th], fill=ink)
    d.polygon(
        [
            (0.66 * tw, y0 + 0.22 * th), (0.86 * tw, y0 + 0.22 * th), (0.99 * tw, y0 + 0.50 * th),
            (0.99 * tw, y0 + 0.72 * th), (0.66 * tw, y0 + 0.72 * th),
        ],
        fill=ink,
    )
    d.rectangle([0.05 * tw, y0 + 0.70 * th, 0.97 * tw, y0 + 0.80 * th], fill=ink)
    wr = 0.15 * th
    for wx in (0.12, 0.24, 0.50, 0.86):
        d.ellipse([wx * tw - wr, y0 + th - 2 * wr, wx * tw + wr, y0 + th], fill=ink)
    rot = tile.rotate(-math.degrees(angle), resample=Image.BICUBIC)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    lift = th / 2 + 0.004 * S
    cx = mid[0] + math.sin(angle) * lift
    cy = mid[1] - math.cos(angle) * lift
    c.img.alpha_composite(rot, (int(cx - tw / 2), int(cy - tw / 2)))


def _face_exit(c, text):
    W, H = c.W, c.H
    _panel(c, (0, 0, W, H), c.pal["green"], c.pal["white"], 0.09 * H, 0.03 * H, 0.03 * H)
    c.text(text, (0.08 * W, 0.31 * H, 0.60 * W, 0.69 * H), c.pal["white"], squeeze=0.8)
    cx, cy, a = 0.79 * W, 0.50 * H, 0.21 * H
    c.stroke([(cx - a, cy + a), (cx + a * 0.35, cy - a * 0.35)], 0.11 * H, c.pal["white"])
    c.arrow_head((cx + a * 1.05, cy - a * 1.05), (1, -1), 0.30 * H, 0.34 * H, c.pal["white"])


def _one_way(c, points_right):
    W, H = c.W, c.H
    _panel(c, (0, 0, W, H), c.pal["black"], c.pal["white"], 0.10 * H, 0.03 * H, 0.025 * H)
    arrow = [
        (0.06, 0.31), (0.72, 0.31), (0.72, 0.15), (0.95, 0.50),
        (0.72, 0.85), (0.72, 0.69), (0.06, 0.69),
    ]
    if not points_right:
        arrow = [(1.0 - x, y) for x, y in arrow]
    c.d.polygon([(x * W, y * H) for x, y in arrow], fill=c.pal["white"])
    x0, x1 = (0.10, 0.73) if points_right else (0.27, 0.90)
    c.text("ONE WAY", (x0 * W, 0.39 * H, x1 * W, 0.61 * H), c.pal["black"], squeeze=0.85)


def _face_one_way_right(c, text):
    _one_way(c, True)


def _face_one_way_left(c, text):
    _one_way(c, False)


def _face_do_not_enter(c, text):
    S = c.W
    c.d.rounded_rectangle([0, 0, S - 1, S - 1], 0.05 * S, fill=c.pal["white"])
    r = 0.465 * S
    c.d.ellipse([S / 2 - r, S / 2 - r, S / 2 + r, S / 2 + r], fill=c.pal["red"])
    c.d.rectangle([0.14 * S, 0.44 * S, 0.86 * S, 0.56 * S], fill=c.pal["white"])
    c.text("DO NOT", (0.25 * S, 0.215 * S, 0.75 * S, 0.325 * S), c.pal["white"])
    c.text("ENTER", (0.27 * S, 0.675 * S, 0.73 * S, 0.785 * S), c.pal["white"])


def _face_street_name(c, text):
    W, H = c.W, c.H
    _panel(c, (0, 0, W, H), c.pal["green"], c.pal["white"], 0.10 * H, 0.035 * H, 0.035 * H)
    c.text(text, (0.06 * W, 0.26 * H, 0.94 * W, 0.74 * H), c.pal["white"], squeeze=0.7)


def _quad_curve(p0, p1, p2, n=14):
    out = []
    for i in range(n + 1):
        t = i / n
        out.append(
            (
                (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1],
            )
        )
    return out


def _face_route_marker(c, text):
    S = c.W
    c.d.rounded_rectangle([0, 0, S - 1, S - 1], 0.06 * S, fill=c.pal["black"])
    half = (
        _quad_curve((0.50, 0.10), (0.70, 0.19), (0.92, 0.12))
        + _quad_curve((0.92, 0.12), (0.83, 0.24), (0.87, 0.38))
        + _quad_curve((0.87, 0.38), (0.99, 0.74), (0.50, 0.93))
    )
    outline = half + [(1.0 - x, y) for x, y in reversed(half)]
    c.d.polygon([(x * S, y * S) for x, y in outline], fill=c.pal["white"])
    digits = str(text)
    half_w = 0.17 if len(digits) < 2 else 0.25
    c.text(digits, (0.5 * S - half_w * S, 0.34 * S, 0.5 * S + half_w * S, 0.70 * S), c.pal["black"], squeeze=0.75)


# -- Overhead freeway signs --------------------------------------------------

_PLACES = (
    "Riverton", "Lakeside", "Fairview", "Oakdale", "Milford", "Ashland", "Brookfield", "Clayton",
    "Dover", "Easton", "Franklin", "Georgetown", "Hillsboro", "Kingston", "Madison", "Newport",
    "Oxford", "Salem", "Trenton", "Winchester", "Airport", "Downtown", "Harbor Blvd", "Mill Rd",
)


def _fields(text, count):
    parts = [p.strip() for p in str(text or "").split("|")]
    return parts + [""] * (count - len(parts))


def _arrow_down(c, cx, top, bottom, fill):
    size = bottom - top
    c.stroke([(cx, top), (cx, bottom - 0.45 * size)], 0.22 * size, fill)
    c.arrow_head((cx, bottom), (0, 1), 0.58 * size, 0.72 * size, fill)


def _shield(c, box, number):
    """A route shield: white, with the number in black."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    half = (
        _quad_curve((0.50, 0.04), (0.72, 0.14), (0.96, 0.06))
        + _quad_curve((0.96, 0.06), (0.86, 0.22), (0.91, 0.40))
        + _quad_curve((0.91, 0.40), (1.02, 0.78), (0.50, 0.98))
    )
    outline = half + [(1.0 - x, y) for x, y in reversed(half)]
    c.d.polygon([(x0 + x * w, y0 + y * h) for x, y in outline], fill=c.pal["white"])
    digits = str(number)
    half_w = 0.20 if len(digits) < 2 else 0.30
    c.text(digits, (x0 + (0.5 - half_w) * w, y0 + 0.30 * h, x0 + (0.5 + half_w) * w, y0 + 0.74 * h), c.pal["black"], squeeze=0.75)


def _face_overhead_guide(c, text):
    """``route|way|place|arrows``: a shield and compass point, a place, and an arrow down to each lane."""
    route, way, place, arrows = _fields(text, 4)
    W, H = c.W, c.H
    _panel(c, (0, 0, W, H), c.pal["green"], c.pal["white"], 0.05 * H, 0.022 * H, 0.022 * H)
    count = int(arrows) if arrows.isdigit() else 0
    low = 0.70 if count else 0.90
    side = 0.30 * H
    x = 0.5 * W - 0.5 * (side + 0.06 * H + 0.9 * side * max(len(way), 1) * 0.42)
    _shield(c, (x, 0.09 * H, x + side, 0.09 * H + side), route)
    if way:
        c.text(way, (x + side + 0.06 * H, 0.16 * H, W - 0.07 * W, 0.32 * H), c.pal["white"], squeeze=0.8)
    c.text(place, (0.07 * W, 0.46 * H, 0.93 * W, (low - 0.05) * H), c.pal["white"], squeeze=0.75)
    for k in range(count):
        _arrow_down(c, W * (k + 0.5) / count, 0.73 * H, 0.94 * H, c.pal["white"])


def _face_overhead_exit(c, text):
    """``number|place|only``: an exit's number and where it leads; ``only`` adds the yellow EXIT ONLY band."""
    number, place, only = _fields(text, 3)
    W, H = c.W, c.H
    _panel(c, (0, 0, W, H), c.pal["green"], c.pal["white"], 0.05 * H, 0.022 * H, 0.022 * H)
    c.text(f"EXIT {number}".strip(), (0.50 * W, 0.08 * H, 0.93 * W, 0.22 * H), c.pal["white"], squeeze=0.8)
    if only:
        c.text(place, (0.07 * W, 0.32 * H, 0.93 * W, 0.56 * H), c.pal["white"], squeeze=0.75)
        inset = 0.035 * H
        c.d.rounded_rectangle([inset, 0.68 * H, W - inset, H - inset], 0.03 * H, fill=c.pal["yellow"])
        c.text("EXIT", (0.07 * W, 0.74 * H, 0.38 * W, 0.90 * H), c.pal["black"], squeeze=0.8)
        _arrow_down(c, 0.5 * W, 0.72 * H, 0.93 * H, c.pal["black"])
        c.text("ONLY", (0.62 * W, 0.74 * H, 0.93 * W, 0.90 * H), c.pal["black"], squeeze=0.8)
    else:
        c.text(place, (0.07 * W, 0.36 * H, 0.70 * W, 0.62 * H), c.pal["white"], squeeze=0.75)
        cx, cy, a = 0.83 * W, 0.62 * H, 0.15 * H
        c.stroke([(cx - a, cy + a), (cx + a * 0.35, cy - a * 0.35)], 0.075 * H, c.pal["white"])
        c.arrow_head((cx + a * 1.05, cy - a * 1.05), (1, -1), 0.21 * H, 0.24 * H, c.pal["white"])


def _face_overhead_distance(c, text):
    """``place miles|place miles|...``: how far it is to the next few places."""
    rows = [r for r in _fields(text, 1) if r][:3]
    W, H = c.W, c.H
    _panel(c, (0, 0, W, H), c.pal["green"], c.pal["white"], 0.05 * H, 0.022 * H, 0.022 * H)
    pitch = 0.84 / max(len(rows), 1)
    for k, row in enumerate(rows):
        name, _, miles = row.rpartition(" ")
        top = (0.08 + k * pitch + 0.2 * pitch) * H
        bottom = (0.08 + (k + 1) * pitch - 0.2 * pitch) * H
        c.text(name or miles, (0.07 * W, top, 0.68 * W, bottom), c.pal["white"], squeeze=0.75)
        if name:
            c.text(miles, (0.76 * W, top, 0.93 * W, bottom), c.pal["white"], squeeze=0.8)


def overhead_text(kind: str, seed: int, lanes: int = 2, exit_only: bool = False) -> str:
    """What an overhead sign says: the same seed always names the same places."""
    rng = _rng("overhead", kind, int(seed))
    # Capitals throughout, as on older signs: every line then stands the same height.
    places = [str(_PLACES[int(i)]).upper() for i in rng.permutation(len(_PLACES))[:3]]
    if kind == "overhead_exit":
        number = f"{int(rng.integers(1, 180))}{'AB'[int(rng.integers(2))] if rng.random() < 0.25 else ''}"
        return f"{number}|{places[0]}|{'only' if exit_only else ''}"
    if kind == "overhead_distance":
        miles = np.sort(rng.integers(2, 90, 3))
        return "|".join(f"{place} {int(m)}" for place, m in zip(places, miles))
    way = ("NORTH", "SOUTH", "EAST", "WEST")[int(rng.integers(4))]
    return f"{int(rng.integers(1, 100))}|{way}|{places[0]}|{max(int(lanes), 1)}"


# -- Registry ---------------------------------------------------------------

@dataclass(frozen=True)
class SignDef:
    """One kind of sign in a sign set.

    ``size_px`` is the texture size; the physical size keeps the same aspect
    ratio.  ``bolts`` are mounting bolt positions as fractions of the texture.
    ``default_text`` is a string or a function of a seeded generator.
    """

    face: Callable
    size_px: Tuple[int, int]
    width_m: Tuple[float, float]
    category: str
    center_height_m: Tuple[float, float] = (1.9, 2.5)
    bolts: Tuple[Tuple[float, float], ...] = ((0.5, 0.115), (0.5, 0.885))
    default_text: object = None
    # Wear never goes past this: nobody reaches a sign hung over a freeway with a spray can.
    max_wear: float = 1.0


@dataclass(frozen=True)
class SignSet:
    """A country's signs, keyed by kind."""

    name: str
    signs: Dict[str, SignDef]


_WARN = dict(size_px=(400, 400), width_m=(0.85, 1.20), category="warning")

_US = SignSet(
    "us",
    {
        "stop": SignDef(_face_stop, (384, 384), (0.60, 0.90), "stop"),
        "stop_all_way": SignDef(
            _face_stop_all_way, (384, 472), (0.60, 0.90), "stop",
            bolts=((0.5, 0.094), (0.5, 0.72)),
        ),
        "yield": SignDef(_face_yield, (420, 364), (0.75, 1.05), "regulatory", bolts=((0.5, 0.075), (0.5, 0.60))),
        "speed_limit": SignDef(
            _face_speed_limit, (336, 420), (0.60, 0.90), "speed_limit",
            bolts=((0.5, 0.392), (0.5, 0.908)), default_text="35",
        ),
        "warn_curve_left": SignDef(_face_warn_curve_left, **_WARN),
        "warn_curve_right": SignDef(_face_warn_curve_right, **_WARN),
        "warn_cross": SignDef(_face_warn_cross, **_WARN),
        "warn_tee": SignDef(_face_warn_tee, **_WARN),
        "warn_signal_ahead": SignDef(_face_warn_signal_ahead, **_WARN),
        "warn_stop_ahead": SignDef(_face_warn_stop_ahead, **_WARN),
        "warn_merge": SignDef(_face_warn_merge, **_WARN),
        "warn_hill": SignDef(_face_warn_hill, **_WARN),
        "exit": SignDef(
            _face_exit, (448, 304), (1.20, 1.80), "guide",
            center_height_m=(2.2, 2.7), bolts=((0.5, 0.11), (0.5, 0.89)), default_text="EXIT",
        ),
        "one_way_left": SignDef(_face_one_way_left, (432, 144), (0.90, 1.10), "regulatory", bolts=((0.5, 0.15), (0.5, 0.85))),
        "one_way_right": SignDef(_face_one_way_right, (432, 144), (0.90, 1.10), "regulatory", bolts=((0.5, 0.15), (0.5, 0.85))),
        "do_not_enter": SignDef(_face_do_not_enter, (384, 384), (0.60, 0.90), "regulatory", bolts=((0.5, 0.12), (0.5, 0.88))),
        "street_name": SignDef(
            _face_street_name, (512, 116), (0.75, 1.20), "guide",
            center_height_m=(2.4, 2.9), bolts=(),
            default_text=lambda rng: _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))],
        ),
        "route_marker": SignDef(
            _face_route_marker, (360, 360), (0.60, 0.75), "guide",
            bolts=((0.5, 0.05), (0.5, 0.955)),
            default_text=lambda rng: str(int(rng.integers(1, 100))),
        ),
        "overhead_guide": SignDef(
            _face_overhead_guide, (512, 308), (4.3, 5.0), "guide", center_height_m=(6.6, 6.9), bolts=(), max_wear=0.6,
            default_text="40|NORTH|RIVERTON|2",
        ),
        "overhead_exit": SignDef(
            _face_overhead_exit, (512, 358), (3.5, 4.1), "guide", center_height_m=(6.6, 6.9), bolts=(), max_wear=0.6,
            default_text="24|LAKESIDE|only",
        ),
        "overhead_distance": SignDef(
            _face_overhead_distance, (512, 282), (4.3, 5.0), "guide", center_height_m=(6.6, 6.9), bolts=(), max_wear=0.6,
            default_text="RIVERTON 4|LAKESIDE 12|FAIRVIEW 31",
        ),
    },
)

SIGN_SETS: Dict[str, SignSet] = {"us": _US}
SIGN_KINDS: Tuple[str, ...] = tuple(_US.signs)


def sign_kinds(sign_set: str = "us") -> Tuple[str, ...]:
    """Kinds available in *sign_set*."""
    return tuple(_sign_set(sign_set).signs)


def sign_category(kind: str, sign_set: str = "us") -> str:
    """Broad group of a kind: stop, regulatory, warning, guide or speed_limit."""
    return _sign_def(kind, sign_set).category


def _sign_set(sign_set: str) -> SignSet:
    try:
        return SIGN_SETS[sign_set]
    except KeyError:
        raise ValueError(f"unknown sign set {sign_set!r}") from None


def _sign_def(kind: str, sign_set: str) -> SignDef:
    signs = _sign_set(sign_set).signs
    try:
        return signs[kind]
    except KeyError:
        raise ValueError(f"unknown sign kind {kind!r} in sign set {sign_set!r}") from None


def sign_wear(kind: str, seed: int = 0, sign_set: str = "us") -> float:
    """Seeded wear level in 0..1 that :func:`generate_sign` uses by default.

    About 60% of signs are clean (below 0.25), 30% weathered (0.3 to 0.68) and
    10% vandalised (0.7 and up, which is where graffiti appears).
    """
    most = _sign_def(kind, sign_set).max_wear
    rng = _rng(sign_set, kind, int(seed), "wear-level")
    roll, u = float(rng.random()), float(rng.random())
    if roll < 0.60:
        return min(0.02 + 0.21 * u, most)
    if roll < 0.90:
        return min(0.30 + 0.38 * u, most)
    return min(0.70 + 0.30 * u, most)


def sign_text(kind: str, seed: int = 0, sign_set: str = "us") -> Optional[str]:
    """Text :func:`generate_sign` puts on the sign when none is given."""
    default = _sign_def(kind, sign_set).default_text
    if callable(default):
        return default(_rng(sign_set, kind, int(seed), "text"))
    return default


def sign_size_m(kind: str, seed: int = 0, sign_set: str = "us") -> Tuple[float, float]:
    """Physical ``(width_m, height_m)`` of the sign, with a seeded variation.

    The aspect ratio always matches the texture from :func:`generate_sign`.
    """
    sdef = _sign_def(kind, sign_set)
    u = float(_rng(sign_set, kind, int(seed), "size").random())
    width = sdef.width_m[0] + (sdef.width_m[1] - sdef.width_m[0]) * u
    return width, width * sdef.size_px[1] / sdef.size_px[0]


def sign_mount_height_m(kind: str, seed: int = 0, sign_set: str = "us") -> float:
    """Height of the sign centre above the ground, with a seeded variation."""
    sdef = _sign_def(kind, sign_set)
    u = float(_rng(sign_set, kind, int(seed), "height").random())
    lo, hi = sdef.center_height_m
    return lo + (hi - lo) * u


def generate_sign(
    kind: str,
    *,
    seed: int = 0,
    text: Optional[str] = None,
    wear: Optional[float] = None,
    sign_set: str = "us",
) -> Image.Image:
    """Return an RGBA image of a sign, transparent outside its shape.

    *text* is the number of a speed limit or route marker, the name on a
    street blade, or the legend of an exit sign.  *wear* in 0..1 replaces the
    seeded wear level; 0 is factory new and 0.7 or more adds graffiti.  The
    same arguments always give the same pixels.
    """
    sdef = _sign_def(kind, sign_set)
    seed = int(seed)
    level = sign_wear(kind, seed, sign_set) if wear is None else float(min(1.0, max(0.0, wear)))
    if text is None:
        text = sign_text(kind, seed, sign_set)
    canvas = _Canvas(sdef.size_px, _palette(_rng(sign_set, kind, seed, "palette"), level))
    sdef.face(canvas, text)
    _draw_bolts(canvas, sdef.bolts)
    img = canvas.img.resize(sdef.size_px, Image.LANCZOS)
    if level > 0.0:
        img = _apply_wear(img, _rng(sign_set, kind, seed, "wear"), level, sdef.bolts)
    return img


def _draw_bolts(c, bolts):
    r = 0.011 * max(c.W, c.H)
    for bx, by in bolts:
        x, y = bx * c.W, by * c.H
        c.d.ellipse([x - r, y - r, x + r, y + r], fill=(96, 98, 100))
        c.d.ellipse([x - r * 0.68, y - r * 0.68, x + r * 0.68, y + r * 0.68], fill=(176, 178, 180))


# -- Wear -------------------------------------------------------------------

def _noise(rng, w, h, cell):
    """Smooth random field in 0..1 with features about *cell* pixels wide."""
    gw, gh = max(2, w // cell + 2), max(2, h // cell + 2)
    grid = (rng.random((gh, gw)) * 255).astype(np.uint8)
    img = Image.fromarray(grid).resize((w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def _blend(rgb, color, mask):
    m = np.clip(mask, 0.0, 1.0)[..., None]
    return rgb * (1.0 - m) + np.asarray(color, dtype=np.float32) * m


def _smooth_path(points, steps=10):
    """Catmull-Rom curve through *points*."""
    p = np.asarray(points, dtype=np.float64)
    p = np.vstack([p[0], p, p[-1]])
    t = np.linspace(0.0, 1.0, steps, endpoint=False)[:, None]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(
            0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)
        )
    out.append(p[-2][None])
    return np.vstack(out)


def _random_inside(rng, alpha, margin=0.18):
    """Random point well inside the sign shape."""
    h, w = alpha.shape
    for _ in range(40):
        x = float(rng.uniform(margin, 1 - margin)) * w
        y = float(rng.uniform(margin, 1 - margin)) * h
        if alpha[int(y), int(x)] > 0.9:
            return x, y
    return w / 2.0, h / 2.0


def _apply_wear(img, rng, wear, bolts):
    """Weather a finished sign face: fade, dirt, rust, damage and vandalism."""
    w, h = img.size
    size = float(min(w, h))
    arr = np.asarray(img, dtype=np.float32)
    rgb, alpha = arr[..., :3].copy(), arr[..., 3] / 255.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    blur = Image.fromarray((alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(size * 0.05))
    edge = np.clip((1.0 - np.asarray(blur, dtype=np.float32) / 255.0) * 2.0, 0.0, 1.0)
    coarse = _noise(rng, w, h, 70)
    medium = _noise(rng, w, h, 26)
    fine = 0.5 * _noise(rng, w, h, 6) + 0.5 * _noise(rng, w, h, 18)

    # Chalky sun fade in patches, then a film of dirt that gathers low down.
    rgb = _blend(rgb, (232, 230, 222), wear * 0.17 * (0.35 + 0.65 * coarse))
    rgb *= (1.0 - wear * 0.10 * (medium - 0.3))[..., None]
    grime = wear * 0.24 * _noise(rng, w, h, 40) * (0.35 + 0.65 * yy / h)
    rgb = _blend(rgb, (70, 60, 48), grime)

    # Dirt and rust streaks running down from the top edge and the bolts.
    streaks = np.zeros((h, w), dtype=np.float32)
    rust_streaks = np.zeros((h, w), dtype=np.float32)
    for _ in range(int(rng.poisson(wear * 9.0))):
        from_bolt = bool(bolts) and rng.random() < 0.3
        if from_bolt:
            bx, by = bolts[int(rng.integers(len(bolts)))]
            x0, y0 = bx * w + float(rng.normal(0, 2.0)), by * h
        else:
            x0, y0 = float(rng.uniform(0.05, 0.95)) * w, float(rng.uniform(-0.1, 0.35)) * h
        length = float(rng.uniform(0.15, 0.7)) * h
        half = float(rng.uniform(1.0, 4.5)) * size / 384.0
        strength = float(rng.uniform(0.25, 0.7)) * wear
        along = np.clip((yy - y0) / length, 0.0, 1.0)
        streak = np.exp(-((xx - x0) / half) ** 2) * (yy >= y0) * (1.0 - along) ** 1.5 * strength
        if from_bolt:
            rust_streaks = np.maximum(rust_streaks, streak)
        else:
            streaks = np.maximum(streaks, streak)
    rgb = _blend(rgb, (58, 48, 38), streaks)
    rgb = _blend(rgb, (140, 72, 30), rust_streaks)

    # Rust creeping in from the edges and around the bolts.
    near_bolt = np.zeros((h, w), dtype=np.float32)
    for bx, by in bolts:
        near_bolt = np.maximum(near_bolt, np.exp(-(((xx - bx * w) ** 2 + (yy - by * h) ** 2) / (size * 0.035) ** 2)))
    rust = np.clip((edge * 1.3 + near_bolt * 1.0 + (fine - 0.5) * 1.3 - (1.62 - 1.05 * wear)) * 5.0, 0.0, 1.0)
    rust_color = np.asarray((132, 66, 28), np.float32) * (0.55 + 0.6 * medium[..., None])
    rgb = rgb * (1.0 - rust[..., None]) + rust_color * rust[..., None]

    # Reflective sheeting peeling away from the aluminium.
    if wear > 0.45:
        for _ in range(int(rng.poisson((wear - 0.4) * 2.0))):
            ang = float(rng.uniform(0, 2 * math.pi))
            reach = float(rng.uniform(0.30, 0.50))
            cx, cy = w / 2 + math.cos(ang) * reach * w, h / 2 + math.sin(ang) * reach * h
            radius = float(rng.uniform(0.04, 0.10)) * size
            n = 11
            radii = radius * rng.uniform(0.55, 1.25, n)
            poly = [
                (cx + radii[i] * math.cos(2 * math.pi * i / n), cy + radii[i] * math.sin(2 * math.pi * i / n))
                for i in range(n)
            ]
            layer = Image.new("L", (w, h), 0)
            ImageDraw.Draw(layer).polygon(poly, fill=255)
            patch = np.asarray(layer.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32) / 255.0
            lip = np.asarray(layer.filter(ImageFilter.GaussianBlur(2.5)), dtype=np.float32) / 255.0
            rgb *= (1.0 - 0.35 * np.clip(lip - patch, 0.0, 1.0) * 2.0)[..., None]
            metal = np.asarray((158, 160, 160), np.float32) * (0.78 + 0.3 * fine[..., None])
            rgb = rgb * (1.0 - patch[..., None]) + metal * patch[..., None]

    # Scratches.
    count = int(rng.poisson(wear * 8.0))
    if count:
        layer = Image.new("L", (w * 2, h * 2), 0)
        d = ImageDraw.Draw(layer)
        dark = Image.new("L", (w * 2, h * 2), 0)
        dd = ImageDraw.Draw(dark)
        for _ in range(count):
            x0, y0 = float(rng.uniform(0, w * 2)), float(rng.uniform(0, h * 2))
            ang = float(rng.uniform(0, math.pi))
            length = float(rng.uniform(0.08, 0.45)) * size * 2
            bend = float(rng.normal(0, 0.08)) * length
            mid = (x0 + math.cos(ang) * length / 2 - math.sin(ang) * bend, y0 + math.sin(ang) * length / 2 + math.cos(ang) * bend)
            end = (x0 + math.cos(ang) * length, y0 + math.sin(ang) * length)
            target = d if rng.random() < 0.7 else dd
            target.line([(x0, y0), mid, end], fill=int(rng.uniform(90, 220)), width=int(rng.integers(1, 4)))
        light = np.asarray(layer.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0
        shade = np.asarray(dark.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0
        rgb = _blend(rgb, (205, 205, 200), light * min(1.0, 0.4 + wear))
        rgb = _blend(rgb, (60, 58, 55), shade * min(1.0, 0.4 + wear))

    # Dents, shown as a lit and a shadowed side.
    if wear > 0.3:
        for _ in range(int(rng.poisson(wear * 2.2))):
            cx, cy = _random_inside(rng, alpha, 0.1)
            sigma = float(rng.uniform(0.035, 0.085)) * size
            depth = float(rng.uniform(0.25, 0.6)) * (1 if rng.random() < 0.8 else -1)
            g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)))
            slope = g * ((xx - cx) + (yy - cy)) / sigma
            rgb *= (1.0 + depth * 0.55 * slope)[..., None]

    rgb = np.clip(rgb, 0.0, 255.0)

    # Stickers.
    sticker_chance = min(0.6, max(0.0, (wear - 0.35) * 1.2))
    if rng.random() < sticker_chance:
        for _ in range(int(rng.integers(1, 3))):
            rgb = _paste_overlay(rgb, _sticker(rng, size), _random_inside(rng, alpha, 0.15))

    # Spray paint.
    if wear >= 0.7:
        mean = rgb[alpha > 0.5].mean(axis=0) if (alpha > 0.5).any() else np.zeros(3)
        tags = 1 + int(rng.random() < 0.45) + int(wear > 0.9 and rng.random() < 0.5)
        for _ in range(tags):
            rgb = _spray_tag(rgb, rng, alpha, mean)

    out = np.dstack([np.clip(rgb, 0.0, 255.0), arr[..., 3]]).astype(np.uint8)
    return Image.fromarray(out)


def _paste_overlay(rgb, overlay, center):
    """Alpha-blend an RGBA image onto the float rgb array, centred at a point."""
    h, w = rgb.shape[:2]
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    layer.paste(overlay, (int(center[0] - overlay.width / 2), int(center[1] - overlay.height / 2)))
    o = np.asarray(layer, dtype=np.float32)
    a = o[..., 3:4] / 255.0
    return rgb * (1.0 - a) + o[..., :3] * a


def _sticker(rng, size):
    """Small bumper-style sticker: a coloured shape with a simple mark on it."""
    s = int(float(rng.uniform(0.09, 0.16)) * size) * 3
    wide = float(rng.uniform(1.0, 1.9))
    tw, th = int(s * wide), s
    tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    base = _rgb(rng.uniform(40, 250, 3)) if rng.random() < 0.7 else (240, 240, 235)
    mark = _rgb(255 - np.asarray(base) * float(rng.uniform(0.6, 1.0)))
    if rng.random() < 0.35:
        d.ellipse([0, 0, tw - 1, th - 1], fill=base + (255,))
    else:
        d.rounded_rectangle([0, 0, tw - 1, th - 1], th * 0.12, fill=base + (255,))
    style = int(rng.integers(3))
    if style == 0:
        r = th * 0.28
        d.ellipse([tw / 2 - r, th / 2 - r, tw / 2 + r, th / 2 + r], fill=mark + (255,))
    elif style == 1:
        for k in range(3):
            y = th * (0.3 + 0.2 * k)
            d.line([(tw * 0.2, y), (tw * 0.8, y)], fill=mark + (255,), width=max(2, int(th * 0.07)))
    else:
        pts = []
        for k in range(10):
            r = th * (0.36 if k % 2 == 0 else 0.15)
            a = -math.pi / 2 + k * math.pi / 5
            pts.append((tw / 2 + r * math.cos(a), th / 2 + r * math.sin(a)))
        d.polygon(pts, fill=mark + (255,))
    tile = tile.rotate(float(rng.uniform(-35, 35)), resample=Image.BICUBIC, expand=True)
    tile = tile.resize((max(1, tile.width // 3), max(1, tile.height // 3)), Image.LANCZOS)
    # Stickers age too: wash the colours out a little.
    t = np.asarray(tile, dtype=np.float32)
    t[..., :3] = t[..., :3] * 0.82 + 215 * 0.18
    return Image.fromarray(t.astype(np.uint8))


def _spray_tag(rgb, rng, alpha, mean_color):
    """Spray one graffiti tag: a scribble or a few letters, never a word."""
    h, w = rgb.shape[:2]
    size = float(min(w, h))
    # Of two random paints take the one that shows up better on this sign.
    picks = [_SPRAY_COLORS[int(i)] for i in rng.integers(len(_SPRAY_COLORS), size=2)]
    color = max(picks, key=lambda c: float(np.abs(np.asarray(c) - mean_color).sum()))
    cx, cy = _random_inside(rng, alpha, 0.25)
    span_x = float(rng.uniform(0.28, 0.50)) * w
    span_y = float(rng.uniform(0.22, 0.38)) * size
    line_w = float(rng.uniform(0.016, 0.028)) * size * 2
    tilt = float(rng.uniform(-0.45, 0.45))
    layer = Image.new("L", (w * 2, h * 2), 0)
    d = ImageDraw.Draw(layer)

    def place(points):
        ca, sa = math.cos(tilt), math.sin(tilt)
        return [((cx + x * ca - y * sa) * 2, (cy + x * sa + y * ca) * 2) for x, y in points]

    def spray(points):
        pts = place(points)
        d.line(pts, fill=255, width=int(line_w), joint="curve")
        r = line_w / 2
        for x, y in (pts[0], pts[-1]):
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        return pts

    drips_from = []
    if rng.random() < 0.6:
        # Zigzag scribble that wanders from left to right.
        n = int(rng.integers(5, 10))
        ctrl = []
        for i in range(n):
            x = (i / (n - 1) - 0.5) * span_x + float(rng.normal(0, 0.04)) * span_x
            y = (0.5 if i % 2 else -0.5) * span_y * float(rng.uniform(0.4, 1.0))
            ctrl.append((x, y))
        if rng.random() < 0.5:
            loop = ctrl[int(rng.integers(1, n - 1))]
            ctrl.insert(int(rng.integers(1, n - 1)), (loop[0] + 0.1 * span_x, -loop[1]))
        drips_from = spray([tuple(p) for p in _smooth_path(ctrl)])
    else:
        # Two or three letters with an underline swoosh.
        letters = "".join(_TAG_LETTERS[int(i)] for i in rng.integers(len(_TAG_LETTERS), size=int(rng.integers(2, 4))))
        mask = _text_mask(letters)
        th = int(float(rng.uniform(0.13, 0.22)) * size * 2)
        tw = int(th * mask.width / mask.height)
        if tw > span_x * 2:
            th, tw = int(th * span_x * 2 / tw), int(span_x * 2)
        th, tw = max(8, th), max(8, tw)
        glyphs = mask.resize((tw, th), Image.LANCZOS).rotate(-math.degrees(tilt), resample=Image.BICUBIC, expand=True)
        layer.paste(255, (int(cx * 2 - glyphs.width / 2), int(cy * 2 - glyphs.height / 2)), glyphs)
        d = ImageDraw.Draw(layer)
        sag = float(rng.uniform(0.05, 0.2)) * span_y
        under = [(-0.55 * span_x, th / 4 + sag), (0.0, th / 4 + 2.2 * sag), (0.6 * span_x, th / 4 + 0.5 * sag)]
        drips_from = spray([tuple(p) for p in _smooth_path(under)])

    for _ in range(int(rng.integers(0, 3))):
        x, y = drips_from[int(rng.integers(len(drips_from)))]
        length = float(rng.uniform(0.04, 0.14)) * size * 2
        d.line([(x, y), (x, y + length)], fill=255, width=max(2, int(line_w * 0.3)))

    core = layer.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.7))
    mist = core.filter(ImageFilter.GaussianBlur(size * 0.012))
    core_a = np.asarray(core, dtype=np.float32) / 255.0
    mist_a = np.asarray(mist, dtype=np.float32) / 255.0
    coverage = np.clip(np.maximum(core_a * 0.93, mist_a * 0.55), 0.0, 1.0)
    return _blend(rgb, color, coverage)


if __name__ == "__main__":
    # Generate the standard set of signs for manual inspection / debugging
    for sp in range(5, 91, 5):
        generate_speed_limit_sign(sp).save(f"{sp}.png")
        print(f"Saved {sp}.png")
