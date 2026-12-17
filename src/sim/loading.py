"""The screen shown while a new world is built: the last scene still and dimmed, and a turning ring.

It is the pause screen's look: the frozen picture under the same dim, and
one card of the HUD's dark glass over it, here with a ring turning beside a
line saying what is happening.  The backdrop (picture, dim and card) is made
once; each frame only the ring is drawn on a copy of it.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import pygame

from .hud import ACCENT, DIM, EDGE, INK, _font, _round_rect, _text

_DIM = (8, 10, 14, 150)
_CARD = (12, 14, 18, 235)
_BLANK = (8, 10, 14, 255)
SPIN = 1.1          # turns a second
ARC = 0.28          # of the ring lit
SMOOTH = 3          # drawn this many times larger, then scaled down, for soft edges


def _scale(size: Tuple[int, int]) -> float:
    w, h = size
    return max(0.6, min(h / 800.0, w / 1100.0))


def backdrop(size: Tuple[int, int], still: Optional[pygame.Surface], title: str, detail: str = "") -> Tuple[pygame.Surface, pygame.Rect]:
    """The unchanging part: the still picture dimmed (black without one) and the card.

    Returns the picture and where on it the ring goes.
    """
    w, h = size
    u = _scale(size)
    surf = pygame.Surface(size, pygame.SRCALPHA)
    if still is not None:
        surf.blit(still if still.get_size() == size else pygame.transform.smoothscale(still, size), (0, 0))
        shade = pygame.Surface(size, pygame.SRCALPHA)
        shade.fill(_DIM)
        surf.blit(shade, (0, 0))
    else:
        surf.fill(_BLANK)
    head = _text(_font("Light", 24 * u), title, INK)
    sub = _text(_font("Regular", 13.5 * u), detail, DIM) if detail else None
    ring = int(34 * u)
    pad_x, pad_y, gap = int(28 * u), int(22 * u), int(18 * u)
    text_h = head.get_height() + (int(4 * u) + sub.get_height() if sub else 0)
    text_w = max(head.get_width(), sub.get_width() if sub else 0)
    card_w = pad_x + ring + gap + text_w + pad_x
    card_h = pad_y + max(ring, text_h) + pad_y
    card = _round_rect((card_w, card_h), 16 * u, _CARD, EDGE)
    x = pad_x + ring + gap
    y = (card_h - text_h) // 2
    card.blit(head, (x, y))
    if sub:
        card.blit(sub, (x, y + head.get_height() + int(4 * u)))
    left, top = (w - card_w) // 2, max(int(16 * u), (h - card_h) // 2)
    surf.blit(card, (left, top))
    return surf, pygame.Rect(left + pad_x, top + (card_h - ring) // 2, ring, ring)


def ring(diameter: int, t: float) -> pygame.Surface:
    """The ring at time ``t`` [s]: a faint circle with a bright arc going round it."""
    big = diameter * SMOOTH
    surf = pygame.Surface((big, big), pygame.SRCALPHA)
    width = max(2, big // 8)
    box = pygame.Rect(0, 0, big, big).inflate(-width, -width)
    pygame.draw.circle(surf, (255, 255, 255, 40), box.center, box.width // 2, width)
    start = -t * SPIN * 2.0 * math.pi
    pygame.draw.arc(surf, (*ACCENT, 255), box, start, start + ARC * 2.0 * math.pi, width)
    return pygame.transform.smoothscale(surf, (diameter, diameter))


def draw_loading(surf: pygame.Surface, base: Tuple[pygame.Surface, pygame.Rect], t: float, again: bool = False) -> pygame.Rect:
    """Fill ``surf`` with the backdrop from :func:`backdrop` and the ring as it is at ``t`` [s].

    With ``again``, ``surf`` already holds it from the last time, and only the ring is drawn
    afresh.  Returns the part the ring is in.  (The world is being made on another thread
    meanwhile, and Python runs one at a time: on a 4K screen, filling and sending the whole
    picture 30 times a second made a 6 s wait one of 43.)
    """
    picture, where = base
    if again:
        surf.fill((0, 0, 0, 0), where)
        surf.blit(picture, where.topleft, where)
    else:
        surf.blit(picture, (0, 0))
    surf.blit(ring(where.width, t), where.topleft)
    return where


__all__ = ["backdrop", "draw_loading", "ring"]
