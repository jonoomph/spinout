"""The pause screen: the frozen scene dimmed, and how the drive has gone."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import pygame

_DIM = (8, 10, 14, 170)
_TITLE = (240, 240, 240)
_LABEL = (170, 178, 190)
_VALUE = (245, 245, 245)
_SUB = (130, 138, 150)
_HINT = (200, 205, 215)

_fonts: dict = {}


def _font(size: int, bold: bool = False) -> pygame.font.Font:
    key = (size, bold)
    if key not in _fonts:
        if not pygame.font.get_init():
            pygame.font.init()
        _fonts[key] = pygame.font.SysFont(None, size, bold=bold)
    return _fonts[key]


def draw_pause(surf: pygame.Surface, stats: Sequence[Tuple[str, str]], title: str = "Paused",
               hint: str = "Esc  exit        Enter  start over        any other key  keep driving") -> None:
    """Fill ``surf`` (full screen, with transparency) with the pause screen."""
    w, h = surf.get_size()
    surf.fill(_DIM)
    scale = max(0.6, min(w / 1280.0, h / 720.0))
    title_font = _font(int(64 * scale), bold=True)
    row_font = _font(int(30 * scale))
    hint_font = _font(int(26 * scale))
    gap = int(row_font.get_linesize() * 1.15)

    lines: List[Tuple[pygame.Surface, pygame.Surface]] = []
    for label, value in stats:
        sub = label.startswith("  ")
        colour = _SUB if sub else _LABEL
        lines.append((row_font.render(label.strip(), True, colour),
                      row_font.render(value, True, _SUB if sub else _VALUE)))
    label_w = max((l.get_width() for l, _ in lines), default=0)
    value_w = max((v.get_width() for _, v in lines), default=0)
    col_gap = int(48 * scale)
    table_w = label_w + col_gap + value_w

    title = title_font.render(title, True, _TITLE)
    hint = hint_font.render(hint, True, _HINT)
    block_h = title.get_height() + int(24 * scale) + gap * len(lines) + int(28 * scale) + hint.get_height()
    y = max(int(20 * scale), (h - block_h) // 2)

    surf.blit(title, ((w - title.get_width()) // 2, y))
    y += title.get_height() + int(24 * scale)
    left = (w - table_w) // 2
    for (label, value), (label_text, _) in zip(lines, stats):
        indent = int(24 * scale) if label_text.startswith("  ") else 0
        surf.blit(label, (left + indent, y))
        surf.blit(value, (left + table_w - value.get_width(), y))
        y += gap
    y += int(28 * scale)
    surf.blit(hint, ((w - hint.get_width()) // 2, y))


__all__ = ["draw_pause"]
