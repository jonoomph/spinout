"""The pause and end-of-drive screen: the frozen scene dimmed, and one card over it.

The card is the HUD's dark glass: a title, how the drive has gone, and under a
thin line the keys that can be pressed, drawn as keys.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import pygame

from .hud import ACCENT, AMBER, DIM, EDGE, FAINT, INK, _font, _round_rect, _text, keycap

_DIM = (8, 10, 14, 150)
_CARD = (12, 14, 18, 235)

# What can be pressed: (key, what it does).
PAUSED_ACTIONS: Tuple[Tuple[str, str], ...] = (("Esc", "Exit"), ("Enter", "Start over"), ("J", "Jump"), ("Other", "Resume"))
ENDED_ACTIONS: Tuple[Tuple[str, str], ...] = (("Esc", "Exit"), ("Enter", "Start over"), ("J", "Jump"))


NOTE_LINES = 4          # the most lines a typed note may run to


def _lines(font, text: str, width: int) -> list:
    """``text`` broken into lines no wider than ``width``."""
    words = []
    for word in text.split(" "):
        while len(word) > 1 and font.size(word)[0] > width:      # too long for a line of its own: cut
            cut = next((k for k in range(1, len(word)) if font.size(word[:k + 1])[0] > width), len(word) - 1)
            words.append(word[:cut])
            word = word[cut:]
        words.append(word)
    lines, line = [], ""
    for word in words:
        trial = line + " " + word if line else word
        if line and font.size(trial)[0] > width:
            lines.append(line)
            line = word
        else:
            line = trial
    lines.append(line)
    return lines


def _wrapped(font, text: str, colour, width: int) -> pygame.Surface:
    """``text`` on as many lines as it needs to be no wider than ``width`` (a long note)."""
    drawn = [_text(font, part, colour) for part in _lines(font, text, width)]
    block = pygame.Surface((max(d.get_width() for d in drawn), sum(d.get_height() for d in drawn)), pygame.SRCALPHA)
    y = 0
    for d in drawn:
        block.blit(d, (0, y))
        y += d.get_height()
    return block


def _scale(size: Tuple[int, int]) -> float:
    w, h = size
    return max(0.6, min(h / 800.0, w / 1100.0))


def _note_width(size: Tuple[int, int]) -> int:
    """How wide a typed note's lines are: the card is that wide from the first letter, so it never grows."""
    u = _scale(size)
    return max(int(200 * u), min(int(400 * u), size[0] - int(4 * 32 * u) - int(120 * u)))


def note_fits(size: Tuple[int, int], text: str, lines: int = NOTE_LINES) -> bool:
    """Whether ``text`` typed as a note fits in ``lines`` lines on a screen of ``size``."""
    return len(_lines(_font("Medium", 15 * _scale(size)), text, _note_width(size))) <= lines


def draw_pause(surf: pygame.Surface, stats: Sequence[Tuple[str, str]], title: str = "Paused",
               actions: Optional[Sequence[Tuple[str, str]]] = None, alert: bool = False,
               notes: Optional[Mapping[str, str]] = None, typed: Optional[str] = None) -> Dict[str, pygame.Rect]:
    """Fill ``surf`` (full screen, with transparency) with the pause screen.

    ``stats`` are ``(label, value)`` rows; a label starting with two spaces is a
    detail of the row above it.  ``alert`` shows the title in amber (a crash).
    ``notes`` puts a word in blue before a row's value (``{"Seed": "Copied"}``).
    A value too long for one line is wrapped, and its row made taller.  ``typed`` names the
    row being typed into (a mark's note): it is given its full width from the start, so the
    card does not stretch as the note grows, only gains lines.
    Returns where each row is on ``surf``, by label, for clicks.
    """
    w, h = surf.get_size()
    surf.fill(_DIM)
    u = _scale((w, h))
    title_font = _font("Light", 34 * u)
    row_font = _font("Regular", 15 * u)
    sub_font = _font("Regular", 13 * u)
    value_font = _font("Medium", 15 * u)
    key_font = _font("Medium", 12 * u)
    act_font = _font("Regular", 13.5 * u)
    actions = PAUSED_ACTIONS if actions is None else actions

    pad_x, pad_y = int(32 * u), int(26 * u)
    indent = int(16 * u)
    col_gap = int(40 * u)

    notes = notes or {}
    lines = []
    row_h = int(row_font.get_linesize() * 1.5)
    sub_h = int(sub_font.get_linesize() * 1.35)
    widest = max(int(200 * u), min(int(460 * u), w - 4 * pad_x - int(120 * u)))
    for label, value in stats:
        sub = label.startswith("  ")
        f = sub_font if sub else row_font
        shown = _text(sub_font if sub else value_font, value, DIM if sub else INK)
        if label == typed:
            room = _note_width((w, h))
            text = _wrapped(value_font, value, INK, room)
            shown = pygame.Surface((room, text.get_height()), pygame.SRCALPHA)
            shown.blit(text, (0, 0))                     # read from the left, as it is typed
        elif shown.get_width() > widest:
            shown = _wrapped(sub_font if sub else value_font, value, DIM if sub else INK, widest)
        note = notes.get(label)
        if note:
            word = _text(row_font, note, ACCENT)
            gap = int(10 * u)
            both = pygame.Surface((word.get_width() + gap + shown.get_width(),
                                   max(word.get_height(), shown.get_height())), pygame.SRCALPHA)
            both.blit(word, (0, (both.get_height() - word.get_height()) // 2))
            both.blit(shown, (word.get_width() + gap, (both.get_height() - shown.get_height()) // 2))
            shown = both
        step = sub_h if sub else row_h
        lines.append((sub, _text(f, label.strip(), FAINT if sub else DIM), shown, label,
                      max(step, shown.get_height() + step - f.get_linesize())))

    # The keys, as one centred row.
    pieces = []
    for key, what in actions:
        pieces.append((keycap(key, key_font, u), _text(act_font, what, INK)))
    act_gap, inner_gap = int(26 * u), int(9 * u)
    act_w = sum(c.get_width() + inner_gap + t.get_width() for c, t in pieces) + act_gap * max(0, len(pieces) - 1)
    act_h = max((c.get_height() for c, _ in pieces), default=0)

    head = _text(title_font, title, AMBER if alert else INK)
    table_w = max((l.get_width() + (indent if sub else 0) for sub, l, _, _, _ in lines), default=0) + col_gap + \
        max((v.get_width() for _, _, v, _, _ in lines), default=0)
    card_w = max(table_w, act_w, head.get_width(), int(360 * u)) + 2 * pad_x
    table_h = sum(step for _, _, _, _, step in lines)
    rule_gap = int(20 * u)
    card_h = pad_y + head.get_height() + int(16 * u) + table_h + rule_gap * 2 + act_h + pad_y
    card = _round_rect((card_w, card_h), 16 * u, _CARD, EDGE)

    y = pad_y
    card.blit(head, (pad_x, y))
    y += head.get_height() + int(16 * u)
    right = card_w - pad_x
    rows: Dict[str, pygame.Rect] = {}
    for sub, label, value, key, step in lines:
        first = sub_h if sub else row_h
        card.blit(label, (pad_x + (indent if sub else 0), y + (first - label.get_height()) // 2))
        card.blit(value, (right - value.get_width(), y + (step - value.get_height()) // 2))
        rows[key] = pygame.Rect(pad_x, y, card_w - 2 * pad_x, step)
        y += step
    y += rule_gap
    card.fill((255, 255, 255, 28), (pad_x, y, card_w - 2 * pad_x, max(1, int(u))))
    y += rule_gap
    x = (card_w - act_w) // 2
    for cap, text in pieces:
        card.blit(cap, (x, y + (act_h - cap.get_height()) // 2))
        x += cap.get_width() + inner_gap
        card.blit(text, (x, y + (act_h - text.get_height()) // 2))
        x += text.get_width() + act_gap

    at = ((w - card_w) // 2, max(int(16 * u), (h - card_h) // 2))
    surf.blit(card, at)
    return {key: rect.move(at) for key, rect in rows.items()}


__all__ = ["draw_pause", "PAUSED_ACTIONS", "ENDED_ACTIONS"]
