"""Procedural road signs: determinism, shapes, wear and sizes."""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.signs import build
from src.sim.signs.build import (
    SIGN_KINDS,
    generate_sign,
    generate_speed_limit_sign,
    sign_mount_height_m,
    sign_size_m,
    sign_wear,
)


def _rgba(img):
    """Pixels as floats with colour weighted by opacity, so edge pixels compare fairly."""
    px = np.asarray(img.convert("RGBA"), dtype=np.float32).copy()
    px[..., :3] *= px[..., 3:4] / 255.0
    return px


def _corner_alpha(img):
    a = np.asarray(img)[..., 3]
    return [int(a[2, 2]), int(a[2, -3]), int(a[-3, 2]), int(a[-3, -3])]


def test_expected_kinds_present():
    for kind in ("stop", "stop_all_way", "yield", "speed_limit", "warn_curve_left", "warn_curve_right",
                 "warn_cross", "warn_tee", "warn_signal_ahead", "warn_stop_ahead", "warn_merge", "warn_hill",
                 "exit", "one_way_left", "one_way_right", "do_not_enter", "street_name", "route_marker"):
        assert kind in SIGN_KINDS
    assert build.sign_kinds("us") == SIGN_KINDS


@pytest.mark.parametrize("kind", SIGN_KINDS)
def test_every_kind_renders(kind):
    img = generate_sign(kind, seed=3)
    assert img.mode == "RGBA"
    assert 256 <= max(img.size) <= 512
    alpha = np.asarray(img)[..., 3]
    assert (alpha == 255).mean() > 0.3
    width, height = sign_size_m(kind, 3)
    assert width / height == pytest.approx(img.size[0] / img.size[1], rel=1e-6)


@pytest.mark.parametrize("kind", ["stop", "yield", "warn_cross", "route_marker"])
def test_same_seed_same_pixels(kind):
    np.random.seed(1)
    first = generate_sign(kind, seed=11)
    np.random.seed(2)  # global random state must not matter
    np.random.random(5)
    second = generate_sign(kind, seed=11)
    assert first.tobytes() == second.tobytes()
    assert generate_sign(kind, seed=11, wear=0.9).tobytes() == generate_sign(kind, seed=11, wear=0.9).tobytes()


@pytest.mark.parametrize("kind", ["stop", "speed_limit", "warn_merge"])
def test_different_seeds_differ(kind):
    assert generate_sign(kind, seed=1).tobytes() != generate_sign(kind, seed=2).tobytes()
    assert generate_sign(kind, seed=1, wear=0.0).tobytes() != generate_sign(kind, seed=2, wear=0.0).tobytes()


def test_shapes_leave_corners_transparent():
    for kind in ("stop", "yield", "warn_cross", "warn_hill", "warn_signal_ahead"):
        assert _corner_alpha(generate_sign(kind, seed=5)) == [0, 0, 0, 0], kind
    # Yield points down: solid along the top edge, empty beside the bottom tip.
    alpha = np.asarray(generate_sign("yield", seed=5, wear=0))[..., 3]
    h, w = alpha.shape
    assert alpha[int(h * 0.08), w // 2] == 255
    assert alpha[int(h * 0.9), w // 2] == 255
    assert alpha[int(h * 0.9), int(w * 0.2)] == 0
    # Rectangular signs are solid right up to the edge.
    alpha = np.asarray(generate_sign("speed_limit", seed=5, wear=0))[..., 3]
    assert alpha[alpha.shape[0] // 2, 1] == 255


def test_wear_keeps_the_shape():
    clean = np.asarray(generate_sign("stop", seed=4, wear=0))[..., 3]
    worn = np.asarray(generate_sign("stop", seed=4, wear=1.0))[..., 3]
    assert np.array_equal(clean, worn)


@pytest.mark.parametrize("kind", ["stop", "warn_tee", "do_not_enter", "exit"])
def test_factory_new_is_clean(kind):
    reference = _rgba(generate_sign(kind, seed=0, wear=0))
    for seed in (1, 2, 3):
        other = _rgba(generate_sign(kind, seed=seed, wear=0))
        diff = np.abs(other - reference)[..., :3]
        # Only the paint batch differs: a small, even colour shift with no marks.
        assert diff.mean() < 14.0
        assert diff.max() < 60.0
    vandalised = _rgba(generate_sign(kind, seed=1, wear=1.0))
    assert np.abs(vandalised - reference)[..., :3].mean() > 20.0


def test_wear_grows_with_level():
    reference = _rgba(generate_sign("stop", seed=6, wear=0))
    diffs = [np.abs(_rgba(generate_sign("stop", seed=6, wear=w)) - reference).mean() for w in (0.1, 0.5, 1.0)]
    assert diffs[0] < diffs[1] < diffs[2]


def test_wear_distribution_is_mostly_clean():
    levels = np.array([sign_wear("stop", s) for s in range(600)])
    assert ((levels >= 0) & (levels <= 1)).all()
    assert 0.5 < (levels < 0.25).mean() < 0.7
    assert 0.04 < (levels >= 0.7).mean() < 0.17


def test_text_changes_the_face():
    a = generate_sign("speed_limit", seed=1, text="25", wear=0)
    b = generate_sign("speed_limit", seed=1, text="65", wear=0)
    assert a.tobytes() != b.tobytes()
    assert a.size == b.size
    long_name = generate_sign("street_name", seed=1, text="MARTIN LUTHER KING JR BLVD", wear=0)
    assert long_name.size == generate_sign("street_name", seed=1, wear=0).size


@pytest.mark.parametrize("kind", SIGN_KINDS)
def test_sizes_are_sane(kind):
    for seed in range(12):
        width, height = sign_size_m(kind, seed)
        if kind.startswith("overhead_"):
            # Hung over a freeway: several metres across, and above the lorries.
            assert 3.0 <= width <= 5.5
            assert 1.5 <= height <= 3.2
            assert 6.0 <= sign_mount_height_m(kind, seed) <= 7.5
            continue
        assert 0.5 <= width <= 2.0
        assert 0.15 <= height <= 1.6
        assert 1.6 <= sign_mount_height_m(kind, seed) <= 3.0
    assert sign_size_m(kind, 5) == sign_size_m(kind, 5)
    assert len({sign_size_m(kind, s) for s in range(12)}) > 1


def test_stop_and_speed_limit_sizes():
    for seed in range(30):
        assert 0.6 <= sign_size_m("stop", seed)[0] <= 0.9
        width, height = sign_size_m("speed_limit", seed)
        assert 0.6 <= width <= 0.9 and 0.75 <= height <= 1.2


def test_unknown_kind_and_set_rejected():
    with pytest.raises(ValueError):
        generate_sign("no_such_sign")
    with pytest.raises(ValueError):
        generate_sign("stop", sign_set="atlantis")


def test_legacy_speed_limit_sign_unchanged():
    img = generate_speed_limit_sign(45)
    assert img.size == (300, 400) and img.mode == "RGBA"
    px = np.asarray(img)
    assert px[0, 0, 3] == 0
    assert tuple(px[200, 150]) in {(0, 0, 0, 255), (255, 255, 255, 255)}
    assert img.tobytes() == generate_speed_limit_sign(45).tobytes()


def test_review_page_has_an_image_per_asset(tmp_path):
    from tools import asset_review

    kinds = ("stop", "warn_cross", "speed_limit")
    out = asset_review.write_page(tmp_path / "review.html", count=3, signal_count=2, kinds=kinds)
    page = out.read_text(encoding="utf-8")
    assert page.count("data:image/png;base64,") == len(kinds) * 3 + 2 * 3
    assert page.count("<textarea data-id=") == len(kinds) * 3 + 2
    for needle in ("stop#seed=0,wear=0", "stop#seed=1", "signal#seed=1", "Copy all feedback", "Traffic signals"):
        assert needle in page
    assert "http://" not in page and "https://" not in page
