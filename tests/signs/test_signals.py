"""Procedural traffic signal heads: specs, lamp logic and geometry."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.sim.signs import signals
from src.sim.signs.signals import (
    LAMP_COLORS,
    SignalHeadSpec,
    build_signal_head,
    build_signal_mount,
    head_size_m,
    lamp_disc_vertices,
    lamps_lit,
    random_signal_spec,
    render_signal_preview,
    viewer_right,
)

FACINGS = [(0.0, -1.0), (1.0, 0.0), (0.6, 0.8), (-0.7071068, 0.7071068)]


def test_specs_are_deterministic_and_varied():
    np.random.seed(0)
    first = [random_signal_spec(s) for s in range(60)]
    np.random.seed(99)
    assert first == [random_signal_spec(s) for s in range(60)]
    assert len(set(first)) > 30
    assert {s.mount for s in first} == {"post", "mast_arm", "span_wire"}
    assert {s.orientation for s in first} == {"vertical", "horizontal"}


@pytest.mark.parametrize("seed", range(80))
def test_spec_fields_are_valid(seed):
    spec = random_signal_spec(seed)
    assert spec.lamps[:3] == ("red", "yellow", "green")
    assert 3 <= len(spec.lamps) <= 5
    assert all(name in LAMP_COLORS for name in spec.lamps)
    assert spec.lamp_diameter_m in (0.2, 0.3)
    assert spec.visor in ("tunnel", "cap", "none")
    assert all(0.0 <= c <= 1.0 for c in spec.housing_color)
    assert 0.0 <= spec.wear <= 1.0
    assert 2.5 <= spec.mount_height_m <= 7.0
    assert not (spec.backplate_border and not spec.backplate)
    assert random_signal_spec(seed, allow_arrows=False).lamps == ("red", "yellow", "green")


def test_lamps_lit():
    spec = SignalHeadSpec(lamps=("red", "yellow", "green", "yellow_arrow_left", "green_arrow_left"))
    assert lamps_lit(spec, "red") == {"red"}
    assert lamps_lit(spec, "yellow") == {"yellow"}
    assert lamps_lit(spec, "green") == {"green"}
    assert lamps_lit(spec, "off") == set()
    assert lamps_lit(spec, "red_left_green_arrow") == {"red", "green_arrow_left"}
    assert lamps_lit(SignalHeadSpec(), "red_left_green_arrow") == {"red"}
    assert lamps_lit(spec, "flash_red", 0.1) == {"red"}
    assert lamps_lit(spec, "flash_red", 0.6) == set()
    with pytest.raises(ValueError):
        lamps_lit(spec, "purple")


def test_lamp_colors():
    assert set(LAMP_COLORS) == set(signals.LAMP_NAMES)
    for lit, unlit in LAMP_COLORS.values():
        assert sum(lit) > sum(unlit) * 2
    assert LAMP_COLORS["red"][0][0] > 0.8 and LAMP_COLORS["green"][0][1] > 0.8


@pytest.mark.parametrize("seed", range(24))
def test_head_geometry(seed):
    spec = random_signal_spec(seed)
    origin = np.array([12.0, spec.mount_height_m, -7.0])
    facing = FACINGS[seed % len(FACINGS)]
    head = build_signal_head(spec, origin, facing)
    static = head["static"]
    assert static.dtype == np.float32 and static.ndim == 2 and static.shape[1] == 10
    assert len(static) > 0 and len(static) % 3 == 0
    assert np.isfinite(static).all()
    assert np.allclose(np.linalg.norm(static[:, 3:6], axis=1), 1.0, atol=1e-4)
    assert (static[:, 6:] >= 0).all() and (static[:, 6:] <= 1).all()
    # Winding agrees with the stored normals.
    tris = static.reshape(-1, 3, 10)
    face_n = np.cross(tris[:, 1, :3] - tris[:, 0, :3], tris[:, 2, :3] - tris[:, 0, :3])
    assert (np.einsum("ij,ij->i", face_n, tris[:, 0, 3:6]) > 0).all()
    # Everything stays near the head.
    assert np.abs(static[:, :3] - origin).max() < 1.6

    forward = np.array([facing[0], 0.0, facing[1]])
    assert [lamp["name"] for lamp in head["lamps"]] == list(spec.lamps)
    width, height, depth = head_size_m(spec)
    for lamp in head["lamps"]:
        right, up = np.array(lamp["right"]), np.array(lamp["up"])
        assert np.allclose(np.cross(right, up), forward, atol=1e-6)
        assert np.allclose(up, (0, 1, 0))
        assert lamp["radius"] == pytest.approx(spec.lamp_diameter_m / 2)
        offset = np.array(lamp["center"]) - origin
        assert offset @ forward == pytest.approx(depth / 2)

    centers = np.array([lamp["center"] for lamp in head["lamps"]])
    if spec.orientation == "vertical":
        assert (np.diff(centers[:, 1]) < 0).all()  # red on top
    else:
        along = centers @ np.array(viewer_right(facing))
        assert (np.diff(along) > 0).all()  # red on the viewer's left
        assert np.allclose(centers[:, 1], origin[1])


def test_horizontal_head_reads_red_on_the_left():
    spec = SignalHeadSpec(orientation="horizontal")
    # Head faces south; the driver stands south of it looking north, east on the right.
    head = build_signal_head(spec, (0.0, 6.0, 0.0), (0.0, -1.0))
    assert viewer_right((0.0, -1.0)) == (1.0, 0.0, 0.0)
    xs = {lamp["name"]: lamp["center"][0] for lamp in head["lamps"]}
    assert xs["red"] < xs["yellow"] < xs["green"]
    assert all(lamp["center"][2] < 0 for lamp in head["lamps"])  # on the south face


def test_lamp_disc_vertices():
    spec = SignalHeadSpec(lamps=("red", "yellow", "green", "green_arrow_left", "green_arrow_right"))
    facing = (0.0, -1.0)
    head = build_signal_head(spec, (0.0, 5.0, 0.0), facing)
    forward = np.array([0.0, 0.0, -1.0])
    red = head["lamps"][0]
    disc = lamp_disc_vertices(red, LAMP_COLORS["red"][0], segments=12)
    assert disc.dtype == np.float32 and disc.shape == (36, 7)
    assert np.allclose(disc[:, 3:], (*LAMP_COLORS["red"][0], 1.0))
    rel = disc[:, :3] - np.array(red["center"], dtype=np.float32)
    assert np.allclose(rel @ forward, 0.01, atol=1e-5)
    assert np.linalg.norm(rel, axis=1).max() <= red["radius"] + 0.011

    east = np.array(viewer_right(facing))
    for lamp, sign in ((head["lamps"][3], -1.0), (head["lamps"][4], 1.0)):
        verts = lamp_disc_vertices(lamp, LAMP_COLORS[lamp["name"]][0])
        assert len(verts) % 3 == 0 and np.isfinite(verts).all()
        arrow = verts[-9:]
        rel = arrow[:, :3] - np.array(lamp["center"], dtype=np.float32)
        tip = rel[np.argmax(np.abs(rel @ east))]
        assert np.sign(tip @ east) == sign  # the arrow tip is on the side it points to
        tris = arrow[:, :3].reshape(3, 3, 3)
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        assert (normals @ forward > 0).all()


@pytest.mark.parametrize("mount", ["post", "mast_arm", "span_wire"])
def test_mount_geometry(mount):
    spec = dataclasses.replace(random_signal_spec(5), mount=mount)
    base = (2.0, 0.5, 3.0)
    heads = [(8.0, 6.0, 3.5), (5.5, 6.0, 3.5)]
    for origins in (heads[0], heads):
        mesh = build_signal_mount(spec, base, origins)
        assert mesh.dtype == np.float32 and mesh.shape[1] == 10
        assert len(mesh) > 0 and len(mesh) % 3 == 0
        assert np.isfinite(mesh).all()
        assert mesh[:, 1].min() == pytest.approx(0.5, abs=1e-5)  # starts at the ground point
        assert mesh[:, 1].max() >= 6.0
    with pytest.raises(ValueError):
        build_signal_mount(dataclasses.replace(spec, mount="balloon"), base, heads)


def test_preview_shows_the_lit_lamp():
    spec = SignalHeadSpec(visor="none", backplate=False)
    size = (120, 240)
    images = {state: np.asarray(render_signal_preview(spec, state, size=size), dtype=np.float32) for state in ("red", "yellow", "green", "off")}
    assert images["red"].shape == (240, 120, 4)
    ys, xs = np.nonzero(np.abs(images["red"] - images["off"]).sum(axis=2) > 80)
    gy, _ = np.nonzero(np.abs(images["green"] - images["off"]).sum(axis=2) > 80)
    yy, _ = np.nonzero(np.abs(images["yellow"] - images["off"]).sum(axis=2) > 80)
    assert ys.mean() < yy.mean() < gy.mean()  # red on top, green at the bottom
    assert render_signal_preview(spec, "red", size=size).tobytes() == render_signal_preview(spec, "red", size=size).tobytes()

    wide = dataclasses.replace(spec, orientation="horizontal")
    red = np.asarray(render_signal_preview(wide, "red", size=(240, 120)), dtype=np.float32)
    off = np.asarray(render_signal_preview(wide, "off", size=(240, 120)), dtype=np.float32)
    _, xs = np.nonzero(np.abs(red - off).sum(axis=2) > 80)
    assert xs.mean() < 100  # red on the left
