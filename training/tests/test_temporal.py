import pytest

torch = pytest.importorskip("torch")

from training.temporal import LaneMemory, N, STATIONS, advance, changes, sample


def test_motion_sign_scale_and_nonuniform_interpolation():
    state = torch.tensor([[.2, 0., .3], [.4, 0., .9]])
    ds, angle = advance(state)
    torch.testing.assert_close(ds, torch.tensor([.9]))
    torch.testing.assert_close(angle, torch.tensor([.02]))
    s = torch.tensor(STATIONS, dtype=torch.float32)
    lines = torch.stack((.1 * s, 2. - .1 * s))
    result = sample(lines, s + ds, s)
    torch.testing.assert_close(result, lines + torch.tensor([[.09], [-.09]]))


def test_matching_residuals_ignore_vehicle_motion_and_mask_gaps():
    s = torch.tensor(STATIONS, dtype=torch.float32)
    truth = torch.randn(3, 3, N)
    residual = (s[None, None] + torch.arange(3.)[:, None, None]) / 10
    truth[0, 0, 3] = torch.nan
    truth[2, 1, 0] = torch.nan
    delta = changes(truth + residual, truth, torch.ones(2), s)
    assert delta.isnan().sum() == 3
    assert delta[0, 0, 2:4].isnan().all()
    torch.testing.assert_close(delta.nan_to_num(), torch.zeros_like(delta), atol=1e-5, rtol=0)
    # A frozen line gets penalized while the actual lane moves.
    assert changes(torch.zeros_like(truth), truth, torch.ones(2), s).abs().nanmean() > .1


@pytest.mark.parametrize("mode", ["aligned", "average", "pose"])
def test_stream_matches_drive_and_has_no_future_or_cross_reset_leakage(mode):
    memory = LaneMemory(mode)
    pred = torch.randn(2, 17, 2 + 3 * N)
    sensors = torch.randn(2, 17, 3) * .1
    sensors[..., 0] = .4
    window = memory.windows(pred, sensors)
    expected = memory.combine(memory.project(window), window[..., -1] > 0)
    past = torch.zeros(2, memory.width)
    outputs = []
    for tick in range(pred.shape[1]):
        out, past = memory(pred[:, tick], sensors[:, tick], past)
        outputs.append(out)
    actual = torch.stack(outputs, dim=1)
    torch.testing.assert_close(actual[..., :2], pred[..., :2])
    torch.testing.assert_close(actual[..., 2:], expected.flatten(-2))
    torch.testing.assert_close(actual[:, 0], pred[:, 0])
    fresh, _ = memory(pred[:, -1], sensors[:, -1], torch.zeros_like(past))
    torch.testing.assert_close(fresh, pred[:, -1])


def test_pose_mode_tracks_instantaneous_offset_and_heading_changes():
    memory = LaneMemory("pose")
    state = torch.zeros(1, 3)
    past = torch.zeros(1, memory.width)
    s = memory.stations
    shape = .002 * s.square() + torch.tensor([0., -1.6, 1.6])[:, None]
    for offset, angle in [(0., 0.), (1., .05), (-.5, -.02)]:
        line = shape + offset + angle * s
        pred = torch.cat((torch.tensor([offset, 10 * angle]), line.flatten()))[None]
        output, past = memory(pred, state, past)
        torch.testing.assert_close(output, pred)


def test_projected_history_advances_the_station_and_turns_in_the_correct_direction():
    memory = LaneMemory("aligned")
    # Each tick covers 1 m, rotating right by 0.01 radians. Check two old observations.
    state = torch.tensor([[1 / 3, 0., .3]]).expand(3, -1)
    pred = torch.zeros(3, 2 + 3 * N)
    pred[:, 2:] = .2 * memory.stations.repeat(3)
    projected = memory.project(memory.windows(pred, state))[-1]
    for i in range(3):
        expected = .2 * (memory.stations + i) - .01 * i * (memory.stations + .5 * i)
        torch.testing.assert_close(projected[i, 0], expected)
