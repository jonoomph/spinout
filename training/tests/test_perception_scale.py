import json

import pytest

from training.perception_roads import conditions, manifest


def test_count_only_distinct_completed_roads(tmp_path):
    road = dict(seed=31001, geometry="road", split="train")
    path = tmp_path / "roads.jsonl"
    path.write_text(json.dumps(road) + '\n{"rejected":"crash"}\n{"seed":')
    assert manifest(tmp_path) == [road]
    duplicate = dict(road, seed=41000, split="validation")
    path.write_text(json.dumps(road) + "\n" + json.dumps(duplicate) + "\n")
    with pytest.raises(ValueError, match="Repeated"):
        manifest(tmp_path)


def test_scene_variation_is_seeded():
    roads = [conditions(seed) for seed in range(31000, 31100)]
    assert roads == [conditions(seed) for seed in range(31000, 31100)]
    assert roads.count({}) == 50
    assert len({row.get("terrain") for row in roads}) == 5
    assert any(row.get("precipitation") == "rain" for row in roads)
    assert any(row.get("car_index") == 1 for row in roads)


def test_select_validation_minimum_and_stop_after_replay_plateau():
    pytest.importorskip("lightning")
    from training.perception_scale import best_checkpoint, plateau

    log = [dict(checkpoint=i, rounds=max(0, i - 1), train={"loss": 1 / (i + 1)},
                validation={"loss": loss}) for i, loss in enumerate([.6, .3, .4, .4, .5, .4])]
    assert best_checkpoint(log)["checkpoint"] == 1
    assert not plateau(log[:-1])
    assert plateau(log)
    log[-1]["validation"]["loss"] = .29
    assert not plateau(log)


def test_update_uses_both_views_and_keeps_statistics(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    from training.perception_scale import LaneReader, feature, update

    (tmp_path / "features").mkdir()
    model = LaneReader()
    start = model.reduce[0].weight.detach().clone()
    stats = model.reduce[1].running_mean.clone()
    opt = torch.optim.AdamW(model.parameters(), lr=.00025, weight_decay=0.)
    for seed in [1, 2]:
        target = torch.randn(3, 35)
        target[:, -1] = float("nan")
        torch.save(dict(maps=torch.randn(3, 640, 12, 32).half(), target=target), feature(tmp_path, seed))
    assert update(model, opt, tmp_path, [1, 2], "cpu", 2) == 2
    assert torch.equal(model.reduce[1].running_mean, stats)
    delta = model.reduce[0].weight.detach() - start
    assert all(x.abs().sum() > 0 for x in delta.chunk(2, 1))
