import json
import math

import pytest

from training.reproduce import REPLAY, clear_cache, new_run, road_sets


def test_run_isolation_and_cleanup(tmp_path):
    root = new_run(tmp_path, "first")
    model = root / "signals/perception/frame.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        new_run(tmp_path, "first")
    with pytest.raises(ValueError):
        new_run(tmp_path, "../first")
    raw = model.with_name("102.npz")
    raw.touch()
    (root / "features").mkdir()
    clear_cache(root)
    assert model.read_bytes() == b"keep"
    assert not raw.exists() and not (root / "features").exists()


def test_reference_schedule(tmp_path, monkeypatch):
    pytest.importorskip("lightning")
    from training import perception_scale as scale

    jobs = list(road_sets(False))
    assert len(set(seed for _, seed in jobs)) == len(jobs) == 474
    assert len(list(road_sets(True))) == 3
    seeds = [s for kind, s in jobs if kind == "train"]
    assert len(seeds) == 444 and 31050 not in seeds
    monkeypatch.setattr(scale, "split_seeds", lambda root, k: [s for kind, s in jobs if kind == k])
    monkeypatch.setattr(scale, "weights", lambda model, name, device: model)
    monkeypatch.setattr(scale, "update", lambda model, opt, root, group, device, repeats:
                        repeats * math.ceil(600 * len(group) / 96))
    monkeypatch.setattr(scale, "evaluate", lambda *args: {"mean": {"loss": 1.0}})
    (tmp_path / "encoded").touch()
    scale.train(tmp_path, "cpu", float("inf"), replay=REPLAY)
    records = [json.loads(s) for s in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["steps"] for r in records[-5:]] == [15544, 18356, 21168, 23980, 25728]
    assert records[-1]["checkpoint"] == 15
    assert records[-1]["lr"] == .000035
    assert json.loads((tmp_path / "best.json").read_text())["checkpoint"] == 0
