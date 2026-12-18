"""Check ONNX steering direction and signed geometry on matched expert images."""

import json

import numpy as np

from .plan import ROAD_SCALE
from .recovery import BASE, drill
from .sim import model_controller, open_env, run_many
from .vision_trial import OUT


def summarize(delta):
    offset, heading, *curve = np.nanmean(abs(delta), axis=(0, 1))
    return dict(offset_m=float(offset), heading_deg=float(np.degrees(heading)),
                curvature_per_m=float(np.mean(curve)))


def predict(path, episodes):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    predictions = []
    for e in episodes:
        memory = np.zeros((1, session.get_inputs()[-1].shape[1]), dtype="f")
        rows = []
        for images, scalars in zip(e["images"][:10], e["x"][:10]):
            outputs = session.run(None, dict(road=images[0:1], wide=images[1:2],
                                             scalars=scalars[None], memory=memory))
            memory = outputs[1]
            rows.append([outputs[0][0, 0], *(outputs[4][0] if len(outputs) > 4 else [])])
        predictions.append(rows)
    return np.asarray(predictions)


def paired_views(seed):
    """Move right to left at a fixed station, speed, heading and simulation time."""
    from src.controllers.pid import PIDDriveController
    from src.sim.place import Spot, put

    env = open_env(seed, "country")
    expert = PIDDriveController()
    env.attach_controller(expert)
    expert.enable()
    while env.time < 4 - 1e-9:
        _, _, ended, truncated, _ = env.step(None, [])
        if ended or truncated:
            raise RuntimeError(f"Seed {seed} ended before placement")
    driver = model_controller(str(OUT / "tuned.onnx"))
    env.attach_controller(driver)
    driver.enable()
    pair = []
    for left in (-.75, .75):
        put(env, Spot(left, 0., 6.))
        _, inputs = driver.capture()
        if not np.isclose(env._planner._project(env.car.body.pos)[1], left, atol=.01):
            raise RuntimeError(f"Incorrect offset on seed {seed}")
        pair.append(inputs)
    return pair


def paired_check():
    pairs = run_many(paired_views, [(seed,) for seed in range(301, 313)], 4)
    results = {}
    for name in ("control", "geometry", "tuned"):
        driver = model_controller(str(OUT / f"{name}.onnx"))
        rows = []
        for pair in pairs:
            outputs = [driver.session.run(None, inputs) for inputs in pair]
            rows.append([[float(y[0][0, 0]), float(y[4][0, 0]) if driver.planning and len(y) > 4 else None]
                         for y in outputs])
        results[name] = rows
        if name != "control":
            delta = np.diff(np.asarray(rows), axis=1)[:, 0, 1]
            print(name, "median predicted offset change", np.median(delta), "correct sign", sum(delta > 0))
    (OUT / "paired.json").write_text(json.dumps(results, indent=2))


def check_first_second(checkpoints, folder=OUT):
    reserved = json.loads((OUT / "placements.json").read_text())[12:]
    jobs = [(BASE, row["seed"], [row["kind"]], True, True) for batch in reserved for row in batch if row["recovered"]]
    episodes = [batch[0]["episode"] for batch in run_many(drill, jobs, 4)]
    labels = np.stack([e["y"][:10] for e in episodes])
    geometry = labels[..., -len(ROAD_SCALE):]
    steering = labels[..., 0]
    strong = abs(steering) >= .5
    result = {"always_centered": summarize(geometry)}
    for name, checkpoint in checkpoints.items():
        pred = predict(checkpoint, episodes)
        output = dict(direction_agreement=int((steering[strong] * pred[..., 0][strong] > 0).sum()),
                      total=int(strong.sum()), lateral_accel_mae=float(abs(pred[..., 0] - steering).mean()))
        if pred.shape[-1] > 1:
            output.update(summarize(pred[..., 1:] - geometry))
        result[name] = output
    print(result)
    (folder / "first-second.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    check_first_second({name: OUT / f"{name}.onnx" for name in ("control", "geometry", "tuned")})
    paired_check()
