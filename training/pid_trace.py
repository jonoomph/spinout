"""Compare the learner and reference at identical poses, outside the control loop."""
import argparse
import csv

import numpy as np

from .pid_driver import LaneDriver
from .pid_plan import path
from .pid_trial import OUT, world
from .sim import _drive, run_many


def trace(seed, template, seconds):
    env = world(seed, template)
    rows = []

    class Probe(LaneDriver):
        def step(self, telemetry, manual):
            previous = self.current
            command = super().step(telemetry, manual)
            if self.current is not previous:
                row = dict(time=env.time, speed=telemetry.state.v_ego,
                           request=self.speed.last_request, throttle=command.throttle,
                           brake=command.brake, steer=command.steer, holding=self.speed.holding)
                for prefix, plan in (("", self.current), ("ref_", telemetry)):
                    t, f = plan.target, plan.future
                    xy = path(plan)
                    values = dict(target=t.speed, speed1=f.speed[10], speed3=f.speed[30],
                                  accel=t.long_accel, stop=t.stop_distance, offset=t.lateral_error,
                                  heading=t.heading_error, curvature=t.curvature,
                                  x3=xy[30, 0], y3=xy[30, 1])
                    for metres in (5, 10, 15):
                        values[f"right_{metres}m"] = np.interp(
                            metres, f.distance[:31], xy[:31, 1], right=np.nan)
                    row.update({prefix + k: v for k, v in values.items()})
                rows.append(row)
            return command

    env.attach_controller(Probe(OUT / "planner.onnx"))
    env._controller.enable()
    report = _drive(env, seconds, lambda: None)
    with (OUT / f"trace-{template}-{seed}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return seed, template, report["ended"], len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=40)
    args = parser.parse_args()
    print(run_many(trace, [(102, "country", args.seconds), (846829, "country", args.seconds),
                           (102, "town", args.seconds)], 3))
