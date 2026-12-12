"""Drive the scenario levels with the built-in planner and score each.

    python -m tools.scenarios                 # every level, seed 0
    python -m tools.scenarios crowd --seeds 3 # one level, three crowds

A level is passed by reaching its finish in time without touching anyone or
anything, and without moving over onto someone the blind-spot monitor shows
beside.  ``closest`` is the nearest the car came to a person or a thing [m];
``squeezed`` the seconds spent moving over onto someone beside.
To watch the planner drive one, add ``--watch``; to drive it yourself (S hands
the car to the planner): ``python -m src.game --scenario crowd``.
"""

from __future__ import annotations

import argparse
import os
import time


def run(name: str, seed: int = 0, watch: bool = False) -> dict:
    """Drive level ``name``; its result.

    Headless and as fast as it computes, or with ``watch`` in a window, in real time.
    """
    if not watch:
        os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    from src.controllers.pid import PIDDriveController
    from src.sim.environment import Environment

    cfg = {"seed": seed, "scenario": name, "dt": 0.01, "substeps": 3, "realtime": watch}
    env = Environment(cfg, mode="eval" if watch else "train")
    env.reset(seed=seed)
    if watch:
        env.init_renderer()
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    scenario = env.scenario
    # The hardest braking, as the change of speed over a fifth of a second
    # (what a passenger feels, not the jolts of the suspension).
    # Measured over the time that really passed: in real time one step may
    # catch up several after a slow frame.
    times, speeds, hardest = [], [], 0.0
    while scenario.time < scenario.level.limit and env.crash is None:
        env.step(None, [])
        times.append(float(env.time))
        speeds.append(float(env._telemetry.state.v_ego))
        while len(times) > 2 and times[-1] - times[1] >= 0.2:
            times.pop(0)
            speeds.pop(0)
        if times[-1] - times[0] >= 0.2:
            hardest = max(hardest, (speeds[0] - speeds[-1]) / (times[-1] - times[0]))
        if scenario.result(env)["finished"]:
            break
    return {**scenario.result(env), "hardest_brake": round(hardest, 1)}


def main(argv=None) -> None:
    from src.sim.scenario import scenario_names

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", nargs="*", default=list(scenario_names()))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--watch", action="store_true", help="in a window, in real time")
    args = parser.parse_args(argv)
    print(f"{'level':10} {'seed':>4} {'passed':>6} {'time':>6} {'closest':>7} {'brake':>6} {'squeezed':>8}  crash")
    for name in args.levels:
        for seed in range(args.seeds):
            start = time.perf_counter()
            r = run(name, seed, watch=args.watch)
            print(f"{name:10} {seed:4d} {str(r['passed']):>6} {r['time']:6.1f} {r['closest']:7.2f} "
                  f"{r['hardest_brake']:6.1f} {r['squeezed']:8.1f}  {r['crash'] or '-'}   ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
