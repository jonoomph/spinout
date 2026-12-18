"""Watch an exported policy in SpinOut with the usual game controls."""

import argparse
from pathlib import Path

from src import game
from .sim import EMPTY, model_controller


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    runs = Path(__file__).parent / "runs"
    preview = runs / "plan-28/round-0.onnx"
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lane", choices=("country", "town"), help="run the no-navigation PID planner")
    parser.add_argument("--tracking", choices=("direct", "path", "both"), default="direct",
                        help="direct control, predicted path steering, or predicted path and speed")
    parser.add_argument("--traffic", action="store_true", help="use the game's normal traffic and weather")
    args, game_args = parser.parse_known_args(argv)
    if "--help" in game_args or "-h" in game_args:
        parser.print_help()
        game.main(game_args)
        return
    if args.checkpoint is None:
        if args.lane:
            distance = runs / "lane-pid/distance.onnx"
            args.checkpoint = distance if distance.is_file() else runs / "lane-pid/planner.onnx"
        else:
            args.checkpoint = preview if preview.is_file() else runs / "overnight-1218/round-28.onnx"
    if not args.checkpoint.is_file():
        parser.error(f"Missing local checkpoint {args.checkpoint}. Supply --checkpoint PATH.onnx")
    if args.lane:
        from .pid_driver import LaneDriver
        if args.tracking != "direct":
            parser.error("--lane already uses PID tracking")
        config = {} if args.traffic else dict(EMPTY)
        config.update(world=args.lane, stay_in_lane=True)
        game.main(game_args, driver=LaneDriver(args.checkpoint, interactive=True), config=config)
        return
    driver = model_controller(str(args.checkpoint), interactive=True, tracking=args.tracking)
    driver.name = f"{args.checkpoint.parent.name} / {args.checkpoint.stem} / {args.tracking}"
    game.main(game_args, driver=driver, config=None if args.traffic else EMPTY)


if __name__ == "__main__":
    main()
