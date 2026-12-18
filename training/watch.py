"""Watch an exported policy in SpinOut with the usual game controls."""

import argparse
from pathlib import Path

from src import game
from .sim import EMPTY, model_controller


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).parent / "runs/overnight-1218/round-28.onnx")
    parser.add_argument("--traffic", action="store_true", help="use the game's normal traffic and weather")
    args, game_args = parser.parse_known_args(argv)
    if "--help" in game_args or "-h" in game_args:
        parser.print_help()
        game.main(game_args)
        return
    if not args.checkpoint.is_file():
        parser.error(f"Missing local checkpoint {args.checkpoint}. Supply --checkpoint PATH.onnx")
    driver = model_controller(str(args.checkpoint), interactive=True)
    driver.name = args.checkpoint.stem
    game.main(game_args, driver=driver, config=None if args.traffic else EMPTY)


if __name__ == "__main__":
    main()
