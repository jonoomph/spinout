"""Replay a recorded drive exactly: to a mark, a few seconds short of it, headless or in a window.

The game records every drive (``src/sim/debug_session.py``); M in the game
marks a moment.  With no arguments this lists the latest session's marks.

    python -m tools.replay                                  # the latest session, its drives and marks
    python -m tools.replay --mark 2                         # mark 2 of the latest session, headless
    python -m tools.replay --mark 2 --rewind 8 --after 4    # from 8 s before it to 4 s after
    python -m tools.replay --mark 2 --shots                 # and pictures, with a contact sheet
    python -m tools.replay --mark 2 --watch                 # in a window, from 5 s before it
    python -m tools.replay --drive 1 --at 51.0              # a moment of a drive, without a mark
    python -m tools.replay --check                          # replay every drive, check it matches
    python -m tools.replay --prune 10                       # keep only the newest 10 sessions

``--session`` picks a session by folder name or path (default: the latest).

Headless, it writes ``replay-mark-NN/`` (or ``replay-drive-NN-tSSS/``) in the
drive's folder:

    report.txt        what happened over the stretch, and whether the replay matched
    events.jsonl      the driving's events over the stretch (line moves and why, ...)
    trace.jsonl       every frame: car, planner (line offsets ahead, nudges), controller, who it weighed
    frames/, sheet-N.jpg   with --shots

In the window: Space pauses, Right steps a frame while paused, Left goes back
5 s, Esc quits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import one_thread  # noqa: E402,F401  (before numpy)

import numpy as np  # noqa: E402

from src.sim import debug_session as ds  # noqa: E402

TOLERANCE_M = 1e-6


def find_session(name: Optional[str]) -> Path:
    if name:
        path = Path(name)
        if not path.is_dir():
            path = ds.SESSIONS / name
        if not (path / "session.json").exists():
            raise SystemExit(f"No session at {path}")
        return path
    found = ds.sessions()
    if not found:
        raise SystemExit(f"No sessions yet in {ds.SESSIONS}")
    return found[-1]


def load_drive(drive_dir: Path) -> dict:
    info = json.loads((drive_dir / "drive.json").read_text())
    rows = []
    with open(drive_dir / "inputs.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    info["inputs"] = rows
    return info


class Replayer:
    """Drives a recorded drive again, frame by frame, as the game did."""

    def __init__(self, drive_dir: Path, render: bool = False) -> None:
        self.dir = Path(drive_dir)
        self.info = load_drive(self.dir)
        self.render = render
        self.env = None
        self.frame = 0
        self.diverged_at: Optional[int] = None
        self.worst = 0.0
        self.trace = ds.DriveTrace()

    def start(self) -> None:
        """Build the world and hand over the car as the game did at the start of the drive."""
        import pygame

        from src.controllers.pid import PIDDriveController
        from src.sim.environment import Environment

        info = self.info
        cfg = dict(info["cfg"])
        if self.env is None:
            self.env = Environment(dict(cfg), mode="eval")
        env = self.env
        env.cfg.clear()
        env.cfg.update(cfg)
        env.manual_override_absolute = bool(info.get("manual_override_absolute", False))
        controller = PIDDriveController()
        self.controller = controller
        seed = int(info["seed"])
        if info.get("start", "first") == "first":
            # As the game's first drive: the world first, then the controller, standing by.
            env.reset(seed=seed)
            env.attach_controller(controller)
        else:
            # As R: the world rebuilt under the controller, on if it was on.
            env.attach_controller(controller)
            if info.get("autosteer_at_start"):
                controller.enable()
            env.reset(seed=seed)
            controller.attach(env)
            if info.get("autosteer_at_start"):
                controller.reset()
        if "approach" in info:
            env.restart_at(**info["approach"])
        env.surface_idx = int(info.get("surface_idx", getattr(env, "surface_idx", 0)))
        if self.render:
            env.prepare_renderer()
            env.init_renderer()
        self.frame = 0
        self.diverged_at = None
        self.worst = 0.0
        self.trace = ds.DriveTrace()
        names = {v: k for k, v in ds.replay_keys().items()}
        self._events = {name: pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode=name, scancode=0)
                        for name, key in names.items()}

    @property
    def frames(self) -> int:
        return len(self.info["inputs"])

    def step(self) -> List[dict]:
        """Replay one recorded frame; returns the driving's events from it."""
        from src.sim.control_api import DriverCommand

        env = self.env
        row = self.info["inputs"][self.frame]
        steps, steer, throttle, brake = row[:4]
        extra = row[4] if len(row) > 4 else {}
        for action in extra.get("actions", ()):
            if action == "s":
                self.controller.toggle()
            elif isinstance(action, list) and action[0] == "reverse":
                env.car.select_reverse(bool(action[1]))
        events = [self._events[k] for k in extra.get("keys", ())]
        _, _, _, _, info = env.step(DriverCommand(steer=steer, throttle=throttle, brake=brake), events, steps=steps)
        self.frame += 1
        check = extra.get("check")
        if check is not None:
            off = float(np.max(np.abs(np.asarray(env.car.body.pos, dtype=float) - np.asarray(check[:3]))))
            off = max(off, abs(float(env.time) - check[3]))
            self.worst = max(self.worst, off)
            if off > TOLERANCE_M and self.diverged_at is None:
                self.diverged_at = self.frame
        return self.trace.after_step(env, info)

    def frame_at(self, seconds: float) -> int:
        """The frame by whose end ``seconds`` of the drive have passed."""
        dt = float(self.info["dt"])
        total = 0
        for i, row in enumerate(self.info["inputs"]):
            total += int(row[0])
            if total * dt >= seconds - 1e-9:
                return i + 1
        return len(self.info["inputs"])

    def matched(self) -> str:
        if not self.info.get("replayable", True):
            return f"NOT REPLAYABLE: {self.info.get('not_replayable_because')}"
        if self.diverged_at is not None:
            return (f"DIVERGED by frame {self.diverged_at} (off by up to {self.worst:.3g} m): "
                    "the replay is not the drive as it was")
        return f"matches the recording (checked to frame {self.frame}, within {TOLERANCE_M:g} m)"


# ----------------------------------------------------------------------


def _offscreen() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def list_session(session: Path) -> None:
    data = json.loads((session / "session.json").read_text())
    print(f"Session {session}")
    print(f"  started {data.get('started')}, commit {data.get('commit', '')[:10]}"
          + (" (with uncommitted changes, see code.diff)" if data.get("code_changed") else ""))
    for d in data.get("drives", []):
        mins = (d.get("sim_time_s") or 0.0) / 60.0
        print(f"  drive {d['drive']}: seed {d['seed']}, {mins:.1f} min, {d.get('distance_mi') or 0:.2f} mi, "
              f"ended: {d.get('end_reason')}" + ("" if d.get("replayable", True) else "  [not replayable]"))
        for m in d.get("marks", []):
            note = f'  "{m["note"]}"' if m.get("note") else ""
            print(f"    mark {m['mark']}: {m['d_mi']:.2f} mi, {m['t']:.1f} s, frame {m['frame']}{note}")


def find_mark(session: Path, number: int) -> tuple:
    data = json.loads((session / "session.json").read_text())
    for d in data.get("drives", []):
        for m in d.get("marks", []):
            if m["mark"] == number:
                drive_dir = session / f"drive-{d['drive']:02d}"
                return drive_dir, json.loads((drive_dir / m["file"]).read_text())
    raise SystemExit(f"No mark {number} in {session}")


def headless(drive_dir: Path, end_frame: int, rewind: float, after: float, out: Path, shots: bool,
             mark: Optional[dict]) -> None:
    import pygame

    _offscreen()
    pygame.init()
    if shots:
        # As the game asks for: left to itself a window has 16 bits of depth, and its pictures
        # show flat things flickering through each other that the game does not.
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.set_mode((960, 540), pygame.OPENGL | pygame.DOUBLEBUF)
    rp = Replayer(drive_dir, render=shots)
    rp.start()
    dt = float(rp.info["dt"])
    t_mark = sum(int(r[0]) for r in rp.info["inputs"][:end_frame]) * dt
    first = rp.frame_at(max(t_mark - rewind, 0.0))
    last = min(rp.frame_at(t_mark + after), rp.frames)
    out.mkdir(parents=True, exist_ok=True)
    if shots:
        (out / "frames").mkdir(exist_ok=True)
    started = time.perf_counter()
    if shots:
        rp.env.skip_render = True
    while rp.frame < first:
        rp.step()
    if shots:
        rp.env.skip_render = False
    window_events: List[dict] = []
    next_shot = rp.env.time
    at_mark = None
    with open(out / "trace.jsonl", "w") as trace:
        while rp.frame < last:
            events = rp.step()
            window_events.extend(events)
            env = rp.env
            row = {"frame": rp.frame, **ds.DriveTrace.where(env), "car": ds.DriveTrace.car_state(env),
                   "planner": ds.DriveTrace.planner_state(env), "controller": ds.DriveTrace.controller_state(env),
                   "weighed": ds.DriveTrace._avoid_users(env)}
            trace.write(json.dumps(row, separators=(",", ":")) + "\n")
            if rp.frame == end_frame:
                at_mark = {"pos": [round(float(v), 3) for v in env.car.body.pos], "t": round(env.time, 3)}
            if shots and env.time >= next_shot - 1e-9:
                next_shot = env.time + 0.1
                picture = env.still_frame()
                if picture is not None:
                    pygame.image.save(picture, str(out / "frames" / f"{env.time:07.2f}.png"))
    with open(out / "events.jsonl", "w") as f:
        for e in window_events:
            f.write(json.dumps(e, separators=(",", ":")) + "\n")
    if shots:
        _sheets(out)
    lines = [f"Replay of {drive_dir} (seed {rp.info['seed']})",
             f"  frames {first}..{last} ({t_mark - rewind:.1f}..{t_mark + after:.1f} s); took {time.perf_counter() - started:.1f} s",
             f"  replay {rp.matched()}"]
    if mark is not None:
        lines.append(f"  mark {mark['mark']} at frame {mark['frame']}, {mark['t']} s, {mark['d_mi']} mi: "
                     f"\"{mark.get('note') or ''}\"")
        if at_mark is not None:
            same = np.allclose(at_mark["pos"], mark["car"]["pos"], atol=2e-3)
            lines.append(f"  car at the mark: {'as recorded' if same else 'NOT as recorded'} "
                         f"(replay {at_mark['pos']}, recorded {mark['car']['pos']})")
    lines.append("  events:")
    for e in window_events:
        detail = {k: v for k, v in e.items() if k not in ("frame", "t", "d_m", "s", "type", "nearby", "weighed")}
        lines.append(f"    {e['t']:7.2f} s  {e['type']:<14} {json.dumps(detail, separators=(',', ':'))[:220]}")
    lines.append(f"  files: {out}")
    report = "\n".join(lines)
    (out / "report.txt").write_text(report + "\n")
    print(report)


def _sheets(out: Path) -> None:
    from PIL import Image, ImageDraw

    files = sorted((out / "frames").glob("*.png"))
    for k in range(0, len(files), 16):
        sheet = Image.new("RGB", (4 * 480, 4 * 270))
        for j, f in enumerate(files[k:k + 16]):
            im = Image.open(f).convert("RGB").resize((480, 270))
            ImageDraw.Draw(im).text((6, 6), f.stem + " s", fill="yellow")
            sheet.paste(im, ((j % 4) * 480, (j // 4) * 270))
        sheet.save(out / f"sheet-{k // 16}.jpg", quality=80)


def watch(drive_dir: Path, start_seconds: float) -> None:
    """Play the drive in a window from ``start_seconds``, with pause, step and rewind."""
    import pygame

    from src import splash

    pygame.init()
    screen = splash.open_window((1280, 720))
    pygame.display.set_caption("SPINOUT replay")
    rp = Replayer(drive_dir, render=True)

    def go_to(seconds: float) -> None:
        rp.start()
        target = rp.frame_at(max(seconds, 0.0))
        rp.env.skip_render = True
        while rp.frame < target:
            rp.step()
        rp.env.skip_render = False
        rp.env.hud_note("Replay", f"{rp.env.time:.1f} s")

    go_to(start_seconds)
    paused, clock = False, pygame.time.Clock()
    anchor = time.perf_counter() - rp.env.time
    while rp.frame < rp.frames:
        step_once = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                print(rp.matched())
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                    rp.env.hud_note("Replay", "paused" if paused else "playing")
                elif event.key == pygame.K_RIGHT and paused:
                    step_once = True
                elif event.key == pygame.K_LEFT:
                    go_to(rp.env.time - 5.0)
                    anchor = time.perf_counter() - rp.env.time
        if paused and not step_once:
            rp.env.show_paused(title=f"Replay paused at {rp.env.time:.2f} s",
                               actions=(("Space", "Play"), ("Right", "Step"), ("Left", "Back 5 s"), ("Esc", "Quit")))
            clock.tick(30)
            anchor = time.perf_counter() - rp.env.time
            continue
        for event in rp.step():
            print(f"{event['t']:7.2f} s  {event['type']}: "
                  + json.dumps({k: v for k, v in event.items() if k in ("what", "reason", "who", "to", "kind", "on")}))
        wait = anchor + rp.env.time - time.perf_counter()
        if wait > 0 and not step_once:
            time.sleep(wait)
    print(rp.matched())
    _ = screen


def check_all(session: Path) -> int:
    _offscreen()
    import pygame

    pygame.init()
    bad = 0
    for drive_dir in sorted(session.glob("drive-*")):
        rp = Replayer(drive_dir)
        if not rp.info.get("replayable", True):
            print(f"{drive_dir.name}: {rp.matched()}")
            continue
        rp.start()
        while rp.frame < rp.frames:
            rp.step()
        print(f"{drive_dir.name}: seed {rp.info['seed']}, {rp.frames} frames: {rp.matched()}")
        bad += rp.diverged_at is not None
    return bad


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--session", help="session folder name or path (default: the latest)")
    parser.add_argument("--mark", type=int, help="replay to this mark")
    parser.add_argument("--drive", type=int, help="with --at: replay this drive")
    parser.add_argument("--at", type=float, help="with --drive: seconds into the drive")
    parser.add_argument("--rewind", type=float, default=5.0, help="start this many seconds before [s]")
    parser.add_argument("--after", type=float, default=3.0, help="carry on this long after [s]")
    parser.add_argument("--shots", action="store_true", help="also save pictures every 0.1 s and contact sheets")
    parser.add_argument("--watch", action="store_true", help="play it in a window instead")
    parser.add_argument("--check", action="store_true", help="replay every drive of the session and check it")
    parser.add_argument("--prune", type=int, help="keep only the newest N sessions")
    parser.add_argument("--out", type=Path, help="where to write (default: in the drive's folder)")
    args = parser.parse_args(argv)

    if args.prune is not None:
        gone = ds.prune(args.prune)
        print(f"Removed {len(gone)} session(s); {len(ds.sessions())} left in {ds.SESSIONS}")
        return
    session = find_session(args.session)
    if args.check:
        raise SystemExit(1 if check_all(session) else 0)
    mark = None
    if args.mark is not None:
        drive_dir, mark = find_mark(session, args.mark)
        end_frame = int(mark["frame"])
        name = f"replay-mark-{args.mark:02d}"
    elif args.drive is not None and args.at is not None:
        drive_dir = session / f"drive-{args.drive:02d}"
        end_frame = Replayer(drive_dir).frame_at(args.at)
        name = f"replay-drive-{args.drive:02d}-t{args.at:06.1f}"
    else:
        list_session(session)
        return
    if args.watch:
        dt = float(load_drive(drive_dir)["dt"])
        rows = load_drive(drive_dir)["inputs"][:end_frame]
        watch(drive_dir, sum(int(r[0]) for r in rows) * dt - args.rewind)
        return
    headless(drive_dir, end_frame, args.rewind, args.after, args.out or drive_dir / name, args.shots, mark)


if __name__ == "__main__":
    main()
