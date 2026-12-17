"""Always-on debug sessions: every drive recorded so it can be replayed exactly, and marks.

A session is one run of the game, in ``debug/sessions/<started>/``::

    session.json              when, the code (commit, and code.diff if changed), the drives
    code.diff                 uncommitted changes to the code, if any
    drive-01/drive.json       seed, settings, how it started and ended, its marks
    drive-01/inputs.jsonl     one line per frame: steps run, the driver's inputs, keys
    drive-01/events.jsonl     what the driving did: line moves and why, giving way, stops, crashes
    drive-01/mark-01.json     a mark: the moment's state, what was about, the last seconds
    drive-01/mark-01.png      and the picture on screen

The simulation is deterministic given the seed and, frame by frame, how many
fixed steps ran and what the driver did; ``inputs.jsonl`` keeps exactly that,
so ``tools/replay.py`` drives the same drive again (headless or in a window),
to a mark or a few seconds short of it.  The same :class:`DriveTrace` watches
the replay, so its events can be had again in full detail.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from collections import deque
from dataclasses import fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SESSIONS = ROOT / "debug" / "sessions"
KEEP_SESSIONS = 30            # older sessions are removed as new ones start
CHECKPOINT_FRAMES = 60        # the car's place is kept every this many frames, to check a replay
RING_SECONDS = 10.0           # how much recent history a mark keeps
RING_HZ = 10.0
NEARBY_M = 80.0

KIND_NAMES = {4: "vehicle", 5: "person", 6: "cyclist", 7: "thing", 9: "animal"}


def replay_keys() -> Dict[int, str]:
    """Keys that change the simulation itself (not the view), which a replay presses again."""
    import pygame

    keys = {pygame.K_t: "t", pygame.K_q: "q", pygame.K_e: "e"}
    for i in range(6):
        keys[pygame.K_1 + i] = str(i + 1)
    return keys


def _num(x, digits: int = 3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else round(v, digits)


def _plain(obj) -> Optional[dict]:
    """The simple fields of a dataclass (a lane move, a nudge, a lead), rounded."""
    if obj is None:
        return None
    out = {}
    items = ((f.name, getattr(obj, f.name)) for f in fields(obj)) if is_dataclass(obj) else vars(obj).items()
    for k, v in items:
        if isinstance(v, bool) or isinstance(v, str):
            out[k] = v
        elif isinstance(v, (int, float, np.floating, np.integer)):
            out[k] = _num(v)
    return out


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


# ----------------------------------------------------------------------
# Watching a drive


class DriveTrace:
    """Notices what the driving does, frame by frame, as events; keeps the last seconds for marks.

    Call :meth:`after_step` after each ``env.step``.  It only reads the
    environment, so a replay watched by it drives exactly as the game did.
    """

    def __init__(self) -> None:
        self.frame = 0
        self.ring: deque = deque(maxlen=int(RING_SECONDS * RING_HZ) + 1)
        self.recent: deque = deque(maxlen=40)
        self._next_sample = 0.0
        self._last: Dict[str, Any] = {}

    # -- what is where -------------------------------------------------
    @staticmethod
    def where(env) -> dict:
        planner = env._planner
        proj = planner._last_projection
        return {
            "t": _num(env.time, 3),
            "d_m": _num(env.distance_m, 2),
            "s": _num(proj[0], 2) if proj else None,
        }

    @staticmethod
    def nearby(env, radius: float = NEARBY_M) -> List[dict]:
        """Every road user within ``radius``, in the car's frame (true places, not what the driver knows)."""
        from .carmodel import mount_pose
        from .truth import boxes_of

        boxes = boxes_of(env)
        if boxes is None or env.car is None or not len(boxes["x"]):
            return []
        pos, fwd, right, _ = mount_pose(env.car, "radar")
        f = np.array([fwd[0], fwd[2]], dtype=float)
        r = np.array([right[0], right[2]], dtype=float)
        f /= max(np.linalg.norm(f), 1e-9)
        r /= max(np.linalg.norm(r), 1e-9)
        rel = np.column_stack([boxes["x"] - pos[0], boxes["z"] - pos[2]])
        dist = np.hypot(rel[:, 0], rel[:, 1])
        vel = np.column_stack([boxes["vx"], boxes["vz"]])
        car_yaw = math.atan2(f[0], f[1])
        out = []
        for i in np.argsort(dist):
            if dist[i] > radius:
                break
            out.append({
                "uid": int(boxes["uid"][i]),
                "kind": KIND_NAMES.get(int(boxes["klass"][i]), str(int(boxes["klass"][i]))),
                "dist": _num(dist[i], 1),
                "ahead": _num(rel[i] @ f, 1),
                "left": _num(-(rel[i] @ r), 1),
                "speed_along": _num(vel[i] @ f, 1),
                "speed_left": _num(-(vel[i] @ r), 1),
                "heading_deg": _num(math.degrees((float(boxes["yaw"][i]) - car_yaw + math.pi) % (2 * math.pi) - math.pi), 0),
                "x": _num(boxes["x"][i], 2),
                "z": _num(boxes["z"][i], 2),
            })
        return out

    @staticmethod
    def _avoid_users(env) -> List[dict]:
        """The road users the controller weighed for moving the line, nearest first."""
        c = env._controller
        users = getattr(c, "_avoid_users", None)
        if users is None or not len(users.uid):
            return []
        order = np.argsort(users.ahead)[:6]
        return [{"uid": int(users.uid[i]), "kind": KIND_NAMES.get(int(users.kind[i]), str(int(users.kind[i]))),
                 "ahead": _num(users.ahead[i], 1), "beside": _num(users.beside[i], 2),
                 "speed": _num(users.speed[i], 1), "cross": _num(users.cross[i], 1)} for i in order]

    @staticmethod
    def controller_state(env) -> dict:
        c = env._controller
        out: Dict[str, Any] = {"name": getattr(c, "name", None), "enabled": bool(getattr(c, "enabled", False))}
        decider = getattr(c, "decider", None)
        if decider is not None:
            out["decider"] = decider.reason
            out["weighed"] = int(decider.weighed)
            out["line_moved"] = None if decider.nudge is None else _num(decider.nudge.offset, 2)
            turns = getattr(c, "turns", None)
            out["waiting_turn_for"] = sorted(turns.waiting) if turns is not None else []
        lead = getattr(c, "lead", None)
        out["lead"] = None if lead is None else {
            "kind": KIND_NAMES.get(int(lead.kind), str(lead.kind)), "distance": _num(lead.distance, 1),
            "speed": _num(lead.speed, 1), "closing": _num(lead.closing, 1)}
        return out

    @staticmethod
    def planner_state(env) -> dict:
        p = env._planner
        proj = p._last_projection
        s = float(proj[0]) if proj else 0.0
        status = p.speed.status
        ahead = []
        if proj:
            for d in (0, 5, 10, 20, 30, 45, 60, 80):
                ahead.append([d, _num(p.merge_at(s + d)[0] + p.line_shift, 2)])
        stops = [{"kind": st.kind, "ahead_m": _num(st.s - s, 1), "cleared": st.cleared, "ran": st.ran}
                 for st in p.stops if not st.cleared][:3]
        return {
            "s": _num(s, 2),
            "lateral_error": _num(proj[1], 2) if proj else None,
            "line_offset_ahead": ahead,         # [metres ahead, metres left of the road's line]
            "nudge": _plain(p.nudge),
            "room": _plain(p.room),
            "lane_move": _plain(p.lane_move),
            "line_shift": _num(p.line_shift, 2),
            "speed_limit": _num(p._speed_limit_at(s), 1) if proj else None,
            "stop_distance": _num(status.stop_distance, 1),
            "stop_kind": status.stop_kind or "",
            "signal": status.signal_state or "",
            "giving_way_to": sorted(str(k) for k in p.speed.hazards),
            "stops_ahead": stops,
        }

    @staticmethod
    def car_state(env) -> dict:
        car = env.car
        pos = np.asarray(car.body.pos, dtype=float)
        vel = np.asarray(car.body.vel, dtype=float)
        cmd = env._last_driver_command
        return {
            "pos": [_num(v, 3) for v in pos],
            "speed_mps": _num(np.linalg.norm(vel), 2),
            "steer": _num(cmd.steer, 3), "throttle": _num(cmd.throttle, 3), "brake": _num(cmd.brake, 3),
            "reverse": bool(getattr(car, "in_reverse", False)),
        }

    # -- frame by frame ----------------------------------------------
    def _emit(self, env, kind: str, /, **data) -> dict:
        # ``kind`` is positional only: an event may carry a "kind" of its own (a stop's, say).
        event = {"frame": self.frame, **self.where(env), "type": kind, **data}
        self.recent.append(event)
        return event

    def after_step(self, env, info: Optional[dict] = None) -> List[dict]:
        """Events this frame brought; also samples the history kept for marks."""
        self.frame += 1
        info = info or {}
        events: List[dict] = []
        last = self._last
        c = env._controller
        p = env._planner
        enabled = bool(c is not None and getattr(c, "enabled", False))
        if enabled != last.get("enabled", False):
            events.append(self._emit(env, "autosteer", on=enabled, controller=getattr(c, "name", None)))
        # The driving line moved sideways: going round, making room, changing lanes.
        for attr, what in (("nudge", "go round"), ("room", "make room"), ("lane_move", "lane move")):
            obj = getattr(p, attr)
            if id(obj) != last.get(attr) or (obj is None) != (last.get(attr) is None):
                if obj is None and last.get(attr) is not None:
                    events.append(self._emit(env, "line_move_end", what=what))
                elif obj is not None:
                    events.append(self._emit(env, "line_move", what=what, move=_plain(obj),
                                             reason=self.controller_state(env), weighed=self._avoid_users(env)))
            last[attr] = None if obj is None else id(obj)
        # The line drawn afresh from under the car while the controller followed it.
        merge = id(p._merge) if p._merge is not None else None
        if enabled and last.get("enabled") and merge != last.get("merge") and merge is not None:
            proj = p._last_projection
            events.append(self._emit(env, "line_redrawn", lateral_error=_num(proj[1], 2) if proj else None))
        last["merge"] = merge
        last["enabled"] = enabled
        if c is not None:
            for part in ("decider",):
                reason = getattr(getattr(c, part, None), "reason", "")
                if reason != last.get(part, ""):
                    events.append(self._emit(env, "reason", who=part, reason=reason, weighed=self._avoid_users(env)))
                last[part] = reason
            lead = getattr(c, "lead", None)
            had = last.get("lead")
            now = None if lead is None else KIND_NAMES.get(int(lead.kind), str(lead.kind))
            if now != had:
                events.append(self._emit(env, "lead", lead=self.controller_state(env)["lead"]))
            last["lead"] = now
        giving = tuple(sorted(str(k) for k in p.speed.hazards))
        if giving != last.get("giving", ()):
            events.append(self._emit(env, "give_way", to=list(giving), nearby=self.nearby(env, 40.0)[:6]))
        last["giving"] = giving
        for i, st in enumerate(p.stops):
            state = (st.arrived_at is not None, st.cleared, st.ran)
            before = last.get(("stop", i), (False, False, False))
            if state != before:
                signal = st.state_fn(env.time) if st.state_fn is not None else ""
                what = "ran" if st.ran and not before[2] else "cleared" if st.cleared and not before[1] else "arrived"
                events.append(self._emit(env, "stop", what=what, kind=st.kind, signal=signal))
            last[("stop", i)] = state
        if info.get("crash"):
            events.append(self._emit(env, "crash", crash={k: (v if isinstance(v, (str, bool)) else _num(v))
                                                          for k, v in info["crash"].items()
                                                          if isinstance(v, (str, bool, int, float))},
                                     nearby=self.nearby(env, 15.0)))
        for strike in info.get("struck") or ():
            events.append(self._emit(env, "struck", struck={k: (v if isinstance(v, str) else _num(v))
                                                            for k, v in strike.items() if isinstance(v, (str, int, float))}))
        for ran in info.get("violations") or ():
            events.append(self._emit(env, "violation", violation={k: (v if isinstance(v, (str, bool)) else _num(v))
                                                                  for k, v in ran.items()}))
        if info.get("realtime_steps_dropped"):
            events.append(self._emit(env, "hitch", dropped_steps=int(info["realtime_steps_dropped"])))
        if env.time >= self._next_sample:
            self._next_sample = env.time + 1.0 / RING_HZ
            ctrl = self.controller_state(env)
            plan = self.planner_state(env)
            self.ring.append({**self.where(env), "frame": self.frame, "car": self.car_state(env),
                              "line_offset_ahead": plan["line_offset_ahead"], "lateral_error": plan["lateral_error"],
                              "stop_distance": plan["stop_distance"], "signal": plan["signal"],
                              "lead": ctrl.get("lead"), "decider": ctrl.get("decider")})
        return events

    def snapshot(self, env) -> dict:
        """Everything about this moment, for a mark."""
        return {
            **self.where(env),
            "frame": self.frame,
            "d_mi": _num(env.distance_m / 1609.344, 3),
            "car": self.car_state(env),
            "controller": self.controller_state(env),
            "planner": self.planner_state(env),
            "weighed": self._avoid_users(env),
            "nearby": self.nearby(env),
            "recent_events": list(self.recent),
            "history": list(self.ring),
        }


# ----------------------------------------------------------------------
# Writing it down


class Drive:
    """One drive's files: its inputs frame by frame, its events and its marks."""

    def __init__(self, session: "Session", index: int, env, seed: int, autosteer: bool,
                 controller: str) -> None:
        self.session = session
        self.index = index
        self.dir = session.dir / f"drive-{index:02d}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trace = DriveTrace()
        self.frames = 0
        self.marks: List[dict] = []
        self.info: Dict[str, Any] = {
            "drive": index,
            "seed": int(seed),
            "cfg": {k: v for k, v in env.cfg.items() if isinstance(v, (str, int, float, bool)) or v is None},
            "dt": env.dt,
            # A drive begun with auto-steer already on (R with it on) starts it
            # differently from one where it is pressed later; a replay does the same.
            "autosteer_at_start": bool(autosteer),
            "controller": controller,
            "manual_override_absolute": bool(getattr(env, "manual_override_absolute", False)),
            "replayable": True,
            "started": datetime.now().isoformat(timespec="seconds"),
            "marks": self.marks,
        }
        self._inputs = open(self.dir / "inputs.jsonl", "w", buffering=1)
        self._events = open(self.dir / "events.jsonl", "w", buffering=1)
        self._keys = replay_keys()
        self.ended = False
        self._write_info()

    def _write_info(self) -> None:
        (self.dir / "drive.json").write_text(json.dumps(self.info, indent=1))

    def not_replayable(self, why: str) -> None:
        if self.info["replayable"]:
            self.info["replayable"] = False
            self.info["not_replayable_because"] = why
            self._write_info()

    def frame(self, env, info: Optional[dict], command, events=(), actions=()) -> None:
        """Record one ``env.step``: call it just after, with what was passed in and done before it."""
        import pygame

        self.frames += 1
        keys = [self._keys[e.key] for e in events
                if getattr(e, "type", None) == pygame.KEYDOWN and getattr(e, "key", None) in self._keys]
        row: list = [int(getattr(env, "last_step_count", 1)), float(command.steer), float(command.throttle),
                     float(command.brake)]
        extra: Dict[str, Any] = {}
        if keys:
            extra["keys"] = keys
        if actions:
            extra["actions"] = list(actions)
        if self.frames % CHECKPOINT_FRAMES == 0:
            extra["check"] = [float(v) for v in env.car.body.pos] + [float(env.time)]
        if extra:
            row.append(extra)
        self._inputs.write(json.dumps(row, separators=(",", ":")) + "\n")
        for event in self.trace.after_step(env, info):
            self._events.write(json.dumps(event, separators=(",", ":")) + "\n")

    def mark(self, env, note: str, picture=None) -> dict:
        """Keep this moment.  ``picture`` is a pygame surface of the screen."""
        n = len(self.session.all_marks()) + 1
        snap = self.trace.snapshot(env)
        record = {"mark": n, "drive": self.index, "seed": self.info["seed"], "note": note,
                  "wall_time": datetime.now().isoformat(timespec="seconds"), **snap}
        name = f"mark-{n:02d}"
        if picture is not None:
            import pygame

            pygame.image.save(picture, str(self.dir / f"{name}.png"))
            record["picture"] = f"{name}.png"
        (self.dir / f"{name}.json").write_text(json.dumps(record, indent=1))
        self.marks.append({"mark": n, "note": note, "t": snap["t"], "frame": snap["frame"],
                           "d_mi": snap["d_mi"], "file": f"{name}.json"})
        self._events.write(json.dumps({"frame": snap["frame"], "t": snap["t"], "type": "mark", "mark": n,
                                       "note": note}) + "\n")
        self._write_info()
        self.session.write()
        return record

    def end(self, env, reason: str) -> None:
        if self.ended:
            return
        self.ended = True
        self.info.update({
            "ended": datetime.now().isoformat(timespec="seconds"),
            "end_reason": reason,
            "frames": self.frames,
            "sim_time_s": _num(env.time, 2),
            "distance_mi": _num(env.distance_m / 1609.344, 3),
            "end_pos": [_num(v, 3) for v in env.car.body.pos] if env.car is not None else None,
        })
        self._inputs.close()
        self._events.close()
        self._write_info()
        self.session.write()


class Session:
    """One run of the game: its drives, in a folder of their own."""

    def __init__(self) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir = SESSIONS / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self.drives: List[Drive] = []
        self.started = time.time()
        self.closed = False
        diff = _git("diff", "HEAD")
        if diff:
            (self.dir / "code.diff").write_text(diff)
        self.info = {
            "started": datetime.now().isoformat(timespec="seconds"),
            "commit": _git("rev-parse", "HEAD").strip(),
            "code_changed": bool(diff),
            "replay": "python -m tools.replay --session " + self.dir.name,
        }
        prune(KEEP_SESSIONS, keep=self.dir)
        self.write()

    def new_drive(self, env, seed: int, autosteer: bool = False, controller: str = "pid") -> Drive:
        drive = Drive(self, len(self.drives) + 1, env, seed, autosteer, controller)
        self.drives.append(drive)
        self.write()
        return drive

    def all_marks(self) -> List[dict]:
        return [m for d in self.drives for m in d.marks]

    def write(self) -> None:
        data = dict(self.info)
        data["drives"] = [{k: d.info.get(k) for k in ("drive", "seed", "end_reason", "sim_time_s", "distance_mi",
                                                      "replayable", "marks")} for d in self.drives]
        (self.dir / "session.json").write_text(json.dumps(data, indent=1))

    def summary(self) -> str:
        """A few lines to paste to whoever looks into it."""
        lines = [f"Debug session: {self.dir}"]
        for d in self.drives:
            i = d.info
            mins = (i.get("sim_time_s") or 0.0) / 60.0
            lines.append(f"  drive {d.index}: seed {i['seed']}, {mins:.1f} min, {i.get('distance_mi') or 0:.2f} mi, "
                         f"{len(d.marks)} mark(s), ended: {i.get('end_reason', '?')}"
                         + ("" if i["replayable"] else f" (not replayable: {i.get('not_replayable_because')})"))
            for m in d.marks:
                note = f' "{m["note"]}"' if m["note"] else ""
                lines.append(f"    mark {m['mark']}: {m['d_mi']:.2f} mi, {m['t']:.1f} s{note}")
        n = len(self.all_marks())
        lines.append(f"  {n} mark(s). Replay one: python -m tools.replay --session {self.dir.name} --mark N")
        return "\n".join(lines)


def sessions() -> List[Path]:
    """Every session folder, oldest first."""
    if not SESSIONS.is_dir():
        return []
    return sorted(p for p in SESSIONS.iterdir() if p.is_dir() and (p / "session.json").exists())


def prune(count: int, keep: Optional[Path] = None) -> List[Path]:
    """Remove all but the newest ``count`` sessions (never ``keep``); returns those removed."""
    gone = []
    for path in sessions()[:-count] if count > 0 else sessions():
        if keep is not None and path.resolve() == Path(keep).resolve():
            continue
        shutil.rmtree(path, ignore_errors=True)
        gone.append(path)
    return gone
