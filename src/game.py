# game.py
"""Minimal entry point demonstrating the :class:`Environment` API.

This script mirrors the behaviour of the old ``game.py`` but delegates the
heavy lifting to :class:`environment.Environment`.  When run it opens a pygame
window and allows manual control of the car using the existing ``get_controls``
helper.  The script is intentionally small – all simulation details live in
``environment.py``.
"""

import argparse
import atexit
import os
import secrets
import threading
import time

from src import one_thread  # noqa: F401  (before numpy)

import numpy as np
import pygame

from src import splash
from src.controllers.pid import PIDDriveController
from src.sim.control_api import DriverCommand
from src.sim.debug_session import Session
from src.sim.pause import ENDED_ACTIONS
from src.sim.controls import (
    get_controls,
    reset_steering,
    has_joystick,
    STEER_MAX,
    ACCEL_MAX,
    BRAKE_MAX,
)

DEFAULT_GAME_ENV_CFG = {
    "render_fps": 60,
    "physics_hz": 300,
    # Other road users: anything from empty roads to a busy town, well or badly driven.
    "traffic": "random",
}


class SeedClick:
    """The seed on the pause screen: a hand over it, and a click copies it, saying "Copied"."""

    SHOW = 1.5          # s the word stays

    def __init__(self) -> None:
        self.until = 0.0

    def handle(self, env, event) -> bool:
        """Look at one event; True if it was a click that copied the seed."""
        rect = (getattr(env, "pause_rows", None) or {}).get("Seed")
        if rect is None or event.type not in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            return False
        over = rect.inflate(8, 4).collidepoint(event.pos)
        if event.type == pygame.MOUSEMOTION:
            _cursor(pygame.SYSTEM_CURSOR_HAND if over else pygame.SYSTEM_CURSOR_ARROW)
            return False
        if event.button == 1 and over:
            from src.sim.window import copy_text

            if copy_text(str(env.cfg.get("seed"))):
                self.until = time.monotonic() + self.SHOW
                return True
        return False

    def notes(self):
        return {"Seed": "Copied"} if time.monotonic() < self.until else None

    def leave(self, env) -> None:
        """Back to driving: the card is gone, and so is what it had under the pointer."""
        self.until = 0.0
        env.pause_rows = {}
        _cursor(pygame.SYSTEM_CURSOR_ARROW)


def _cursor(kind) -> None:
    try:
        pygame.mouse.set_cursor(kind)
    except pygame.error:            # no pointer (offscreen and dummy displays)
        pass


def rebuild(env, seed: int) -> bool:
    """Build a new world from ``seed`` with the loading screen turning over the last scene.

    The world and its meshes are made on a background thread (they need no
    GPU) while the main thread draws the screen, then the renderer is started
    here, which is quick.  Returns False if the window was closed meanwhile.
    """
    from src.sim import loading

    size = (int(env.render_ctx.width), int(env.render_ctx.height))
    base = loading.backdrop(size, env.still_frame(), "Building a new world", f"Seed {seed}")
    result: dict = {}

    def build() -> None:
        try:
            env.cfg["seed"] = seed
            env.reset(seed=seed)
            env.prepare_renderer()
        except BaseException as error:           # raised again on the main thread
            result["error"] = error

    worker = threading.Thread(target=build, daemon=True)
    worker.start()
    screen = pygame.Surface(size, pygame.SRCALPHA)
    clock = pygame.time.Clock()
    start, closed = time.monotonic(), False
    shown = False
    while worker.is_alive():
        closed |= any(e.type == pygame.QUIT for e in pygame.event.get())
        turned = loading.draw_loading(screen, base, time.monotonic() - start, again=shown)
        env.show_picture(screen, changed=turned if shown else None)
        shown = True
        clock.tick(30)
    worker.join()
    if "error" in result:
        raise result["error"]
    pygame.event.clear(pygame.KEYDOWN)       # keys pressed while waiting do not drive the new world
    env.init_renderer()
    return not closed


MARK_ACTIONS = (("Enter", "Save"), ("Esc", "Cancel"))


def ask_mark_note(env, number: int, rows) -> tuple:
    """The mark's box: type a note (or none), Enter keeps the mark, Esc drops it.

    Returns ``(kept, note, quit)``; the scene stands still meanwhile.
    """
    from src.sim.pause import note_fits

    text = ""
    size = (int(env.width), int(env.height))
    pygame.key.start_text_input()
    pygame.event.clear(pygame.TEXTINPUT)      # the M that opened the box
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False, "", True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False, "", False
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    return True, text.strip(), False
                if event.key == pygame.K_BACKSPACE:
                    text = text[:-1]
            elif event.type == pygame.TEXTINPUT and note_fits(size, text + event.text + "_"):
                text += event.text                       # as much as fits in four lines
        env.show_paused(stats=[("Note", text + "_" if text else "_  (optional)"), *rows],
                        title=f"Mark {number}", actions=MARK_ACTIONS, typed="Note")
        clock.tick(30)


def choose_approach(env, previous=None):
    """Choose a route object on the frozen scene. Return (approach, quit)."""
    from src.sim.approach import Approach, targets

    options = targets(env.world) if env.world is not None and env.scenario is None else []
    where = env._planner._last_projection
    station = where[0] if where is not None else 0.
    index = next((i for i, item in enumerate(options) if item.station > station), 0)
    lead, speed, phase = 40, 0, 0
    if previous and previous.target in options:
        index = options.index(previous.target)
        lead, speed, phase = previous.lead, previous.speed, previous.phase
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None, True
            if event.type != pygame.KEYDOWN:
                continue
            key = event.key
            if key == pygame.K_ESCAPE or not options:
                return None, False
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return Approach(options[index], lead, speed, phase), False
            if key in (pygame.K_LEFT, pygame.K_RIGHT):
                index = (index + (1 if key == pygame.K_RIGHT else -1)) % len(options)
            elif key in (pygame.K_UP, pygame.K_DOWN):
                lead = min(200, max(5, lead + (5 if key == pygame.K_UP else -5)))
            elif key in (pygame.K_w, pygame.K_s):
                speed = min(30, max(0, speed + (1 if key == pygame.K_w else -1)))
            elif key in (pygame.K_a, pygame.K_d):
                phase = (phase + (1 if key == pygame.K_d else -1)) % 120
        if options:
            target = options[index]
            tag = f"  /  {target.turn}" if target.turn else ""
            clock_label = f"Start at {phase} s"
            if target.kind == "signal":
                light = next(s for s in env.world.route.stops if s["s"] == target.station and s["kind"] == "signal")
                if light.get("state_fn"):
                    clock_label += f"    {light['state_fn'](phase).title()}"
            rows = [("Left / Right", f"{index+1} of {len(options)}    {target.name}{tag}"),
                    ("Route position", f"{target.station:.0f} m"),
                    ("Up / Down", f"{min(lead, target.station):.0f} m before"),
                    ("W / S", f"{speed} m/s    ({speed * 2.237:.0f} mph)"),
                    ("A / D", clock_label),
                    ("Shift + J", "Repeat last approach")]
            actions = (("Esc", "Cancel"), ("Enter", "Jump"))
        else:
            rows = [("No targets", "Try a generated town route")]
            actions = (("Esc", "Back"),)
        env.show_paused(stats=rows, title="Jump to approach", actions=actions)
        clock.tick(30)


def new_seed() -> int:
    """A seed for a new drive: six digits, short enough to read off the pause screen."""
    return 100000 + secrets.randbelow(900000)


def _prefer_native_display() -> None:
    """Open the window natively under Wayland, on the GPU (see ``window.prefer_native_display``)."""
    from src.sim.window import prefer_native_display

    prefer_native_display()


def _start_openpilot():
    """Start openpilot and return the car's link to it, or None (with the reason
    printed) if it is not installed."""
    try:
        from src.openpilot_bridge import OpenpilotStack, OpenpilotStackController

        return OpenpilotStackController(OpenpilotStack(), follow_route=True)
    except (ImportError, OSError) as error:
        print(f"openpilot is not available: {error}")
        return None


def main(argv=None, *, driver=None, config=None) -> None:
    parser = argparse.ArgumentParser(description="Drive in SPINOUT.")
    parser.add_argument("--scenario", help="drive a scenario level instead of a random world "
                        "(cones, crossing or crowd; see src/sim/scenario.py)")
    parser.add_argument("--seed", type=int, help="drive the world with this seed again, first "
                        "(the pause screen shows each drive's seed; R then starts a new one)")
    parser.add_argument("--road", help="the road: asphalt, concrete, gravel, dirt_trail or gravel_trail "
                        "(a trail is a one-lane country road)")
    parser.add_argument("--ground", help="the ground: grass, sand, dirt or snow (snow puts snow on the roads)")
    parser.add_argument("--weather", choices=("dry", "wet"))
    parser.add_argument("--frozen", choices=("yes", "no"),
                        help="on snow: ice on the bridges and across the roads (left out, one world in five)")
    args = parser.parse_args(argv)
    env_cfg = {**DEFAULT_GAME_ENV_CFG, **(config or {})}
    if args.scenario:
        env_cfg["scenario"] = args.scenario
    for key, value in (("road_type", args.road), ("terrain", args.ground), ("weather", args.weather),
                       ("frozen", None if args.frozen is None else args.frozen == "yes")):
        if value is not None:
            env_cfg[key] = value
    # Every drive has a seed, which makes it again: the world, the traffic and the sky.
    env_cfg["seed"] = args.seed if args.seed is not None else new_seed()
    _prefer_native_display()
    pygame.init()
    screen = splash.open_window()
    pygame.display.set_caption("SPINOUT")

    # The loading screen plays while the world is built.
    env, obs = splash.run(screen, env_cfg=env_cfg)

    # A wheel or stick reports its real position; a keyboard ramps from zero.
    env.manual_override_absolute = has_joystick()

    # S hands the car over: the controller steers and follows the speed plan
    # (slowing for bends, stopping at signs and signals).  The pedals still
    # override it while pressed.
    #
    # O is the cruise button for openpilot (needs the openpilot checkout, see
    # src/openpilot_bridge).  The first press starts the whole of openpilot,
    # with its own window, and engages it once it is ready; after that O
    # engages and disengages it, as does the brake.  It sees the car as a
    # Toyota Corolla and steers and works the pedals over simulated CAN.
    # Q and E are the turn signal; while openpilot drives it is also put on
    # ahead of the route's turns, which is all openpilot learns of the route.
    builtin = PIDDriveController() if driver is None else driver
    openpilot = None
    controller = builtin
    env.attach_controller(controller)
    auto_steer_enabled = driver is not None
    if driver is not None:
        controller.enable()
        pygame.display.set_caption(f"SPINOUT — {driver.name}")
        preview = getattr(driver, "preview", None)
        env.hud_note(driver.name, "engaged" if preview is None else f"P  {preview.modes[0]}")
        print(f"{driver.name} engaged")

    # Every drive is recorded so it can be replayed exactly (tools/replay.py);
    # M marks a moment worth looking into.  The folder is printed on exit.
    session = Session()

    def start_recording(first: bool) -> None:
        nonlocal drive
        drive = session.new_drive(env, int(env.cfg["seed"]), autosteer=auto_steer_enabled and controller is builtin)
        drive.info["start"] = "first" if first else "restart"
        drive.info["surface_idx"] = int(getattr(env, "surface_idx", 0))
        if controller is not builtin:
            drive.not_replayable("driven by openpilot")
        elif driver is not None:
            drive.not_replayable(f"custom controller: {driver.name}")

    drive = None
    start_recording(True)

    def finish_recording() -> None:
        # Also on the way out after an error, so the drive up to it can be replayed.
        if session.closed:
            return
        session.closed = True
        env.stop_recording()
        drive.end(env, "quit")
        print(session.summary())

    atexit.register(finish_recording)

    done = False
    # Esc pauses: the scene freezes, dimmed, with the drive's stats over it.
    # Esc again exits, Enter starts the drive over, any other key drives on.
    # (In the free camera, Esc first goes back to the car.)  When a drive
    # ends the same screen shows, with Esc to exit and Enter to start over.
    paused = False
    clock = pygame.time.Clock()
    lever_held = 0.0            # how long the key that would change direction has been held at a standstill
    info: dict = {}
    start_over = (pygame.K_RETURN, pygame.K_KP_ENTER)
    seed_click = SeedClick()

    previous = None

    def jump(event):
        nonlocal previous, done, lever_held, paused, info
        if previous and getattr(event, "mod", 0) & pygame.KMOD_SHIFT:
            approach = previous
        else:
            approach, done = choose_approach(env, previous)
        env.resume()
        if approach is None:
            return False
        seed_click.leave(env)
        drive.end(env, "jump")
        approach.start(env)
        reset_steering()
        previous = approach
        lever_held = 0.
        paused = False
        info = {}
        start_recording(False)
        drive.info["approach"] = dict(station=approach.station, speed=approach.speed, phase=approach.phase)
        env.hud_note(approach.target.name, f"{approach.target.station - approach.station:.0f} m ahead")
        return True

    def restart() -> None:
        nonlocal previous, lever_held
        previous = None
        lever_held = 0.
        # Always a new one: a seed asked for (--seed) is the first drive's, not every drive's.
        seed = new_seed()
        drive.end(env, "restart")
        if not rebuild(env, seed):
            nonlocal done
            done = True
            return
        controller.attach(env)
        env.attach_controller(controller)
        if auto_steer_enabled:
            controller.reset()
        start_recording(False)

    while not done:
        events = pygame.event.get()
        actions: list = []          # what the game did to the car this frame, for the recording
        request = next((e for e in events if e.type == pygame.KEYDOWN and e.key == pygame.K_j), None)
        if request is not None and not any(e.type == pygame.QUIT for e in events):
            jump(request)
            continue
        if paused:
            for event in events:
                if event.type == pygame.QUIT:
                    done = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        done = True
                    else:
                        paused = False
                        seed_click.leave(env)
                        if event.key in start_over:
                            restart()
                        else:
                            env.resume()
                        break
                else:
                    seed_click.handle(env, event)
            if paused and not done:
                env.show_paused(notes=seed_click.notes())
                clock.tick(30)
            continue
        if any(e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE for e in events) and env.camera_mode != 3:
            paused = True
            events = [e for e in events if not (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE)]
        if any(e.type == pygame.KEYDOWN and e.key == pygame.K_r for e in events):
            # R: a new drive, as Enter on the pause screen (with a new seed, and the loading ring).
            restart()
            continue
        if any(e.type == pygame.KEYDOWN and e.key == pygame.K_m for e in events) and not paused:
            # M: mark this moment.  The state is kept as it stands; the box asks for a note.
            number = len(session.all_marks()) + 1
            picture = env.still_frame()
            rows = [("Seed", str(env.cfg.get("seed"))),
                    ("At", f"{env.distance_m / 1609.344:.2f} mi, {env.time:.1f} s")]
            kept, note, quit_now = ask_mark_note(env, number, rows)
            if kept:
                drive.mark(env, note, picture)
                env.hud_note("Marked", f"#{number}")
            done = done or quit_now
            env.resume()
            continue
        for event in events:
            if event.type == pygame.QUIT:
                done = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p and getattr(controller, "preview", None) is not None:
                    env.hud_note("P  Preview", controller.preview.cycle())
                elif event.key == pygame.K_o:
                    if openpilot is None:
                        openpilot = _start_openpilot()
                    if openpilot is not None:
                        drive.not_replayable("driven by openpilot")
                        if controller is not openpilot:
                            # The car stays connected to openpilot from here on;
                            # until it engages, whoever was driving drives.
                            driving = controller is builtin and auto_steer_enabled
                            controller = openpilot
                            env.attach_controller(controller)
                            controller.enable()
                            if driving:
                                # The built-in driver was driving: it goes on until openpilot is ready.
                                controller.stand_in(builtin)
                        auto_steer_enabled = controller.press_cruise()
                        env.hud_note("openpilot", "standing by" if not auto_steer_enabled
                                     else "engaged" if controller.cruise_active else "starting")
                    else:
                        env.hud_note("openpilot", "not available")
                elif event.key == pygame.K_s and not env.flying:     # (flying, S is backwards)
                    actions.append("s")
                    if controller is builtin:
                        auto_steer_enabled = controller.toggle()
                    else:
                        controller = builtin
                        env.attach_controller(controller)
                        controller.enable()
                        auto_steer_enabled = True
                    print(f"{controller.name} {'engaged' if auto_steer_enabled else 'disengaged'}")
                    env.hud_note("Auto-steer", "on" if auto_steer_enabled else "off")

        keys = pygame.key.get_pressed()
        steer, accel, brake, _ = get_controls(keys)
        if not has_joystick():
            # On a keyboard the down key is the brake until the car has stopped;
            # held a moment longer it puts the gearbox in reverse and is then the
            # accelerator, with the up key the brake, until the same is done the
            # other way.  The gearbox itself only changes direction at a standstill.
            car = env.car
            back = keys[pygame.K_UP] if car.in_reverse else keys[pygame.K_DOWN]
            other = keys[pygame.K_DOWN] if car.in_reverse else keys[pygame.K_UP]
            stopped = float(np.linalg.norm(car.body.vel)) < 0.3
            lever_held = lever_held + env.dt if (back and not other and stopped) else 0.0
            if lever_held > 0.35 and car.select_reverse(not car.in_reverse):
                lever_held = 0.0
                actions.append(["reverse", bool(car.in_reverse)])
            if car.in_reverse:
                accel, brake = (ACCEL_MAX if keys[pygame.K_DOWN] and not keys[pygame.K_UP] else 0,
                                BRAKE_MAX if keys[pygame.K_UP] and not keys[pygame.K_DOWN] else 0)
        command = DriverCommand(
            steer=steer / STEER_MAX,
            throttle=accel / ACCEL_MAX,
            brake=brake / BRAKE_MAX,
        )

        if paused:
            env.show_paused(notes=seed_click.notes())
            continue
        obs, reward, terminated, truncated, info = env.step(command, events)
        drive.frame(env, info, command, events, actions)
        if terminated or truncated:
            drive.end(env, str(info.get("reason") or "over"))
        if (terminated or truncated) and not done:
            # The drive is over: show how it went until Esc exits or Enter starts over.
            title = "Crashed" if info.get("reason") == "crash" else "Drive over"
            again = jumped = False
            while not done and not again and not jumped:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        done = True
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_j:
                        jumped = jump(event)
                        break
                    elif event.type == pygame.KEYDOWN and event.key in start_over:
                        again = True
                    else:
                        seed_click.handle(env, event)
                if not done and not again and not jumped:
                    env.show_paused(title=title, actions=ENDED_ACTIONS, alert=info.get("reason") == "crash",
                                    notes=seed_click.notes())
                    clock.tick(30)
            seed_click.leave(env)
            if jumped:
                continue
            if again:
                restart()
                continue

        if info.get("reset"):
            controller.attach(env)
            env.attach_controller(controller)
            if auto_steer_enabled:
                controller.reset()
            drive.end(env, "reset")
            start_recording(False)
            drive.not_replayable("started over from inside the environment")

    finish_recording()
    if openpilot is not None:
        openpilot.stack.close()
    print("episode_cost:", info.get("episode_cost"))
    print("reason:", info.get("reason"))
    crash = info.get("crash")
    if crash:
        print(f"crash: hit a {crash['kind']} at {crash['speed'] * 2.237:.0f} mph (penalty {crash['penalty']:.0f})")
    pygame.quit()


if __name__ == "__main__":
    main()
