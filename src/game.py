# game.py
"""Minimal entry point demonstrating the :class:`Environment` API.

This script mirrors the behaviour of the old ``game.py`` but delegates the
heavy lifting to :class:`environment.Environment`.  When run it opens a pygame
window and allows manual control of the car using the existing ``get_controls``
helper.  The script is intentionally small – all simulation details live in
``environment.py``.
"""

import os

import pygame

from src import splash
from src.controllers.pid import PIDDriveController
from src.sim.control_api import DriverCommand
from src.sim.controls import (
    get_controls,
    has_joystick,
    STEER_MAX,
    ACCEL_MAX,
    BRAKE_MAX,
)

DEFAULT_GAME_ENV_CFG = {
    "render_fps": 60,
    "physics_hz": 300,
}


def _prefer_native_display() -> None:
    """Under Wayland, open the window natively rather than through XWayland.

    Through XWayland the window can be given a software OpenGL renderer
    (llvmpipe), which draws on the CPU at a few frames a second.  SDL falls
    back to X11 by itself where Wayland is not available.
    """
    if os.environ.get("SDL_VIDEODRIVER"):
        return
    if os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland":
        os.environ["SDL_VIDEODRIVER"] = "wayland,x11"


def _start_openpilot():
    """The openpilot driver, or None (with the reason printed) if it is not installed."""
    try:
        from src.openpilot_bridge import OpenpilotController

        return OpenpilotController(mode="full", wait=False)
    except Exception as error:  # no checkout, no model file, ...
        print(f"openpilot is not available: {error}")
        return None


def main() -> None:
    _prefer_native_display()
    pygame.init()
    display_info = pygame.display.Info()
    width, height = display_info.current_w, display_info.current_h
    screen = pygame.display.set_mode((width, height), pygame.DOUBLEBUF)
    pygame.display.set_caption("SPINOUT")

    # Show the animated splash screen while the environment initialises.
    env, obs = splash.run(screen, env_cfg=DEFAULT_GAME_ENV_CFG)

    # A wheel or stick reports its real position; a keyboard ramps from zero.
    env.manual_override_absolute = has_joystick()

    # S hands the car over: the controller steers and follows the speed plan
    # (slowing for bends, stopping at signs and signals).  The pedals still
    # override it while pressed.
    #
    # O hands it to openpilot instead: comma's driving model steers and works
    # the pedals from the car's two cameras (needs the openpilot checkout, see
    # src/openpilot_bridge).  O again, or S, takes it back.
    builtin = PIDDriveController()
    openpilot = None
    controller = builtin
    env.attach_controller(controller)
    auto_steer_enabled = False

    done = False
    info: dict = {}
    while not done:
        events = pygame.event.get()
        for event in events:
            if event.type == pygame.QUIT:
                done = True
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_s, pygame.K_o):
                    wanted = builtin
                    if event.key == pygame.K_o:
                        if openpilot is None:
                            openpilot = _start_openpilot()
                        wanted = openpilot or controller
                    if wanted is controller:
                        auto_steer_enabled = controller.toggle()
                    else:
                        # Switch drivers: the other one takes over, engaged.
                        controller = wanted
                        env.attach_controller(controller)
                        controller.enable()
                        auto_steer_enabled = True
                    status = "engaged" if auto_steer_enabled else "disengaged"
                    print(f"{controller.name} {status}")

        keys = pygame.key.get_pressed()
        steer, accel, brake, _ = get_controls(keys)
        command = DriverCommand(
            steer=steer / STEER_MAX,
            throttle=accel / ACCEL_MAX,
            brake=brake / BRAKE_MAX,
        )

        obs, reward, terminated, truncated, info = env.step(command, events)
        done = done or terminated or truncated

        if info.get("reset"):
            controller.attach(env)
            env.attach_controller(controller)
            if auto_steer_enabled:
                controller.reset()

    if openpilot is not None:
        openpilot.openpilot.close()
    print("episode_cost:", info.get("episode_cost"))
    print("reason:", info.get("reason"))
    pygame.quit()


if __name__ == "__main__":
    main()
