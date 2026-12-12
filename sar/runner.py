"""The control loop shared by the real robot and the simulator.

Each tick: perceive, read IR, update odometry from the measured wheel speeds, ask the
controller, send the wheel speeds (and the victim event), wait for the next tick.

If `perceive` returns None the camera has stopped delivering frames (the Continuity Camera
sometimes pauses for a few seconds). The robot then stands still and the controller is not
stepped, so it never acts on an old frame and its timeouts do not run out during the pause.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

from .controller import Command, MissionController, Observation
from .perception import Perception


@dataclass
class Tick:
    t: float
    perception: Perception
    prox: list[int]
    command: Command
    state: str


async def run_mission(
    robot,
    perceive: Callable[[], Optional[Perception]],
    controller: MissionController,
    period: float = 0.1,
    max_time: float = 600.0,
    simulated: bool = False,
    on_tick: Callable[[Tick], bool | None] | None = None,
) -> None:
    """Run until the controller is DONE, `max_time` passes, or `on_tick` returns True (abort).

    With `simulated=True`, time only advances through `robot.sleep(period)`, so a long mission
    runs in a fraction of a second.
    """
    odom = controller.odom
    last = time.monotonic()
    elapsed = 0.0
    paused_since: float | None = None
    try:
        while not controller.done:
            if simulated:
                dt = period
            else:
                now = time.monotonic()
                dt, last = now - last, now
            elapsed += dt
            odom.update(*robot.wheel_speeds(), dt)
            perception = perceive()
            prox = robot.prox()
            if perception is None:
                if paused_since is None:
                    paused_since = elapsed
                    controller._log("camera_paused", state=controller.state.value)
                await robot.set_speed(0, 0)
                if on_tick is not None and on_tick(Tick(controller.t, Perception(), prox, Command(), "CAMERA_PAUSED")):
                    controller._finish("aborted_by_user")
                    break
                if elapsed > max_time:
                    controller._finish("timeout")
                    break
                if simulated:
                    await robot.sleep(period)
                else:
                    await robot.sleep(max(period - (time.monotonic() - last), 0.0))
                continue
            if paused_since is not None:
                controller._log("camera_resumed", paused_s=round(elapsed - paused_since, 1))
                paused_since = None
            cmd = controller.step(Observation(perception, prox, dt, robot.emergency_stopped()))
            await robot.set_speed(cmd.left, cmd.right)
            if cmd.signal_victim:
                await robot.signal_victim()
            if on_tick is not None and on_tick(Tick(controller.t, perception, prox, cmd, controller.state.value)):
                controller._finish("aborted_by_user")
                break
            if elapsed > max_time:
                controller._finish("timeout")
                break
            if simulated:
                await robot.sleep(period)
            else:
                spent = time.monotonic() - last
                await robot.sleep(max(period - spent, 0.0))
    finally:
        await robot.stop()
