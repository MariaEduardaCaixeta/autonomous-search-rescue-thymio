"""The control loop shared by the real robot and the simulator.

Each tick: perceive, read IR, update odometry from the measured wheel speeds, ask the
controller, send the wheel speeds (and the victim event), wait for the next tick.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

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
    perceive: Callable[[], Perception],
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
