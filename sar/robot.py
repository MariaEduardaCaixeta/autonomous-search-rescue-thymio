"""Thymio interface via tdmclient, plus a fake robot for tests without hardware.

Motors, IR sensors and LEDs are variables the PC reads and writes. Sound is not: it is a native
function that only runs on the robot. So we load an Aseba program (RESCUE_PROGRAM) with:
- a `victim` event, fired by the PC: blinks the top LED red and beeps;
- an emergency stop: if a front IR sensor exceeds the threshold while the robot moves forward,
  the motors are zeroed on the robot itself, without waiting for the PC (guards against radio lag).

Requirements: Thymio Suite open (it runs the Thymio Device Manager), USB dongle plugged in.
"""
from __future__ import annotations

from dataclasses import dataclass, field

RESCUE_PROGRAM_TEMPLATE = """
var blinks = 0
var estop = 0

onevent victim
    blinks = 8
    timer.period[0] = 200

onevent timer0
    if blinks > 0 then
        if blinks % 2 == 0 then
            call leds.top(32, 0, 0)
            call sound.freq(880, 10)
        else
            call leds.top(0, 0, 0)
        end
        blinks = blinks - 1
    else
        timer.period[0] = 0
        call leds.top(0, 0, 0)
    end

onevent prox
    if prox.horizontal[0] > {t} or prox.horizontal[1] > {t} or prox.horizontal[2] > {t} or prox.horizontal[3] > {t} or prox.horizontal[4] > {t} then
        estop = 1
        if motor.left.target + motor.right.target > 0 then
            motor.left.target = 0
            motor.right.target = 0
        end
    else
        estop = 0
    end
"""


def rescue_program(emergency_threshold: int = 4000) -> str:
    return RESCUE_PROGRAM_TEMPLATE.replace("{t}", str(int(emergency_threshold)))


MAX_SPEED = 500


def _clamp(v: float) -> int:
    return int(max(-MAX_SPEED, min(MAX_SPEED, v)))


class ThymioRobot:
    """Usage (inside client.run_async_program or an asyncio loop):

        robot = ThymioRobot()
        await robot.connect()
        await robot.set_speed(100, 100)
        print(robot.prox())
        await robot.signal_victim()
        await robot.stop()
    """

    def __init__(self, emergency_threshold: int = 4000, wheel_trim: float = 0.0):
        from tdmclient import ClientAsync  # imported here so tests run without tdmclient

        self.client = ClientAsync()
        self.node = None
        self.emergency_threshold = emergency_threshold
        # Compensates a robot that drifts sideways with equal wheel targets: positive slows the
        # left wheel and speeds up the right one (for a robot that drifts right).
        self.wheel_trim = wheel_trim

    async def connect(self) -> None:
        self.node = await self.client.lock()
        await self.node.register_events([("victim", 0)])
        error = await self.node.compile(rescue_program(self.emergency_threshold))
        if error is not None:
            raise RuntimeError(f"Failed to compile the Aseba program: {error}")
        await self.node.run()
        await self.node.wait_for_variables({"prox.horizontal", "estop", "motor.left.speed", "motor.right.speed"})

    async def set_speed(self, left: float, right: float) -> None:
        left, right = left * (1 - self.wheel_trim), right * (1 + self.wheel_trim)
        await self.node.set_variables(
            {"motor.left.target": [_clamp(left)], "motor.right.target": [_clamp(right)]}
        )

    async def stop(self) -> None:
        await self.set_speed(0, 0)

    def prox(self) -> list[int]:
        """7 values: 0-4 front (left to right), 5-6 rear. Higher = closer."""
        return list(self.node.v.prox.horizontal)

    def emergency_stopped(self) -> bool:
        return bool(self.node.v.estop)

    def wheel_speeds(self) -> tuple[int, int]:
        """Measured wheel speeds (for rough odometry; the Thymio has no encoders)."""
        # Undo the trim so the odometry sees the speeds the controller asked for.
        left = self.node.v.motor.left.speed / (1 - self.wheel_trim)
        right = self.node.v.motor.right.speed / (1 + self.wheel_trim)
        return int(left), int(right)

    async def signal_victim(self) -> None:
        await self.node.send_events({"victim": []})

    async def sleep(self, seconds: float) -> None:
        """Wait while processing robot messages (keeps IR readings up to date)."""
        await self.client.sleep(seconds)

    async def close(self) -> None:
        if self.node is not None:
            await self.stop()
            await self.node.unlock()


@dataclass
class FakeRobot:
    """Simulated robot to test the logic without a Thymio connected."""

    prox_values: list[int] = field(default_factory=lambda: [0] * 7)
    left: int = 0
    right: int = 0
    victims_signaled: int = 0
    log: list[tuple] = field(default_factory=list)

    async def connect(self) -> None:
        self.log.append(("connect",))

    async def set_speed(self, left: float, right: float) -> None:
        self.left, self.right = _clamp(left), _clamp(right)
        self.log.append(("speed", self.left, self.right))

    async def stop(self) -> None:
        await self.set_speed(0, 0)

    def prox(self) -> list[int]:
        return list(self.prox_values)

    def emergency_stopped(self) -> bool:
        return max(self.prox_values[:5]) > 4000

    def wheel_speeds(self) -> tuple[int, int]:
        return self.left, self.right

    async def signal_victim(self) -> None:
        self.victims_signaled += 1
        self.log.append(("victim",))

    async def sleep(self, seconds: float) -> None:
        pass

    async def close(self) -> None:
        await self.stop()
