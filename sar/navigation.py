"""Low-level motion: odometry, corridor following, obstacle checks and odometry-based turns.

Everything here is pure computation on IR readings and wheel speeds, so it can be tested
without a robot. Speeds are in Thymio units (-500 to 500).

Conventions:
- prox: the 7 `prox.horizontal` values. 0 = front-left ... 2 = front-centre ... 4 = front-right,
  5-6 = rear. Higher = closer (0 when nothing is seen).
- theta: robot heading in degrees, clockwise positive (like a compass: turning right from N
  reaches E at +90). This matches `world_map.turn_angle`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class NavParams:
    cruise_speed: int = 120
    turn_speed: int = 100
    # Corridor following (proportional control on the diagonal front sensors 0 and 4).
    wall_gain: float = 0.03  # wheel-speed difference per IR unit of error
    wall_seen: int = 400  # side reading above which a wall is considered present
    wall_target: int = 1500  # reading to keep when only one wall is visible
    wall_offset: int = 0  # left minus right reading when centred (the two sensors differ slightly)
    max_correction: int = 80
    # Corridor entrances: the front-left/front-right sensors (1 and 3) see a corner before the
    # robot hits it; steer away from it instead of treating it as an obstacle.
    corner_gain: float = 0.02
    corner_seen: int = 1000
    heading_gain: float = 2.0  # wheel-speed difference per degree away from the corridor heading
    # Obstacles.
    obstacle_threshold: int = 2500  # front (sensors 1-3) reading that means "something ahead"
    front_clear: int = 1200  # below this, the front is free again
    slow_down_from: int = 1200  # start slowing down when the centre sensor passes this
    # Odometry calibration: Thymio units -> cm/s, and distance between the wheels.
    speed_to_cms: float = 0.04  # 500 units is about 20 cm/s
    wheel_base_cm: float = 9.4
    turn_tolerance_deg: float = 3.0

    @classmethod
    def from_config(cls, cfg: dict) -> "NavParams":
        values = dict(cfg.get("navigation", {}))
        robot = cfg.get("robot", {})
        for key in ("cruise_speed", "turn_speed"):
            if key in robot and key not in values:
                values[key] = robot[key]
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in values.items() if k in known})


def wrap180(angle: float) -> float:
    """Angle in (-180, 180]."""
    a = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def clamp(v: float, limit: float) -> float:
    return max(-limit, min(limit, v))


class Odometry:
    """Dead reckoning from wheel speeds (the Thymio has no encoders, so it drifts).

    It is only used over short spans (a turn, a few centimetres of approach); every QR code read
    resets what matters, which is the discrete heading and the current node.
    """

    def __init__(self, params: NavParams | None = None):
        self.p = params or NavParams()
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0  # degrees, clockwise positive, unbounded (not wrapped)
        self.distance = 0.0  # total distance travelled (cm), for the metrics
        self.forward = 0.0  # signed distance along the robot's path (cm)

    def update(self, left: float, right: float, dt: float) -> None:
        vl = left * self.p.speed_to_cms
        vr = right * self.p.speed_to_cms
        v = (vl + vr) / 2.0
        omega = math.degrees((vl - vr) / self.p.wheel_base_cm)  # deg/s, clockwise positive
        mid = math.radians(self.theta + omega * dt / 2.0)
        self.x += v * dt * math.sin(mid)
        self.y += v * dt * math.cos(mid)
        self.theta += omega * dt
        self.distance += abs(v) * dt
        self.forward += v * dt


def side_walls(prox: list[int]) -> tuple[int, int]:
    """(left, right) wall readings from the diagonal front sensors."""
    return prox[0], prox[4]


def front_reading(prox: list[int]) -> int:
    return max(prox[1], prox[2], prox[3])


def obstacle_ahead(prox: list[int], p: NavParams) -> bool:
    """Something in front: the centre sensor, or both front-diagonal sensors at once.

    One diagonal sensor alone is usually a corridor corner, handled by steering in corridor_follow.
    """
    return prox[2] > p.obstacle_threshold or min(prox[1], prox[3]) > p.obstacle_threshold


def front_clear(prox: list[int], p: NavParams) -> bool:
    return front_reading(prox) < p.front_clear


def freer_side(prox: list[int]) -> int:
    """+1 if the right side is freer (turn right), -1 if the left side is."""
    left = prox[0] + prox[1]
    right = prox[3] + prox[4]
    return 1 if right <= left else -1


def corridor_follow(prox: list[int], p: NavParams, heading_error: float = 0.0) -> tuple[int, int]:
    """Wheel speeds to drive along a corridor.

    - Both walls visible: centre between them (error = left - right).
    - One wall visible: keep `wall_target` from it.
    - No wall: go straight.
    `heading_error` (degrees, robot heading minus corridor heading) adds a term that keeps the
    robot pointing along the corridor where the walls are missing (junctions, open sides).
    A positive correction turns right.
    """
    left, right = side_walls(prox)
    if left > p.wall_seen and right > p.wall_seen:
        err = left - right - p.wall_offset
    elif left > p.wall_seen:
        err = left - (p.wall_target + p.wall_offset / 2)
    elif right > p.wall_seen:
        err = (p.wall_target - p.wall_offset / 2) - right
    else:
        err = 0.0
    correction = p.wall_gain * err - p.heading_gain * heading_error
    if max(prox[1], prox[3]) > p.corner_seen:
        correction += p.corner_gain * (prox[1] - prox[3])  # corner on the left -> turn right
    correction = clamp(correction, p.max_correction)

    speed = float(p.cruise_speed)
    centre = prox[2]
    if centre > p.slow_down_from:
        span = max(p.obstacle_threshold - p.slow_down_from, 1)
        speed *= max(0.3, 1.0 - (centre - p.slow_down_from) / span)
    return int(speed + correction), int(speed - correction)


def steer_to(offset_x: float, speed: float, gain: float) -> tuple[int, int]:
    """Drive forward while turning towards an image target (offset_x: -1 left .. 1 right)."""
    turn = gain * offset_x
    return int(speed + turn), int(speed - turn)


class TurnTask:
    """Turn in place to an absolute odometry heading (degrees). Slows down near the end."""

    def __init__(self, target_theta: float, params: NavParams, speed: int | None = None):
        self.target = target_theta
        self.p = params
        self.speed = speed or params.turn_speed

    @classmethod
    def by(cls, odom: Odometry, angle: float, params: NavParams, speed: int | None = None) -> "TurnTask":
        return cls(odom.theta + angle, params, speed)

    def remaining(self, odom: Odometry) -> float:
        return self.target - odom.theta

    def step(self, odom: Odometry) -> tuple[int, int] | None:
        """Wheel speeds, or None when the turn is complete."""
        rem = self.remaining(odom)
        if abs(rem) <= self.p.turn_tolerance_deg:
            return None
        speed = self.speed if abs(rem) > 20 else max(self.speed * 0.4, 30)
        s = speed if rem > 0 else -speed
        return int(s), int(-s)


class DriveTask:
    """Drive straight for a signed distance (cm), measured by odometry."""

    def __init__(self, odom: Odometry, distance_cm: float, params: NavParams, speed: int | None = None):
        self.start = odom.forward
        self.distance = distance_cm
        self.speed = abs(speed or params.cruise_speed)

    def step(self, odom: Odometry) -> tuple[int, int] | None:
        done = odom.forward - self.start
        if abs(done) >= abs(self.distance) - 0.2:
            return None
        s = self.speed if self.distance > 0 else -self.speed
        return int(s), int(s)
