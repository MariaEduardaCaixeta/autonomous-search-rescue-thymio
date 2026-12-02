import pytest

from sar import navigation as nav
from sar.navigation import DriveTask, NavParams, Odometry, TurnTask


def run_task(task, odom, dt=0.05, limit=2000):
    for _ in range(limit):
        speeds = task.step(odom)
        if speeds is None:
            return True
        odom.update(*speeds, dt)
    return False


def test_wrap180():
    assert nav.wrap180(190) == -170
    assert nav.wrap180(-190) == 170
    assert nav.wrap180(180) == 180
    assert nav.wrap180(-180) == 180
    assert nav.wrap180(720 + 10) == 10


def test_odometry_straight_and_turn():
    p = NavParams()
    odom = Odometry(p)
    for _ in range(10):
        odom.update(100, 100, 0.1)  # 4 cm/s for 1 s
    assert odom.y == pytest.approx(4.0)
    assert odom.theta == pytest.approx(0.0)
    assert odom.distance == pytest.approx(4.0)
    # Left forward, right backward = clockwise (turning right) = positive theta.
    odom.update(100, -100, 1.0)
    assert odom.theta > 0
    assert odom.distance == pytest.approx(4.0)  # turning in place does not add distance


@pytest.mark.parametrize("angle", [90, -90, 180, 360, 30])
def test_turn_task_reaches_target(angle):
    p = NavParams()
    odom = Odometry(p)
    assert run_task(TurnTask.by(odom, angle, p), odom)
    assert odom.theta == pytest.approx(angle, abs=p.turn_tolerance_deg)


@pytest.mark.parametrize("cm", [20, -8])
def test_drive_task(cm):
    p = NavParams()
    odom = Odometry(p)
    assert run_task(DriveTask(odom, cm, p), odom)
    assert odom.forward == pytest.approx(cm, abs=0.5)


def test_corridor_follow_centres_between_walls():
    p = NavParams()
    # Closer to the left wall -> left wheel faster -> turns right.
    left, right = nav.corridor_follow([2500, 0, 0, 0, 1000, 0, 0], p)
    assert left > right
    left, right = nav.corridor_follow([1000, 0, 0, 0, 2500, 0, 0], p)
    assert left < right
    left, right = nav.corridor_follow([1500, 0, 0, 0, 1500, 0, 0], p)
    assert left == right == p.cruise_speed


def test_corridor_follow_single_wall_and_heading_term():
    p = NavParams()
    # Only a right wall, too far (below target) -> steer right towards it.
    left, right = nav.corridor_follow([0, 0, 0, 0, 800, 0, 0], p)
    assert left > right
    # No walls, robot pointing 10 degrees right of the corridor -> steer left.
    left, right = nav.corridor_follow([0] * 7, p, heading_error=10)
    assert left < right


def test_corridor_follow_slows_down_near_front_obstacle():
    p = NavParams()
    free = sum(nav.corridor_follow([0] * 7, p))
    near = sum(nav.corridor_follow([0, 0, 2200, 0, 0, 0, 0], p))
    assert near < free


def test_obstacle_helpers():
    p = NavParams()
    assert nav.obstacle_ahead([0, 0, 3000, 0, 0, 0, 0], p)
    assert not nav.obstacle_ahead([4000, 0, 0, 0, 4000, 0, 0], p)  # side walls are not obstacles
    assert not nav.obstacle_ahead([2800, 3000, 0, 0, 0, 0, 0], p)  # a corner on one side is not
    assert nav.obstacle_ahead([0, 3000, 1000, 3000, 0, 0, 0], p)  # both diagonals: something ahead
    assert nav.front_clear([0] * 7, p)
    assert nav.freer_side([3000, 3000, 0, 0, 0, 0, 0]) == 1  # obstacle on the left -> turn right
    assert nav.freer_side([0, 0, 0, 3000, 3000, 0, 0]) == -1


def test_params_from_config():
    cfg = {"robot": {"cruise_speed": 90}, "navigation": {"wall_gain": 0.05, "unknown": 1}}
    p = NavParams.from_config(cfg)
    assert p.cruise_speed == 90
    assert p.wall_gain == 0.05


def test_corridor_follow_steers_away_from_a_corner():
    p = nav.NavParams()
    left, right = nav.corridor_follow([0, 2500, 0, 0, 0, 0, 0], p)
    assert left > right  # corner on the front-left -> turn right
    left, right = nav.corridor_follow([0, 0, 0, 2500, 0, 0, 0], p)
    assert left < right


def test_touching_a_corner_backs_off_instead_of_pushing():
    from sar.config import load_config
    from sar.controller import Observation, State
    from sar.main import make_controller
    from sar.perception import Perception

    c = make_controller(load_config(), None)
    c.state = State.EXPLORING
    c.edge = ("S", "I1")
    cmd = c.step(Observation(Perception(), [0, 0, 0, 1500, 4100, 0, 0], 0.1, estop=True))
    assert cmd.left + cmd.right <= 0  # the robot's emergency stop would block forward motion
    assert cmd.left < cmd.right  # corner on the right -> turn left while backing off
