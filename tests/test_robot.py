import asyncio

from sar.robot import FakeRobot, rescue_program


def test_rescue_program_uses_threshold():
    program = rescue_program(3500)
    assert "{t}" not in program
    assert program.count("> 3500") == 5
    assert "onevent victim" in program


def test_fake_robot_clamps_speed_and_counts_victims():
    robot = FakeRobot()

    async def run():
        await robot.set_speed(900, -900)
        await robot.signal_victim()

    asyncio.run(run())
    assert robot.wheel_speeds() == (500, -500)
    assert robot.victims_signaled == 1
