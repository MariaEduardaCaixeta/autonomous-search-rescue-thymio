# Thymio Search & Rescue

Autonomous search and rescue mission with a Thymio Wireless robot, an iPhone as the onboard
camera and all the processing in Python on a Mac. The robot knows the arena map, reads QR codes
on the nodes (rooms and junctions) to localise itself, looks for victims (toy figures) and
signals each one with a red blink and a beep.

Course project for *Visão Computacional e Sistemas Robóticos* (Universidade Lusófona).

## Architecture

```
iPhone (Continuity Camera) ──video──▶ Mac (Python)
                                       ├─ sar/camera.py      latest-frame grabber
                                       ├─ sar/perception.py  QR nodes + victims
                                       ├─ sar/dolls.py       doll detection (colour histograms)
                                       ├─ sar/world_map.py   graph, BFS, turn per node
                                       ├─ sar/navigation.py  odometry, corridor following, turns
                                       ├─ sar/controller.py  mission state machine
                                       ├─ sar/mission.py     progress and end criterion
                                       ├─ sar/report.py      report and metrics (JSON + Markdown)
                                       ├─ sar/runner.py      control loop (~10 Hz)
                                       ├─ sar/sim.py         arena simulator (tests without hardware)
                                       └─ sar/robot.py  ◀──tdmclient──▶  Thymio
                                                         motors, IR, LEDs, sound (Aseba program)
```

The mission state machine (`sar/controller.py`):

```
AT_NODE ──plan (BFS)──▶ TURNING ──▶ EXPLORING ──QR of next node──▶ ARRIVING ──▶ AT_NODE
                                      │  ▲                                        │
                         obstacle ahead│  │front clear            room not scanned │
                                      ▼  │                                        ▼
                                    AVOIDING ──too long──▶ corridor blocked    SCANNING ──▶ ALIGNING
                                                          (edge removed,          │ new victim
                                                           turn back, replan)     ▼
                                                                APPROACHING ▶ SIGNALLING ▶ BACKING
Mission complete ──▶ DONE
```

Priorities follow the proposal: obstacle avoidance, then victims, then navigation. The Aseba
emergency stop sits underneath all of it.

Key ideas:

- **QR codes carry node and heading** (`I1:E` = "you are at I1, facing East"), and the map
  stores the absolute direction of each corridor. That is how the robot knows which corridor to
  take at a junction. See [`maps/arena.yaml`](maps/arena.yaml).
- **Victims are toy figures, recognised without a trained model.** Each doll and the arena
  background are learned as colour histograms; every pixel gets P(doll | colour) against the
  background and the other dolls (histogram back-projection), and blobs are verified against the
  doll's histogram. Register the dolls in the arena lighting. ArUco victims remain available with
  `perception.victims: aruco`.
- **Sound runs on the robot.** An Aseba program loaded at connect time handles a `victim`
  event (blink + beep) and an emergency stop that zeroes forward motion if a front IR sensor
  gets too close, without waiting for the PC.
- **Two mission modes:** with a known victim count (`--victims N`) the mission ends as soon
  as all victims are found; with an unknown count it ends after every reachable room is scanned.
- **Turns aim at absolute angles.** The controller remembers the odometry angle of the current
  heading, so the error of each turn does not add up. Corridor walls re-anchor it while driving,
  and after each 360° room scan the robot re-centres the room's QR code to remove the drift.
- **Rooms are scanned in steps** (30° turn, short pause), which gives sharp frames for the doll
  detector. A victim must be seen in 2 consecutive frames before the robot approaches it; it is
  signalled once (identity = doll) and recorded in the room where it was found.
- **Blocked corridors:** if the front stays blocked (several avoidance attempts or 8 s), the
  corridor is removed from the graph, the robot drives back to the previous node and replans.

## Setup (macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- **Thymio:** install [Thymio Suite](https://www.thymio.org/program/), open it (it starts the
  Thymio Device Manager that `tdmclient` talks to) and plug in the wireless dongle.
- **Camera:** iPhone and Mac on the same Apple ID with Wi-Fi and Bluetooth on (macOS 13+,
  iOS 16+). The iPhone shows up as a webcam. Find its index with
  `python -m tools.perception_demo --list` and set `camera.source` in [`config.yaml`](config.yaml).
  A Wi-Fi webcam app also works: put its stream URL in `camera.source`.

## Usage

```bash
python -m tools.make_markers               # printable A4 PDF with the node QR codes: markers_out/markers.pdf
python -m tools.register_dolls             # learn the arena background and register each doll
python -m tools.perception_demo            # M1 demo: live detections over the video
python -m tools.robot_check                # connect, read IR, signal a victim, small turn
python -m tools.nav_check ir|turn|drive|follow   # M2 calibration (see below)
python -m tools.record [--robot]           # record video (+ IR, keyboard driving) for offline tests
python -m sar.main --sim                   # full mission in the simulator
python -m sar.main [--victims N]           # full mission on the Thymio
pytest                                     # unit + simulated mission tests (no hardware needed)
```

Print every marker at the same size and keep the white border around it. Stick the QR codes at
the height of the iPhone lens: at a junction, on the wall the robot faces when it arrives from
each corridor; in a room, on the back wall opposite the door (`A:N` for a room entered heading
North).

## Running a mission

```bash
python -m sar.main                                  # unknown number of victims: scan every room
python -m sar.main --victims 2                      # known number: stop as soon as 2 are found
python -m sar.main --truth red_suit:B,silver_robot:C --record runs/run1.mp4
```

Place the robot on the start node facing `start_heading` (see `maps/arena.yaml`). A window shows
the camera with detections, the state, the current node and the victims found; press `q` or
`Esc` to abort (the robot stops). At the end, `runs/<timestamp>/report.md` and `report.json`
hold the mode, end reason, victims with room and time, route, distance, collisions (emergency
stops), time per state and, with `--truth`, precision/recall of the recognition and whether the
end was declared at the right moment. Run the same placement in both modes to compare times.

## Calibration (M2)

Do these once on the arena floor, then put the values in the `navigation` section of
[`config.yaml`](config.yaml):

1. `python -m tools.nav_check drive --cm 30`: measure the real distance D,
   `speed_to_cms = speed_to_cms * D / 30`.
2. `python -m tools.nav_check turn --angle 360`: measure the real angle R,
   `wheel_base_cm = wheel_base_cm * 360 / R`. Repeat until it is within a few degrees.
3. `python -m tools.nav_check ir` in a corridor: the side readings centred are a good
   `wall_target`; a reading that never appears in an empty corridor is a safe `obstacle_threshold`.
4. `python -m tools.nav_check follow --seconds 10`: zig-zag means `wall_gain` is too high, slow
   corrections mean it is too low.

The simulator tolerates turns about 7% off; the real robot benefits from better.

## Simulator

`python -m sar.main --sim [--scenario scenarios/sim_example.yaml] [--victims N]` runs the real
controller against `sar/sim.py`: corridors with walls, junctions, rooms with a door, victims at
given angles, optional blocked corridors and miscalibrated turns. It synthesises the IR readings
and the QR/victim sightings the camera would give. It is not physics; it is there to test the
planning, the state machine and the end criterion. `tests/test_sim_mission.py` runs missions in
both modes, with a blocked corridor, with a detour through a loop and with bad turn calibration.

## Status

| Milestone | Scope | State |
| --- | --- | --- |
| M1 Perception | camera, QR and doll detection, Thymio link, markers | done, doll detector tested on real photos; QR reading in motion still to measure |
| M2 Navigation | odometry turns, corridor following, avoidance, blocked corridors, state machine | done and tested in the simulator; needs calibration on the arena |
| M3 Mission | room scan, victim approach and signal, both modes, report and metrics | done and tested in the simulator; needs runs on the arena |
