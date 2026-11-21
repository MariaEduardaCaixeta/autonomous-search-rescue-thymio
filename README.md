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
                                       ├─ sar/mission.py     progress and end criterion
                                       └─ sar/robot.py  ◀──tdmclient──▶  Thymio
                                                         motors, IR, LEDs, sound (Aseba program)
```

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
- **Two mission modes:** with a known victim count (`expected_victims`) the mission ends as soon
  as all victims are found; with an unknown count it ends after every reachable room is scanned.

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
pytest                                     # unit tests (no hardware needed)
```

Print every marker at the same size and keep the white border around it. Stick the QR codes at
the height of the iPhone lens, on the wall the robot faces when it arrives from each corridor.

## Status

| Milestone | Scope | State |
| --- | --- | --- |
| M1 Perception | camera, QR and doll detection, Thymio link, markers | scaffold done, needs hardware tests |
| M2 Navigation | wall following, turns, state machine | not started |
| M3 Mission | room scan, victim approach, report, metrics | not started |
