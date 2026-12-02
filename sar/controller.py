"""Mission state machine: decides the wheel speeds at every control tick.

States (the proposal's EXPLORING / AVOIDING / AT_NODE / APPROACHING / DONE, plus the short
manoeuvres between them):

    AT_NODE ──plan (BFS)──▶ TURNING ──▶ EXPLORING ──QR of next node──▶ ARRIVING ──▶ AT_NODE
                                           │  ▲                                        │
                              obstacle ahead│  │front clear            room not scanned │
                                           ▼  │                                        ▼
                                         AVOIDING ──too long──▶ corridor blocked    SCANNING
                                                               (edge removed,          │ new victim
                                                                turn back, replan)     ▼
                                                                     APPROACHING ▶ SIGNALLING ▶ BACKING
                                                                                         (back to SCANNING)
    Mission complete (all expected victims, or no reachable unvisited room) ──▶ DONE

Priorities (proposal, Listing 1): obstacle avoidance first, then victims, then navigation.
The on-robot Aseba emergency stop sits underneath all of this.

The controller is pure logic: `step(observation)` returns a `Command`. The main loop owns the
camera, the robot and the odometry updates, so the same controller runs against the real
Thymio, the simulator (sar/sim.py) or scripted observations in tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from . import navigation as nav
from .mission import MissionProgress
from .navigation import DriveTask, NavParams, Odometry, TurnTask
from .perception import NodeSighting, Perception, VictimSighting
from .world_map import HEADINGS, OPPOSITE, WorldMap, turn_angle


class State(str, Enum):
    AT_NODE = "AT_NODE"
    TURNING = "TURNING"
    EXPLORING = "EXPLORING"
    AVOIDING = "AVOIDING"
    ARRIVING = "ARRIVING"
    SCANNING = "SCANNING"
    ALIGNING = "ALIGNING"
    APPROACHING = "APPROACHING"
    SIGNALLING = "SIGNALLING"
    BACKING = "BACKING"
    LOST = "LOST"
    DONE = "DONE"


@dataclass
class MissionParams:
    # Arriving at a node: drive towards its QR until it looks this big (fraction of the frame).
    node_close_area: float = 0.04
    arrive_front_stop: int = 2500  # ...or until the front IR sees the wall this close
    arrive_timeout: float = 15.0
    qr_lost_timeout: float = 1.5  # QR out of view this long while arriving: assume arrived
    room_backoff_cm: float = 8.0  # back off from the room's back wall before scanning
    # Junction QRs sit beside the openings and leave the frame before the robot reaches the centre.
    # If set, a junction counts as reached when its QR looks this big, and the robot then drives
    # `junction_forward_cm` further (odometry) to stand in the middle before turning.
    junction_close_area: float | None = None
    junction_forward_cm: float = 0.0
    room_steer_gain: float = 25.0  # steering towards a room's QR while arriving (0 = keep heading)
    # Room scan: rotate in steps and pause on each (sharper frames, time to detect).
    scan_step_deg: float = 30.0
    scan_pause: float = 0.6
    scan_turn_speed: int = 60
    victim_confirm_frames: int = 2  # consecutive frames before a victim is believed
    # Approach.
    victim_close_area: float = 0.04
    approach_speed: int = 70
    approach_gain: float = 60.0
    approach_front_stop: int = 2000
    victim_lost_timeout: float = 2.0
    approach_timeout: float = 15.0
    signal_time: float = 2.0  # the Aseba blink lasts about 1.6 s
    # Corridors.
    edge_timeout: float = 40.0  # no QR after this long in a corridor: LOST
    blocked_timeout: float = 8.0  # obstacle ahead for this long in one corridor: blocked
    max_avoid_attempts: int = 3
    avoid_max_angle: float = 70.0
    avoid_forward_cm: float = 8.0
    max_heading_error: float = 45.0  # beyond this, turn in place back to the corridor heading
    lost_turn_speed: int = 60
    # After a room scan, turn to centre the room's QR again (removes the scan's turning drift).
    align_gain: float = 80.0
    align_tolerance: float = 0.05  # |offset_x| considered centred
    align_sweep_deg: float = 50.0
    align_timeout: float = 12.0

    @classmethod
    def from_config(cls, cfg: dict) -> "MissionParams":
        values = dict(cfg.get("mission", {}))
        p = cfg.get("perception", {})
        if "victim_close_area" in p and "victim_close_area" not in values:
            values["victim_close_area"] = p["victim_close_area"]
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in values.items() if k in known})


@dataclass
class Observation:
    perception: Perception
    prox: list[int]
    dt: float
    estop: bool = False


@dataclass
class Command:
    left: int = 0
    right: int = 0
    signal_victim: bool = False


@dataclass
class Event:
    t: float
    kind: str
    data: dict = field(default_factory=dict)


class MissionController:
    def __init__(
        self,
        world: WorldMap,
        progress: MissionProgress,
        odom: Odometry,
        nav_params: NavParams | None = None,
        params: MissionParams | None = None,
    ):
        self.world = world
        self.progress = progress
        self.odom = odom
        self.np = nav_params or NavParams()
        self.p = params or MissionParams()

        self.t = 0.0
        progress.clock = lambda: self.t
        progress.started_at = 0.0
        self.node = world.start  # last confirmed node
        self.heading = world.start_heading  # absolute direction the robot faces
        self.state = State.AT_NODE
        self.state_since = 0.0
        self.end_reason: str | None = None
        self.events: list[Event] = []
        self.state_time: dict[str, float] = {}
        self.collisions = 0
        self._estop_prev = False

        # Manoeuvre in progress (TURNING, BACKING, part of AVOIDING) and what to do after it.
        self._task: TurnTask | DriveTask | None = None
        self._then: Callable[[], None] | None = None

        # Corridor.
        self.edge: tuple[str, str] | None = None
        # Odometry angle that corresponds to `self.heading`. Turns aim at absolute angles from it,
        # so small errors of each turn do not accumulate; corridor walls slowly re-anchor it.
        self._heading_theta = odom.theta
        self._edge_t = 0.0
        self._blocked_t = 0.0
        self._avoid_attempts = 0
        self._avoid_side = 1
        self._avoid_start = 0.0

        # Arriving.
        self._arrive_target: str | None = None
        self._arrive_heading: str | None = None
        self._qr_last_seen = 0.0
        self._qr_last_area = 0.0

        # Room scan and approach.
        self._scan_turned = 0.0
        self._scan_base = self._heading_theta
        self._scan_pause_until = 0.0
        self._scan_resume_theta = 0.0
        self._seen_streak: dict[int, int] = {}
        self._target: int | None = None
        self._target_name = ""
        self._target_last_seen = 0.0
        self._approach_start_forward = 0.0

        # Lost.
        self._lost_start_theta = 0.0

        self._log("mission_start", node=self.node, heading=self.heading,
                  expected_victims=progress.expected_victims)

    # ------------------------------------------------------------------ helpers

    def _log(self, kind: str, **data) -> None:
        self.events.append(Event(round(self.t, 2), kind, data))

    def _set_state(self, state: State) -> None:
        if state != self.state:
            self._log("state", frm=self.state.value, to=state.value, node=self.node)
            self.state = state
            self.state_since = self.t

    def _in_state(self) -> float:
        return self.t - self.state_since

    def _run(self, task: TurnTask | DriveTask, then: Callable[[], None], state: State = State.TURNING) -> None:
        """Start a manoeuvre; `then` is called when it finishes."""
        self._task = task
        self._then = then
        self._set_state(state)

    def _finish(self, reason: str) -> None:
        self.end_reason = reason
        self._log("mission_end", reason=reason, node=self.node)
        self._set_state(State.DONE)

    @property
    def done(self) -> bool:
        return self.state == State.DONE

    # ------------------------------------------------------------------ main entry

    def step(self, obs: Observation) -> Command:
        self.t += obs.dt
        self.state_time[self.state.value] = self.state_time.get(self.state.value, 0.0) + obs.dt
        if obs.estop and not self._estop_prev:
            self.collisions += 1
            self._log("emergency_stop", state=self.state.value, prox=list(obs.prox))
        self._estop_prev = obs.estop

        if self.state == State.DONE:
            return Command()
        if self._task is not None:
            speeds = self._task.step(self.odom)
            if speeds is not None:
                # Obstacle avoidance has priority over forward manoeuvres.
                if isinstance(self._task, DriveTask) and self._task.distance > 0 and nav.obstacle_ahead(obs.prox, self.np):
                    self._task = None
                    self._then = None
                    return self._start_avoiding(obs)
                return Command(*speeds)
            self._task = None
            then, self._then = self._then, None
            if then:
                then()
            return self.step_again(obs)

        handler = {
            State.AT_NODE: self._at_node,
            State.EXPLORING: self._exploring,
            State.AVOIDING: self._avoiding,
            State.ARRIVING: self._arriving,
            State.SCANNING: self._scanning,
            State.ALIGNING: self._aligning,
            State.APPROACHING: self._approaching,
            State.SIGNALLING: self._signalling,
            State.LOST: self._lost,
            State.TURNING: lambda o: Command(),
            State.BACKING: lambda o: Command(),
        }[self.state]
        cmd = handler(obs)
        if obs.estop and self.state in (State.EXPLORING, State.ARRIVING) and cmd.left + cmd.right > 0:
            # Touching a wall or corner: the robot's emergency stop blocks forward motion, so
            # pushing on would just jerk back and forth. Back off while turning away from it.
            d = nav.freer_side(obs.prox)
            cmd = Command(int(40 * d - 30), int(-40 * d - 30))
        return cmd

    def step_again(self, obs: Observation) -> Command:
        """Run the new state's handler in the same tick (no time passes)."""
        return self.step(Observation(obs.perception, obs.prox, 0.0, obs.estop))

    # ------------------------------------------------------------------ AT_NODE

    def _at_node(self, obs: Observation) -> Command:
        self.progress.arrive(self.node)
        node = self.world.nodes[self.node]
        if node.type == "room" and self.node not in self.progress.visited_rooms:
            self._start_scan()
            return Command()
        if self.progress.is_complete(self.node):
            self._finish(self.progress.end_reason(self.node))
            return Command()
        path = self.progress.next_path(self.node)
        if path is None or len(path) < 2:
            self._finish("no_path")
            return Command()
        nxt = path[1]
        direction = self.world.direction_to(self.node, nxt)
        angle = turn_angle(self.heading, direction)
        self._log("plan", node=self.node, path=path, heading=self.heading, go=direction, turn=angle)

        target = self._heading_theta + angle

        def enter_corridor() -> None:
            self.heading = direction
            self._heading_theta = target
            self._start_edge(self.node, nxt)

        self._run(TurnTask(target, self.np), enter_corridor)
        return Command()

    # ------------------------------------------------------------------ corridors

    def _start_edge(self, frm: str, to: str) -> None:
        self.edge = (frm, to)
        self._edge_t = 0.0
        self._blocked_t = 0.0
        self._avoid_attempts = 0
        self._log("corridor", frm=frm, to=to, heading=self.heading)
        self._set_state(State.EXPLORING)

    def _heading_error(self) -> float:
        return nav.wrap180(self.odom.theta - self._heading_theta)

    def _expected_node(self, obs: Observation) -> NodeSighting | None:
        """A QR of the node we are heading to, or of any other known node (relocalisation)."""
        assert self.edge is not None
        frm, to = self.edge
        best = None
        for n in obs.perception.nodes:
            if n.node not in self.world.nodes or n.node == frm:
                continue
            if n.node == to:
                return n
            best = best or n
        return best

    def _exploring(self, obs: Observation) -> Command:
        self._edge_t += obs.dt
        sighting = self._expected_node(obs)
        if sighting is not None:
            self._start_arriving(sighting)
            return self._arriving(obs)
        if nav.obstacle_ahead(obs.prox, self.np):
            return self._start_avoiding(obs)
        if self._edge_t > self.p.edge_timeout:
            self._log("lost", reason="no_qr_in_corridor", edge=list(self.edge or ()))
            self._lost_start_theta = self.odom.theta
            self._set_state(State.LOST)
            return Command()
        err = self._heading_error()
        left, right = nav.side_walls(obs.prox)
        if min(left, right) > self.np.wall_seen and abs(left - right - self.np.wall_offset) < 200 and abs(err) < 15:
            # Centred between two walls: the corridor is straight ahead, trust it over odometry.
            self._heading_theta += 0.05 * err
            err = self._heading_error()
        if abs(err) > self.p.max_heading_error:
            # Way off the corridor heading (after avoiding): turn back in place first.
            s = self.np.turn_speed if err < 0 else -self.np.turn_speed
            return Command(int(s), int(-s))
        return Command(*nav.corridor_follow(obs.prox, self.np, err))

    def _start_avoiding(self, obs: Observation) -> Command:
        self._avoid_attempts += 1
        self._avoid_side = nav.freer_side(obs.prox) if self._avoid_attempts == 1 else -self._avoid_side
        self._avoid_start = self.odom.theta
        self._log("obstacle", attempt=self._avoid_attempts, side="right" if self._avoid_side > 0 else "left",
                  prox=list(obs.prox))
        self._task = None
        self._set_state(State.AVOIDING)
        return self._avoiding(Observation(obs.perception, obs.prox, 0.0, obs.estop))

    def _avoiding(self, obs: Observation) -> Command:
        self._blocked_t += obs.dt
        if self._blocked_t > self.p.blocked_timeout or self._avoid_attempts > self.p.max_avoid_attempts:
            return self._corridor_blocked()
        if nav.front_clear(obs.prox, self.np):
            # Free: move forward a little to get past it, then resume corridor following.
            self._run(DriveTask(self.odom, self.p.avoid_forward_cm, self.np),
                      lambda: self._set_state(State.EXPLORING), State.AVOIDING)
            return Command()
        if abs(self.odom.theta - self._avoid_start) > self.p.avoid_max_angle:
            # Could not find a way round on this side: face the corridor again and retry.
            if self._avoid_attempts >= self.p.max_avoid_attempts:
                return self._corridor_blocked()
            self._run(TurnTask(self._heading_theta, self.np), lambda: self._set_state(State.EXPLORING), State.AVOIDING)
            return Command()
        s = self.np.turn_speed * self._avoid_side
        return Command(int(s), int(-s))

    def _corridor_blocked(self) -> Command:
        assert self.edge is not None
        frm, to = self.edge
        if frozenset((frm, to)) in self.world.blocked:
            # Already on the way back from a blocked corridor and blocked again: give up.
            self._log("stuck", frm=frm, to=to)
            self._finish("stuck")
            return Command()
        self.world.block_edge(frm, to)
        self.progress.blocked_edges.append((frm, to))
        self._log("corridor_blocked", frm=frm, to=to)
        back_theta = self._heading_theta + 180.0

        def go_back() -> None:
            self.heading = OPPOSITE[self.heading]
            self._heading_theta = back_theta
            self._start_edge(to, frm)  # drive back to the node we came from, then replan

        self._run(TurnTask(back_theta, self.np), go_back)
        return Command()

    # ------------------------------------------------------------------ arriving

    def _start_arriving(self, sighting: NodeSighting) -> None:
        if self.edge is None or sighting.node != self.edge[1]:
            # Unexpected node (or lost): we face its QR, so re-anchor the heading on it.
            self._heading_theta = self.odom.theta
        if self.edge and sighting.node != self.edge[1]:
            self._log("relocalised", expected=self.edge[1], seen=sighting.node, heading=sighting.heading)
        self._arrive_target = sighting.node
        self._arrive_heading = sighting.heading
        self._qr_last_seen = self.t
        self._qr_last_area = sighting.area
        self._set_state(State.ARRIVING)

    def _arriving(self, obs: Observation) -> Command:
        sighting = next((n for n in obs.perception.nodes if n.node == self._arrive_target), None)
        if sighting is not None:
            self._qr_last_seen = self.t
            self._qr_last_area = sighting.area
            if sighting.heading:
                self._arrive_heading = sighting.heading
        # Close enough to the QR to trust a wall or a lost QR as "arrived"; a QR seen from afar
        # (e.g. beyond an obstacle in the corridor) is not.
        near = self._qr_last_area >= 0.4 * self._close_area(self._arrive_target)
        close = sighting is not None and sighting.area >= self._close_area(self._arrive_target)
        wall = nav.front_reading(obs.prox) >= self.p.arrive_front_stop
        lost = self.t - self._qr_last_seen > self.p.qr_lost_timeout
        timeout = self._in_state() > self.p.arrive_timeout
        if close or (wall and near) or (lost and near) or timeout:
            self._arrived(reason="close" if close else "wall" if wall else "qr_lost" if lost else "timeout")
            return Command()
        if self.edge is not None and wall:
            return self._start_avoiding(obs)
        if lost:
            self._set_state(State.EXPLORING)
            return Command()
        # Junction QRs sit beside the opening, not on the centre line: steering towards them pulls
        # the robot into the corner, so keep the corridor heading. A room QR is centred on the back
        # wall, so steer gently towards it to end up in the middle of the room.
        is_room = self.world.nodes[self._arrive_target].type == "room"
        if sighting is not None and is_room and self.p.room_steer_gain > 0:
            # The QR replaces the odometry heading; walls and corners still push the robot away.
            left, right = nav.corridor_follow(obs.prox, self.np, 0.0)
            turn = self.p.room_steer_gain * sighting.offset_x
            return Command(int(left + turn), int(right - turn))
        return Command(*nav.corridor_follow(obs.prox, self.np, self._heading_error()))

    def _close_area(self, node: str | None) -> float:
        if node in self.world.nodes and self.world.nodes[node].type == "junction" \
                and self.p.junction_close_area is not None:
            return self.p.junction_close_area
        return self.p.node_close_area

    def _arrived(self, reason: str) -> None:
        assert self._arrive_target is not None
        self.node = self._arrive_target
        if self._arrive_heading in HEADINGS:
            self.heading = self._arrive_heading
        self.edge = None
        self._log("arrived", node=self.node, heading=self.heading, reason=reason)
        self.progress.arrive(self.node)
        node_type = self.world.nodes[self.node].type
        if node_type == "junction" and reason == "close" and self.p.junction_forward_cm > 0:
            self._run(DriveTask(self.odom, self.p.junction_forward_cm, self.np),
                      lambda: self._set_state(State.AT_NODE), State.ARRIVING)
        elif node_type == "room" and self.p.room_backoff_cm > 0:
            self._run(DriveTask(self.odom, -self.p.room_backoff_cm, self.np),
                      lambda: self._set_state(State.AT_NODE), State.BACKING)
        else:
            self._set_state(State.AT_NODE)

    # ------------------------------------------------------------------ room scan

    def _start_scan(self) -> None:
        self._scan_turned = 0.0
        self._scan_base = self._heading_theta
        self._scan_pause_until = self.t + self.p.scan_pause
        self._seen_streak.clear()
        self._log("scan_start", room=self.node)
        self._set_state(State.SCANNING)

    def _new_victims(self, perception: Perception) -> list[VictimSighting]:
        return [v for v in perception.victims if v.victim_id not in self.progress.victims]

    def _scanning(self, obs: Observation) -> Command:
        if self.t < self._scan_pause_until:
            seen = {v.victim_id: v for v in self._new_victims(obs.perception)}
            self._seen_streak = {i: self._seen_streak.get(i, 0) + 1 for i in seen}
            confirmed = [v for i, v in seen.items() if self._seen_streak[i] >= self.p.victim_confirm_frames]
            if confirmed:
                target = max(confirmed, key=lambda v: v.area)
                self._start_approach(target)
                return self._approaching(obs)
            return Command()

        if self._scan_turned >= 360.0 - 1e-6:
            self.progress.room_scanned(self.node)
            self._heading_theta = self._scan_base + 360.0
            self._log("scan_done", room=self.node, victims=sorted(
                v.name or str(v.victim_id) for v in self.progress.victims.values() if v.node == self.node))
            self._start_align()
            return Command()

        step = min(self.p.scan_step_deg, 360.0 - self._scan_turned)

        def paused() -> None:
            self._scan_turned += step
            self._scan_pause_until = self.t + self.p.scan_pause
            self._seen_streak.clear()
            self._set_state(State.SCANNING)

        target = self._scan_base + self._scan_turned + step
        self._run(TurnTask(target, self.np, self.p.scan_turn_speed), paused, State.SCANNING)
        return Command()

    # ------------------------------------------------------------------ re-align on the room QR

    def _start_align(self) -> None:
        self._align_sweep = 0  # 0: look around the expected angle, 1: sweep left, 2: sweep right
        self._set_state(State.ALIGNING)

    def _aligning(self, obs: Observation) -> Command:
        qr = next((n for n in obs.perception.nodes if n.node == self.node), None)
        if qr is not None:
            if abs(qr.offset_x) <= self.p.align_tolerance:
                old = self._heading_theta
                self._heading_theta = self.odom.theta
                self._log("aligned", node=self.node, correction=round(self._heading_theta - old, 1))
                self._set_state(State.AT_NODE)
                return Command()
            s = nav.clamp(self.p.align_gain * qr.offset_x, self.p.scan_turn_speed)
            s = s if abs(s) >= 25 else (25 if s > 0 else -25)
            return Command(int(s), int(-s))
        if self._in_state() > self.p.align_timeout or self._align_sweep >= 3:
            self._log("align_failed", node=self.node)
            self._run(TurnTask(self._heading_theta, self.np), lambda: self._set_state(State.AT_NODE))
            return Command()
        # QR not in view: sweep to one side, then to the other.
        targets = [self._heading_theta, self._heading_theta - self.p.align_sweep_deg,
                   self._heading_theta + self.p.align_sweep_deg]
        target = targets[self._align_sweep]

        def next_sweep() -> None:
            self._align_sweep += 1
            self._set_state(State.ALIGNING)

        self._run(TurnTask(target, self.np, self.p.scan_turn_speed // 2 or 30), next_sweep, State.ALIGNING)
        return Command()

    # ------------------------------------------------------------------ approach

    def _start_approach(self, v: VictimSighting) -> None:
        self._target = v.victim_id
        self._target_name = v.name
        self._target_last_seen = self.t
        self._scan_resume_theta = self._scan_base + self._scan_turned
        self._approach_start_forward = self.odom.forward
        self._log("victim_seen", victim=v.name or v.victim_id, room=self.node, area=round(v.area, 4))
        self._set_state(State.APPROACHING)

    def _approaching(self, obs: Observation) -> Command:
        v = next((x for x in obs.perception.victims if x.victim_id == self._target), None)
        if v is None:
            if self.t - self._target_last_seen > self.p.victim_lost_timeout:
                self._log("victim_lost", victim=self._target_name or self._target)
                self._back_to_scan()
            return Command()
        self._target_last_seen = self.t
        close = v.area >= self.p.victim_close_area or obs.prox[2] >= self.p.approach_front_stop
        if close or self._in_state() > self.p.approach_timeout:
            assert self._target is not None
            new = self.progress.register_victim(self._target, self.node, self._target_name)
            self._log("victim_found", victim=self._target_name or self._target, room=self.node, new=new,
                      reason="close" if close else "timeout")
            self._set_state(State.SIGNALLING)
            return Command(signal_victim=new)
        return Command(*nav.steer_to(v.offset_x, self.p.approach_speed, self.p.approach_gain))

    def _signalling(self, obs: Observation) -> Command:
        if self._in_state() >= self.p.signal_time:
            self._back_to_scan()
        return Command()

    def _back_to_scan(self) -> None:
        """Reverse to where the approach started, face the scan heading again, carry on."""
        back = self.odom.forward - self._approach_start_forward
        self._target = None

        def resume() -> None:
            if self.progress.is_complete(self.node):
                self._finish(self.progress.end_reason(self.node))
                return
            self._scan_pause_until = self.t + self.p.scan_pause
            self._seen_streak.clear()
            self._set_state(State.SCANNING)

        def face_scan_heading() -> None:
            self._run(TurnTask(self._scan_resume_theta, self.np, self.p.scan_turn_speed), resume, State.SCANNING)

        if abs(back) > 0.5:
            self._run(DriveTask(self.odom, -back, self.np, self.p.approach_speed), face_scan_heading, State.BACKING)
        else:
            face_scan_heading()

    # ------------------------------------------------------------------ lost

    def _lost(self, obs: Observation) -> Command:
        known = [n for n in obs.perception.nodes if n.node in self.world.nodes]
        if known:
            sighting = max(known, key=lambda n: n.area)
            self._log("relocalised", seen=sighting.node, heading=sighting.heading)
            self._start_arriving(sighting)
            return Command()
        if abs(self.odom.theta - self._lost_start_theta) >= 360.0:
            self._finish("lost")
            return Command()
        s = self.p.lost_turn_speed
        return Command(int(s), int(-s))
