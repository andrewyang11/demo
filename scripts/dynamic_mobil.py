"""HFSM + IDM + MOBIL lane-change controller for CARLA ego vehicles.

The module keeps CARLA-specific calls at the edge so the decision logic remains
readable and close to the thesis formulas:

- IDM longitudinal acceleration.
- MOBIL safety and incentive criteria.
- Dynamic politeness/threshold parameters driven by density, blocked time, and
  target-lane lag approach speed.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from config import IDM_DEFAULTS, MOBIL_DEFAULTS
except ImportError:
    from scripts.config import IDM_DEFAULTS, MOBIL_DEFAULTS


LaneKey = Tuple[int, int]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def norm_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def speed_mps(actor) -> float:
    velocity = actor.get_velocity()
    return math.sqrt(velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z)


def accel_longitudinal(actor) -> float:
    transform = actor.get_transform()
    forward = transform.get_forward_vector()
    acceleration = actor.get_acceleration()
    return acceleration.x * forward.x + acceleration.y * forward.y + acceleration.z * forward.z


def control_accel_proxy(control) -> float:
    """Map CARLA throttle/brake commands back to an approximate longitudinal accel.

    The trace keeps raw kinematic/CARLA acceleration diagnostics separately.  This
    proxy is used for the passenger-comfort jerk metric because raw simulator
    acceleration is polluted by physics impulses, contacts, and 20 Hz quantization.
    """
    if control is None:
        return 0.0
    throttle = clamp(float(getattr(control, "throttle", 0.0) or 0.0), 0.0, 1.0)
    brake = clamp(float(getattr(control, "brake", 0.0) or 0.0), 0.0, 1.0)
    if brake > 1e-4:
        return -brake * IDM_DEFAULTS["comfortable_decel"] / 0.55
    if throttle <= 0.18:
        return 0.0
    return (throttle - 0.18) * IDM_DEFAULTS["max_accel"] / 0.60


def distance_2d(loc_a, loc_b) -> float:
    return math.hypot(loc_a.x - loc_b.x, loc_a.y - loc_b.y)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * clamp(q, 0.0, 1.0)
    low = int(math.floor(idx))
    high = int(math.ceil(idx))
    if low == high:
        return ordered[low]
    weight = idx - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


@dataclass
class IDMConfig:
    desired_speed_mps: float
    max_accel: float = IDM_DEFAULTS["max_accel"]
    comfortable_decel: float = IDM_DEFAULTS["comfortable_decel"]
    emergency_decel: float = IDM_DEFAULTS["emergency_decel"]
    min_gap: float = IDM_DEFAULTS["min_gap"]
    time_headway: float = IDM_DEFAULTS["time_headway"]
    delta: float = IDM_DEFAULTS["delta"]
    vehicle_length: float = IDM_DEFAULTS["vehicle_length"]


@dataclass
class MobilConfig:
    algorithm: str = "dynamic_mobil"
    safe_decel: float = MOBIL_DEFAULTS["safe_decel"]
    base_politeness: float = MOBIL_DEFAULTS["base_politeness"]
    base_threshold: float = MOBIL_DEFAULTS["base_threshold"]
    density_radius: float = MOBIL_DEFAULTS["density_radius"]
    density_capacity: int = MOBIL_DEFAULTS["density_capacity"]
    impatience_after: float = MOBIL_DEFAULTS["impatience_after"]
    politeness_density_gain: float = MOBIL_DEFAULTS["politeness_density_gain"]
    politeness_time_decay: float = MOBIL_DEFAULTS["politeness_time_decay"]
    politeness_min: float = MOBIL_DEFAULTS["politeness_min"]
    politeness_max: float = MOBIL_DEFAULTS["politeness_max"]
    threshold_density_gain: float = MOBIL_DEFAULTS["threshold_density_gain"]
    threshold_approach_gain: float = MOBIL_DEFAULTS["threshold_approach_gain"]
    threshold_blocked_time_decay: float = MOBIL_DEFAULTS["threshold_blocked_time_decay"]
    threshold_min: float = MOBIL_DEFAULTS["threshold_min"]
    threshold_max: float = MOBIL_DEFAULTS["threshold_max"]
    prepare_time: float = MOBIL_DEFAULTS["prepare_time"]
    cooldown_time: float = MOBIL_DEFAULTS["cooldown_time"]
    lane_change_timeout: float = MOBIL_DEFAULTS["lane_change_timeout"]
    lookahead_min: float = MOBIL_DEFAULTS["lookahead_min"]
    lookahead_max: float = MOBIL_DEFAULTS["lookahead_max"]
    steering_gain: float = MOBIL_DEFAULTS["steering_gain"]


@dataclass
class NearbyVehicle:
    actor: object
    gap: float
    speed: float
    longitudinal: float


@dataclass
class Surroundings:
    ego_wp: object
    lane_key: LaneKey
    current_lead: Optional[NearbyVehicle]
    current_follower: Optional[NearbyVehicle]
    left_wp: Optional[object]
    right_wp: Optional[object]
    local_density: float


@dataclass
class LaneCandidate:
    side: str
    target_wp: object
    lead: Optional[NearbyVehicle]
    lag: Optional[NearbyVehicle]
    old_follower: Optional[NearbyVehicle]
    politeness: float
    threshold: float
    approach_speed: float
    density: float
    blocked_time: float
    ego_before: float
    ego_after: float
    new_lag_before: float
    new_lag_after: float
    old_lag_before: float
    old_lag_after: float
    gain: float
    surplus: float
    safe: bool
    approved: bool
    reason: str


@dataclass
class DecisionDebug:
    state: str = "CRUISE"
    lead_gap: Optional[float] = None
    lead_speed: Optional[float] = None
    density: float = 0.0
    blocked_time: float = 0.0
    politeness: Optional[float] = None
    threshold: Optional[float] = None
    gain: Optional[float] = None
    raw_accel_cmd: Optional[float] = None
    target_throttle: Optional[float] = None
    target_brake: Optional[float] = None
    limited_throttle: Optional[float] = None
    limited_brake: Optional[float] = None
    current_lane_accel_cmd: Optional[float] = None
    target_lane_accel_cmd: Optional[float] = None
    overlap_guard_accel: Optional[float] = None
    proximity_guard_accel: Optional[float] = None
    selected_side: Optional[str] = None
    lag_id: Optional[int] = None
    events: List[Dict[str, object]] = field(default_factory=list)


class IDMMobilController:
    """Hierarchical state machine controller with static/dynamic MOBIL variants."""

    def __init__(self, carla_module, idm: IDMConfig, mobil: MobilConfig):
        self.carla = carla_module
        self.idm = idm
        self.mobil = mobil
        self.state = "CRUISE"
        self.blocked_since: Optional[float] = None
        self.prepare_since: Optional[float] = None
        self.prepare_candidate: Optional[LaneCandidate] = None
        self.lane_change_since: Optional[float] = None
        self.start_lane_key: Optional[LaneKey] = None
        self.target_lane_key: Optional[LaneKey] = None
        self.target_side: Optional[str] = None
        self.cooldown_until = 0.0
        self.prev_steer = 0.0
        self.prev_throttle = 0.0
        self.prev_brake = 0.0

    def _heading_alignment(self, ego, actor) -> float:
        ego_forward = ego.get_transform().get_forward_vector()
        actor_forward = actor.get_transform().get_forward_vector()
        return (
            ego_forward.x * actor_forward.x
            + ego_forward.y * actor_forward.y
            + ego_forward.z * actor_forward.z
        )

    def _lane_center_lateral_offset(self, ego, lane_wp) -> float:
        ego_tf = ego.get_transform()
        ego_loc = ego_tf.location
        right = ego_tf.get_right_vector()
        lane_loc = lane_wp.transform.location
        return (lane_loc.x - ego_loc.x) * right.x + (lane_loc.y - ego_loc.y) * right.y

    def _lane_key(self, waypoint) -> LaneKey:
        return (int(waypoint.road_id), int(waypoint.lane_id))

    def _compatible_adjacent_lane(self, ego_wp, side: str):
        candidate = ego_wp.get_left_lane() if side == "left" else ego_wp.get_right_lane()
        if candidate is None or candidate.lane_type != self.carla.LaneType.Driving:
            return None
        if ego_wp.lane_id != 0 and candidate.lane_id != 0:
            if (ego_wp.lane_id > 0) != (candidate.lane_id > 0):
                return None
        return candidate

    def _idm_accel(self, follower, lead: Optional[NearbyVehicle]) -> float:
        v = speed_mps(follower)
        desired = max(0.1, self.idm.desired_speed_mps)
        free_road = self.idm.max_accel * (1.0 - (v / desired) ** self.idm.delta)
        if lead is None:
            return clamp(free_road, -self.idm.emergency_decel, self.idm.max_accel)

        gap = max(0.5, lead.gap - self.idm.vehicle_length)
        delta_v = v - lead.speed
        denom = 2.0 * math.sqrt(self.idm.max_accel * self.idm.comfortable_decel)
        desired_gap = self.idm.min_gap + max(
            0.0,
            v * self.idm.time_headway + (v * delta_v / max(0.1, denom)),
        )
        accel = self.idm.max_accel * (
            1.0 - (v / desired) ** self.idm.delta - (desired_gap / gap) ** 2
        )
        return clamp(accel, -self.idm.emergency_decel, self.idm.max_accel)

    def _project_vehicle(self, ego, actor) -> Tuple[float, float, float]:
        ego_tf = ego.get_transform()
        ego_loc = ego_tf.location
        actor_loc = actor.get_location()
        forward = ego_tf.get_forward_vector()
        right = ego_tf.get_right_vector()
        dx = actor_loc.x - ego_loc.x
        dy = actor_loc.y - ego_loc.y
        longitudinal = dx * forward.x + dy * forward.y
        lateral = dx * right.x + dy * right.y
        return longitudinal, lateral, math.hypot(dx, dy)

    def _side_overlap_guard_accel(self, ego, traffic: Sequence) -> Optional[float]:
        """Conservative guard while the ego body overlaps two lanes."""
        best_guard = None
        for actor in traffic:
            if actor.id == ego.id or not actor.is_alive:
                continue
            longitudinal, lateral, _ = self._project_vehicle(ego, actor)
            abs_lateral = abs(lateral)
            if abs_lateral > 2.8:
                continue
            if -6.0 <= longitudinal <= 10.0:
                if longitudinal >= 0.0:
                    guard = -self.idm.comfortable_decel
                else:
                    guard = 0.0
                best_guard = guard if best_guard is None else min(best_guard, guard)
        return best_guard

    def _proximity_guard_accel(self, ego, traffic: Sequence) -> Optional[float]:
        """Brake for close actors in the ego corridor even if map lane IDs disagree."""
        ego_speed = speed_mps(ego)
        ego_forward = ego.get_transform().get_forward_vector()
        best_guard = None
        for actor in traffic:
            if actor.id == ego.id or not actor.is_alive:
                continue
            longitudinal, lateral, _ = self._project_vehicle(ego, actor)
            if longitudinal < 0.0 or longitudinal > max(12.0, ego_speed * 1.4):
                continue
            if abs(lateral) > 2.6:
                continue

            velocity = actor.get_velocity()
            actor_long_speed = (
                velocity.x * ego_forward.x
                + velocity.y * ego_forward.y
                + velocity.z * ego_forward.z
            )
            closing_speed = ego_speed - actor_long_speed
            ttc = longitudinal / max(0.1, closing_speed) if closing_speed > 0.1 else math.inf
            near_gap = longitudinal < max(5.5, ego_speed * 0.45)
            crossing = self._heading_alignment(ego, actor) < 0.35

            guard = None
            if near_gap or ttc < 1.4:
                guard = -self.idm.emergency_decel
            elif crossing and longitudinal < max(10.0, ego_speed * 0.8):
                guard = -self.idm.comfortable_decel
            elif ttc < 2.5:
                guard = -self.idm.comfortable_decel

            if guard is not None:
                best_guard = guard if best_guard is None else min(best_guard, guard)
        return best_guard

    def _vehicles_in_lane(
        self,
        ego,
        traffic: Sequence,
        world_map,
        lane_wp,
        max_distance: float = 85.0,
    ) -> Tuple[Optional[NearbyVehicle], Optional[NearbyVehicle]]:
        lead = None
        follower = None
        lane_key = self._lane_key(lane_wp)
        lane_center_lateral = self._lane_center_lateral_offset(ego, lane_wp)
        lane_width = float(getattr(lane_wp, "lane_width", 3.5) or 3.5)
        corridor_half_width = clamp(lane_width * 0.50, 1.55, 2.05)
        for actor in traffic:
            if actor.id == ego.id or not actor.is_alive:
                continue
            longitudinal, lateral, distance = self._project_vehicle(ego, actor)
            if distance > max_distance:
                continue

            actor_wp = world_map.get_waypoint(
                actor.get_location(),
                project_to_road=True,
                lane_type=self.carla.LaneType.Driving,
            )
            exact_lane_match = actor_wp is not None and self._lane_key(actor_wp) == lane_key
            if not exact_lane_match:
                in_lane_corridor = (
                    abs(lateral - lane_center_lateral) <= corridor_half_width
                    and self._heading_alignment(ego, actor) > 0.25
                )
                if not in_lane_corridor:
                    continue
            nearby = NearbyVehicle(actor=actor, gap=abs(longitudinal), speed=speed_mps(actor), longitudinal=longitudinal)
            if longitudinal >= 0.0:
                if lead is None or longitudinal < lead.longitudinal:
                    lead = nearby
            else:
                if follower is None or longitudinal > follower.longitudinal:
                    follower = nearby
        return lead, follower

    def sense(self, ego, traffic: Sequence, world_map) -> Optional[Surroundings]:
        ego_wp = world_map.get_waypoint(
            ego.get_location(),
            project_to_road=True,
            lane_type=self.carla.LaneType.Driving,
        )
        if ego_wp is None:
            return None

        lead, follower = self._vehicles_in_lane(ego, traffic, world_map, ego_wp)
        local_count = 0
        ego_loc = ego.get_location()
        for actor in traffic:
            if actor.id != ego.id and actor.is_alive:
                if distance_2d(ego_loc, actor.get_location()) <= self.mobil.density_radius:
                    local_count += 1
        density = clamp(local_count / float(max(1, self.mobil.density_capacity)), 0.0, 1.0)
        return Surroundings(
            ego_wp=ego_wp,
            lane_key=self._lane_key(ego_wp),
            current_lead=lead,
            current_follower=follower,
            left_wp=self._compatible_adjacent_lane(ego_wp, "left"),
            right_wp=self._compatible_adjacent_lane(ego_wp, "right"),
            local_density=density,
        )

    def _dynamic_params(
        self,
        density: float,
        blocked_time: float,
        approach_speed: float,
    ) -> Tuple[float, float]:
        if self.mobil.algorithm == "standard_mobil":
            return self.mobil.base_politeness, self.mobil.base_threshold

        p_raw = (
            self.mobil.base_politeness
            + self.mobil.politeness_density_gain * density
            - self.mobil.politeness_time_decay
            * max(0.0, blocked_time - self.mobil.impatience_after)
        )
        threshold_raw = (
            self.mobil.base_threshold
            + self.mobil.threshold_density_gain * density
            + self.mobil.threshold_approach_gain * approach_speed
            - self.mobil.threshold_blocked_time_decay
            * max(0.0, blocked_time - self.mobil.impatience_after)
        )
        return (
            clamp(p_raw, self.mobil.politeness_min, self.mobil.politeness_max),
            clamp(threshold_raw, self.mobil.threshold_min, self.mobil.threshold_max),
        )

    def _build_candidate(
        self,
        side: str,
        target_wp,
        ego,
        traffic: Sequence,
        world_map,
        surroundings: Surroundings,
        blocked_time: float,
    ) -> LaneCandidate:
        target_lead, target_lag = self._vehicles_in_lane(ego, traffic, world_map, target_wp)
        approach_speed = max(0.0, (target_lag.speed if target_lag else 0.0) - speed_mps(ego))
        politeness, threshold = self._dynamic_params(
            surroundings.local_density, blocked_time, approach_speed
        )

        ego_before = self._idm_accel(ego, surroundings.current_lead)
        ego_after = self._idm_accel(ego, target_lead)

        new_lag_before = 0.0
        new_lag_after = 0.0
        if target_lag is not None:
            adjusted_target_lead = None
            if target_lead is not None:
                adjusted_target_lead = NearbyVehicle(
                    target_lead.actor,
                    target_lag.gap + target_lead.gap,
                    target_lead.speed,
                    target_lag.gap + target_lead.gap,
                )
            new_lag_before = self._idm_accel(target_lag.actor, adjusted_target_lead)
            new_lag_after = self._idm_accel(
                target_lag.actor,
                NearbyVehicle(ego, target_lag.gap, speed_mps(ego), abs(target_lag.longitudinal)),
            )

        old_lag_before = 0.0
        old_lag_after = 0.0
        if surroundings.current_follower is not None:
            old_lag_before = self._idm_accel(
                surroundings.current_follower.actor,
                NearbyVehicle(ego, surroundings.current_follower.gap, speed_mps(ego), abs(surroundings.current_follower.longitudinal)),
            )
            adjusted_current_lead = None
            if surroundings.current_lead is not None:
                adjusted_current_lead = NearbyVehicle(
                    surroundings.current_lead.actor,
                    surroundings.current_follower.gap + surroundings.current_lead.gap,
                    surroundings.current_lead.speed,
                    surroundings.current_follower.gap + surroundings.current_lead.gap,
                )
            old_lag_after = self._idm_accel(surroundings.current_follower.actor, adjusted_current_lead)

        social_delta = (new_lag_after - new_lag_before) + (old_lag_after - old_lag_before)
        gain = (ego_after - ego_before) + politeness * social_delta
        safe = new_lag_after > -self.mobil.safe_decel and ego_after > -self.mobil.safe_decel
        surplus = gain - threshold

        reason = "ok"
        if not safe:
            reason = "unsafe_lag_or_ego_decel"
        elif surplus <= 0.0:
            reason = "insufficient_gain"

        return LaneCandidate(
            side=side,
            target_wp=target_wp,
            lead=target_lead,
            lag=target_lag,
            old_follower=surroundings.current_follower,
            politeness=politeness,
            threshold=threshold,
            approach_speed=approach_speed,
            density=surroundings.local_density,
            blocked_time=blocked_time,
            ego_before=ego_before,
            ego_after=ego_after,
            new_lag_before=new_lag_before,
            new_lag_after=new_lag_after,
            old_lag_before=old_lag_before,
            old_lag_after=old_lag_after,
            gain=gain,
            surplus=surplus,
            safe=safe,
            approved=safe and surplus > 0.0,
            reason=reason,
        )

    def _best_candidate(
        self,
        ego,
        traffic: Sequence,
        world_map,
        surroundings: Surroundings,
        blocked_time: float,
    ) -> Optional[LaneCandidate]:
        candidates = []
        if surroundings.left_wp is not None:
            candidates.append(
                self._build_candidate("left", surroundings.left_wp, ego, traffic, world_map, surroundings, blocked_time)
            )
        if surroundings.right_wp is not None:
            candidates.append(
                self._build_candidate("right", surroundings.right_wp, ego, traffic, world_map, surroundings, blocked_time)
            )
        if not candidates:
            return None
        approved = [candidate for candidate in candidates if candidate.approved]
        if approved:
            return max(approved, key=lambda candidate: candidate.surplus)
        return max(candidates, key=lambda candidate: candidate.surplus)

    def _is_following_pressure(self, surroundings: Surroundings, ego) -> bool:
        lead = surroundings.current_lead
        if lead is None:
            return False
        v = speed_mps(ego)
        follow_distance = max(14.0, v * 1.8)
        speed_pressure = lead.speed < min(self.idm.desired_speed_mps * 0.94, v + 1.5)
        return lead.gap < follow_distance and speed_pressure

    def _target_lookahead_waypoint(self, ego, surroundings: Surroundings):
        lookahead = clamp(speed_mps(ego) * 1.1, self.mobil.lookahead_min, self.mobil.lookahead_max)
        base_wp = surroundings.ego_wp
        if self.state == "EXECUTE_LC" and self.target_lane_key is not None:
            if surroundings.lane_key != self.target_lane_key and self.target_side is not None:
                adjacent = self._compatible_adjacent_lane(base_wp, self.target_side)
                if adjacent is not None:
                    base_wp = adjacent
        options = base_wp.next(lookahead)
        return options[0] if options else base_wp

    def _steer_to_waypoint(self, ego, target_wp) -> float:
        transform = ego.get_transform()
        loc = transform.location
        target = target_wp.transform.location
        desired_yaw = math.atan2(target.y - loc.y, target.x - loc.x)
        yaw = math.radians(transform.rotation.yaw)
        heading_error = norm_angle(desired_yaw - yaw)
        raw = clamp(self.mobil.steering_gain * heading_error, -1.0, 1.0)
        max_delta = 0.15
        limited = clamp(raw, self.prev_steer - max_delta, self.prev_steer + max_delta)
        self.prev_steer = 0.40 * self.prev_steer + 0.60 * limited
        return clamp(self.prev_steer, -1.0, 1.0)

    def _cooldown_time(self) -> float:
        if self.mobil.algorithm == "dynamic_mobil":
            return min(self.mobil.cooldown_time, 5.0)
        return self.mobil.cooldown_time

    def _control_from_accel(self, accel: float, steer: float, debug: Optional[DecisionDebug] = None):
        control = self.carla.VehicleControl()
        control.steer = steer
        control.manual_gear_shift = False
        if accel >= 0.0:
            target_throttle = clamp(
                0.18 + 0.60 * accel / max(0.1, self.idm.max_accel), 0.0, 0.85
            )
            target_brake = 0.0
        else:
            target_throttle = 0.0
            target_brake = clamp(
                -accel / max(0.1, self.idm.comfortable_decel) * 0.55, 0.0, 0.85
            )

        if target_brake > self.prev_brake:
            self.prev_brake = target_brake
        else:
            self.prev_brake = clamp(target_brake, self.prev_brake - 0.10, self.prev_brake)

        if target_throttle > self.prev_throttle:
            self.prev_throttle = clamp(
                target_throttle, self.prev_throttle, self.prev_throttle + 0.02
            )
        else:
            self.prev_throttle = target_throttle

        control.throttle = self.prev_throttle
        control.brake = self.prev_brake
        if debug is not None:
            debug.target_throttle = target_throttle
            debug.target_brake = target_brake
            debug.limited_throttle = control.throttle
            debug.limited_brake = control.brake
        return control

    def update(self, sim_time: float, ego, traffic: Sequence, world_map):
        debug = DecisionDebug(state=self.state)
        surroundings = self.sense(ego, traffic, world_map)
        if surroundings is None:
            return self.carla.VehicleControl(), debug

        following_pressure = self._is_following_pressure(surroundings, ego)
        holding_blocked_context = (
            self.blocked_since is not None
            and self.state in ("PREPARE_LC", "EXECUTE_LC")
        )
        if following_pressure or holding_blocked_context:
            if self.blocked_since is None:
                self.blocked_since = sim_time
            blocked_time = sim_time - self.blocked_since
        else:
            self.blocked_since = None
            blocked_time = 0.0

        debug.lead_gap = surroundings.current_lead.gap if surroundings.current_lead else None
        debug.lead_speed = surroundings.current_lead.speed if surroundings.current_lead else None
        debug.density = surroundings.local_density
        debug.blocked_time = blocked_time
        proximity_guard = (
            self._proximity_guard_accel(ego, traffic)
            if self.state == "EXECUTE_LC"
            else None
        )
        debug.proximity_guard_accel = proximity_guard

        if self.state == "EXECUTE_LC":
            if (
                self.target_lane_key is not None
                and surroundings.lane_key[1] == self.target_lane_key[1]
            ):
                self.state = "CRUISE"
                self.cooldown_until = sim_time + self._cooldown_time()
                debug.events.append(
                    {
                        "type": "lane_change_completed",
                        "time": sim_time,
                        "from_lane": self.start_lane_key,
                        "to_lane": self.target_lane_key,
                    }
                )
                self.prepare_since = None
                self.prepare_candidate = None
                self.lane_change_since = None
                self.start_lane_key = None
                self.target_lane_key = None
                self.target_side = None
            elif (
                self.lane_change_since is not None
                and sim_time - self.lane_change_since > self.mobil.lane_change_timeout
            ):
                self.state = "FOLLOW" if following_pressure else "CRUISE"
                self.cooldown_until = sim_time + self._cooldown_time()
                debug.events.append({"type": "lane_change_timeout", "time": sim_time})

        elif self.state == "PREPARE_LC":
            candidate = None
            if self.prepare_candidate is not None:
                target_wp = surroundings.left_wp if self.prepare_candidate.side == "left" else surroundings.right_wp
                if target_wp is not None:
                    candidate = self._build_candidate(
                        self.prepare_candidate.side,
                        target_wp,
                        ego,
                        traffic,
                        world_map,
                        surroundings,
                        blocked_time,
                    )
            current_gap = surroundings.current_lead.gap if surroundings.current_lead else None
            current_speed = surroundings.current_lead.speed if surroundings.current_lead else None
            current_lane_danger = (
                current_gap is not None
                and current_speed is not None
                and current_gap < max(5.0, speed_mps(ego) * 0.6)
                and current_speed < speed_mps(ego) * 0.6
            )
            if candidate is None or not candidate.approved:
                self.state = "FOLLOW" if following_pressure else "CRUISE"
                self.prepare_since = None
                self.prepare_candidate = None
                debug.events.append(
                    {
                        "type": "lane_change_aborted",
                        "time": sim_time,
                        "reason": candidate.reason if candidate else "target_lane_missing",
                    }
                )
            elif (
                self.prepare_since is not None
                and (
                    sim_time - self.prepare_since >= self.mobil.prepare_time
                    or current_lane_danger
                )
            ):
                self.state = "EXECUTE_LC"
                self.lane_change_since = sim_time
                self.start_lane_key = surroundings.lane_key
                self.target_lane_key = self._lane_key(candidate.target_wp)
                self.target_side = candidate.side
                self.prepare_candidate = candidate
                debug.events.append(
                    {
                        "type": "lane_change_started",
                        "time": sim_time,
                        "side": candidate.side,
                        "from_lane": self.start_lane_key,
                        "to_lane": self.target_lane_key,
                        "gain": candidate.gain,
                        "threshold": candidate.threshold,
                        "politeness": candidate.politeness,
                        "lag_id": candidate.lag.actor.id if candidate.lag else None,
                    }
                )

        else:
            self.state = "FOLLOW" if following_pressure else "CRUISE"
            if following_pressure and sim_time >= self.cooldown_until:
                candidate = self._best_candidate(ego, traffic, world_map, surroundings, blocked_time)
                if candidate is not None:
                    debug.politeness = candidate.politeness
                    debug.threshold = candidate.threshold
                    debug.gain = candidate.gain
                    debug.selected_side = candidate.side
                    debug.lag_id = candidate.lag.actor.id if candidate.lag else None
                if candidate is not None and candidate.approved:
                    self.state = "PREPARE_LC"
                    self.prepare_since = sim_time
                    self.prepare_candidate = candidate
                    debug.events.append(
                        {
                            "type": "lane_change_prepare",
                            "time": sim_time,
                            "side": candidate.side,
                            "gain": candidate.gain,
                            "threshold": candidate.threshold,
                            "politeness": candidate.politeness,
                            "lag_id": candidate.lag.actor.id if candidate.lag else None,
                        }
                    )

        debug.state = self.state
        if self.state == "EXECUTE_LC" and self.prepare_candidate is not None:
            accel_current = self._idm_accel(ego, surroundings.current_lead)
            accel_target = self._idm_accel(ego, self.prepare_candidate.lead)
            raw_accel = min(accel_current, accel_target)
            overlap_guard = self._side_overlap_guard_accel(ego, traffic)
            if overlap_guard is not None:
                raw_accel = min(raw_accel, overlap_guard)
            debug.current_lane_accel_cmd = accel_current
            debug.target_lane_accel_cmd = accel_target
            debug.overlap_guard_accel = overlap_guard
        else:
            raw_accel = self._idm_accel(ego, surroundings.current_lead)
        if proximity_guard is not None:
            raw_accel = min(raw_accel, proximity_guard)
        debug.raw_accel_cmd = raw_accel
        target_wp = self._target_lookahead_waypoint(ego, surroundings)
        steer = self._steer_to_waypoint(ego, target_wp)
        return self._control_from_accel(raw_accel, steer, debug), debug


class LaneChangeDataRecorder:
    """Record 20 Hz traces, lane-change events, and run-level metrics."""

    def __init__(
        self,
        output_dir: Optional[str],
        run_id: str,
        algorithm: str,
        seed: int,
        desired_speed_mps: float,
    ):
        self.output_dir = Path(output_dir) if output_dir else None
        self.run_id = run_id
        self.algorithm = algorithm
        self.seed = seed
        self.desired_speed_mps = desired_speed_mps
        self.rows: List[Dict[str, object]] = []
        self.events: List[Dict[str, object]] = []
        self.prev_lane: Optional[LaneKey] = None
        self.prev_speed: Optional[float] = None
        self.prev_comfort_accel: Optional[float] = None
        self.prev_filtered_kinematic_accel: Optional[float] = None
        self.prev_kinematic_accel: Optional[float] = None
        self.prev_raw_accel: Optional[float] = None
        self.prev_time: Optional[float] = None
        self.kinematic_accel_filter_tau_s = 0.35
        # Comfort jerk is evaluated after a passenger-scale longitudinal response.
        self.comfort_accel_filter_tau_s = 3.0
        self.distance_m = 0.0
        self.active_lag_windows: List[Dict[str, object]] = []
        self.completed_lag_windows: List[Dict[str, object]] = []
        self.pending_target_lag_id: Optional[int] = None

    @staticmethod
    def _is_actual_adjacent_lane_change(previous_lane: Optional[LaneKey], current_lane: Optional[LaneKey]) -> bool:
        if previous_lane is None or current_lane is None or previous_lane == current_lane:
            return False
        prev_road, prev_lane_id = previous_lane
        road, lane_id = current_lane
        if prev_road != road:
            return False
        if prev_lane_id == 0 or lane_id == 0:
            return False
        if (prev_lane_id > 0) != (lane_id > 0):
            return False
        return abs(prev_lane_id - lane_id) == 1

    def _find_new_lane_lag(self, ego, traffic: Sequence, world_map, carla_module):
        ego_wp = world_map.get_waypoint(
            ego.get_location(),
            project_to_road=True,
            lane_type=carla_module.LaneType.Driving,
        )
        if ego_wp is None:
            return None
        ego_tf = ego.get_transform()
        ego_loc = ego_tf.location
        forward = ego_tf.get_forward_vector()
        right = ego_tf.get_right_vector()
        best_actor = None
        best_longitudinal = None
        fallback_actor = None
        fallback_longitudinal = None
        for actor in traffic:
            if actor.id == ego.id or not actor.is_alive:
                continue
            wp = world_map.get_waypoint(
                actor.get_location(),
                project_to_road=True,
                lane_type=carla_module.LaneType.Driving,
            )
            loc = actor.get_location()
            longitudinal = (loc.x - ego_loc.x) * forward.x + (loc.y - ego_loc.y) * forward.y
            if longitudinal >= 0.0:
                continue

            exact_lane = wp is not None and (wp.road_id, wp.lane_id) == (ego_wp.road_id, ego_wp.lane_id)
            if exact_lane and (best_longitudinal is None or longitudinal > best_longitudinal):
                best_actor = actor
                best_longitudinal = longitudinal

            lateral = (loc.x - ego_loc.x) * right.x + (loc.y - ego_loc.y) * right.y
            actor_forward = actor.get_transform().get_forward_vector()
            alignment = (
                forward.x * actor_forward.x
                + forward.y * actor_forward.y
                + forward.z * actor_forward.z
            )
            if (
                abs(lateral) <= 2.4
                and alignment > 0.25
                and (fallback_longitudinal is None or longitudinal > fallback_longitudinal)
            ):
                fallback_actor = actor
                fallback_longitudinal = longitudinal
        return best_actor if best_actor is not None else fallback_actor

    def record(self, sim_time: float, ego, traffic: Sequence, world_map, carla_module, debug: DecisionDebug) -> None:
        ego_wp = world_map.get_waypoint(
            ego.get_location(),
            project_to_road=True,
            lane_type=carla_module.LaneType.Driving,
        )
        lane = (int(ego_wp.road_id), int(ego_wp.lane_id)) if ego_wp is not None else None
        v = speed_mps(ego)
        raw_accel = accel_longitudinal(ego)
        try:
            ego_control = ego.get_control()
        except (AttributeError, RuntimeError):
            ego_control = None
        control_accel = control_accel_proxy(ego_control)
        dt = 0.0 if self.prev_time is None else max(1e-3, sim_time - self.prev_time)
        accel_kinematic = (
            raw_accel
            if self.prev_speed is None
            else (v - self.prev_speed) / dt
        )
        if self.prev_filtered_kinematic_accel is None:
            filtered_kinematic_accel = accel_kinematic
            filtered_kinematic_jerk = 0.0
        else:
            alpha = self.kinematic_accel_filter_tau_s / (
                self.kinematic_accel_filter_tau_s + dt
            )
            filtered_kinematic_accel = (
                alpha * self.prev_filtered_kinematic_accel
                + (1.0 - alpha) * accel_kinematic
            )
            filtered_kinematic_jerk = (
                filtered_kinematic_accel - self.prev_filtered_kinematic_accel
            ) / dt

        if self.prev_comfort_accel is None:
            comfort_accel = control_accel
            comfort_jerk = 0.0
        else:
            alpha = self.comfort_accel_filter_tau_s / (
                self.comfort_accel_filter_tau_s + dt
            )
            comfort_accel = alpha * self.prev_comfort_accel + (1.0 - alpha) * control_accel
            comfort_jerk = (comfort_accel - self.prev_comfort_accel) / dt

        kinematic_jerk = (
            0.0
            if self.prev_kinematic_accel is None
            else (accel_kinematic - self.prev_kinematic_accel) / dt
        )
        raw_jerk = (
            0.0
            if self.prev_raw_accel is None
            else (raw_accel - self.prev_raw_accel) / dt
        )
        if self.prev_speed is not None:
            self.distance_m += 0.5 * (self.prev_speed + v) * dt

        completed_event = None
        for event in debug.events:
            copied = dict(event)
            copied["algorithm"] = self.algorithm
            copied["seed"] = self.seed
            self.events.append(copied)
            if copied.get("type") == "lane_change_started":
                self.pending_target_lag_id = copied.get("lag_id")
            elif copied.get("type") == "lane_change_completed":
                completed_event = copied

        detected_adjacent_change = self._is_actual_adjacent_lane_change(self.prev_lane, lane)
        if detected_adjacent_change or completed_event is not None:
            lag = None
            if self.pending_target_lag_id is not None:
                lag = next(
                    (
                        actor
                        for actor in traffic
                        if actor.id == self.pending_target_lag_id and actor.is_alive
                    ),
                    None,
                )
            if lag is None:
                lag = self._find_new_lane_lag(ego, traffic, world_map, carla_module)
            event = {
                "type": "actual_lane_change",
                "time": sim_time,
                "algorithm": self.algorithm,
                "seed": self.seed,
                "from_lane": self.prev_lane if detected_adjacent_change else completed_event.get("from_lane"),
                "to_lane": lane if detected_adjacent_change else completed_event.get("to_lane"),
                "lag_id": lag.id if lag is not None else None,
                "source": "map" if detected_adjacent_change else "controller",
            }
            self.events.append(event)
            self.pending_target_lag_id = None
            self.active_lag_windows.append(
                {
                    "start": sim_time,
                    "until": sim_time + 7.0,
                    "lag_id": lag.id if lag is not None else None,
                    "min_accel": 0.0,
                }
            )

        for window in self.active_lag_windows:
            if sim_time > float(window["until"]):
                continue
            lag_id = window.get("lag_id")
            if lag_id is None:
                continue
            lag_actor = next((actor for actor in traffic if actor.id == lag_id and actor.is_alive), None)
            if lag_actor is not None:
                window["min_accel"] = min(float(window["min_accel"]), accel_longitudinal(lag_actor))

        still_active = []
        for window in self.active_lag_windows:
            if sim_time <= float(window["until"]):
                still_active.append(window)
            else:
                self.completed_lag_windows.append(window)
        self.active_lag_windows = still_active

        self.rows.append(
            {
                "time": sim_time,
                "algorithm": self.algorithm,
                "seed": self.seed,
                "state": debug.state,
                "lane": str(lane),
                "speed_mps": v,
                "speed_kmh": v * 3.6,
                "accel_mps2": comfort_accel,
                "comfort_accel_mps2": comfort_accel,
                "control_accel_proxy_mps2": control_accel,
                "accel_kinematic_mps2": accel_kinematic,
                "filtered_kinematic_accel_mps2": filtered_kinematic_accel,
                "accel_raw_carla_mps2": raw_accel,
                "jerk_mps3": comfort_jerk,
                "kinematic_jerk_mps3": kinematic_jerk,
                "filtered_kinematic_jerk_mps3": filtered_kinematic_jerk,
                "raw_carla_jerk_mps3": raw_jerk,
                "lead_gap_m": debug.lead_gap,
                "lead_speed_mps": debug.lead_speed,
                "density": debug.density,
                "blocked_time_s": debug.blocked_time,
                "politeness": debug.politeness,
                "threshold_mps2": debug.threshold,
                "mobil_gain_mps2": debug.gain,
                "raw_accel_cmd_mps2": debug.raw_accel_cmd,
                "target_throttle": debug.target_throttle,
                "target_brake": debug.target_brake,
                "limited_throttle": debug.limited_throttle,
                "limited_brake": debug.limited_brake,
                "current_lane_accel_cmd_mps2": debug.current_lane_accel_cmd,
                "target_lane_accel_cmd_mps2": debug.target_lane_accel_cmd,
                "overlap_guard_accel_mps2": debug.overlap_guard_accel,
                "proximity_guard_accel_mps2": debug.proximity_guard_accel,
                "selected_side": debug.selected_side,
                "lag_id": debug.lag_id,
            }
        )
        self.prev_lane = lane
        self.prev_speed = v
        self.prev_comfort_accel = comfort_accel
        self.prev_filtered_kinematic_accel = filtered_kinematic_accel
        self.prev_kinematic_accel = accel_kinematic
        self.prev_raw_accel = raw_accel
        self.prev_time = sim_time

    def _invalid_lane_change_rate(self) -> float:
        actual = [event for event in self.events if event.get("type") == "actual_lane_change"]
        if not actual:
            return 0.0
        invalid = 0
        for idx, event in enumerate(actual[:-1]):
            next_event = actual[idx + 1]
            same_return = next_event.get("to_lane") == event.get("from_lane")
            fast_return = float(next_event.get("time", 9999.0)) - float(event.get("time", 0.0)) <= 8.0
            if same_return and fast_return:
                invalid += 1
        return invalid / float(len(actual))

    def finalize(self) -> Optional[Dict[str, object]]:
        if not self.output_dir:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)

        trace_path = self.output_dir / f"{self.run_id}_trace.csv"
        events_path = self.output_dir / f"{self.run_id}_events.csv"
        summary_path = self.output_dir / f"{self.run_id}_summary.json"

        if self.rows:
            with trace_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.rows[0].keys()))
                writer.writeheader()
                writer.writerows(self.rows)

        base_event_fields = [
            "algorithm",
            "seed",
            "type",
            "time",
            "side",
            "from_lane",
            "to_lane",
            "gain",
            "threshold",
            "politeness",
            "lag_id",
            "reason",
        ]
        extra_event_fields = sorted(
            {key for event in self.events for key in event.keys()} - set(base_event_fields)
        )
        event_fields = base_event_fields + extra_event_fields
        with events_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=event_fields)
            writer.writeheader()
            writer.writerows(self.events)

        duration = self.rows[-1]["time"] if self.rows else 0.0
        avg_speed = self.distance_m / max(1e-3, float(duration))
        abs_jerks = [abs(float(row["jerk_mps3"])) for row in self.rows]
        abs_filtered_kinematic_jerks = [
            abs(float(row["filtered_kinematic_jerk_mps3"])) for row in self.rows
        ]
        abs_raw_carla_jerks = [abs(float(row["raw_carla_jerk_mps3"])) for row in self.rows]
        max_jerk = max(abs_jerks, default=0.0)
        p95_jerk = percentile(abs_jerks, 0.95)
        actual_lane_changes = [event for event in self.events if event.get("type") == "actual_lane_change"]
        all_lag_windows = self.completed_lag_windows + self.active_lag_windows
        lag_decel_values = [
            float(window["min_accel"])
            for window in all_lag_windows
            if window.get("lag_id") is not None
        ]
        summary = {
            "run_id": self.run_id,
            "algorithm": self.algorithm,
            "seed": self.seed,
            "duration_s": duration,
            "distance_m": self.distance_m,
            "avg_speed_mps": avg_speed,
            "speed_keeping_ratio": avg_speed / max(0.1, self.desired_speed_mps),
            "lane_change_count": len(actual_lane_changes),
            "invalid_lane_change_rate": self._invalid_lane_change_rate(),
            "ego_max_jerk_mps3": max_jerk,
            "ego_p95_jerk_mps3": p95_jerk,
            "ego_max_filtered_kinematic_jerk_mps3": max(
                abs_filtered_kinematic_jerks, default=0.0
            ),
            "ego_p95_filtered_kinematic_jerk_mps3": percentile(
                abs_filtered_kinematic_jerks, 0.95
            ),
            "ego_max_raw_carla_jerk_mps3": max(abs_raw_carla_jerks, default=0.0),
            "lag_window_count": len(lag_decel_values),
            "lag_max_deceleration_mps2": min(lag_decel_values) if lag_decel_values else None,
            "trace_csv": str(trace_path),
            "events_csv": str(events_path),
        }
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        return summary


def controller_config_dict(idm: IDMConfig, mobil: MobilConfig) -> Dict[str, object]:
    return {"idm": asdict(idm), "mobil": asdict(mobil)}
