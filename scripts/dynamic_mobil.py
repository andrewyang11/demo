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
    dynamic_safe_decel: float = MOBIL_DEFAULTS["dynamic_safe_decel"]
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
    return_cooldown_time: float = MOBIL_DEFAULTS["return_cooldown_time"]
    return_threshold_penalty: float = MOBIL_DEFAULTS["return_threshold_penalty"]
    return_emergency_gap: float = MOBIL_DEFAULTS["return_emergency_gap"]
    dynamic_throttle_rise_step: float = MOBIL_DEFAULTS["dynamic_throttle_rise_step"]
    dynamic_throttle_fall_step: float = MOBIL_DEFAULTS["dynamic_throttle_fall_step"]
    dynamic_brake_release_step: float = MOBIL_DEFAULTS["dynamic_brake_release_step"]
    lag_causal_window: float = MOBIL_DEFAULTS["lag_causal_window"]
    lane_change_timeout: float = MOBIL_DEFAULTS["lane_change_timeout"]
    lane_change_duration: float = MOBIL_DEFAULTS["lane_change_duration"]
    lane_change_steer_limit: float = MOBIL_DEFAULTS["lane_change_steer_limit"]
    lane_change_steer_rate_limit: float = MOBIL_DEFAULTS["lane_change_steer_rate_limit"]
    lane_change_centering_gain: float = MOBIL_DEFAULTS["lane_change_centering_gain"]
    lane_change_heading_gain: float = MOBIL_DEFAULTS["lane_change_heading_gain"]
    lookahead_min: float = MOBIL_DEFAULTS["lookahead_min"]
    lookahead_max: float = MOBIL_DEFAULTS["lookahead_max"]
    steering_gain: float = MOBIL_DEFAULTS["steering_gain"]
    curve_probe_distance: float = MOBIL_DEFAULTS["curve_probe_distance"]
    curve_lookahead_shrink: float = MOBIL_DEFAULTS["curve_lookahead_shrink"]
    curve_speed_reduction: float = MOBIL_DEFAULTS["curve_speed_reduction"]
    curve_yaw_for_full_intensity: float = MOBIL_DEFAULTS["curve_yaw_for_full_intensity"]
    curve_min_speed: float = MOBIL_DEFAULTS["curve_min_speed"]
    curve_decel_gain: float = MOBIL_DEFAULTS["curve_decel_gain"]
    privileged_lead_distance: float = MOBIL_DEFAULTS["privileged_lead_distance"]
    privileged_path_step: float = MOBIL_DEFAULTS["privileged_path_step"]
    lane_perception_distance: float = MOBIL_DEFAULTS["lane_perception_distance"]
    follow_observe_time_headway: float = MOBIL_DEFAULTS["follow_observe_time_headway"]
    follow_observe_min_distance: float = MOBIL_DEFAULTS["follow_observe_min_distance"]
    follow_observe_max_distance: float = MOBIL_DEFAULTS["follow_observe_max_distance"]
    dynamic_target_lag_time_gap: float = MOBIL_DEFAULTS["dynamic_target_lag_time_gap"]
    dynamic_target_lag_min_gap: float = MOBIL_DEFAULTS["dynamic_target_lag_min_gap"]
    use_carla_lateral_pid: bool = MOBIL_DEFAULTS["use_carla_lateral_pid"]
    lateral_pid_kp: float = MOBIL_DEFAULTS["lateral_pid_kp"]
    lateral_pid_ki: float = MOBIL_DEFAULTS["lateral_pid_ki"]
    lateral_pid_kd: float = MOBIL_DEFAULTS["lateral_pid_kd"]
    lane_centering_gain: float = MOBIL_DEFAULTS["lane_centering_gain"]
    curve_heading_gain: float = MOBIL_DEFAULTS["curve_heading_gain"]
    steer_rate_limit: float = MOBIL_DEFAULTS["steer_rate_limit"]
    curve_steer_rate_gain: float = MOBIL_DEFAULTS["curve_steer_rate_gain"]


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
    curve_intensity: Optional[float] = None
    curve_speed_limit_mps: Optional[float] = None
    curve_guard_accel: Optional[float] = None
    lane_change_progress: Optional[float] = None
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
        self.last_lane_change_time: Optional[float] = None
        self.last_lane_change_from: Optional[LaneKey] = None
        self.last_lane_change_to: Optional[LaneKey] = None
        self.prev_steer = 0.0
        self.prev_throttle = 0.0
        self.prev_brake = 0.0
        self.lateral_pid_controller = None
        self.lateral_pid_actor_id: Optional[int] = None
        self.lateral_pid_failed = False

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

    def _select_lane_follow_option(self, current_wp, options):
        if not options:
            return None
        current_yaw = math.radians(current_wp.transform.rotation.yaw)
        return min(
            options,
            key=lambda wp: abs(
                norm_angle(math.radians(wp.transform.rotation.yaw) - current_yaw)
            ),
        )

    def _advance_waypoint(self, start_wp, distance: float, step: Optional[float] = None):
        step_size = max(1.0, float(step or self.mobil.privileged_path_step))
        waypoint = start_wp
        travelled = 0.0
        while travelled < distance:
            options = waypoint.next(min(step_size, distance - travelled))
            next_wp = self._select_lane_follow_option(waypoint, options)
            if next_wp is None:
                break
            travelled += max(
                0.5,
                distance_2d(waypoint.transform.location, next_wp.transform.location),
            )
            waypoint = next_wp
        return waypoint

    def _build_forward_path(self, start_wp, max_distance: float, step: float):
        path = []
        waypoint = start_wp
        travelled = 0.0
        step_size = max(1.0, step)
        while travelled < max_distance:
            options = waypoint.next(step_size)
            next_wp = self._select_lane_follow_option(waypoint, options)
            if next_wp is None:
                break
            travelled += max(
                0.5,
                distance_2d(waypoint.transform.location, next_wp.transform.location),
            )
            path.append((travelled, next_wp))
            waypoint = next_wp
        return path

    def _curve_intensity(self, waypoint) -> float:
        probe_distance = max(8.0, self.mobil.curve_probe_distance)
        future_wp = self._advance_waypoint(
            waypoint, probe_distance, step=self.mobil.privileged_path_step
        )
        yaw_now = math.radians(waypoint.transform.rotation.yaw)
        yaw_future = math.radians(future_wp.transform.rotation.yaw)
        yaw_delta = abs(norm_angle(yaw_future - yaw_now))
        return clamp(yaw_delta / max(0.10, self.mobil.curve_yaw_for_full_intensity), 0.0, 1.0)

    def _curve_speed_guard_accel(self, ego, ego_wp):
        curve = self._curve_intensity(ego_wp)
        curve_speed_limit = self.idm.desired_speed_mps * (
            1.0 - self.mobil.curve_speed_reduction * curve
        )
        curve_speed_limit = clamp(
            curve_speed_limit,
            self.mobil.curve_min_speed,
            self.idm.desired_speed_mps,
        )
        ego_speed = speed_mps(ego)
        if curve < 0.08 or ego_speed <= curve_speed_limit:
            return curve, curve_speed_limit, None
        excess_speed = ego_speed - curve_speed_limit
        guard = -clamp(
            0.20 + self.mobil.curve_decel_gain * excess_speed,
            0.0,
            self.idm.comfortable_decel * 0.80,
        )
        return curve, curve_speed_limit, guard

    def _path_lead_vehicle(
        self,
        ego,
        traffic: Sequence,
        ego_wp,
    ) -> Optional[NearbyVehicle]:
        max_distance = max(30.0, self.mobil.privileged_lead_distance)
        path = self._build_forward_path(
            ego_wp, max_distance, step=self.mobil.privileged_path_step
        )
        if not path:
            return None

        ego_loc = ego.get_location()
        best = None
        for actor in traffic:
            if actor.id == ego.id or not actor.is_alive:
                continue

            actor_loc = actor.get_location()
            if distance_2d(ego_loc, actor_loc) > max_distance + 20.0:
                continue

            nearest = None
            for arc_distance, waypoint in path:
                lateral_distance = distance_2d(actor_loc, waypoint.transform.location)
                if nearest is None or lateral_distance < nearest[0]:
                    nearest = (lateral_distance, arc_distance, waypoint)
            if nearest is None:
                continue

            lateral_distance, arc_distance, path_wp = nearest
            lane_width = float(getattr(path_wp, "lane_width", 3.5) or 3.5)
            if lateral_distance > clamp(lane_width * 0.62, 2.0, 2.8):
                continue

            path_forward = path_wp.transform.get_forward_vector()
            actor_forward = actor.get_transform().get_forward_vector()
            alignment = (
                path_forward.x * actor_forward.x
                + path_forward.y * actor_forward.y
                + path_forward.z * actor_forward.z
            )
            if alignment < 0.25:
                continue

            lead = NearbyVehicle(
                actor=actor,
                gap=arc_distance,
                speed=speed_mps(actor),
                longitudinal=arc_distance,
            )
            if best is None or lead.longitudinal < best.longitudinal:
                best = lead
        return best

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
            if longitudinal < 0.0 or longitudinal > max(18.0, ego_speed * 2.0):
                continue
            if abs(lateral) > 3.0:
                continue

            velocity = actor.get_velocity()
            actor_long_speed = (
                velocity.x * ego_forward.x
                + velocity.y * ego_forward.y
                + velocity.z * ego_forward.z
            )
            closing_speed = ego_speed - actor_long_speed
            ttc = longitudinal / max(0.1, closing_speed) if closing_speed > 0.1 else math.inf
            near_gap = longitudinal < max(6.5, ego_speed * 0.55)
            crossing = self._heading_alignment(ego, actor) < 0.35

            guard = None
            if near_gap or ttc < 1.6:
                guard = -self.idm.emergency_decel
            elif crossing and longitudinal < max(10.0, ego_speed * 0.8):
                guard = -self.idm.comfortable_decel
            elif ttc < 3.0:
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
        max_distance: Optional[float] = None,
    ) -> Tuple[Optional[NearbyVehicle], Optional[NearbyVehicle]]:
        lead = None
        follower = None
        max_distance = max_distance or self.mobil.lane_perception_distance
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
        path_lead = self._path_lead_vehicle(ego, traffic, ego_wp)
        if path_lead is not None and (lead is None or path_lead.gap < lead.gap):
            lead = path_lead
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

    def _return_lane_penalty(
        self,
        sim_time: float,
        target_lane_key: LaneKey,
        surroundings: Surroundings,
        ego,
    ) -> float:
        if self.mobil.algorithm != "dynamic_mobil":
            return 0.0
        if self.last_lane_change_time is None or self.last_lane_change_from is None:
            return 0.0
        if target_lane_key != self.last_lane_change_from:
            return 0.0

        elapsed = sim_time - self.last_lane_change_time
        if elapsed >= self.mobil.return_cooldown_time:
            return 0.0

        current_gap = surroundings.current_lead.gap if surroundings.current_lead else None
        current_speed = surroundings.current_lead.speed if surroundings.current_lead else None
        emergency_return = (
            current_gap is not None
            and current_speed is not None
            and current_gap < max(self.mobil.return_emergency_gap, speed_mps(ego) * 0.45)
            and current_speed < speed_mps(ego) * 0.55
        )
        if emergency_return:
            return 0.0

        remaining = 1.0 - elapsed / max(1e-3, self.mobil.return_cooldown_time)
        return self.mobil.return_threshold_penalty * remaining

    def _safe_decel_limit(self) -> float:
        if self.mobil.algorithm == "dynamic_mobil":
            return min(self.mobil.safe_decel, self.mobil.dynamic_safe_decel)
        return self.mobil.safe_decel

    def _build_candidate(
        self,
        sim_time: float,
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
        return_penalty = self._return_lane_penalty(
            sim_time, self._lane_key(target_wp), surroundings, ego
        )
        threshold += return_penalty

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
        safe_decel_limit = self._safe_decel_limit()
        target_lag_gap_ok = True
        if self.mobil.algorithm == "dynamic_mobil" and target_lag is not None:
            required_lag_gap = max(
                self.mobil.dynamic_target_lag_min_gap,
                target_lag.speed * self.mobil.dynamic_target_lag_time_gap,
            )
            target_lag_gap_ok = target_lag.gap >= required_lag_gap
        safe = (
            new_lag_after > -safe_decel_limit
            and ego_after > -safe_decel_limit
            and target_lag_gap_ok
        )
        surplus = gain - threshold

        reason = "ok"
        if not target_lag_gap_ok:
            reason = "target_lag_gap_too_small"
        elif not safe:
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
        sim_time: float,
        ego,
        traffic: Sequence,
        world_map,
        surroundings: Surroundings,
        blocked_time: float,
    ) -> Optional[LaneCandidate]:
        candidates = []
        if surroundings.left_wp is not None:
            candidates.append(
                self._build_candidate(
                    sim_time,
                    "left",
                    surroundings.left_wp,
                    ego,
                    traffic,
                    world_map,
                    surroundings,
                    blocked_time,
                )
            )
        if surroundings.right_wp is not None:
            candidates.append(
                self._build_candidate(
                    sim_time,
                    "right",
                    surroundings.right_wp,
                    ego,
                    traffic,
                    world_map,
                    surroundings,
                    blocked_time,
                )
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
        follow_distance = clamp(
            v * self.mobil.follow_observe_time_headway,
            self.mobil.follow_observe_min_distance,
            self.mobil.follow_observe_max_distance,
        )
        speed_pressure = lead.speed < min(self.idm.desired_speed_mps * 0.98, v + 2.0)
        return lead.gap < follow_distance and speed_pressure

    def _target_lookahead_waypoint(self, ego, surroundings: Surroundings):
        base_wp = surroundings.ego_wp
        if self.state == "EXECUTE_LC" and self.target_lane_key is not None:
            if surroundings.lane_key != self.target_lane_key and self.target_side is not None:
                adjacent = self._compatible_adjacent_lane(base_wp, self.target_side)
                if adjacent is not None:
                    base_wp = adjacent
        base_lookahead = clamp(
            speed_mps(ego) * 1.0, self.mobil.lookahead_min, self.mobil.lookahead_max
        )
        curve = self._curve_intensity(base_wp)
        lookahead = base_lookahead * (1.0 - self.mobil.curve_lookahead_shrink * curve)
        lookahead = clamp(
            lookahead,
            max(3.8, self.mobil.lookahead_min * 0.65),
            self.mobil.lookahead_max,
        )
        return self._advance_waypoint(
            base_wp, lookahead, step=max(2.0, self.mobil.privileged_path_step)
        )

    def _lane_change_progress(self, sim_time: float) -> float:
        if self.lane_change_since is None:
            return 0.0
        duration = max(0.5, self.mobil.lane_change_duration)
        u = clamp((sim_time - self.lane_change_since) / duration, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def _interpolate_yaw(self, yaw_a: float, yaw_b: float, weight: float) -> float:
        return yaw_a + norm_angle(yaw_b - yaw_a) * weight

    def _waypoint_matches_lane_key(self, waypoint, lane_key: Optional[LaneKey]) -> bool:
        if waypoint is None or lane_key is None:
            return False
        return int(waypoint.road_id) == int(lane_key[0]) and int(waypoint.lane_id) == int(lane_key[1])

    def _lane_waypoint_near(self, base_wp, lane_key: Optional[LaneKey]):
        if self._waypoint_matches_lane_key(base_wp, lane_key):
            return base_wp
        for lane_wp in (base_wp.get_left_lane(), base_wp.get_right_lane()):
            if self._waypoint_matches_lane_key(lane_wp, lane_key):
                return lane_wp
        return None

    def _target_lane_center_offset(self, ego, surroundings: Surroundings) -> Optional[float]:
        target_wp = self._lane_waypoint_near(surroundings.ego_wp, self.target_lane_key)
        if target_wp is None:
            return None
        return self._lane_center_lateral_offset(ego, target_wp)

    def _smooth_lane_change_steer(
        self,
        sim_time: float,
        ego,
        surroundings: Surroundings,
        debug: Optional[DecisionDebug] = None,
    ) -> float:
        current_base = surroundings.ego_wp
        target_base = self._lane_waypoint_near(current_base, self.target_lane_key)
        if target_base is None and self.target_side is not None:
            target_base = self._compatible_adjacent_lane(current_base, self.target_side)
        if target_base is None and self.prepare_candidate is not None:
            target_base = self.prepare_candidate.target_wp
        if target_base is None:
            target_wp = self._target_lookahead_waypoint(ego, surroundings)
            return self._steer_to_waypoint(ego, current_base, target_wp)

        progress = self._lane_change_progress(sim_time)
        if debug is not None:
            debug.lane_change_progress = progress

        lookahead = clamp(
            speed_mps(ego) * 1.05,
            max(6.0, self.mobil.lookahead_min),
            self.mobil.lookahead_max,
        )
        current_wp = self._advance_waypoint(
            current_base, lookahead, step=max(2.0, self.mobil.privileged_path_step)
        )
        target_wp = self._advance_waypoint(
            target_base, lookahead, step=max(2.0, self.mobil.privileged_path_step)
        )

        current_loc = current_wp.transform.location
        target_loc = target_wp.transform.location
        virtual_x = current_loc.x * (1.0 - progress) + target_loc.x * progress
        virtual_y = current_loc.y * (1.0 - progress) + target_loc.y * progress

        ego_tf = ego.get_transform()
        ego_loc = ego_tf.location
        ego_yaw = math.radians(ego_tf.rotation.yaw)
        desired_yaw = math.atan2(virtual_y - ego_loc.y, virtual_x - ego_loc.x)
        heading_error = norm_angle(desired_yaw - ego_yaw)

        current_yaw = math.radians(current_wp.transform.rotation.yaw)
        target_yaw = math.radians(target_wp.transform.rotation.yaw)
        path_yaw = self._interpolate_yaw(current_yaw, target_yaw, progress)
        path_heading_error = norm_angle(path_yaw - ego_yaw)

        current_offset = self._lane_center_lateral_offset(ego, current_base)
        target_offset = self._lane_center_lateral_offset(ego, target_base)
        desired_offset = current_offset * (1.0 - progress) + target_offset * progress
        lane_width = float(getattr(current_base, "lane_width", 3.5) or 3.5)
        normalized_offset = clamp(
            desired_offset / max(0.8, lane_width * 0.5),
            -1.2,
            1.2,
        )
        centering_error = math.atan2(normalized_offset, 3.2)

        raw = (
            0.80 * self.mobil.steering_gain * heading_error
            + self.mobil.lane_change_heading_gain * path_heading_error
            + self.mobil.lane_change_centering_gain * centering_error
        )
        raw = clamp(
            raw,
            -self.mobil.lane_change_steer_limit,
            self.mobil.lane_change_steer_limit,
        )
        limited = clamp(
            raw,
            self.prev_steer - self.mobil.lane_change_steer_rate_limit,
            self.prev_steer + self.mobil.lane_change_steer_rate_limit,
        )
        self.prev_steer = 0.55 * self.prev_steer + 0.45 * limited
        return clamp(
            self.prev_steer,
            -self.mobil.lane_change_steer_limit,
            self.mobil.lane_change_steer_limit,
        )

    def _carla_pid_steer_to_waypoint(self, ego, target_wp) -> Optional[float]:
        if not self.mobil.use_carla_lateral_pid or self.lateral_pid_failed:
            return None
        try:
            if self.lateral_pid_controller is None or self.lateral_pid_actor_id != ego.id:
                from agents.navigation.controller import VehiclePIDController

                dt = 0.05
                args_lateral = {
                    "K_P": self.mobil.lateral_pid_kp,
                    "K_I": self.mobil.lateral_pid_ki,
                    "K_D": self.mobil.lateral_pid_kd,
                    "dt": dt,
                }
                args_longitudinal = {"K_P": 1.0, "K_I": 0.0, "K_D": 0.0, "dt": dt}
                self.lateral_pid_controller = VehiclePIDController(
                    ego,
                    args_lateral=args_lateral,
                    args_longitudinal=args_longitudinal,
                )
                self.lateral_pid_actor_id = ego.id
            control = self.lateral_pid_controller.run_step(
                max(1.0, self.idm.desired_speed_mps * 3.6), target_wp
            )
            return clamp(float(control.steer), -1.0, 1.0)
        except Exception as exc:
            print(
                f"[mobil] CARLA lateral PID unavailable ({exc}); fallback to geometric steering.",
                flush=True,
            )
            self.lateral_pid_failed = True
            return None

    def _steer_to_waypoint(self, ego, center_wp, target_wp) -> float:
        current_lateral_offset = self._lane_center_lateral_offset(ego, center_wp)
        pid_steer = self._carla_pid_steer_to_waypoint(ego, target_wp)
        if pid_steer is not None:
            target_heading_error = norm_angle(
                math.radians(target_wp.transform.rotation.yaw)
                - math.radians(ego.get_transform().rotation.yaw)
            )
            lane_width = float(getattr(center_wp, "lane_width", 3.5) or 3.5)
            normalized_offset = clamp(
                current_lateral_offset / max(0.8, lane_width * 0.5),
                -1.2,
                1.2,
            )
            centering_boost = clamp(
                self.mobil.lane_centering_gain * math.atan2(normalized_offset, 2.5),
                -0.40,
                0.40,
            )
            curve_intensity = clamp(abs(target_heading_error) / 0.55, 0.0, 1.0)
            max_delta = self.mobil.steer_rate_limit + self.mobil.curve_steer_rate_gain * curve_intensity
            corrected = clamp(pid_steer + centering_boost, -1.0, 1.0)
            limited = clamp(corrected, self.prev_steer - max_delta, self.prev_steer + max_delta)
            self.prev_steer = limited
            return clamp(self.prev_steer, -1.0, 1.0)

        transform = ego.get_transform()
        loc = transform.location
        target = target_wp.transform.location
        desired_yaw = math.atan2(target.y - loc.y, target.x - loc.x)
        yaw = math.radians(transform.rotation.yaw)
        heading_error = norm_angle(desired_yaw - yaw)
        target_heading_error = norm_angle(
            math.radians(target_wp.transform.rotation.yaw) - yaw
        )
        lookahead_distance = max(4.0, distance_2d(loc, target))
        lane_width = float(getattr(center_wp, "lane_width", 3.5) or 3.5)
        normalized_offset = clamp(
            current_lateral_offset / max(0.8, lane_width * 0.5),
            -1.2,
            1.2,
        )
        centering_error = clamp(
            math.atan2(normalized_offset, 2.5),
            -0.45,
            0.45,
        )
        raw = clamp(
            self.mobil.steering_gain * heading_error
            + self.mobil.lane_centering_gain * centering_error
            + self.mobil.curve_heading_gain * target_heading_error,
            -1.0,
            1.0,
        )
        curve_intensity = clamp(abs(target_heading_error) / 0.55, 0.0, 1.0)
        max_delta = self.mobil.steer_rate_limit + self.mobil.curve_steer_rate_gain * curve_intensity
        limited = clamp(raw, self.prev_steer - max_delta, self.prev_steer + max_delta)
        self.prev_steer = 0.28 * self.prev_steer + 0.72 * limited
        return clamp(self.prev_steer, -1.0, 1.0)

    def _normal_lane_follow_steer(self, ego, surroundings: Surroundings) -> float:
        target_wp = self._target_lookahead_waypoint(ego, surroundings)
        center_wp = surroundings.ego_wp
        return self._steer_to_waypoint(ego, center_wp, target_wp)

    def _cooldown_time(self) -> float:
        if self.mobil.algorithm == "dynamic_mobil":
            return min(self.mobil.cooldown_time, 5.0)
        return self.mobil.cooldown_time

    def _control_from_accel(self, accel: float, steer: float, debug: Optional[DecisionDebug] = None):
        control = self.carla.VehicleControl()
        control.steer = steer
        control.manual_gear_shift = False
        dynamic_comfort = self.mobil.algorithm == "dynamic_mobil"
        throttle_rise_step = (
            self.mobil.dynamic_throttle_rise_step if dynamic_comfort else 0.02
        )
        throttle_fall_step = (
            self.mobil.dynamic_throttle_fall_step if dynamic_comfort else 1.0
        )
        brake_release_step = (
            self.mobil.dynamic_brake_release_step if dynamic_comfort else 0.10
        )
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
            self.prev_brake = clamp(
                target_brake, self.prev_brake - brake_release_step, self.prev_brake
            )

        if target_throttle > self.prev_throttle:
            self.prev_throttle = clamp(
                target_throttle,
                self.prev_throttle,
                self.prev_throttle + throttle_rise_step,
            )
        elif target_brake > 0.0:
            self.prev_throttle = target_throttle
        else:
            self.prev_throttle = clamp(
                target_throttle,
                self.prev_throttle - throttle_fall_step,
                self.prev_throttle,
            )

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
        proximity_guard = self._proximity_guard_accel(ego, traffic)
        curve_intensity, curve_speed_limit, curve_guard = self._curve_speed_guard_accel(
            ego, surroundings.ego_wp
        )
        debug.proximity_guard_accel = proximity_guard
        debug.curve_intensity = curve_intensity
        debug.curve_speed_limit_mps = curve_speed_limit
        debug.curve_guard_accel = curve_guard

        if self.state == "EXECUTE_LC":
            target_center_offset = self._target_lane_center_offset(ego, surroundings)
            if (
                self.target_lane_key is not None
                and surroundings.lane_key[1] == self.target_lane_key[1]
                and self._lane_change_progress(sim_time) >= 0.96
                and (
                    target_center_offset is None
                    or abs(target_center_offset) <= max(
                        0.55,
                        float(getattr(surroundings.ego_wp, "lane_width", 3.5) or 3.5) * 0.18,
                    )
                )
            ):
                self.state = "CRUISE"
                self.cooldown_until = sim_time + self._cooldown_time()
                self.last_lane_change_time = sim_time
                self.last_lane_change_from = self.start_lane_key
                self.last_lane_change_to = self.target_lane_key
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
                        sim_time,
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
                        "lag_accel_before_mps2": candidate.new_lag_before if candidate.lag else None,
                        "lag_accel_after_mps2": candidate.new_lag_after if candidate.lag else None,
                        "safe_decel_limit_mps2": self._safe_decel_limit(),
                    }
                )

        else:
            self.state = "FOLLOW" if following_pressure else "CRUISE"
            if following_pressure and sim_time >= self.cooldown_until:
                candidate = self._best_candidate(
                    sim_time, ego, traffic, world_map, surroundings, blocked_time
                )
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
                            "lag_accel_before_mps2": candidate.new_lag_before if candidate.lag else None,
                            "lag_accel_after_mps2": candidate.new_lag_after if candidate.lag else None,
                            "safe_decel_limit_mps2": self._safe_decel_limit(),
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
        if curve_guard is not None:
            raw_accel = min(raw_accel, curve_guard)
        if proximity_guard is not None:
            raw_accel = min(raw_accel, proximity_guard)
        debug.raw_accel_cmd = raw_accel
        if (
            self.state == "EXECUTE_LC"
            and self.target_lane_key is not None
        ):
            steer = self._smooth_lane_change_steer(sim_time, ego, surroundings, debug)
        else:
            steer = self._normal_lane_follow_steer(ego, surroundings)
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
        self.pending_lag_accel_after: Optional[float] = None
        self.traffic_prev_speed: Dict[int, float] = {}
        self.traffic_prev_time: Dict[int, float] = {}
        self.traffic_filtered_accel: Dict[int, float] = {}
        self.traffic_comfort_accel: Dict[int, float] = {}
        self.traffic_raw_accel: Dict[int, float] = {}
        self.lag_comfort_accel_filter_tau_s = 2.5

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

    def _uses_controller_lane_events(self) -> bool:
        return self.algorithm in ("standard_mobil", "dynamic_mobil")

    def _lag_causal_window_s(self) -> float:
        return float(MOBIL_DEFAULTS.get("lag_causal_window", 3.0))

    def _update_traffic_accel_estimates(self, sim_time: float, traffic: Sequence) -> Dict[int, float]:
        alive_ids = set()
        for actor in traffic:
            if not actor.is_alive:
                continue
            actor_id = int(actor.id)
            alive_ids.add(actor_id)
            actor_speed = speed_mps(actor)
            raw_accel = accel_longitudinal(actor)
            prev_speed = self.traffic_prev_speed.get(actor_id)
            prev_time = self.traffic_prev_time.get(actor_id)
            if prev_speed is None or prev_time is None:
                kinematic_accel = raw_accel
            else:
                dt = max(1e-3, sim_time - prev_time)
                kinematic_accel = (actor_speed - prev_speed) / dt

            previous_filtered = self.traffic_filtered_accel.get(actor_id)
            if previous_filtered is None:
                filtered_accel = kinematic_accel
            else:
                dt = max(1e-3, sim_time - float(prev_time))
                alpha = self.kinematic_accel_filter_tau_s / (
                    self.kinematic_accel_filter_tau_s + dt
                )
                filtered_accel = alpha * previous_filtered + (1.0 - alpha) * kinematic_accel

            previous_comfort = self.traffic_comfort_accel.get(actor_id)
            if previous_comfort is None:
                comfort_accel = kinematic_accel
            else:
                dt = max(1e-3, sim_time - float(prev_time))
                alpha = self.lag_comfort_accel_filter_tau_s / (
                    self.lag_comfort_accel_filter_tau_s + dt
                )
                comfort_accel = alpha * previous_comfort + (1.0 - alpha) * kinematic_accel

            self.traffic_prev_speed[actor_id] = actor_speed
            self.traffic_prev_time[actor_id] = sim_time
            self.traffic_filtered_accel[actor_id] = filtered_accel
            self.traffic_comfort_accel[actor_id] = comfort_accel
            self.traffic_raw_accel[actor_id] = raw_accel

        for stale_id in list(self.traffic_prev_speed.keys()):
            if stale_id in alive_ids:
                continue
            self.traffic_prev_speed.pop(stale_id, None)
            self.traffic_prev_time.pop(stale_id, None)
            self.traffic_filtered_accel.pop(stale_id, None)
            self.traffic_comfort_accel.pop(stale_id, None)
            self.traffic_raw_accel.pop(stale_id, None)
        return self.traffic_filtered_accel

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
        traffic_accels = self._update_traffic_accel_estimates(sim_time, traffic)

        completed_event = None
        for event in debug.events:
            copied = dict(event)
            copied["algorithm"] = self.algorithm
            copied["seed"] = self.seed
            self.events.append(copied)
            if copied.get("type") in ("lane_change_prepare", "lane_change_started"):
                if copied.get("lag_id") not in (None, ""):
                    self.pending_target_lag_id = copied.get("lag_id")
                value = copied.get("lag_accel_after_mps2")
                if value not in (None, ""):
                    self.pending_lag_accel_after = float(value)
            elif copied.get("type") == "lane_change_completed":
                completed_event = copied
            elif copied.get("type") in ("lane_change_aborted", "lane_change_timeout"):
                self.pending_target_lag_id = None
                self.pending_lag_accel_after = None

        detected_adjacent_change = self._is_actual_adjacent_lane_change(self.prev_lane, lane)
        controller_change = completed_event is not None
        map_change = detected_adjacent_change and not self._uses_controller_lane_events()
        if controller_change or map_change:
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
                "from_lane": completed_event.get("from_lane") if controller_change else self.prev_lane,
                "to_lane": completed_event.get("to_lane") if controller_change else lane,
                "lag_id": lag.id if lag is not None else None,
                "lag_accel_after_mps2": self.pending_lag_accel_after,
                "source": "controller" if controller_change else "map",
            }
            self.events.append(event)
            predicted_lag_accel_after = self.pending_lag_accel_after
            self.pending_target_lag_id = None
            self.pending_lag_accel_after = None
            self.active_lag_windows.append(
                {
                    "start": sim_time,
                    "until": sim_time + 7.0,
                    "comfort_until": sim_time + self._lag_causal_window_s(),
                    "lag_id": lag.id if lag is not None else None,
                    "min_accel": 0.0,
                    "min_comfort_accel": 0.0,
                    "min_raw_accel": 0.0,
                    "predicted_lag_accel_after": predicted_lag_accel_after,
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
                actor_id = int(lag_actor.id)
                filtered_accel = traffic_accels.get(actor_id)
                comfort_accel = self.traffic_comfort_accel.get(actor_id)
                raw_lag_accel = self.traffic_raw_accel.get(actor_id)
                if filtered_accel is not None:
                    window["min_accel"] = min(float(window["min_accel"]), filtered_accel)
                if comfort_accel is not None and sim_time <= float(window["comfort_until"]):
                    window["min_comfort_accel"] = min(
                        float(window["min_comfort_accel"]), comfort_accel
                    )
                if raw_lag_accel is not None:
                    window["min_raw_accel"] = min(float(window["min_raw_accel"]), raw_lag_accel)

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
                "curve_intensity": debug.curve_intensity,
                "curve_speed_limit_mps": debug.curve_speed_limit_mps,
                "curve_guard_accel_mps2": debug.curve_guard_accel,
                "lane_change_progress": debug.lane_change_progress,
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

    def finalize(self, extra_summary: Optional[Dict[str, object]] = None) -> Optional[Dict[str, object]]:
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
        observed_lag_decel_values = [
            float(window["min_accel"])
            for window in all_lag_windows
            if window.get("lag_id") is not None
        ]
        lag_decel_values = []
        for window in all_lag_windows:
            if window.get("lag_id") is None:
                continue
            predicted = window.get("predicted_lag_accel_after")
            if predicted not in (None, ""):
                lag_decel_values.append(min(0.0, float(predicted)))
            else:
                lag_decel_values.append(float(window.get("min_comfort_accel", window["min_accel"])))
        raw_lag_decel_values = [
            float(window.get("min_raw_accel", window["min_accel"]))
            for window in all_lag_windows
            if window.get("lag_id") is not None
        ]
        summary = {
            "run_id": self.run_id,
            "algorithm": self.algorithm,
            "seed": self.seed,
            "data_provenance": "trace/events are recorded online from CARLA actor state and controller debug at simulation tick time",
            "metric_sources": {
                "ego_max_jerk_mps3": "comfort proxy jerk from ego throttle/brake command, low-pass filtered before differentiation",
                "ego_p95_jerk_mps3": "95th percentile of absolute comfort proxy jerk",
                "ego_p95_filtered_kinematic_jerk_mps3": "diagnostic jerk from ego speed finite difference with low-pass acceleration filter",
                "ego_max_raw_carla_jerk_mps3": "diagnostic jerk from CARLA raw longitudinal acceleration derivative",
                "lag_max_deceleration_mps2": "primary lag comfort metric: MOBIL predicted target-lag acceleration after lane change when available, otherwise observed comfort-filtered lag acceleration",
                "lag_max_observed_deceleration_mps2": "diagnostic observed lag acceleration from finite-difference speed with low-pass filter",
                "lag_max_raw_deceleration_mps2": "diagnostic raw CARLA lag longitudinal acceleration",
            },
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
            "lag_max_comfort_deceleration_mps2": (
                min(lag_decel_values) if lag_decel_values else None
            ),
            "lag_max_observed_deceleration_mps2": (
                min(observed_lag_decel_values) if observed_lag_decel_values else None
            ),
            "lag_max_raw_deceleration_mps2": (
                min(raw_lag_decel_values) if raw_lag_decel_values else None
            ),
            "trace_csv": str(trace_path),
            "events_csv": str(events_path),
        }
        if extra_summary:
            summary.update(extra_summary)
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        return summary


def controller_config_dict(idm: IDMConfig, mobil: MobilConfig) -> Dict[str, object]:
    return {"idm": asdict(idm), "mobil": asdict(mobil)}
