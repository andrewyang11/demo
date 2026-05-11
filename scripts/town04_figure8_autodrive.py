"""Town04 figure-8 autonomous driving scenario for CARLA.

Features:
- Loads Town04 in synchronous mode.
- Locates the densest junction area (usually the figure-8 interchange).
- Spawns ego vehicle + mixed traffic flow.
- Enables ego autonomous driving with cruise/follow/lane-change/overtake behavior:
  - BehaviorAgent when available.
  - Traffic Manager fallback when agent API is unavailable.
"""

from __future__ import annotations

import argparse
import math
import random
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from carla_bootstrap import import_carla
    from config import ALGORITHMS, SCENARIO_DEFAULTS
    from dynamic_mobil import (
        DecisionDebug,
        IDMConfig,
        IDMMobilController,
        LaneChangeDataRecorder,
        MobilConfig,
        clamp,
        controller_config_dict,
        norm_angle,
        speed_mps,
    )
except ImportError:
    # Support `python -m scripts.town04_figure8_autodrive`
    from scripts.carla_bootstrap import import_carla
    from scripts.config import ALGORITHMS, SCENARIO_DEFAULTS
    from scripts.dynamic_mobil import (
        DecisionDebug,
        IDMConfig,
        IDMMobilController,
        LaneChangeDataRecorder,
        MobilConfig,
        clamp,
        controller_config_dict,
        norm_angle,
        speed_mps,
    )


@dataclass
class ScenarioConfig:
    host: str = SCENARIO_DEFAULTS["host"]
    port: int = SCENARIO_DEFAULTS["port"]
    tm_port: int = SCENARIO_DEFAULTS["tm_port"]
    timeout: float = SCENARIO_DEFAULTS["timeout"]
    town: str = SCENARIO_DEFAULTS["town"]
    traffic_count: int = SCENARIO_DEFAULTS["traffic_count"]
    radius: float = SCENARIO_DEFAULTS["radius"]
    duration: float = SCENARIO_DEFAULTS["duration"]
    fps: float = SCENARIO_DEFAULTS["fps"]
    seed: int = SCENARIO_DEFAULTS["seed"]
    no_rendering: bool = SCENARIO_DEFAULTS["no_rendering"]
    algorithm: str = SCENARIO_DEFAULTS["algorithm"]
    ego_behavior: str = SCENARIO_DEFAULTS["ego_behavior"]
    ego_target_speed: float = SCENARIO_DEFAULTS["ego_target_speed"]
    blocker_distance: float = SCENARIO_DEFAULTS["blocker_distance"]
    traffic_spawn_spacing: float = SCENARIO_DEFAULTS["traffic_spawn_spacing"]
    traffic_spawn_min_gap: float = SCENARIO_DEFAULTS["traffic_spawn_min_gap"]
    traffic_follow_distance_min: float = SCENARIO_DEFAULTS["traffic_follow_distance_min"]
    traffic_follow_distance_max: float = SCENARIO_DEFAULTS["traffic_follow_distance_max"]
    traffic_speed_diff_min: float = SCENARIO_DEFAULTS["traffic_speed_diff_min"]
    traffic_speed_diff_max: float = SCENARIO_DEFAULTS["traffic_speed_diff_max"]
    blocker_speed_diff: float = SCENARIO_DEFAULTS["blocker_speed_diff"]
    traffic_control_mode: str = SCENARIO_DEFAULTS["traffic_control_mode"]
    traffic_idm_time_headway: float = SCENARIO_DEFAULTS["traffic_idm_time_headway"]
    traffic_idm_min_gap: float = SCENARIO_DEFAULTS["traffic_idm_min_gap"]
    traffic_idm_max_accel: float = SCENARIO_DEFAULTS["traffic_idm_max_accel"]
    traffic_idm_comfortable_decel: float = SCENARIO_DEFAULTS["traffic_idm_comfortable_decel"]
    traffic_idm_emergency_decel: float = SCENARIO_DEFAULTS["traffic_idm_emergency_decel"]
    traffic_idm_update_hz: float = SCENARIO_DEFAULTS["traffic_idm_update_hz"]
    traffic_perception_distance: float = SCENARIO_DEFAULTS["traffic_perception_distance"]
    traffic_path_step: float = SCENARIO_DEFAULTS["traffic_path_step"]
    traffic_lookahead_min: float = SCENARIO_DEFAULTS["traffic_lookahead_min"]
    traffic_lookahead_max: float = SCENARIO_DEFAULTS["traffic_lookahead_max"]
    traffic_steering_gain: float = SCENARIO_DEFAULTS["traffic_steering_gain"]
    traffic_use_carla_pid: bool = SCENARIO_DEFAULTS["traffic_use_carla_pid"]
    roi_recycle_margin: float = SCENARIO_DEFAULTS["roi_recycle_margin"]
    traffic_ego_density_radius: float = SCENARIO_DEFAULTS["traffic_ego_density_radius"]
    traffic_ego_min_count: int = SCENARIO_DEFAULTS["traffic_ego_min_count"]
    traffic_recycle_distance: float = SCENARIO_DEFAULTS["traffic_recycle_distance"]
    traffic_recycle_ahead_min: float = SCENARIO_DEFAULTS["traffic_recycle_ahead_min"]
    traffic_recycle_ahead_max: float = SCENARIO_DEFAULTS["traffic_recycle_ahead_max"]
    traffic_recycle_behind_max: float = SCENARIO_DEFAULTS["traffic_recycle_behind_max"]
    traffic_cross_lane_min_gap: float = SCENARIO_DEFAULTS["traffic_cross_lane_min_gap"]
    support_traffic_enabled: bool = SCENARIO_DEFAULTS["support_traffic_enabled"]
    support_observation_range: float = SCENARIO_DEFAULTS["support_observation_range"]
    support_min_observed_vehicles: int = SCENARIO_DEFAULTS["support_min_observed_vehicles"]
    support_cooldown_time: float = SCENARIO_DEFAULTS["support_cooldown_time"]
    support_front_distance: float = SCENARIO_DEFAULTS["support_front_distance"]
    support_front_speed_diff: float = SCENARIO_DEFAULTS["support_front_speed_diff"]
    support_adjacent_rear_gap_factor: float = SCENARIO_DEFAULTS["support_adjacent_rear_gap_factor"]
    support_safe_distance_per_kmh: float = SCENARIO_DEFAULTS["support_safe_distance_per_kmh"]
    support_max_actors: int = SCENARIO_DEFAULTS["support_max_actors"]
    topdown_view: bool = SCENARIO_DEFAULTS["topdown_view"]
    topdown_width: int = SCENARIO_DEFAULTS["topdown_width"]
    topdown_height: int = SCENARIO_DEFAULTS["topdown_height"]
    topdown_altitude: float = SCENARIO_DEFAULTS["topdown_altitude"]
    topdown_fov: float = SCENARIO_DEFAULTS["topdown_fov"]
    spectator_follow: bool = SCENARIO_DEFAULTS["spectator_follow"]
    carla_root: Optional[str] = SCENARIO_DEFAULTS["carla_root"]
    record_dir: Optional[str] = SCENARIO_DEFAULTS["record_dir"]
    run_id: Optional[str] = SCENARIO_DEFAULTS["run_id"]


class EgoEventMonitor:
    """Lightweight event detector for lane-change/follow/overtake status logging."""

    def __init__(self, carla_module):
        self.carla = carla_module
        self.last_lane: Optional[Tuple[int, int]] = None
        self.last_lane_change_t: Optional[float] = None
        self.last_lead_id: Optional[int] = None
        self.was_following = False
        self.last_status_t = -999.0

    @staticmethod
    def _kmh(vehicle) -> float:
        velocity = vehicle.get_velocity()
        return 3.6 * math.sqrt(
            velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z
        )

    @staticmethod
    def _distance_2d(loc_a, loc_b) -> float:
        return math.hypot(loc_a.x - loc_b.x, loc_a.y - loc_b.y)

    def _find_lead_vehicle(self, ego, vehicles: Sequence, world_map, max_distance: float = 60.0):
        ego_tf = ego.get_transform()
        ego_loc = ego_tf.location
        ego_wp = world_map.get_waypoint(
            ego_loc, project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if ego_wp is None:
            return None, None

        forward = ego_tf.get_forward_vector()
        right = ego_tf.get_right_vector()
        best_vehicle = None
        best_distance = None

        for veh in vehicles:
            if veh.id == ego.id or not veh.is_alive:
                continue

            v_loc = veh.get_location()
            diff_x = v_loc.x - ego_loc.x
            diff_y = v_loc.y - ego_loc.y
            longitudinal = diff_x * forward.x + diff_y * forward.y
            lateral = abs(diff_x * right.x + diff_y * right.y)
            if longitudinal < 0.0 or lateral > 4.2:
                continue

            veh_wp = world_map.get_waypoint(
                v_loc, project_to_road=True, lane_type=self.carla.LaneType.Driving
            )
            if veh_wp is None:
                continue
            if veh_wp.road_id != ego_wp.road_id:
                continue

            distance = self._distance_2d(ego_loc, v_loc)
            if distance > max_distance:
                continue
            if best_distance is None or distance < best_distance:
                best_vehicle = veh
                best_distance = distance

        return best_vehicle, best_distance

    def update(self, sim_time: float, ego, traffic: Sequence, world_map) -> None:
        if not ego or not ego.is_alive:
            return

        ego_wp = world_map.get_waypoint(
            ego.get_location(), project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if ego_wp is None:
            return

        lane_key = (ego_wp.road_id, ego_wp.lane_id)
        if self.last_lane is None:
            self.last_lane = lane_key
        elif lane_key != self.last_lane:
            print(
                f"[{sim_time:6.1f}s] lane change: road/lane {self.last_lane} -> {lane_key}",
                flush=True,
            )
            self.last_lane = lane_key
            self.last_lane_change_t = sim_time

        lead_vehicle, lead_distance = self._find_lead_vehicle(ego, traffic, world_map)
        speed_kmh = self._kmh(ego)
        is_following = lead_vehicle is not None and lead_distance is not None and lead_distance < 28.0

        if is_following and not self.was_following:
            print(
                f"[{sim_time:6.1f}s] following vehicle #{lead_vehicle.id} at {lead_distance:.1f} m",
                flush=True,
            )

        if (
            self.was_following
            and self.last_lead_id is not None
            and (lead_vehicle is None or lead_vehicle.id != self.last_lead_id)
            and self.last_lane_change_t is not None
            and sim_time - self.last_lane_change_t < 10.0
        ):
            print(
                f"[{sim_time:6.1f}s] overtake completed, current speed {speed_kmh:.1f} km/h",
                flush=True,
            )
            self.last_lane_change_t = None

        if not is_following and speed_kmh > 50.0 and sim_time - self.last_status_t > 8.0:
            print(f"[{sim_time:6.1f}s] cruising at {speed_kmh:.1f} km/h", flush=True)
            self.last_status_t = sim_time

        self.was_following = is_following
        self.last_lead_id = lead_vehicle.id if lead_vehicle else None


class BackgroundTrafficIDM:
    """Lightweight lane-following IDM for non-ego vehicles."""

    def __init__(self, carla_module, world_map, cfg: ScenarioConfig):
        self.carla = carla_module
        self.world_map = world_map
        self.cfg = cfg
        self.desired_speeds: Dict[int, float] = {}
        self.prev_steer: Dict[int, float] = {}
        self.prev_throttle: Dict[int, float] = {}
        self.prev_brake: Dict[int, float] = {}
        self.pid_controllers: Dict[int, object] = {}
        self.pid_failed = False
        self.last_update_time = -1.0

    @staticmethod
    def _distance_2d(loc_a, loc_b) -> float:
        return math.hypot(loc_a.x - loc_b.x, loc_a.y - loc_b.y)

    def register(self, actor, speed_diff_percent: float) -> None:
        desired_kmh = self.cfg.ego_target_speed * (1.0 - speed_diff_percent / 100.0)
        self.desired_speeds[actor.id] = max(30.0 / 3.6, desired_kmh / 3.6)
        self.prev_steer.setdefault(actor.id, 0.0)
        self.prev_throttle.setdefault(actor.id, 0.0)
        self.prev_brake.setdefault(actor.id, 0.0)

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

    def _advance_waypoint(self, start_wp, distance: float, step: float = 4.0):
        waypoint = start_wp
        travelled = 0.0
        step_size = max(1.0, step)
        while travelled < distance:
            options = waypoint.next(min(step_size, distance - travelled))
            next_wp = self._select_lane_follow_option(waypoint, options)
            if next_wp is None:
                break
            travelled += max(
                0.5,
                self._distance_2d(waypoint.transform.location, next_wp.transform.location),
            )
            waypoint = next_wp
        return waypoint

    def _forward_path(self, start_wp):
        path = []
        waypoint = start_wp
        travelled = 0.0
        step = max(2.0, self.cfg.traffic_path_step)
        while travelled < self.cfg.traffic_perception_distance:
            options = waypoint.next(step)
            next_wp = self._select_lane_follow_option(waypoint, options)
            if next_wp is None:
                break
            travelled += max(
                0.5,
                self._distance_2d(waypoint.transform.location, next_wp.transform.location),
            )
            path.append((travelled, next_wp))
            waypoint = next_wp
        return path

    def _find_lead(self, actor, actors: Sequence):
        actor_wp = self.world_map.get_waypoint(
            actor.get_location(), project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if actor_wp is None:
            return None

        path = self._forward_path(actor_wp)
        if not path:
            return None

        actor_loc = actor.get_location()
        best = None
        for other in actors:
            if other.id == actor.id or not other.is_alive:
                continue
            other_loc = other.get_location()
            if self._distance_2d(actor_loc, other_loc) > self.cfg.traffic_perception_distance + 15.0:
                continue

            nearest = None
            for arc_distance, waypoint in path:
                lateral_distance = self._distance_2d(other_loc, waypoint.transform.location)
                if nearest is None or lateral_distance < nearest[0]:
                    nearest = (lateral_distance, arc_distance, waypoint)
            if nearest is None:
                continue

            lateral_distance, arc_distance, path_wp = nearest
            lane_width = float(getattr(path_wp, "lane_width", 3.5) or 3.5)
            if lateral_distance > clamp(lane_width * 0.62, 2.0, 2.8):
                continue

            path_forward = path_wp.transform.get_forward_vector()
            other_forward = other.get_transform().get_forward_vector()
            alignment = (
                path_forward.x * other_forward.x
                + path_forward.y * other_forward.y
                + path_forward.z * other_forward.z
            )
            if alignment < 0.25:
                continue

            lead = (arc_distance, speed_mps(other))
            if best is None or lead[0] < best[0]:
                best = lead
        return best

    def _idm_accel(self, actor, lead) -> float:
        desired = max(0.1, self.desired_speeds.get(actor.id, self.cfg.ego_target_speed / 3.6))
        max_accel = self.cfg.traffic_idm_max_accel
        comfortable_decel = self.cfg.traffic_idm_comfortable_decel
        emergency_decel = self.cfg.traffic_idm_emergency_decel
        v = speed_mps(actor)
        free_road = max_accel * (1.0 - (v / desired) ** 4.0)
        if lead is None:
            return clamp(free_road, -emergency_decel, max_accel)

        lead_gap, lead_speed = lead
        gap = max(0.5, lead_gap - 4.8)
        delta_v = v - lead_speed
        denom = 2.0 * math.sqrt(max_accel * comfortable_decel)
        desired_gap = self.cfg.traffic_idm_min_gap + max(
            0.0,
            v * self.cfg.traffic_idm_time_headway + v * delta_v / max(0.1, denom),
        )
        accel = max_accel * (1.0 - (v / desired) ** 4.0 - (desired_gap / gap) ** 2.0)
        return clamp(accel, -emergency_decel, max_accel)

    def _pid_steer(self, actor, target_wp) -> Optional[float]:
        if not self.cfg.traffic_use_carla_pid or self.pid_failed:
            return None
        try:
            if actor.id not in self.pid_controllers:
                from agents.navigation.controller import VehiclePIDController

                args_lateral = {"K_P": 1.75, "K_I": 0.04, "K_D": 0.18, "dt": 0.05}
                args_longitudinal = {"K_P": 1.0, "K_I": 0.0, "K_D": 0.0, "dt": 0.05}
                self.pid_controllers[actor.id] = VehiclePIDController(
                    actor,
                    args_lateral=args_lateral,
                    args_longitudinal=args_longitudinal,
                )
            control = self.pid_controllers[actor.id].run_step(
                max(1.0, self.desired_speeds.get(actor.id, self.cfg.ego_target_speed / 3.6) * 3.6),
                target_wp,
            )
            return clamp(float(control.steer), -1.0, 1.0)
        except Exception as exc:
            print(
                f"[traffic-idm] CARLA lateral PID unavailable ({exc}); fallback to geometric steering.",
                flush=True,
            )
            self.pid_failed = True
            return None

    def _fallback_steer(self, actor, target_wp) -> float:
        transform = actor.get_transform()
        loc = transform.location
        target = target_wp.transform.location
        yaw = math.radians(transform.rotation.yaw)
        desired_yaw = math.atan2(target.y - loc.y, target.x - loc.x)
        heading_error = norm_angle(desired_yaw - yaw)
        target_heading_error = norm_angle(math.radians(target_wp.transform.rotation.yaw) - yaw)
        raw = clamp(
            self.cfg.traffic_steering_gain * heading_error + 0.45 * target_heading_error,
            -1.0,
            1.0,
        )
        prev = self.prev_steer.get(actor.id, 0.0)
        steer = clamp(raw, prev - 0.20, prev + 0.20)
        self.prev_steer[actor.id] = 0.35 * prev + 0.65 * steer
        return clamp(self.prev_steer[actor.id], -1.0, 1.0)

    def _steer_to_waypoint(self, actor, target_wp) -> float:
        steer = self._pid_steer(actor, target_wp)
        if steer is None:
            return self._fallback_steer(actor, target_wp)
        prev = self.prev_steer.get(actor.id, 0.0)
        limited = clamp(steer, prev - 0.22, prev + 0.22)
        self.prev_steer[actor.id] = limited
        return limited

    def _control_from_accel(self, actor, accel: float, steer: float):
        control = self.carla.VehicleControl()
        control.steer = steer
        control.manual_gear_shift = False
        if accel >= 0.0:
            target_throttle = clamp(0.18 + 0.58 * accel / max(0.1, self.cfg.traffic_idm_max_accel), 0.0, 0.78)
            target_brake = 0.0
        else:
            target_throttle = 0.0
            target_brake = clamp(
                -accel / max(0.1, self.cfg.traffic_idm_comfortable_decel) * 0.55,
                0.0,
                0.82,
            )

        prev_brake = self.prev_brake.get(actor.id, 0.0)
        prev_throttle = self.prev_throttle.get(actor.id, 0.0)
        if target_brake > prev_brake:
            prev_brake = target_brake
        else:
            prev_brake = clamp(target_brake, prev_brake - 0.08, prev_brake)

        if target_throttle > prev_throttle:
            prev_throttle = clamp(target_throttle, prev_throttle, prev_throttle + 0.025)
        else:
            prev_throttle = target_throttle

        self.prev_brake[actor.id] = prev_brake
        self.prev_throttle[actor.id] = prev_throttle
        control.throttle = prev_throttle
        control.brake = prev_brake
        return control

    def update(self, sim_time: float, traffic: Sequence, ego) -> None:
        interval = 1.0 / max(1.0, self.cfg.traffic_idm_update_hz)
        if self.last_update_time >= 0.0 and sim_time - self.last_update_time < interval:
            return
        self.last_update_time = sim_time

        actors = [actor for actor in traffic if actor.is_alive]
        if ego is not None and ego.is_alive:
            actors.append(ego)
        alive_ids = {actor.id for actor in actors}
        for actor_id in list(self.desired_speeds.keys()):
            if actor_id not in alive_ids:
                self.desired_speeds.pop(actor_id, None)
                self.prev_steer.pop(actor_id, None)
                self.prev_throttle.pop(actor_id, None)
                self.prev_brake.pop(actor_id, None)
                self.pid_controllers.pop(actor_id, None)

        for actor in traffic:
            if not actor.is_alive or actor.id not in self.desired_speeds:
                continue
            actor_wp = self.world_map.get_waypoint(
                actor.get_location(),
                project_to_road=True,
                lane_type=self.carla.LaneType.Driving,
            )
            if actor_wp is None:
                continue
            lookahead = clamp(
                speed_mps(actor) * 1.0,
                self.cfg.traffic_lookahead_min,
                self.cfg.traffic_lookahead_max,
            )
            target_wp = self._advance_waypoint(actor_wp, lookahead)
            steer = self._steer_to_waypoint(actor, target_wp)
            accel = self._idm_accel(actor, self._find_lead(actor, actors))
            actor.apply_control(self._control_from_accel(actor, accel, steer))


class Town04Figure8Scenario:
    def __init__(self, carla_module, config: ScenarioConfig):
        self.carla = carla_module
        self.cfg = config
        self.rng = random.Random(config.seed)

        self.client = None
        self.world = None
        self.world_map = None
        self.tm = None
        self.original_settings = None

        self.spawned_actors: List = []
        self.traffic_actors: List = []
        self.support_actors: List = []
        self.ego = None
        self.collision_sensor = None
        self.collision_events: List[Tuple[float, int, float]] = []
        self.ego_agent = None
        self.ego_controller: Optional[IDMMobilController] = None
        self.traffic_idm: Optional[BackgroundTrafficIDM] = None
        self.recorder: Optional[LaneChangeDataRecorder] = None
        self.agent_mode = "tm"
        self.spectator = None
        self.topdown_camera = None
        self.topdown_pygame = None
        self.topdown_display = None
        self.topdown_clock = None
        self.topdown_frame = None
        self.topdown_lock = threading.Lock()
        self.topdown_enabled = False
        self.last_support_spawn_time = -999.0
        self.support_spawn_count = 0
        self.support_spawn_roles: Dict[str, int] = defaultdict(int)

        self.monitor = EgoEventMonitor(carla_module)
        self.figure8_center = None
        self.roi_spawn_points = []
        self.traffic_light_snapshots = []

    def _tm_call(self, method_name: str, *args) -> bool:
        method = getattr(self.tm, method_name, None)
        if method is None:
            return False
        method(*args)
        return True

    @staticmethod
    def _distance_2d(loc_a, loc_b) -> float:
        return math.hypot(loc_a.x - loc_b.x, loc_a.y - loc_b.y)

    def _log(self, message: str) -> None:
        print(f"[scenario] {message}", flush=True)

    def connect(self) -> None:
        self.client = self.carla.Client(self.cfg.host, self.cfg.port)
        self.client.set_timeout(self.cfg.timeout)
        self.world = self.client.load_world(self.cfg.town)
        self.world_map = self.world.get_map()
        if self.cfg.traffic_control_mode == "idm":
            self.traffic_idm = BackgroundTrafficIDM(self.carla, self.world_map, self.cfg)
        self.tm = self.client.get_trafficmanager(self.cfg.tm_port)
        self._tm_call("set_random_device_seed", self.cfg.seed)
        self._tm_call("set_hybrid_physics_mode", True)
        self._tm_call("set_hybrid_physics_radius", 120.0)
        self.spectator = self.world.get_spectator()
        self._log(f"connected, map={self.world_map.name}, tm_port={self.cfg.tm_port}")

    def set_sync_mode(self) -> None:
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / self.cfg.fps
        settings.no_rendering_mode = self.cfg.no_rendering
        self.world.apply_settings(settings)
        self._tm_call("set_synchronous_mode", True)
        self.world.tick()
        self._log(
            f"sync mode enabled, dt={settings.fixed_delta_seconds:.3f}s, "
            f"no_rendering={settings.no_rendering_mode}"
        )
        self._force_green_lights(remember=True)

    def _force_green_lights(self, remember: bool = False) -> None:
        if self.world is None:
            return
        lights = self.world.get_actors().filter("traffic.traffic_light*")
        if remember and not self.traffic_light_snapshots:
            for light in lights:
                snapshot = {"actor": light}
                for name, getter in (
                    ("state", "get_state"),
                    ("green_time", "get_green_time"),
                    ("yellow_time", "get_yellow_time"),
                    ("red_time", "get_red_time"),
                ):
                    method = getattr(light, getter, None)
                    if method is None:
                        snapshot[name] = None
                        continue
                    try:
                        snapshot[name] = method()
                    except RuntimeError:
                        snapshot[name] = None
                self.traffic_light_snapshots.append(snapshot)

        forced = 0
        for light in lights:
            try:
                if hasattr(light, "set_green_time"):
                    light.set_green_time(999999.0)
                if hasattr(light, "set_yellow_time"):
                    light.set_yellow_time(0.1)
                if hasattr(light, "set_red_time"):
                    light.set_red_time(0.1)
                light.set_state(self.carla.TrafficLightState.Green)
                if hasattr(light, "freeze"):
                    light.freeze(True)
                forced += 1
            except RuntimeError:
                continue
        if remember:
            self._log(f"forced traffic lights green: {forced}")

    def _restore_traffic_lights(self) -> None:
        for snapshot in self.traffic_light_snapshots:
            light = snapshot.get("actor")
            if light is None or not light.is_alive:
                continue
            try:
                if hasattr(light, "freeze"):
                    light.freeze(False)
                if snapshot.get("green_time") is not None and hasattr(light, "set_green_time"):
                    light.set_green_time(snapshot["green_time"])
                if snapshot.get("yellow_time") is not None and hasattr(light, "set_yellow_time"):
                    light.set_yellow_time(snapshot["yellow_time"])
                if snapshot.get("red_time") is not None and hasattr(light, "set_red_time"):
                    light.set_red_time(snapshot["red_time"])
                if snapshot.get("state") is not None:
                    light.set_state(snapshot["state"])
            except RuntimeError:
                continue

    def _find_figure8_center(self):
        junction_points = defaultdict(list)
        for waypoint in self.world_map.generate_waypoints(4.0):
            if not waypoint.is_junction:
                continue
            junction = waypoint.get_junction()
            junction_points[junction.id].append(waypoint.transform.location)

        if not junction_points:
            spawn_points = self.world_map.get_spawn_points()
            if not spawn_points:
                raise RuntimeError("No spawn points found in map.")
            base_loc = spawn_points[0].location
            return self.carla.Location(base_loc.x, base_loc.y, base_loc.z)

        _, points = max(junction_points.items(), key=lambda kv: len(kv[1]))
        x = sum(p.x for p in points) / len(points)
        y = sum(p.y for p in points) / len(points)
        z = sum(p.z for p in points) / len(points)
        return self.carla.Location(x=x, y=y, z=z)

    def _build_roi_spawn_pool(self, center):
        all_spawns = self.world_map.get_spawn_points()
        near = []
        for waypoint in self.world_map.generate_waypoints(self.cfg.traffic_spawn_spacing):
            if waypoint.lane_type != self.carla.LaneType.Driving:
                continue
            if self._distance_2d(waypoint.transform.location, center) > self.cfg.radius:
                continue
            transform = waypoint.transform
            transform.location.z += 0.2
            near.append(transform)

        if len(near) < self.cfg.traffic_count + 8:
            extra = [
                sp
                for sp in all_spawns
                if self._distance_2d(sp.location, center) <= self.cfg.radius * 1.15
            ]
            near.extend(extra)
            self._log(
                "ROI waypoint spawn pool is small; supplemented with nearby map spawn points."
            )
        if not near:
            near = sorted(
                all_spawns, key=lambda sp: self._distance_2d(sp.location, center)
            )[: self.cfg.traffic_count + 8]
            self._log("ROI spawn pool is empty; using nearest map spawn points.")

        self.rng.shuffle(near)
        return near

    def _has_adjacent_lane(self, transform) -> bool:
        waypoint = self.world_map.get_waypoint(
            transform.location, project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if waypoint is None:
            return False
        for lane in (waypoint.get_left_lane(), waypoint.get_right_lane()):
            if self._same_direction_driving_lane(waypoint, lane):
                return True
        return False

    def _same_direction_driving_lane(self, base_wp, lane_wp) -> bool:
        if lane_wp is None or lane_wp.lane_type != self.carla.LaneType.Driving:
            return False
        if base_wp is None:
            return False
        if base_wp.lane_id != 0 and lane_wp.lane_id != 0:
            if (base_wp.lane_id > 0) != (lane_wp.lane_id > 0):
                return False
        base_forward = base_wp.transform.get_forward_vector()
        lane_forward = lane_wp.transform.get_forward_vector()
        alignment = (
            base_forward.x * lane_forward.x
            + base_forward.y * lane_forward.y
            + base_forward.z * lane_forward.z
        )
        return alignment > 0.25

    def _right_lane_count(self, waypoint) -> int:
        count = 0
        current = waypoint
        while current is not None:
            right = current.get_right_lane()
            if not self._same_direction_driving_lane(current, right):
                break
            count += 1
            current = right
        return count

    def _right_to_left_lane_index(self, transform) -> Optional[int]:
        waypoint = self.world_map.get_waypoint(
            transform.location, project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if waypoint is None:
            return None
        return self._right_lane_count(waypoint) + 1

    def _get_vehicle_blueprints(self):
        library = self.world.get_blueprint_library()
        all_vehicle_bps = []
        for bp in library.filter("vehicle.*"):
            if bp.has_attribute("number_of_wheels"):
                if int(bp.get_attribute("number_of_wheels").as_int()) != 4:
                    continue
            all_vehicle_bps.append(bp)
        return all_vehicle_bps

    def _prepare_bp(self, blueprint, role_name: str):
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", role_name)
        if blueprint.has_attribute("color"):
            colors = blueprint.get_attribute("color").recommended_values
            if colors:
                blueprint.set_attribute("color", self.rng.choice(colors))
        if blueprint.has_attribute("driver_id"):
            drivers = blueprint.get_attribute("driver_id").recommended_values
            if drivers:
                blueprint.set_attribute("driver_id", self.rng.choice(drivers))

    def _choose_ego_blueprint(self):
        preferred_ids = [
            "vehicle.tesla.model3",
            "vehicle.lincoln.mkz_2020",
            "vehicle.mercedes.coupe_2020",
            "vehicle.audi.tt",
        ]
        library = self.world.get_blueprint_library()
        for bp_id in preferred_ids:
            matches = library.filter(bp_id)
            if matches:
                return matches[0]
        return self.rng.choice(self._get_vehicle_blueprints())

    def _try_spawn_vehicle(self, transform, role_name: str, ego: bool = False):
        max_attempts = 8
        for _ in range(max_attempts):
            bp = self._choose_ego_blueprint() if ego else self.rng.choice(self._get_vehicle_blueprints())
            self._prepare_bp(bp, role_name)
            actor = self.world.try_spawn_actor(bp, transform)
            if actor is not None:
                self.spawned_actors.append(actor)
                return actor
        return None

    def _same_road_lane(self, loc_a, loc_b) -> bool:
        wp_a = self.world_map.get_waypoint(
            loc_a, project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        wp_b = self.world_map.get_waypoint(
            loc_b, project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if wp_a is None or wp_b is None:
            return False
        return int(wp_a.road_id) == int(wp_b.road_id) and int(wp_a.lane_id) == int(wp_b.lane_id)

    def _spawn_location_clear(self, transform, occupied_locations: Sequence) -> bool:
        candidate_loc = transform.location
        for loc in occupied_locations:
            distance = self._distance_2d(candidate_loc, loc)
            if distance < self.cfg.traffic_cross_lane_min_gap:
                return False
            if self._same_road_lane(candidate_loc, loc) and distance < self.cfg.traffic_spawn_min_gap:
                return False
        return True

    def _traffic_transform_clear(self, transform, skip_actor=None) -> bool:
        occupied = []
        if self.ego is not None and self.ego.is_alive:
            occupied.append(self.ego.get_location())
        for actor in self.traffic_actors:
            if skip_actor is not None and actor.id == skip_actor.id:
                continue
            if actor.is_alive:
                occupied.append(actor.get_location())
        return self._spawn_location_clear(transform, occupied)

    def _set_vehicle_initial_speed(self, actor, waypoint, speed_mps_value: float) -> None:
        if actor is None or waypoint is None:
            return
        forward = waypoint.transform.get_forward_vector()
        velocity = self.carla.Vector3D(
            forward.x * speed_mps_value,
            forward.y * speed_mps_value,
            forward.z * speed_mps_value,
        )
        try:
            actor.set_target_velocity(velocity)
        except RuntimeError:
            pass

    def _configure_background_vehicle(
        self,
        actor,
        blocker: bool = False,
        speed_diff_percent: Optional[float] = None,
    ) -> None:
        speed_diff = (
            float(speed_diff_percent)
            if speed_diff_percent is not None
            else (
                self.cfg.blocker_speed_diff
                if blocker
                else self.rng.uniform(self.cfg.traffic_speed_diff_min, self.cfg.traffic_speed_diff_max)
            )
        )
        if self.cfg.traffic_control_mode == "idm" and self.traffic_idm is not None:
            try:
                actor.set_autopilot(False, self.cfg.tm_port)
            except TypeError:
                actor.set_autopilot(False)
            self.traffic_idm.register(actor, speed_diff)
            self._tm_call("update_vehicle_lights", actor, True)
            return

        actor.set_autopilot(True, self.cfg.tm_port)
        self._tm_call("auto_lane_change", actor, False)
        if blocker:
            self._tm_call("vehicle_percentage_speed_difference", actor, speed_diff)
            self._tm_call("distance_to_leading_vehicle", actor, self.cfg.traffic_follow_distance_min)
        else:
            self._tm_call(
                "distance_to_leading_vehicle",
                actor,
                self.rng.uniform(
                    self.cfg.traffic_follow_distance_min,
                    self.cfg.traffic_follow_distance_max,
                ),
            )
            self._tm_call(
                "vehicle_percentage_speed_difference",
                actor,
                speed_diff,
            )
            self._tm_call("random_left_lanechange_percentage", actor, 0.0)
            self._tm_call("random_right_lanechange_percentage", actor, 0.0)
        self._tm_call("update_vehicle_lights", actor, True)

    def _attach_collision_sensor(self) -> None:
        library = self.world.get_blueprint_library()
        sensor_bp = library.find("sensor.other.collision")
        transform = self.carla.Transform(self.carla.Location(x=0.0, y=0.0, z=1.2))
        self.collision_sensor = self.world.spawn_actor(sensor_bp, transform, attach_to=self.ego)
        self.spawned_actors.append(self.collision_sensor)

        def _on_collision(event):
            impulse = event.normal_impulse
            intensity = math.sqrt(
                impulse.x * impulse.x + impulse.y * impulse.y + impulse.z * impulse.z
            )
            other_id = event.other_actor.id if event.other_actor is not None else -1
            self.collision_events.append((event.frame, other_id, intensity))

        self.collision_sensor.listen(_on_collision)
        self._log("attached ego collision sensor")

    def _attach_topdown_camera(self) -> None:
        if not self.cfg.topdown_view or self.cfg.no_rendering:
            return
        try:
            import pygame
        except Exception as exc:  # pylint: disable=broad-except
            self._log(f"top-down view disabled, pygame unavailable: {exc}")
            return

        library = self.world.get_blueprint_library()
        camera_bp = library.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(int(self.cfg.topdown_width)))
        camera_bp.set_attribute("image_size_y", str(int(self.cfg.topdown_height)))
        camera_bp.set_attribute("fov", str(float(self.cfg.topdown_fov)))

        transform = self.carla.Transform(
            self.carla.Location(x=0.0, y=0.0, z=float(self.cfg.topdown_altitude)),
            self.carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0),
        )
        self.topdown_camera = self.world.spawn_actor(
            camera_bp,
            transform,
            attach_to=self.ego,
            attachment_type=self.carla.AttachmentType.Rigid,
        )
        self.spawned_actors.append(self.topdown_camera)

        pygame.init()
        pygame.display.init()
        self.topdown_pygame = pygame
        self.topdown_display = pygame.display.set_mode(
            (int(self.cfg.topdown_width), int(self.cfg.topdown_height))
        )
        pygame.display.set_caption("CARLA top-down ego view")
        self.topdown_clock = pygame.time.Clock()

        def _on_image(image):
            with self.topdown_lock:
                self.topdown_frame = (bytes(image.raw_data), image.width, image.height)

        self.topdown_camera.listen(_on_image)
        self.topdown_enabled = True
        self._log(
            "attached top-down camera window, "
            f"{self.cfg.topdown_width}x{self.cfg.topdown_height}, "
            f"altitude={self.cfg.topdown_altitude:.1f}m"
        )

    def _update_topdown_view(self) -> None:
        if not self.topdown_enabled or self.topdown_pygame is None or self.topdown_display is None:
            return
        pygame = self.topdown_pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.topdown_enabled = False
                return

        frame = None
        with self.topdown_lock:
            frame = self.topdown_frame
        if frame is None:
            return

        raw_data, width, height = frame
        surface = pygame.image.frombuffer(raw_data, (width, height), "BGRA")
        self.topdown_display.blit(surface, (0, 0))
        pygame.display.flip()
        if self.topdown_clock is not None:
            self.topdown_clock.tick_busy_loop(int(max(1.0, self.cfg.fps)))

    def _select_ego_spawn(self, spawn_pool: Sequence, center):
        ranked = sorted(spawn_pool, key=lambda sp: self._distance_2d(sp.location, center))
        for transform in ranked:
            if self._right_to_left_lane_index(transform) == 2:
                wp = self.world_map.get_waypoint(
                    transform.location,
                    project_to_road=True,
                    lane_type=self.carla.LaneType.Driving,
                )
                if wp is not None:
                    self._log(
                        "selected ego spawn on right-to-left lane #2, "
                        f"road/lane=({wp.road_id}, {wp.lane_id})"
                    )
                return transform

        self._log("no right-to-left lane #2 spawn found in ROI; falling back to adjacent-lane spawn.")
        for transform in ranked:
            if self._has_adjacent_lane(transform):
                return transform
        return ranked[0]

    def _spawn_blocker_if_possible(self) -> Optional:
        ego_wp = self.world_map.get_waypoint(
            self.ego.get_location(), project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if ego_wp is None:
            return None
        options = ego_wp.next(self.cfg.blocker_distance)
        if not options:
            return None
        blocker_tf = options[0].transform
        blocker_tf.location.z += 0.2
        blocker = self._try_spawn_vehicle(blocker_tf, role_name="traffic.blocker", ego=False)
        if blocker is None:
            return None

        self._configure_background_vehicle(blocker, blocker=True)
        self.traffic_actors.append(blocker)
        self._log(f"spawned slow blocker vehicle #{blocker.id}")
        return blocker

    def _spawn_traffic(self, pool: Sequence, used_locations: List) -> None:
        target = self.cfg.traffic_count
        all_bps = self._get_vehicle_blueprints()
        spawned = 0

        for transform in pool:
            if spawned >= target:
                break

            if not self._spawn_location_clear(transform, used_locations):
                continue

            bp = self.rng.choice(all_bps)
            self._prepare_bp(bp, role_name="traffic")
            actor = self.world.try_spawn_actor(bp, transform)
            if actor is None:
                continue

            self.spawned_actors.append(actor)
            self.traffic_actors.append(actor)
            self._configure_background_vehicle(actor)
            used_locations.append(actor.get_location())
            spawned += 1

        self._log(f"spawned traffic vehicles: {spawned}")

    def _inside_figure8_roi(self, location) -> bool:
        if self.figure8_center is None:
            return True
        return self._distance_2d(location, self.figure8_center) <= self.cfg.radius * self.cfg.roi_recycle_margin

    def _ego_relative_longitudinal(self, location) -> float:
        if self.ego is None or not self.ego.is_alive:
            return 0.0
        ego_tf = self.ego.get_transform()
        ego_loc = ego_tf.location
        forward = ego_tf.get_forward_vector()
        return (location.x - ego_loc.x) * forward.x + (location.y - ego_loc.y) * forward.y

    def _traffic_near_ego_count(self) -> int:
        if self.ego is None or not self.ego.is_alive:
            return 0
        ego_loc = self.ego.get_location()
        return sum(
            1
            for actor in self.traffic_actors
            if actor.is_alive
            and self._distance_2d(actor.get_location(), ego_loc) <= self.cfg.traffic_ego_density_radius
        )

    def _free_roi_transform(self, skip_actor=None):
        if not self.roi_spawn_points:
            return None

        candidates = list(self.roi_spawn_points)
        self.rng.shuffle(candidates)
        for transform in candidates:
            if self._traffic_transform_clear(transform, skip_actor=skip_actor):
                return transform
        return candidates[0]

    def _free_ego_density_transform(self, skip_actor=None):
        if not self.roi_spawn_points or self.ego is None or not self.ego.is_alive:
            return None
        ego_loc = self.ego.get_location()
        candidates = []
        for transform in self.roi_spawn_points:
            loc = transform.location
            distance = self._distance_2d(loc, ego_loc)
            longitudinal = self._ego_relative_longitudinal(loc)
            in_window = (
                -self.cfg.traffic_recycle_behind_max
                <= longitudinal
                <= self.cfg.traffic_recycle_ahead_max
            )
            if not in_window:
                continue
            if distance < self.cfg.traffic_recycle_ahead_min:
                continue
            if distance > self.cfg.traffic_ego_density_radius:
                continue
            if not self._inside_figure8_roi(loc):
                continue
            if not self._traffic_transform_clear(transform, skip_actor=skip_actor):
                continue

            ahead_bias = 0 if longitudinal >= 0.0 else 35.0
            target_distance = 0.5 * (
                self.cfg.traffic_recycle_ahead_min + self.cfg.traffic_recycle_ahead_max
            )
            score = abs(distance - target_distance) + ahead_bias + self.rng.random() * 8.0
            candidates.append((score, transform))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def _maintain_ego_traffic_density(self) -> None:
        # Kept as a stub for compatibility.  The previous implementation moved
        # existing actors with set_transform(), which made cars visibly drop into
        # the scene.  New support traffic is spawned normally at road waypoints.
        return

    def _observed_vehicle_count(self, ego_wp, traffic: Sequence) -> int:
        if self.ego is None or not self.ego.is_alive or ego_wp is None:
            return 0
        ego_tf = self.ego.get_transform()
        ego_loc = ego_tf.location
        forward = ego_tf.get_forward_vector()
        right = ego_tf.get_right_vector()
        range_m = self.cfg.support_observation_range
        lane_keys = {(int(ego_wp.road_id), int(ego_wp.lane_id))}
        for lane_wp in (ego_wp.get_left_lane(), ego_wp.get_right_lane()):
            if lane_wp is not None and lane_wp.lane_type == self.carla.LaneType.Driving:
                lane_keys.add((int(lane_wp.road_id), int(lane_wp.lane_id)))

        count = 0
        for actor in traffic:
            if actor.id == self.ego.id or not actor.is_alive:
                continue
            loc = actor.get_location()
            dx = loc.x - ego_loc.x
            dy = loc.y - ego_loc.y
            longitudinal = dx * forward.x + dy * forward.y
            lateral = abs(dx * right.x + dy * right.y)
            if abs(longitudinal) > range_m or lateral > 9.5:
                continue
            wp = self.world_map.get_waypoint(
                loc, project_to_road=True, lane_type=self.carla.LaneType.Driving
            )
            if wp is None:
                continue
            if (int(wp.road_id), int(wp.lane_id)) in lane_keys:
                count += 1
        return count

    def _safe_distance_m(self) -> float:
        speed_kmh_value = max(1.0, speed_mps(self.ego) * 3.6 if self.ego is not None else self.cfg.ego_target_speed)
        return speed_kmh_value * self.cfg.support_safe_distance_per_kmh

    def _lane_transform_at_distance(self, lane_wp, distance: float):
        if lane_wp is None:
            return None
        if distance >= 0.0:
            options = lane_wp.next(max(1.0, distance))
        else:
            previous = getattr(lane_wp, "previous", None)
            if previous is None:
                return None
            options = previous(max(1.0, abs(distance)))
        if not options:
            return None
        target = min(
            options,
            key=lambda wp: abs(
                norm_angle(
                    math.radians(wp.transform.rotation.yaw)
                    - math.radians(lane_wp.transform.rotation.yaw)
                )
            ),
        )
        transform = target.transform
        transform.location.z += 0.2
        return target, transform

    def _spawn_support_vehicle(
        self,
        lane_wp,
        distance: float,
        role_name: str,
        speed_diff_percent: float,
        initial_speed_mps: float,
        sim_time: Optional[float] = None,
    ) -> bool:
        result = self._lane_transform_at_distance(lane_wp, distance)
        if result is None:
            return False
        spawn_wp, transform = result
        if not self._traffic_transform_clear(transform):
            return False
        actor = self._try_spawn_vehicle(transform, role_name=role_name, ego=False)
        if actor is None:
            return False
        self.traffic_actors.append(actor)
        self.support_actors.append(actor)
        self._configure_background_vehicle(
            actor,
            blocker=False,
            speed_diff_percent=speed_diff_percent,
        )
        self._set_vehicle_initial_speed(actor, spawn_wp, initial_speed_mps)
        self.support_spawn_count += 1
        self.support_spawn_roles[role_name] += 1
        if self.recorder is not None:
            self.recorder.events.append(
                {
                    "type": "support_vehicle_spawned",
                    "time": sim_time if sim_time is not None else "",
                    "algorithm": self.cfg.algorithm,
                    "seed": self.cfg.seed,
                    "actor_id": actor.id,
                    "role_name": role_name,
                    "requested_distance_m": distance,
                    "initial_speed_mps": initial_speed_mps,
                    "speed_diff_percent": speed_diff_percent,
                }
            )
        return True

    def _maintain_lane_change_support_traffic(self, sim_time: float, traffic: Sequence) -> None:
        if (
            not self.cfg.support_traffic_enabled
            or self.ego is None
            or not self.ego.is_alive
            or sim_time - self.last_support_spawn_time < self.cfg.support_cooldown_time
        ):
            return
        self.support_actors = [actor for actor in self.support_actors if actor.is_alive]
        if len(self.support_actors) >= self.cfg.support_max_actors:
            return

        ego_wp = self.world_map.get_waypoint(
            self.ego.get_location(),
            project_to_road=True,
            lane_type=self.carla.LaneType.Driving,
        )
        if ego_wp is None:
            return

        observed = self._observed_vehicle_count(ego_wp, traffic)
        if observed >= self.cfg.support_min_observed_vehicles:
            return

        ego_speed = max(0.1, speed_mps(self.ego))
        safe_distance = self._safe_distance_m()
        rear_distance = self.cfg.support_adjacent_rear_gap_factor * safe_distance
        spawned = 0
        if self._spawn_support_vehicle(
            ego_wp,
            self.cfg.support_front_distance,
            "traffic.support_slow_front",
            self.cfg.support_front_speed_diff,
            ego_speed * max(0.1, 1.0 - self.cfg.support_front_speed_diff / 100.0),
            sim_time,
        ):
            spawned += 1

        for side_getter, role_name in (
            (ego_wp.get_left_lane, "traffic.support_left_rear"),
            (ego_wp.get_right_lane, "traffic.support_right_rear"),
        ):
            lane_wp = side_getter()
            if lane_wp is None or lane_wp.lane_type != self.carla.LaneType.Driving:
                continue
            if self._spawn_support_vehicle(
                lane_wp,
                -rear_distance,
                role_name,
                0.0,
                ego_speed,
                sim_time,
            ):
                spawned += 1

        if spawned:
            self.last_support_spawn_time = sim_time
            self._log(
                f"spawned support traffic: {spawned}, observed={observed}, safe_distance={safe_distance:.1f}m"
            )

    def _summary_metadata(self) -> Dict[str, object]:
        max_impulse = max((event[2] for event in self.collision_events), default=0.0)
        return {
            "collision_count": len(self.collision_events),
            "max_collision_impulse": max_impulse,
            "scenario_name": "Town04 figure-8 lane-change benchmark",
            "scenario_generation": "CARLA simulation with optional online support-traffic spawning when local traffic is sparse",
            "support_traffic_enabled": bool(self.cfg.support_traffic_enabled),
            "support_vehicle_spawn_count": self.support_spawn_count,
            "support_vehicle_spawn_roles": dict(self.support_spawn_roles),
            "support_observation_range_m": self.cfg.support_observation_range,
            "support_min_observed_vehicles": self.cfg.support_min_observed_vehicles,
            "support_front_distance_m": self.cfg.support_front_distance,
            "support_adjacent_rear_gap_factor": self.cfg.support_adjacent_rear_gap_factor,
            "support_safe_distance_per_kmh": self.cfg.support_safe_distance_per_kmh,
            "traffic_control_mode": self.cfg.traffic_control_mode,
        }

    def _agent_set_destination(self, destination) -> None:
        """Support multiple BehaviorAgent API signatures across CARLA versions."""
        origin = self.ego.get_location()
        try:
            self.ego_agent.set_destination(origin, destination, clean=True)
            return
        except TypeError:
            pass

        try:
            self.ego_agent.set_destination(destination, origin, clean=True)
            return
        except TypeError:
            pass

        try:
            self.ego_agent.set_destination(destination, origin)
            return
        except TypeError:
            pass

        self.ego_agent.set_destination(destination)

    def _init_behavior_agent(self) -> bool:
        try:
            from agents.navigation.behavior_agent import BehaviorAgent
        except Exception as exc:  # pylint: disable=broad-except
            self._log(f"BehaviorAgent unavailable ({exc}), fallback to TrafficManager ego mode.")
            return False

        self.ego_agent = BehaviorAgent(self.ego, behavior=self.cfg.ego_behavior)
        if hasattr(self.ego_agent, "set_target_speed"):
            self.ego_agent.set_target_speed(self.cfg.ego_target_speed)

        destination = self._pick_new_destination(self.ego.get_location())
        self._agent_set_destination(destination)
        self.agent_mode = "behavior"
        self._log(
            f"ego in BehaviorAgent mode ({self.cfg.ego_behavior}), "
            f"target_speed={self.cfg.ego_target_speed:.1f} km/h"
        )
        return True

    def _init_tm_ego(self) -> None:
        self.ego.set_autopilot(True, self.cfg.tm_port)
        self._tm_call("auto_lane_change", self.ego, True)
        self._tm_call("distance_to_leading_vehicle", self.ego, 6.0)
        self._tm_call("vehicle_percentage_speed_difference", self.ego, -18.0)
        self._tm_call("random_left_lanechange_percentage", self.ego, 82.0)
        self._tm_call("random_right_lanechange_percentage", self.ego, 78.0)
        self._tm_call("update_vehicle_lights", self.ego, True)
        self.agent_mode = "tm"
        self._log("ego in TrafficManager mode")

    def _init_mobil_ego(self) -> None:
        try:
            self.ego.set_autopilot(False, self.cfg.tm_port)
        except TypeError:
            self.ego.set_autopilot(False)
        idm = IDMConfig(desired_speed_mps=self.cfg.ego_target_speed / 3.6)
        mobil = MobilConfig(algorithm=self.cfg.algorithm)
        self.ego_controller = IDMMobilController(self.carla, idm, mobil)
        self.agent_mode = self.cfg.algorithm
        self._log(
            "ego in HFSM+IDM+MOBIL mode, "
            f"algorithm={self.cfg.algorithm}, params={controller_config_dict(idm, mobil)}"
        )

    def _pick_new_destination(self, source_location):
        candidates = []
        for transform in self.roi_spawn_points:
            distance = self._distance_2d(source_location, transform.location)
            if 90.0 <= distance <= self.cfg.radius * 1.6:
                candidates.append(transform.location)
        if not candidates:
            farthest = max(
                self.roi_spawn_points,
                key=lambda sp: self._distance_2d(source_location, sp.location),
            )
            return farthest.location
        return self.rng.choice(candidates)

    def _update_spectator(self) -> None:
        if not self.cfg.spectator_follow or self.spectator is None or self.ego is None:
            return
        tf = self.ego.get_transform()
        forward = tf.get_forward_vector()
        location = self.carla.Location(
            x=tf.location.x - 10.0 * forward.x,
            y=tf.location.y - 10.0 * forward.y,
            z=tf.location.z + 4.8,
        )
        rotation = self.carla.Rotation(
            pitch=-16.0,
            yaw=tf.rotation.yaw,
            roll=0.0,
        )
        self.spectator.set_transform(self.carla.Transform(location, rotation))

    def setup_actors(self) -> None:
        self.figure8_center = self._find_figure8_center()
        self.roi_spawn_points = self._build_roi_spawn_pool(self.figure8_center)
        self._log(
            "roi center estimated at "
            f"({self.figure8_center.x:.1f}, {self.figure8_center.y:.1f}), "
            f"spawn_pool={len(self.roi_spawn_points)}"
        )

        ego_spawn = self._select_ego_spawn(self.roi_spawn_points, self.figure8_center)
        self.ego = self._try_spawn_vehicle(ego_spawn, role_name="hero", ego=True)
        if self.ego is None:
            raise RuntimeError("Failed to spawn ego vehicle. Try reducing --traffic-count.")
        self._log(f"spawned ego vehicle #{self.ego.id}")
        self._attach_collision_sensor()
        self._attach_topdown_camera()

        blocker = self._spawn_blocker_if_possible()
        used_locations = [self.ego.get_location()]
        if blocker is not None:
            used_locations.append(blocker.get_location())
        self._spawn_traffic(self.roi_spawn_points, used_locations)

        self.world.tick()
        if self.cfg.algorithm == "carla":
            if not self._init_behavior_agent():
                self._init_tm_ego()
        elif self.cfg.algorithm in ("standard_mobil", "dynamic_mobil"):
            self._init_mobil_ego()
        else:
            raise RuntimeError(f"Unsupported algorithm: {self.cfg.algorithm}")

    def run(self) -> None:
        self.connect()
        self.set_sync_mode()
        self.setup_actors()
        run_id = self.cfg.run_id or f"{self.cfg.algorithm}_seed{self.cfg.seed}"
        self.recorder = LaneChangeDataRecorder(
            self.cfg.record_dir,
            run_id,
            self.cfg.algorithm,
            self.cfg.seed,
            self.cfg.ego_target_speed / 3.6,
        )

        dt = 1.0 / self.cfg.fps
        sim_time = 0.0
        self._log(
            "scenario running: "
            f"duration={self.cfg.duration:.1f}s, traffic={len(self.traffic_actors)}, "
            f"mode={self.agent_mode}"
        )

        tick_count = 0
        while sim_time < self.cfg.duration:
            self.world.tick()
            tick_count += 1
            sim_time += dt
            if tick_count % max(1, int(self.cfg.fps)) == 0:
                self._force_green_lights()
                self._maintain_lane_change_support_traffic(
                    sim_time,
                    [veh for veh in self.traffic_actors if veh.is_alive],
                )

            if self.agent_mode == "behavior" and self.ego_agent is not None and self.ego.is_alive:
                if self.ego_agent.done():
                    new_dest = self._pick_new_destination(self.ego.get_location())
                    self._agent_set_destination(new_dest)
                    self._log(
                        "ego reached destination, re-route to "
                        f"({new_dest.x:.1f}, {new_dest.y:.1f})"
                    )

                control = self.ego_agent.run_step()
                control.manual_gear_shift = False
                self.ego.apply_control(control)

            alive_traffic = [veh for veh in self.traffic_actors if veh.is_alive]
            if self.traffic_idm is not None:
                self.traffic_idm.update(sim_time, alive_traffic, self.ego)
            if (
                self.agent_mode in ("standard_mobil", "dynamic_mobil")
                and self.ego_controller is not None
                and self.ego.is_alive
            ):
                control, debug = self.ego_controller.update(
                    sim_time, self.ego, alive_traffic, self.world_map
                )
                self.ego.apply_control(control)
            else:
                debug = None

            self.monitor.update(sim_time, self.ego, alive_traffic, self.world_map)
            if self.recorder is not None and self.ego.is_alive:
                if debug is None:
                    # CARLA built-in mode still gets the same trace/metric pipeline.
                    debug = DecisionDebug(state=self.agent_mode.upper())
                self.recorder.record(sim_time, self.ego, alive_traffic, self.world_map, self.carla, debug)
            self._update_spectator()
            self._update_topdown_view()

        self._log("scenario finished by duration limit")
        if self.recorder is not None:
            summary = self.recorder.finalize(extra_summary=self._summary_metadata())
            if summary is not None:
                self._log(
                    "summary: "
                    f"speed_ratio={summary['speed_keeping_ratio']:.3f}, "
                    f"lane_changes={summary['lane_change_count']}, "
                    f"invalid_rate={summary['invalid_lane_change_rate']:.3f}, "
                    f"max_jerk={summary['ego_max_jerk_mps3']:.2f}"
                )

    def cleanup(self) -> None:
        errors = []
        try:
            if self.topdown_camera is not None:
                self.topdown_camera.stop()
        except RuntimeError as exc:
            errors.append(f"stop top-down camera failed: {exc}")

        try:
            if self.topdown_pygame is not None:
                self.topdown_pygame.display.quit()
                self.topdown_pygame.quit()
        except RuntimeError as exc:
            errors.append(f"close top-down window failed: {exc}")

        try:
            self._restore_traffic_lights()
        except RuntimeError as exc:
            errors.append(f"restore traffic lights failed: {exc}")

        try:
            if self.tm is not None:
                self._tm_call("set_synchronous_mode", False)
        except RuntimeError as exc:
            errors.append(f"disable TM sync failed: {exc}")

        try:
            if self.world is not None and self.original_settings is not None:
                self.world.apply_settings(self.original_settings)
        except RuntimeError as exc:
            errors.append(f"restore world settings failed: {exc}")

        if self.client is not None and self.spawned_actors:
            commands = [self.carla.command.DestroyActor(actor) for actor in self.spawned_actors]
            self.client.apply_batch(commands)
            self._log(f"destroyed actors: {len(commands)}")

        for err in errors:
            self._log(err)


def parse_args() -> ScenarioConfig:
    parser = argparse.ArgumentParser(description="Town04 figure-8 autonomous driving scenario")
    parser.add_argument("--host", default=SCENARIO_DEFAULTS["host"])
    parser.add_argument("--port", type=int, default=SCENARIO_DEFAULTS["port"])
    parser.add_argument("--tm-port", type=int, default=SCENARIO_DEFAULTS["tm_port"])
    parser.add_argument("--timeout", type=float, default=SCENARIO_DEFAULTS["timeout"])
    parser.add_argument("--town", default=SCENARIO_DEFAULTS["town"])
    parser.add_argument("--traffic-count", type=int, default=SCENARIO_DEFAULTS["traffic_count"])
    parser.add_argument("--radius", type=float, default=SCENARIO_DEFAULTS["radius"])
    parser.add_argument("--duration", type=float, default=SCENARIO_DEFAULTS["duration"])
    parser.add_argument("--fps", type=float, default=SCENARIO_DEFAULTS["fps"])
    parser.add_argument("--seed", type=int, default=SCENARIO_DEFAULTS["seed"])
    parser.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        default=SCENARIO_DEFAULTS["algorithm"],
        help="Ego decision algorithm. Use carla for the original BehaviorAgent/TM baseline.",
    )
    parser.add_argument(
        "--ego-behavior",
        choices=["cautious", "normal", "aggressive"],
        default=SCENARIO_DEFAULTS["ego_behavior"],
    )
    parser.add_argument("--ego-target-speed", type=float, default=SCENARIO_DEFAULTS["ego_target_speed"])
    parser.add_argument("--blocker-distance", type=float, default=SCENARIO_DEFAULTS["blocker_distance"])
    parser.add_argument("--traffic-spawn-spacing", type=float, default=SCENARIO_DEFAULTS["traffic_spawn_spacing"])
    parser.add_argument("--traffic-spawn-min-gap", type=float, default=SCENARIO_DEFAULTS["traffic_spawn_min_gap"])
    parser.add_argument(
        "--traffic-follow-distance-min",
        type=float,
        default=SCENARIO_DEFAULTS["traffic_follow_distance_min"],
    )
    parser.add_argument(
        "--traffic-follow-distance-max",
        type=float,
        default=SCENARIO_DEFAULTS["traffic_follow_distance_max"],
    )
    parser.add_argument("--traffic-speed-diff-min", type=float, default=SCENARIO_DEFAULTS["traffic_speed_diff_min"])
    parser.add_argument("--traffic-speed-diff-max", type=float, default=SCENARIO_DEFAULTS["traffic_speed_diff_max"])
    parser.add_argument("--blocker-speed-diff", type=float, default=SCENARIO_DEFAULTS["blocker_speed_diff"])
    parser.add_argument(
        "--traffic-control-mode",
        choices=["idm", "tm"],
        default=SCENARIO_DEFAULTS["traffic_control_mode"],
    )
    parser.add_argument("--traffic-idm-time-headway", type=float, default=SCENARIO_DEFAULTS["traffic_idm_time_headway"])
    parser.add_argument("--traffic-idm-min-gap", type=float, default=SCENARIO_DEFAULTS["traffic_idm_min_gap"])
    parser.add_argument("--traffic-idm-max-accel", type=float, default=SCENARIO_DEFAULTS["traffic_idm_max_accel"])
    parser.add_argument(
        "--traffic-idm-comfortable-decel",
        type=float,
        default=SCENARIO_DEFAULTS["traffic_idm_comfortable_decel"],
    )
    parser.add_argument(
        "--traffic-idm-emergency-decel",
        type=float,
        default=SCENARIO_DEFAULTS["traffic_idm_emergency_decel"],
    )
    parser.add_argument("--traffic-idm-update-hz", type=float, default=SCENARIO_DEFAULTS["traffic_idm_update_hz"])
    parser.add_argument("--traffic-perception-distance", type=float, default=SCENARIO_DEFAULTS["traffic_perception_distance"])
    parser.add_argument("--traffic-path-step", type=float, default=SCENARIO_DEFAULTS["traffic_path_step"])
    parser.add_argument("--traffic-lookahead-min", type=float, default=SCENARIO_DEFAULTS["traffic_lookahead_min"])
    parser.add_argument("--traffic-lookahead-max", type=float, default=SCENARIO_DEFAULTS["traffic_lookahead_max"])
    parser.add_argument("--traffic-steering-gain", type=float, default=SCENARIO_DEFAULTS["traffic_steering_gain"])
    parser.add_argument("--traffic-no-carla-pid", action="store_true")
    parser.add_argument("--roi-recycle-margin", type=float, default=SCENARIO_DEFAULTS["roi_recycle_margin"])
    parser.add_argument("--traffic-ego-density-radius", type=float, default=SCENARIO_DEFAULTS["traffic_ego_density_radius"])
    parser.add_argument("--traffic-ego-min-count", type=int, default=SCENARIO_DEFAULTS["traffic_ego_min_count"])
    parser.add_argument("--traffic-recycle-distance", type=float, default=SCENARIO_DEFAULTS["traffic_recycle_distance"])
    parser.add_argument("--traffic-recycle-ahead-min", type=float, default=SCENARIO_DEFAULTS["traffic_recycle_ahead_min"])
    parser.add_argument("--traffic-recycle-ahead-max", type=float, default=SCENARIO_DEFAULTS["traffic_recycle_ahead_max"])
    parser.add_argument("--traffic-recycle-behind-max", type=float, default=SCENARIO_DEFAULTS["traffic_recycle_behind_max"])
    parser.add_argument("--traffic-cross-lane-min-gap", type=float, default=SCENARIO_DEFAULTS["traffic_cross_lane_min_gap"])
    parser.add_argument("--no-support-traffic", action="store_true", help="Disable automatic lane-change support traffic spawning.")
    parser.add_argument("--support-observation-range", type=float, default=SCENARIO_DEFAULTS["support_observation_range"])
    parser.add_argument("--support-min-observed-vehicles", type=int, default=SCENARIO_DEFAULTS["support_min_observed_vehicles"])
    parser.add_argument("--support-cooldown-time", type=float, default=SCENARIO_DEFAULTS["support_cooldown_time"])
    parser.add_argument("--support-front-distance", type=float, default=SCENARIO_DEFAULTS["support_front_distance"])
    parser.add_argument("--support-front-speed-diff", type=float, default=SCENARIO_DEFAULTS["support_front_speed_diff"])
    parser.add_argument(
        "--support-adjacent-rear-gap-factor",
        type=float,
        default=SCENARIO_DEFAULTS["support_adjacent_rear_gap_factor"],
    )
    parser.add_argument("--support-safe-distance-per-kmh", type=float, default=SCENARIO_DEFAULTS["support_safe_distance_per_kmh"])
    parser.add_argument("--support-max-actors", type=int, default=SCENARIO_DEFAULTS["support_max_actors"])
    parser.add_argument("--no-topdown-view", action="store_true", help="Disable the extra top-down camera window.")
    parser.add_argument("--topdown-width", type=int, default=SCENARIO_DEFAULTS["topdown_width"])
    parser.add_argument("--topdown-height", type=int, default=SCENARIO_DEFAULTS["topdown_height"])
    parser.add_argument("--topdown-altitude", type=float, default=SCENARIO_DEFAULTS["topdown_altitude"])
    parser.add_argument("--topdown-fov", type=float, default=SCENARIO_DEFAULTS["topdown_fov"])
    parser.add_argument("--carla-root", default=SCENARIO_DEFAULTS["carla_root"])
    parser.add_argument("--record-dir", default=SCENARIO_DEFAULTS["record_dir"])
    parser.add_argument("--run-id", default=SCENARIO_DEFAULTS["run_id"])
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--no-rendering", action="store_true")
    parser.add_argument(
        "--no-spectator-follow",
        action="store_true",
        help="Disable spectator chase camera.",
    )
    args = parser.parse_args()

    return ScenarioConfig(
        host=args.host,
        port=args.port,
        tm_port=args.tm_port,
        timeout=args.timeout,
        town=args.town,
        traffic_count=args.traffic_count,
        radius=args.radius,
        duration=args.duration,
        fps=args.fps,
        seed=args.seed,
        algorithm=args.algorithm,
        no_rendering=args.no_rendering,
        ego_behavior=args.ego_behavior,
        ego_target_speed=args.ego_target_speed,
        blocker_distance=args.blocker_distance,
        traffic_spawn_spacing=args.traffic_spawn_spacing,
        traffic_spawn_min_gap=args.traffic_spawn_min_gap,
        traffic_follow_distance_min=args.traffic_follow_distance_min,
        traffic_follow_distance_max=args.traffic_follow_distance_max,
        traffic_speed_diff_min=args.traffic_speed_diff_min,
        traffic_speed_diff_max=args.traffic_speed_diff_max,
        blocker_speed_diff=args.blocker_speed_diff,
        traffic_control_mode=args.traffic_control_mode,
        traffic_idm_time_headway=args.traffic_idm_time_headway,
        traffic_idm_min_gap=args.traffic_idm_min_gap,
        traffic_idm_max_accel=args.traffic_idm_max_accel,
        traffic_idm_comfortable_decel=args.traffic_idm_comfortable_decel,
        traffic_idm_emergency_decel=args.traffic_idm_emergency_decel,
        traffic_idm_update_hz=args.traffic_idm_update_hz,
        traffic_perception_distance=args.traffic_perception_distance,
        traffic_path_step=args.traffic_path_step,
        traffic_lookahead_min=args.traffic_lookahead_min,
        traffic_lookahead_max=args.traffic_lookahead_max,
        traffic_steering_gain=args.traffic_steering_gain,
        traffic_use_carla_pid=not args.traffic_no_carla_pid,
        roi_recycle_margin=args.roi_recycle_margin,
        traffic_ego_density_radius=args.traffic_ego_density_radius,
        traffic_ego_min_count=args.traffic_ego_min_count,
        traffic_recycle_distance=args.traffic_recycle_distance,
        traffic_recycle_ahead_min=args.traffic_recycle_ahead_min,
        traffic_recycle_ahead_max=args.traffic_recycle_ahead_max,
        traffic_recycle_behind_max=args.traffic_recycle_behind_max,
        traffic_cross_lane_min_gap=args.traffic_cross_lane_min_gap,
        support_traffic_enabled=not args.no_support_traffic,
        support_observation_range=args.support_observation_range,
        support_min_observed_vehicles=args.support_min_observed_vehicles,
        support_cooldown_time=args.support_cooldown_time,
        support_front_distance=args.support_front_distance,
        support_front_speed_diff=args.support_front_speed_diff,
        support_adjacent_rear_gap_factor=args.support_adjacent_rear_gap_factor,
        support_safe_distance_per_kmh=args.support_safe_distance_per_kmh,
        support_max_actors=args.support_max_actors,
        topdown_view=not args.no_topdown_view,
        topdown_width=args.topdown_width,
        topdown_height=args.topdown_height,
        topdown_altitude=args.topdown_altitude,
        topdown_fov=args.topdown_fov,
        spectator_follow=not args.no_spectator_follow,
        carla_root=args.carla_root,
        record_dir=None if args.no_record else args.record_dir,
        run_id=args.run_id,
    )


def main() -> int:
    cfg = parse_args()
    carla = import_carla(cfg.carla_root)

    scenario = Town04Figure8Scenario(carla, cfg)
    try:
        scenario.run()
        return 0
    except KeyboardInterrupt:
        print("\n[scenario] interrupted by user", flush=True)
        return 130
    finally:
        scenario.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
