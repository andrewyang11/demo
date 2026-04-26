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
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:
    from carla_bootstrap import import_carla
except ImportError:
    # Support `python -m scripts.town04_figure8_autodrive`
    from scripts.carla_bootstrap import import_carla


@dataclass
class ScenarioConfig:
    host: str = "127.0.0.1"
    port: int = 2000
    tm_port: int = 8000
    timeout: float = 20.0
    town: str = "Town04"
    traffic_count: int = 45
    radius: float = 240.0
    duration: float = 300.0
    fps: float = 20.0
    seed: int = 7
    no_rendering: bool = False
    ego_behavior: str = "aggressive"
    ego_target_speed: float = 85.0
    blocker_distance: float = 35.0
    spectator_follow: bool = True
    carla_root: Optional[str] = None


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
        self.ego = None
        self.ego_agent = None
        self.agent_mode = "tm"
        self.spectator = None

        self.monitor = EgoEventMonitor(carla_module)
        self.figure8_center = None
        self.roi_spawn_points = []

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
        near = [
            sp
            for sp in all_spawns
            if self._distance_2d(sp.location, center) <= self.cfg.radius
        ]

        required = self.cfg.traffic_count + 8
        if len(near) < required:
            near = [
                sp
                for sp in all_spawns
                if self._distance_2d(sp.location, center) <= self.cfg.radius * 1.6
            ]
        if len(near) < required:
            near = list(all_spawns)
            self._log(
                "insufficient spawn points near center, falling back to all map spawn points."
            )

        self.rng.shuffle(near)
        return near

    def _has_adjacent_lane(self, transform) -> bool:
        waypoint = self.world_map.get_waypoint(
            transform.location, project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if waypoint is None:
            return False
        for lane in (waypoint.get_left_lane(), waypoint.get_right_lane()):
            if lane is not None and lane.lane_type == self.carla.LaneType.Driving:
                return True
        return False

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

    def _select_ego_spawn(self, spawn_pool: Sequence, center):
        ranked = sorted(spawn_pool, key=lambda sp: self._distance_2d(sp.location, center))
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

        blocker.set_autopilot(True, self.cfg.tm_port)
        self._tm_call("auto_lane_change", blocker, False)
        self._tm_call("vehicle_percentage_speed_difference", blocker, 55.0)
        self._tm_call("distance_to_leading_vehicle", blocker, 8.0)
        self._tm_call("update_vehicle_lights", blocker, True)
        self.traffic_actors.append(blocker)
        self._log(f"spawned slow blocker vehicle #{blocker.id}")
        return blocker

    def _spawn_traffic(self, pool: Sequence, used_locations: Sequence) -> None:
        target = self.cfg.traffic_count
        all_bps = self._get_vehicle_blueprints()
        spawned = 0

        for transform in pool:
            if spawned >= target:
                break

            if any(self._distance_2d(transform.location, loc) < 10.0 for loc in used_locations):
                continue

            bp = self.rng.choice(all_bps)
            self._prepare_bp(bp, role_name="traffic")
            actor = self.world.try_spawn_actor(bp, transform)
            if actor is None:
                continue

            self.spawned_actors.append(actor)
            self.traffic_actors.append(actor)
            actor.set_autopilot(True, self.cfg.tm_port)
            self._tm_call("auto_lane_change", actor, True)
            self._tm_call("distance_to_leading_vehicle", actor, self.rng.uniform(4.5, 10.0))
            self._tm_call("vehicle_percentage_speed_difference", actor, self.rng.uniform(2.0, 35.0))
            self._tm_call("random_left_lanechange_percentage", actor, self.rng.uniform(5.0, 24.0))
            self._tm_call("random_right_lanechange_percentage", actor, self.rng.uniform(5.0, 24.0))
            self._tm_call("update_vehicle_lights", actor, True)
            spawned += 1

        self._log(f"spawned traffic vehicles: {spawned}")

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

        blocker = self._spawn_blocker_if_possible()
        used_locations = [self.ego.get_location()]
        if blocker is not None:
            used_locations.append(blocker.get_location())
        self._spawn_traffic(self.roi_spawn_points, used_locations)

        self.world.tick()
        if not self._init_behavior_agent():
            self._init_tm_ego()

    def run(self) -> None:
        self.connect()
        self.set_sync_mode()
        self.setup_actors()

        dt = 1.0 / self.cfg.fps
        sim_time = 0.0
        self._log(
            "scenario running: "
            f"duration={self.cfg.duration:.1f}s, traffic={len(self.traffic_actors)}, "
            f"mode={self.agent_mode}"
        )

        while sim_time < self.cfg.duration:
            self.world.tick()
            sim_time += dt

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
            self.monitor.update(sim_time, self.ego, alive_traffic, self.world_map)
            self._update_spectator()

        self._log("scenario finished by duration limit")

    def cleanup(self) -> None:
        errors = []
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
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--traffic-count", type=int, default=45)
    parser.add_argument("--radius", type=float, default=240.0)
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ego-behavior", choices=["cautious", "normal", "aggressive"], default="aggressive")
    parser.add_argument("--ego-target-speed", type=float, default=85.0)
    parser.add_argument("--blocker-distance", type=float, default=35.0)
    parser.add_argument("--carla-root", default=None)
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
        no_rendering=args.no_rendering,
        ego_behavior=args.ego_behavior,
        ego_target_speed=args.ego_target_speed,
        blocker_distance=args.blocker_distance,
        spectator_follow=not args.no_spectator_follow,
        carla_root=args.carla_root,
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
