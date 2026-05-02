"""Town04 figure-8 autonomous driving benchmark.

Modes:
- carla: fully built-in CARLA behavior (BehaviorAgent/TM).
- standard_mobil: TM longitudinal control + standard MOBIL lateral decision.
- dynamic_mobil: TM longitudinal control + dynamic MOBIL lateral decision.

For both MOBIL modes, ego cruise/follow/brake is handled by CARLA TrafficManager.
This script only decides when to trigger lane-change commands.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    from carla_bootstrap import import_carla
except ImportError:
    # Support `python -m scripts.town04_figure8_autodrive`
    from scripts.carla_bootstrap import import_carla

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import (  # noqa: E402
    ALGO_CHOICES,
    DYNAMIC_MOBIL_DEFAULTS,
    EGO_BEHAVIOR_CHOICES,
    IDM_DEFAULTS,
    MOBIL_DEFAULTS,
    OUTPUT_DEFAULTS,
    SCENARIO_DEFAULTS,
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
    ego_behavior: str = SCENARIO_DEFAULTS["ego_behavior"]
    ego_target_speed: float = SCENARIO_DEFAULTS["ego_target_speed"]
    blocker_distance: float = SCENARIO_DEFAULTS["blocker_distance"]
    spectator_follow: bool = SCENARIO_DEFAULTS["spectator_follow"]
    carla_root: Optional[str] = SCENARIO_DEFAULTS["carla_root"]
    algo: str = SCENARIO_DEFAULTS["algo"]
    run_tag: str = SCENARIO_DEFAULTS["run_tag"]
    ego_spawn_left_rank: int = SCENARIO_DEFAULTS["ego_spawn_left_rank"]
    lane_snap_max_offset_m: float = SCENARIO_DEFAULTS["lane_snap_max_offset_m"]
    neighbor_search_s_max_m: float = SCENARIO_DEFAULTS["neighbor_search_s_max_m"]
    traffic_lane_speed_diffs: Tuple[float, float, float, float] = SCENARIO_DEFAULTS[
        "traffic_lane_speed_diffs"
    ]
    traffic_auto_lane_change: bool = SCENARIO_DEFAULTS["traffic_auto_lane_change"]
    traffic_ignore_lights_percentage: float = SCENARIO_DEFAULTS["traffic_ignore_lights_percentage"]
    ego_ignore_lights_percentage: float = SCENARIO_DEFAULTS["ego_ignore_lights_percentage"]
    force_green_traffic_lights: bool = SCENARIO_DEFAULTS["force_green_traffic_lights"]
    event_pre_window_s: float = SCENARIO_DEFAULTS["event_pre_window_s"]
    event_post_window_s: float = SCENARIO_DEFAULTS["event_post_window_s"]
    invalid_eval_horizon_s: float = SCENARIO_DEFAULTS["invalid_eval_horizon_s"]
    follower_brake_threshold_mps2: float = SCENARIO_DEFAULTS["follower_brake_threshold_mps2"]
    ttc_danger_threshold_s: float = SCENARIO_DEFAULTS["ttc_danger_threshold_s"]
    event_csv: str = OUTPUT_DEFAULTS["event_csv"]
    timeseries_csv: str = OUTPUT_DEFAULTS["timeseries_csv"]
    run_metrics_csv: str = OUTPUT_DEFAULTS["run_metrics_csv"]
    decision_interval: float = MOBIL_DEFAULTS["decision_interval"]
    lane_change_prepare_time: float = MOBIL_DEFAULTS["lane_change_prepare_time"]
    lane_change_timeout: float = MOBIL_DEFAULTS["lane_change_timeout"]
    mobil_force_retry_delay_s: float = MOBIL_DEFAULTS["mobil_force_retry_delay_s"]
    mobil_skip_junction_lc: bool = MOBIL_DEFAULTS["mobil_skip_junction_lc"]
    mobil_politeness: float = MOBIL_DEFAULTS["mobil_politeness"]
    mobil_threshold: float = MOBIL_DEFAULTS["mobil_threshold"]
    mobil_safe_brake: float = MOBIL_DEFAULTS["mobil_safe_brake"]
    mobil_overtake_blocked_time_s: float = MOBIL_DEFAULTS["mobil_overtake_blocked_time_s"]
    mobil_overtake_min_speed_gain_mps: float = MOBIL_DEFAULTS["mobil_overtake_min_speed_gain_mps"]
    mobil_overtake_min_front_gap_m: float = MOBIL_DEFAULTS["mobil_overtake_min_front_gap_m"]
    mobil_overtake_min_back_gap_m: float = MOBIL_DEFAULTS["mobil_overtake_min_back_gap_m"]
    mobil_overtake_min_delta_acc: float = MOBIL_DEFAULTS["mobil_overtake_min_delta_acc"]
    force_lane_change_true_is_right: bool = MOBIL_DEFAULTS["force_lane_change_true_is_right"]
    dynamic_block_time: float = DYNAMIC_MOBIL_DEFAULTS["dynamic_block_time"]
    dynamic_politeness_drop: float = DYNAMIC_MOBIL_DEFAULTS["dynamic_politeness_drop"]
    dynamic_threshold_gain: float = DYNAMIC_MOBIL_DEFAULTS["dynamic_threshold_gain"]
    idm_a_max: float = IDM_DEFAULTS["idm_a_max"]
    idm_b_comfort: float = IDM_DEFAULTS["idm_b_comfort"]
    idm_b_emergency: float = IDM_DEFAULTS["idm_b_emergency"]
    idm_time_headway: float = IDM_DEFAULTS["idm_time_headway"]
    idm_min_gap: float = IDM_DEFAULTS["idm_min_gap"]


class LaneChangeDataRecorder:
    EVENT_HEADERS = [
        "Event_ID",
        "Event_UID",
        "Algorithm",
        "Seed",
        "Run_Tag",
        "Start_Time",
        "Exec_Time",
        "End_Time",
        "Success",
        "Invalid_LC",
        "Invalid_By_Speed",
        "Reason",
        "Side",
        "Target_Lane",
        "Lag_Vehicle_ID",
        "Gain",
        "Threshold",
        "Politeness",
        "Event_Duration",
        "Ego_Speed_Before",
        "Ego_Speed_After",
        "Speed_Keeping_Ratio",
        "Ego_Max_Jerk",
        "Lag_Max_Decel_2to5s",
        "Lag_Brake_Time_Ratio_0to5s",
        "Event_Min_TTC",
        "Event_TTC_Lt3_Count",
    ]

    TS_HEADERS = [
        "Event_UID",
        "Event_ID",
        "Algorithm",
        "Seed",
        "Run_Tag",
        "Abs_Time",
        "Rel_Time",
        "Phase",
        "Ego_Speed",
        "Ego_Accel",
        "Ego_Jerk",
        "Ego_X",
        "Ego_Y",
        "Lag_Vehicle_ID",
        "Lag_Speed",
        "Lag_Accel",
        "Lag_Gap",
        "Frame_Min_TTC",
    ]

    RUN_HEADERS = [
        "Algorithm",
        "Seed",
        "Run_Tag",
        "Completed",
        "Duration",
        "Ego_Distance",
        "Run_Min_TTC",
        "Run_TTC_Lt3_Count",
        "Run_Danger_Time_Ratio",
        "Lane_Change_Count",
        "Invalid_Lane_Change_Count",
        "Invalid_Lane_Change_Rate",
        "Avg_Ego_Max_Jerk",
        "Avg_Lag_Max_Decel",
        "Avg_Lag_Brake_Time_Ratio",
        "Avg_Speed_Keeping_Ratio",
        "Note",
    ]

    def __init__(self, cfg: ScenarioConfig):
        self.cfg = cfg
        self.event_counter = 0
        self.active_event: Optional[dict] = None
        self.pending_events: List[dict] = []
        self.run_event_count = 0
        self.run_invalid_count = 0
        self.run_summary_written = False
        self.latest_sim_time = 0.0

        self.ego_id: Optional[int] = None
        self.last_ego_location = None
        self.run_ego_distance_m = 0.0
        self.run_min_ttc = float("inf")
        self.run_ttc_lt3_count = 0
        self.run_ttc_danger_frames = 0
        self.run_total_frames = 0
        self._prev_ttc_danger = False

        self.actor_history: Dict[int, List[dict]] = defaultdict(list)
        self.last_actor_kin: Dict[int, dict] = {}
        self.ttc_history: List[dict] = []

        self._sum_ego_max_jerk = 0.0
        self._sum_lag_max_decel = 0.0
        self._sum_lag_brake_ratio = 0.0
        self._sum_speed_keep = 0.0

        self._ensure_output_files()

    @staticmethod
    def _distance_2d(loc_a, loc_b) -> float:
        return math.hypot(loc_a.x - loc_b.x, loc_a.y - loc_b.y)

    @staticmethod
    def _speed_mps(actor) -> float:
        velocity = actor.get_velocity()
        return math.sqrt(
            velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z
        )

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        return float(sum(values) / len(values))

    @staticmethod
    def _format_float(value: Optional[float], ndigits: int = 5) -> str:
        if value is None:
            return ""
        if not math.isfinite(value):
            return ""
        return f"{value:.{ndigits}f}"

    def _ensure_output_files(self) -> None:
        event_path = Path(self.cfg.event_csv)
        ts_path = Path(self.cfg.timeseries_csv)
        run_path = Path(self.cfg.run_metrics_csv)
        event_path.parent.mkdir(parents=True, exist_ok=True)
        ts_path.parent.mkdir(parents=True, exist_ok=True)
        run_path.parent.mkdir(parents=True, exist_ok=True)

        self._ensure_csv_header(event_path, self.EVENT_HEADERS)
        self._ensure_csv_header(ts_path, self.TS_HEADERS)
        self._ensure_csv_header(run_path, self.RUN_HEADERS)

    @staticmethod
    def _ensure_csv_header(path: Path, headers: List[str]) -> None:
        if path.exists():
            try:
                with path.open("r", newline="", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    existing = next(reader, [])
                if existing == headers:
                    return
            except Exception:
                pass
            backup = path.with_suffix(path.suffix + ".bak")
            if backup.exists():
                backup.unlink()
            path.replace(backup)

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()

    def _append_event_row(self, row: dict) -> None:
        with Path(self.cfg.event_csv).open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.EVENT_HEADERS)
            writer.writerow(row)

    def _append_ts_rows(self, rows: List[dict]) -> None:
        if not rows:
            return
        with Path(self.cfg.timeseries_csv).open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.TS_HEADERS)
            writer.writerows(rows)

    def _append_run_row(self, row: dict) -> None:
        with Path(self.cfg.run_metrics_csv).open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.RUN_HEADERS)
            writer.writerow(row)

    def _register_actor_sample(self, sim_time: float, actor) -> dict:
        actor_id = actor.id
        speed = self._speed_mps(actor)
        velocity = actor.get_velocity()
        location = actor.get_location()

        prev = self.last_actor_kin.get(actor_id)
        accel = 0.0
        jerk = 0.0
        if prev is not None:
            dt = sim_time - prev["time"]
            if dt > 1e-4:
                accel = (speed - prev["speed"]) / dt
                jerk = (accel - prev["accel"]) / dt

        sample = {
            "time": sim_time,
            "speed": speed,
            "accel": accel,
            "jerk": jerk,
            "x": location.x,
            "y": location.y,
            "vx": velocity.x,
            "vy": velocity.y,
        }
        self.actor_history[actor_id].append(sample)
        self.last_actor_kin[actor_id] = {"time": sim_time, "speed": speed, "accel": accel}
        return sample

    @staticmethod
    def _compute_ttc(ego_sample: dict, other_sample: dict) -> float:
        dx = other_sample["x"] - ego_sample["x"]
        dy = other_sample["y"] - ego_sample["y"]
        dist = math.hypot(dx, dy)
        if dist < 0.5:
            return 0.0
        rvx = other_sample["vx"] - ego_sample["vx"]
        rvy = other_sample["vy"] - ego_sample["vy"]
        closing_speed = -(dx * rvx + dy * rvy) / dist
        if closing_speed <= 1e-6:
            return float("inf")
        return dist / closing_speed

    def update(self, sim_time: float, ego, traffic: Sequence) -> None:
        self.latest_sim_time = max(self.latest_sim_time, sim_time)
        if ego is None or not ego.is_alive:
            self._finalize_ready_events(sim_time, force_partial=False)
            return

        if self.ego_id is None:
            self.ego_id = ego.id

        ego_sample = self._register_actor_sample(sim_time, ego)
        if self.last_ego_location is not None:
            self.run_ego_distance_m += self._distance_2d(ego.get_location(), self.last_ego_location)
        self.last_ego_location = ego.get_location()

        min_ttc = float("inf")
        for veh in traffic:
            if not veh.is_alive or veh.id == ego.id:
                continue
            other = self._register_actor_sample(sim_time, veh)
            ttc = self._compute_ttc(ego_sample, other)
            if ttc < min_ttc:
                min_ttc = ttc

        self.ttc_history.append({"time": sim_time, "min_ttc": min_ttc})
        if math.isfinite(min_ttc):
            self.run_min_ttc = min(self.run_min_ttc, min_ttc)

        self.run_total_frames += 1
        danger = math.isfinite(min_ttc) and min_ttc < self.cfg.ttc_danger_threshold_s
        if danger:
            self.run_ttc_danger_frames += 1
        if danger and (not self._prev_ttc_danger):
            self.run_ttc_lt3_count += 1
        self._prev_ttc_danger = danger

        self._finalize_ready_events(sim_time, force_partial=False)

    def _slice_actor_samples(self, actor_id: Optional[int], t0: float, t1: float) -> List[dict]:
        if actor_id is None:
            return []
        history = self.actor_history.get(actor_id, [])
        return [sample for sample in history if t0 <= sample["time"] <= t1]

    def _slice_ttc_samples(self, t0: float, t1: float) -> List[dict]:
        return [sample for sample in self.ttc_history if t0 <= sample["time"] <= t1]

    def _build_event_timeseries_rows(self, event: dict) -> List[dict]:
        if self.ego_id is None:
            return []
        start_t = event["start_time"] - self.cfg.event_pre_window_s
        end_t = event["start_time"] + self.cfg.event_post_window_s
        ego_series = self._slice_actor_samples(self.ego_id, start_t, end_t)
        if not ego_series:
            return []

        lag_id = event.get("lag_vehicle_id")
        lag_series = self._slice_actor_samples(lag_id, start_t, end_t)
        lag_by_time = {round(sample["time"], 3): sample for sample in lag_series}
        ttc_series = self._slice_ttc_samples(start_t, end_t)
        ttc_by_time = {round(sample["time"], 3): sample["min_ttc"] for sample in ttc_series}

        rows = []
        exec_time = event.get("exec_time")
        end_time = event.get("close_time", event["start_time"])
        for sample in ego_series:
            abs_t = sample["time"]
            rel_t = abs_t - event["start_time"]
            if rel_t < 0.0:
                phase = "pre"
            elif exec_time is None or abs_t < exec_time:
                phase = "prepare"
            elif abs_t <= end_time:
                phase = "execute"
            else:
                phase = "post"

            lag_sample = lag_by_time.get(round(abs_t, 3))
            lag_gap = None
            if lag_sample is not None:
                lag_gap = math.hypot(lag_sample["x"] - sample["x"], lag_sample["y"] - sample["y"])

            rows.append(
                {
                    "Event_UID": event["event_uid"],
                    "Event_ID": event["event_id"],
                    "Algorithm": event["algorithm"],
                    "Seed": event["seed"],
                    "Run_Tag": event["run_tag"],
                    "Abs_Time": f"{abs_t:.4f}",
                    "Rel_Time": f"{rel_t:.4f}",
                    "Phase": phase,
                    "Ego_Speed": self._format_float(sample["speed"]),
                    "Ego_Accel": self._format_float(sample["accel"]),
                    "Ego_Jerk": self._format_float(sample["jerk"]),
                    "Ego_X": self._format_float(sample["x"]),
                    "Ego_Y": self._format_float(sample["y"]),
                    "Lag_Vehicle_ID": "" if lag_id is None else lag_id,
                    "Lag_Speed": "" if lag_sample is None else self._format_float(lag_sample["speed"]),
                    "Lag_Accel": "" if lag_sample is None else self._format_float(lag_sample["accel"]),
                    "Lag_Gap": "" if lag_gap is None else self._format_float(lag_gap),
                    "Frame_Min_TTC": self._format_float(ttc_by_time.get(round(abs_t, 3))),
                }
            )
        return rows

    def _compute_event_metrics(self, event: dict, force_partial: bool) -> Optional[dict]:
        if self.ego_id is None:
            return None
        start_t = event["start_time"]
        exec_t = event.get("exec_time", start_t)
        close_t = event.get("close_time", self.latest_sim_time)
        finalize_t = max(close_t, exec_t + self.cfg.invalid_eval_horizon_s)
        if (not force_partial) and self.latest_sim_time + 1e-6 < finalize_t:
            return None

        analysis_end_t = min(self.latest_sim_time, finalize_t)
        ego_pre = self._slice_actor_samples(self.ego_id, start_t - self.cfg.event_pre_window_s, start_t)
        ego_lc = self._slice_actor_samples(self.ego_id, start_t, close_t)
        ego_post = self._slice_actor_samples(
            self.ego_id,
            exec_t + max(0.0, self.cfg.invalid_eval_horizon_s - 4.0),
            min(analysis_end_t, exec_t + self.cfg.invalid_eval_horizon_s),
        )
        if not ego_post:
            ego_post = self._slice_actor_samples(self.ego_id, exec_t + 2.0, analysis_end_t)

        speed_before = self._mean([s["speed"] for s in ego_pre]) if ego_pre else self._mean([s["speed"] for s in ego_lc[:5]])
        speed_after = self._mean([s["speed"] for s in ego_post]) if ego_post else self._mean([s["speed"] for s in ego_lc[-5:]])
        speed_keep_ratio = speed_after / max(0.1, speed_before)
        invalid_by_speed = speed_after < speed_before

        ego_max_jerk = 0.0
        if ego_lc:
            ego_max_jerk = max(abs(s["jerk"]) for s in ego_lc)

        lag_id = event.get("lag_vehicle_id")
        lag_2to5 = self._slice_actor_samples(lag_id, exec_t + 2.0, min(exec_t + 5.0, analysis_end_t))
        lag_0to5 = self._slice_actor_samples(lag_id, exec_t, min(exec_t + 5.0, analysis_end_t))
        lag_max_decel = 0.0
        if lag_2to5:
            lag_max_decel = min(sample["accel"] for sample in lag_2to5)

        lag_brake_ratio = 0.0
        if lag_0to5:
            brake_frames = [
                sample for sample in lag_0to5 if sample["accel"] < self.cfg.follower_brake_threshold_mps2
            ]
            lag_brake_ratio = len(brake_frames) / len(lag_0to5)

        ttc_series = self._slice_ttc_samples(start_t - self.cfg.event_pre_window_s, min(exec_t + 5.0, analysis_end_t))
        event_min_ttc = float("inf")
        event_ttc_lt3_count = 0
        prev_danger = False
        for sample in ttc_series:
            value = sample["min_ttc"]
            if math.isfinite(value):
                event_min_ttc = min(event_min_ttc, value)
            danger = math.isfinite(value) and value < self.cfg.ttc_danger_threshold_s
            if danger and (not prev_danger):
                event_ttc_lt3_count += 1
            prev_danger = danger

        return {
            "speed_before": speed_before,
            "speed_after": speed_after,
            "speed_keep_ratio": speed_keep_ratio,
            "invalid_by_speed": invalid_by_speed,
            "ego_max_jerk": ego_max_jerk,
            "lag_max_decel": lag_max_decel,
            "lag_brake_ratio": lag_brake_ratio,
            "event_min_ttc": event_min_ttc,
            "event_ttc_lt3_count": event_ttc_lt3_count,
            "duration": max(0.0, close_t - start_t),
        }

    def _finalize_one_event(self, event: dict, metrics: dict) -> None:
        invalid_final = bool(event["invalid_lc"] or metrics["invalid_by_speed"])
        self._append_event_row(
            {
                "Event_ID": event["event_id"],
                "Event_UID": event["event_uid"],
                "Algorithm": event["algorithm"],
                "Seed": event["seed"],
                "Run_Tag": event["run_tag"],
                "Start_Time": self._format_float(event["start_time"], 4),
                "Exec_Time": self._format_float(event.get("exec_time"), 4),
                "End_Time": self._format_float(event["close_time"], 4),
                "Success": int(bool(event["success"])),
                "Invalid_LC": int(bool(invalid_final)),
                "Invalid_By_Speed": int(bool(metrics["invalid_by_speed"])),
                "Reason": event["reason"],
                "Side": event["side"],
                "Target_Lane": event["target_lane"],
                "Lag_Vehicle_ID": "" if event["lag_vehicle_id"] is None else event["lag_vehicle_id"],
                "Gain": self._format_float(event["gain"]),
                "Threshold": self._format_float(event["threshold"]),
                "Politeness": self._format_float(event["politeness"]),
                "Event_Duration": self._format_float(metrics["duration"]),
                "Ego_Speed_Before": self._format_float(metrics["speed_before"]),
                "Ego_Speed_After": self._format_float(metrics["speed_after"]),
                "Speed_Keeping_Ratio": self._format_float(metrics["speed_keep_ratio"]),
                "Ego_Max_Jerk": self._format_float(metrics["ego_max_jerk"]),
                "Lag_Max_Decel_2to5s": self._format_float(metrics["lag_max_decel"]),
                "Lag_Brake_Time_Ratio_0to5s": self._format_float(metrics["lag_brake_ratio"]),
                "Event_Min_TTC": self._format_float(metrics["event_min_ttc"]),
                "Event_TTC_Lt3_Count": metrics["event_ttc_lt3_count"],
            }
        )
        self._append_ts_rows(self._build_event_timeseries_rows(event))

        self.run_event_count += 1
        if invalid_final:
            self.run_invalid_count += 1

        self._sum_ego_max_jerk += metrics["ego_max_jerk"]
        self._sum_lag_max_decel += metrics["lag_max_decel"]
        self._sum_lag_brake_ratio += metrics["lag_brake_ratio"]
        self._sum_speed_keep += metrics["speed_keep_ratio"]

    def _finalize_ready_events(self, sim_time: float, force_partial: bool) -> None:
        _ = sim_time
        if not self.pending_events:
            return
        remaining = []
        for event in self.pending_events:
            metrics = self._compute_event_metrics(event, force_partial=force_partial)
            if metrics is None:
                remaining.append(event)
                continue
            self._finalize_one_event(event, metrics)
        self.pending_events = remaining

    def start_event(
        self,
        sim_time: float,
        algorithm: str,
        seed: int,
        run_tag: str,
        side: str,
        target_lane: str,
        lag_vehicle_id: Optional[int],
        gain: Optional[float],
        threshold: Optional[float],
        politeness: Optional[float],
    ) -> None:
        if self.active_event is not None:
            self.request_close(
                sim_time=sim_time,
                success=False,
                invalid_lc=True,
                reason="event_replaced",
            )

        self.event_counter += 1
        tag = run_tag if run_tag else f"{algorithm}_seed{seed}"
        self.active_event = {
            "event_id": self.event_counter,
            "event_uid": f"{tag}_{self.event_counter:05d}",
            "algorithm": algorithm,
            "seed": seed,
            "run_tag": run_tag,
            "start_time": sim_time,
            "side": side,
            "target_lane": target_lane,
            "lag_vehicle_id": lag_vehicle_id,
            "gain": gain,
            "threshold": threshold,
            "politeness": politeness,
        }
        self.latest_sim_time = max(self.latest_sim_time, sim_time)

    def mark_execution(self, sim_time: float) -> None:
        self.latest_sim_time = max(self.latest_sim_time, sim_time)
        if self.active_event is not None:
            self.active_event["exec_time"] = sim_time

    def request_close(
        self,
        sim_time: float,
        success: bool,
        invalid_lc: bool,
        reason: str,
    ) -> None:
        self.latest_sim_time = max(self.latest_sim_time, sim_time)
        if self.active_event is None:
            return

        event = self.active_event
        event["close_time"] = sim_time
        event["success"] = bool(success)
        event["invalid_lc"] = bool(invalid_lc)
        event["reason"] = reason
        self.pending_events.append(event)
        self.active_event = None

    def write_run_summary(self, sim_time: float, completed: bool, reason: str) -> None:
        if self.run_summary_written:
            return
        self.latest_sim_time = max(self.latest_sim_time, sim_time)
        self._finalize_ready_events(sim_time, force_partial=True)

        invalid_rate = 0.0
        if self.run_event_count > 0:
            invalid_rate = self.run_invalid_count / self.run_event_count

        avg_jerk = self._sum_ego_max_jerk / self.run_event_count if self.run_event_count > 0 else 0.0
        avg_lag_decel = self._sum_lag_max_decel / self.run_event_count if self.run_event_count > 0 else 0.0
        avg_lag_brake = self._sum_lag_brake_ratio / self.run_event_count if self.run_event_count > 0 else 0.0
        avg_speed_keep = self._sum_speed_keep / self.run_event_count if self.run_event_count > 0 else 0.0
        run_min_ttc = self.run_min_ttc if math.isfinite(self.run_min_ttc) else 999.0
        danger_ratio = (
            self.run_ttc_danger_frames / self.run_total_frames if self.run_total_frames > 0 else 0.0
        )

        tag = self.cfg.run_tag if self.cfg.run_tag else f"{self.cfg.algo}_seed{self.cfg.seed}"
        summary_reason = (
            f"run_summary|completed={int(bool(completed))}|events={self.run_event_count}|reason={reason}"
        )
        self._append_event_row(
            {
                "Event_ID": 0,
                "Event_UID": f"{tag}_summary",
                "Algorithm": self.cfg.algo,
                "Seed": self.cfg.seed,
                "Run_Tag": self.cfg.run_tag,
                "Start_Time": self._format_float(sim_time, 4),
                "Exec_Time": "",
                "End_Time": self._format_float(sim_time, 4),
                "Success": int(bool(completed)),
                "Invalid_LC": int(self.run_invalid_count),
                "Invalid_By_Speed": "",
                "Reason": summary_reason,
                "Side": "",
                "Target_Lane": "",
                "Lag_Vehicle_ID": "",
                "Gain": "",
                "Threshold": "",
                "Politeness": "",
                "Event_Duration": "",
                "Ego_Speed_Before": "",
                "Ego_Speed_After": "",
                "Speed_Keeping_Ratio": self._format_float(avg_speed_keep),
                "Ego_Max_Jerk": self._format_float(avg_jerk),
                "Lag_Max_Decel_2to5s": self._format_float(avg_lag_decel),
                "Lag_Brake_Time_Ratio_0to5s": self._format_float(avg_lag_brake),
                "Event_Min_TTC": self._format_float(run_min_ttc),
                "Event_TTC_Lt3_Count": self.run_ttc_lt3_count,
            }
        )

        self._append_run_row(
            {
                "Algorithm": self.cfg.algo,
                "Seed": self.cfg.seed,
                "Run_Tag": self.cfg.run_tag,
                "Completed": int(bool(completed)),
                "Duration": self._format_float(sim_time),
                "Ego_Distance": self._format_float(self.run_ego_distance_m),
                "Run_Min_TTC": self._format_float(run_min_ttc),
                "Run_TTC_Lt3_Count": self.run_ttc_lt3_count,
                "Run_Danger_Time_Ratio": self._format_float(danger_ratio),
                "Lane_Change_Count": self.run_event_count,
                "Invalid_Lane_Change_Count": self.run_invalid_count,
                "Invalid_Lane_Change_Rate": self._format_float(invalid_rate),
                "Avg_Ego_Max_Jerk": self._format_float(avg_jerk),
                "Avg_Lag_Max_Decel": self._format_float(avg_lag_decel),
                "Avg_Lag_Brake_Time_Ratio": self._format_float(avg_lag_brake),
                "Avg_Speed_Keeping_Ratio": self._format_float(avg_speed_keep),
                "Note": reason,
            }
        )

        self.run_summary_written = True

    def flush(self, sim_time: Optional[float] = None) -> None:
        if sim_time is not None:
            self.latest_sim_time = max(self.latest_sim_time, sim_time)
        if self.active_event is not None:
            self.active_event["close_time"] = self.latest_sim_time
            self.active_event["success"] = False
            self.active_event["invalid_lc"] = True
            self.active_event["reason"] = "run_end_during_event"
            self.pending_events.append(self.active_event)
            self.active_event = None
        self._finalize_ready_events(self.latest_sim_time, force_partial=True)


class MobilLaneDecisionController:
    CRUISE = "CRUISE"
    FOLLOW = "FOLLOW"
    PREPARE_LC = "PREPARE_LC"
    EXECUTE_LC = "EXECUTE_LC"

    def __init__(self, scenario):
        self.scenario = scenario
        self.carla = scenario.carla
        self.cfg = scenario.cfg
        self.world_map = scenario.world_map
        self.state = self.CRUISE
        self.follow_started_at: Optional[float] = None
        self.last_decision_at = -999.0
        self.cooldown_until = 0.0
        self.prepare_started_at: Optional[float] = None
        self.execute_started_at: Optional[float] = None
        self.pending_side: Optional[str] = None
        self.target_lane_key: Optional[Tuple[int, int]] = None
        self.target_lane_id: Optional[int] = None
        self.last_lane_key: Optional[Tuple[int, int]] = None
        self.dt = 1.0 / self.cfg.fps
        self._lane_s_sign_cache: Dict[Tuple[int, int], float] = {}
        self.last_diag_log_at = -999.0
        self.force_true_is_right_runtime = self.cfg.force_lane_change_true_is_right
        self.execute_retry_count = 0

    @staticmethod
    def _distance_2d(loc_a, loc_b) -> float:
        return math.hypot(loc_a.x - loc_b.x, loc_a.y - loc_b.y)

    @staticmethod
    def _speed_mps(vehicle) -> float:
        velocity = vehicle.get_velocity()
        return math.sqrt(
            velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z
        )

    @staticmethod
    def _bumper_gap(distance_m: Optional[float]) -> Optional[float]:
        if distance_m is None:
            return None
        return max(0.5, distance_m - 4.5)

    @staticmethod
    def _lane_key(waypoint) -> Tuple[int, int]:
        return (waypoint.road_id, waypoint.lane_id)

    def _adjacent_lane(self, current_wp, side: str):
        lane = current_wp.get_left_lane() if side == "left" else current_wp.get_right_lane()
        if lane is None or lane.lane_type != self.carla.LaneType.Driving:
            return None
        return lane

    def _lane_s_sign(self, lane_wp) -> float:
        key = (lane_wp.road_id, lane_wp.lane_id)
        if key in self._lane_s_sign_cache:
            return self._lane_s_sign_cache[key]

        sign = 1.0
        next_candidates = lane_wp.next(2.0)
        next_same = None
        for wp in next_candidates:
            if wp.lane_type == self.carla.LaneType.Driving and wp.lane_id == lane_wp.lane_id:
                next_same = wp
                break
        if next_same is None and next_candidates:
            next_same = next_candidates[0]

        if next_same is not None:
            delta = next_same.s - lane_wp.s
            if abs(delta) > 1e-3:
                sign = 1.0 if delta > 0.0 else -1.0

        self._lane_s_sign_cache[key] = sign
        return sign

    def _is_vehicle_on_lane(self, veh_loc, veh_wp, lane_wp) -> bool:
        if veh_wp.road_id != lane_wp.road_id or veh_wp.lane_id != lane_wp.lane_id:
            return False
        center_offset = self._distance_2d(veh_loc, veh_wp.transform.location)
        if center_offset > self.cfg.lane_snap_max_offset_m:
            return False
        return True

    def _find_lane_neighbors(self, ego, traffic: Sequence, lane_wp) -> dict:
        lane_origin = lane_wp.transform.location
        lane_forward = lane_wp.transform.get_forward_vector()
        s_sign = self._lane_s_sign(lane_wp)
        front = None
        back = None

        for veh in traffic:
            if veh.id == ego.id or not veh.is_alive:
                continue

            veh_loc = veh.get_location()
            veh_wp = self.world_map.get_waypoint(
                veh_loc, project_to_road=True, lane_type=self.carla.LaneType.Driving
            )
            if veh_wp is None:
                continue
            if not self._is_vehicle_on_lane(veh_loc, veh_wp, lane_wp):
                continue

            if veh_wp.road_id == lane_wp.road_id:
                longitudinal = (veh_wp.s - lane_wp.s) * s_sign
            else:
                diff_x = veh_loc.x - lane_origin.x
                diff_y = veh_loc.y - lane_origin.y
                longitudinal = diff_x * lane_forward.x + diff_y * lane_forward.y

            if abs(longitudinal) > self.cfg.neighbor_search_s_max_m:
                continue
            lane_distance = abs(longitudinal)

            if longitudinal >= 0.0:
                if front is None or longitudinal < front["longitudinal"]:
                    front = {
                        "vehicle": veh,
                        "longitudinal": longitudinal,
                        "distance": lane_distance,
                        "s_rel": longitudinal,
                    }
            else:
                if back is None or longitudinal > back["longitudinal"]:
                    back = {
                        "vehicle": veh,
                        "longitudinal": longitudinal,
                        "distance": lane_distance,
                        "s_rel": longitudinal,
                    }

        return {"front": front, "back": back}

    def _local_density(self, ego, traffic: Sequence, radius: float = 45.0) -> float:
        center = ego.get_location()
        count = 0
        for veh in traffic:
            if veh.id == ego.id or not veh.is_alive:
                continue
            if self._distance_2d(center, veh.get_location()) <= radius:
                count += 1
        return min(1.0, count / 12.0)

    def _idm_accel(
        self,
        speed: float,
        lead_speed: Optional[float],
        gap: Optional[float],
        desired_speed: Optional[float] = None,
    ) -> float:
        v0 = desired_speed if desired_speed is not None else max(1.0, self.cfg.ego_target_speed / 3.6)
        v0 = max(1.0, v0)
        delta = 4.0
        a = self.cfg.idm_a_max
        b = self.cfg.idm_b_comfort
        s0 = self.cfg.idm_min_gap
        t_headway = self.cfg.idm_time_headway

        free_term = 1.0 - min(2.0, speed / v0) ** delta
        interaction = 0.0
        if lead_speed is not None and gap is not None:
            dv = speed - lead_speed
            s_star = s0 + max(0.0, speed * t_headway + (speed * dv) / (2.0 * math.sqrt(a * b)))
            interaction = (s_star / max(0.5, gap)) ** 2

        acc = a * (free_term - interaction)
        return max(-self.cfg.idm_b_emergency, min(a, acc))

    def _dynamic_params(
        self,
        blocked_time: float,
        density: float,
        approach_speed: float,
    ) -> Tuple[float, float]:
        politeness = self.cfg.mobil_politeness
        threshold = self.cfg.mobil_threshold

        if self.cfg.algo == "dynamic_mobil":
            politeness += 0.12 * density
            if blocked_time > self.cfg.dynamic_block_time:
                politeness -= self.cfg.dynamic_politeness_drop * (
                    blocked_time - self.cfg.dynamic_block_time
                )
            threshold += self.cfg.dynamic_threshold_gain * max(0.0, approach_speed)
            threshold += 0.2 * density

        politeness = min(0.8, max(0.05, politeness))
        threshold = min(1.5, max(0.05, threshold))
        return politeness, threshold

    def _evaluate_side(
        self,
        side: str,
        ego,
        traffic: Sequence,
        current_wp,
        current_neighbors: dict,
        blocked_time: float,
        density: float,
        desired_speed_mps: float,
    ) -> Optional[dict]:
        target_wp = self._adjacent_lane(current_wp, side)
        if target_wp is None:
            return None
        if self.cfg.mobil_skip_junction_lc and (current_wp.is_junction or target_wp.is_junction):
            return None

        target_neighbors = self._find_lane_neighbors(ego, traffic, target_wp)
        ego_speed = self._speed_mps(ego)

        current_front = current_neighbors["front"]
        current_back = current_neighbors["back"]
        target_front = target_neighbors["front"]
        target_back = target_neighbors["back"]

        cur_front_speed = None if current_front is None else self._speed_mps(current_front["vehicle"])
        cur_front_gap = None if current_front is None else self._bumper_gap(current_front["distance"])
        tgt_front_speed = None if target_front is None else self._speed_mps(target_front["vehicle"])
        tgt_front_gap = None if target_front is None else self._bumper_gap(target_front["distance"])

        a_c = self._idm_accel(ego_speed, cur_front_speed, cur_front_gap, desired_speed_mps)
        a_tilde_c = self._idm_accel(ego_speed, tgt_front_speed, tgt_front_gap, desired_speed_mps)

        approach_speed = 0.0
        a_n = 0.0
        a_tilde_n = 0.0
        lag_vehicle_id = None
        if target_back is not None:
            lag_vehicle = target_back["vehicle"]
            lag_vehicle_id = lag_vehicle.id
            lag_speed = self._speed_mps(lag_vehicle)
            approach_speed = max(0.0, lag_speed - ego_speed)

            if target_front is not None:
                lane_gap_n = target_front["s_rel"] - target_back["s_rel"]
                gap_n = self._bumper_gap(max(0.5, lane_gap_n))
                lead_n_speed = tgt_front_speed
            else:
                gap_n = None
                lead_n_speed = None
            a_n = self._idm_accel(
                lag_speed,
                lead_n_speed,
                gap_n,
                desired_speed=max(desired_speed_mps, lag_speed + 4.0),
            )
            a_tilde_n = self._idm_accel(
                lag_speed,
                ego_speed,
                self._bumper_gap(abs(target_back["s_rel"])),
                desired_speed=max(desired_speed_mps, lag_speed + 4.0),
            )

        a_o = 0.0
        a_tilde_o = 0.0
        if current_back is not None:
            old_follower = current_back["vehicle"]
            old_speed = self._speed_mps(old_follower)
            a_o = self._idm_accel(
                old_speed,
                ego_speed,
                self._bumper_gap(abs(current_back["s_rel"])),
                desired_speed=max(desired_speed_mps, old_speed + 4.0),
            )
            if current_front is not None:
                lane_gap_o = current_front["s_rel"] - current_back["s_rel"]
                gap_o = self._bumper_gap(max(0.5, lane_gap_o))
                lead_o_speed = cur_front_speed
            else:
                gap_o = None
                lead_o_speed = None
            a_tilde_o = self._idm_accel(
                old_speed,
                lead_o_speed,
                gap_o,
                desired_speed=max(desired_speed_mps, old_speed + 4.0),
            )

        politeness, threshold = self._dynamic_params(blocked_time, density, approach_speed)
        gain = a_tilde_c - a_c + politeness * ((a_tilde_n - a_n) + (a_tilde_o - a_o))
        delta_acc = a_tilde_c - a_c
        target_front_gap = float("inf") if tgt_front_gap is None else tgt_front_gap
        target_back_gap = (
            float("inf")
            if target_back is None
            else self._bumper_gap(abs(target_back["s_rel"]))
        )
        front_clear = target_front_gap >= self.cfg.mobil_overtake_min_front_gap_m
        back_clear = target_back_gap >= self.cfg.mobil_overtake_min_back_gap_m
        safe_back = target_back is None or a_tilde_n > -self.cfg.mobil_safe_brake
        safe = a_tilde_c > -self.cfg.mobil_safe_brake and safe_back and front_clear and back_clear
        valid_mobil = safe and gain > threshold
        valid_overtake = safe and delta_acc > self.cfg.mobil_overtake_min_delta_acc
        valid = valid_mobil or valid_overtake

        return {
            "side": side,
            "target_lane_key": self._lane_key(target_wp),
            "target_lane_id": target_wp.lane_id,
            "lag_vehicle_id": lag_vehicle_id,
            "gain": gain,
            "delta_acc": delta_acc,
            "threshold": threshold,
            "politeness": politeness,
            "safe": safe,
            "front_clear": front_clear,
            "back_clear": back_clear,
            "valid": valid,
            "valid_reason": "mobil_gain" if valid_mobil else ("overtake_window" if valid_overtake else ""),
        }

    def _force_lane_change(self, ego, side: str) -> bool:
        if self.force_true_is_right_runtime:
            direction = side == "right"
        else:
            direction = side == "left"
        return self.scenario._tm_call("force_lane_change", ego, direction)

    def step(self, sim_time: float, ego, traffic: Sequence) -> str:
        if ego is None or not ego.is_alive:
            return self.state

        current_wp = self.world_map.get_waypoint(
            ego.get_location(), project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if current_wp is None:
            return self.state

        lane_key = self._lane_key(current_wp)
        if self.last_lane_key is None:
            self.last_lane_key = lane_key

        neighbors = self._find_lane_neighbors(ego, traffic, current_wp)
        lead = neighbors["front"]
        ego_speed = self._speed_mps(ego)
        cruise_speed_mps = min(self.cfg.ego_target_speed / 3.6, max(6.0, ego.get_speed_limit() / 3.6))
        lead_speed = None
        gap = None
        if lead is not None:
            lead_speed = self._speed_mps(lead["vehicle"])
            gap = self._bumper_gap(lead["distance"])

        is_follow = False
        if lead is not None and lead_speed is not None and gap is not None:
            close_enough = gap < max(18.0, ego_speed * 2.2)
            blocked_by_speed = lead_speed + self.cfg.mobil_overtake_min_speed_gain_mps < cruise_speed_mps
            is_follow = close_enough and blocked_by_speed

        blocked_time = 0.0
        if is_follow:
            if self.follow_started_at is None:
                self.follow_started_at = sim_time
            blocked_time = sim_time - self.follow_started_at
        else:
            self.follow_started_at = None

        if self.state == self.EXECUTE_LC:
            reached_target = lane_key == self.target_lane_key
            if (not reached_target) and (self.target_lane_id is not None):
                reached_target = current_wp.lane_id == self.target_lane_id

            if reached_target:
                self.scenario.monitor.request_close(
                    sim_time,
                    success=True,
                    invalid_lc=False,
                    reason="lane_change_completed",
                )
                self.state = self.CRUISE
                self.cooldown_until = sim_time + 1.0
                self.target_lane_key = None
                self.target_lane_id = None
                self.pending_side = None
                self.execute_started_at = None
                self.execute_retry_count = 0
            elif self.execute_started_at is not None:
                elapsed = sim_time - self.execute_started_at
                if (
                    self.execute_retry_count < 1
                    and self.pending_side in ("left", "right")
                    and elapsed > self.cfg.mobil_force_retry_delay_s
                ):
                    self.execute_retry_count += 1
                    self.force_true_is_right_runtime = not self.force_true_is_right_runtime
                    self.scenario._log(
                        "[FSM] execute timeout -> retry with flipped mapping: "
                        f"direction=True->{'right' if self.force_true_is_right_runtime else 'left'}"
                    )
                    if self._force_lane_change(ego, self.pending_side):
                        self.execute_started_at = sim_time
                        self.last_lane_key = lane_key
                        return self.state

                if elapsed > self.cfg.lane_change_timeout:
                    self.scenario.monitor.request_close(
                        sim_time,
                        success=False,
                        invalid_lc=True,
                        reason="lane_change_timeout",
                    )
                    self.state = self.FOLLOW if is_follow else self.CRUISE
                    self.cooldown_until = sim_time + 1.0
                    self.target_lane_key = None
                    self.target_lane_id = None
                    self.pending_side = None
                    self.execute_started_at = None
                    self.execute_retry_count = 0
            self.last_lane_key = lane_key
            return self.state

        if self.state == self.PREPARE_LC:
            if self.cfg.mobil_skip_junction_lc and current_wp.is_junction:
                self.last_lane_key = lane_key
                return self.state
            if self.prepare_started_at is None:
                self.prepare_started_at = sim_time
            if sim_time - self.prepare_started_at < self.cfg.lane_change_prepare_time:
                self.last_lane_key = lane_key
                return self.state

            density = self._local_density(ego, traffic)
            if self.pending_side not in ("left", "right"):
                candidate = None
            else:
                candidate = self._evaluate_side(
                    self.pending_side,
                    ego,
                    traffic,
                    current_wp,
                    neighbors,
                    blocked_time,
                    density,
                    cruise_speed_mps,
                )

            if candidate is not None and candidate["valid"]:
                if self._force_lane_change(ego, self.pending_side):
                    self.state = self.EXECUTE_LC
                    self.execute_started_at = sim_time
                    self.execute_retry_count = 0
                    self.target_lane_key = candidate["target_lane_key"]
                    self.target_lane_id = candidate["target_lane_id"]
                    self.scenario.monitor.mark_execution(sim_time)
                    self.scenario._log(
                        f"[FSM] execute lane change {self.pending_side}, gain={candidate['gain']:.3f}"
                    )
                else:
                    self.scenario.monitor.request_close(
                        sim_time,
                        success=False,
                        invalid_lc=True,
                        reason="force_lane_change_unavailable",
                    )
                    self.state = self.FOLLOW if is_follow else self.CRUISE
                    self.cooldown_until = sim_time + 1.0
            else:
                self.scenario.monitor.request_close(
                    sim_time,
                    success=False,
                    invalid_lc=True,
                    reason="prepare_check_failed",
                )
                self.state = self.FOLLOW if is_follow else self.CRUISE
                self.cooldown_until = sim_time + 1.0

            self.prepare_started_at = None
            self.last_lane_key = lane_key
            return self.state

        if sim_time < self.cooldown_until:
            self.state = self.FOLLOW if is_follow else self.CRUISE
            self.last_lane_key = lane_key
            return self.state

        self.state = self.FOLLOW if is_follow else self.CRUISE
        if self.state != self.FOLLOW:
            self.last_lane_key = lane_key
            return self.state
        if self.cfg.mobil_skip_junction_lc and current_wp.is_junction:
            self.last_lane_key = lane_key
            return self.state
        if blocked_time < self.cfg.mobil_overtake_blocked_time_s:
            self.last_lane_key = lane_key
            return self.state

        if sim_time - self.last_decision_at < self.cfg.decision_interval:
            self.last_lane_key = lane_key
            return self.state
        self.last_decision_at = sim_time

        density = self._local_density(ego, traffic)
        candidates = []
        side_evals = {}
        for side in ("left", "right"):
            candidate = self._evaluate_side(
                side,
                ego,
                traffic,
                current_wp,
                neighbors,
                blocked_time,
                density,
                cruise_speed_mps,
            )
            side_evals[side] = candidate
            if candidate is not None and candidate["valid"]:
                candidates.append(candidate)

        if candidates:
            winner = max(candidates, key=lambda c: c["gain"] - c["threshold"])
            self.state = self.PREPARE_LC
            self.pending_side = winner["side"]
            self.target_lane_key = winner["target_lane_key"]
            self.target_lane_id = winner["target_lane_id"]
            self.prepare_started_at = sim_time
            self.scenario.monitor.start_event(
                sim_time=sim_time,
                algorithm=self.cfg.algo,
                seed=self.cfg.seed,
                run_tag=self.cfg.run_tag,
                side=winner["side"],
                target_lane=str(winner["target_lane_key"]),
                lag_vehicle_id=winner["lag_vehicle_id"],
                gain=winner["gain"],
                threshold=winner["threshold"],
                politeness=winner["politeness"],
            )
            self.scenario._log(
                "[FSM] prepare lane change "
                f"{winner['side']} gain={winner['gain']:.3f} threshold={winner['threshold']:.3f} "
                f"reason={winner['valid_reason']}"
            )
        elif sim_time - self.last_diag_log_at >= 2.0:
            self.last_diag_log_at = sim_time

            def _fmt_eval(item: Optional[dict]) -> str:
                if item is None:
                    return "none"
                return (
                    f"valid={int(item['valid'])},safe={int(item['safe'])},"
                    f"front={int(item.get('front_clear', False))},back={int(item.get('back_clear', False))},"
                    f"gain={item['gain']:.3f},thr={item['threshold']:.3f},dacc={item.get('delta_acc', 0.0):.3f}"
                )

            gap_s = "nan" if gap is None else f"{gap:.1f}"
            lv_s = "nan" if lead_speed is None else f"{lead_speed:.1f}"
            self.scenario._log(
                "[FSM-DIAG] no-lc "
                f"blocked={blocked_time:.1f}s ego_v={ego_speed:.1f} lead_v={lv_s} gap={gap_s} cruise={cruise_speed_mps:.1f} "
                f"left[{_fmt_eval(side_evals.get('left'))}] right[{_fmt_eval(side_evals.get('right'))}]"
            )

        self.last_lane_key = lane_key
        return self.state


class Town04Figure8Scenario:
    def __init__(self, carla_module, config: ScenarioConfig):
        self.carla = carla_module
        self.cfg = config
        self._set_global_seed(config.seed)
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

        self.figure8_center = None
        self.roi_spawn_points = []
        self.monitor = LaneChangeDataRecorder(config)
        self.mobil_controller: Optional[MobilLaneDecisionController] = None
        self.carla_prev_lane_key: Optional[Tuple[int, int]] = None
        self.run_completed = False
        self.last_sim_time = 0.0

    def _set_global_seed(self, seed: int) -> None:
        random.seed(seed)
        if np is not None:
            np.random.seed(seed)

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
        self._enforce_green_traffic_lights()
        self._log(
            f"connected map={self.world_map.name} tm_port={self.cfg.tm_port} "
            f"algo={self.cfg.algo} seed={self.cfg.seed}"
        )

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
            f"sync enabled dt={settings.fixed_delta_seconds:.3f}s no_rendering={settings.no_rendering_mode}"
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
        near = [sp for sp in all_spawns if self._distance_2d(sp.location, center) <= self.cfg.radius]

        required = self.cfg.traffic_count + 8
        if len(near) < required:
            near = [
                sp for sp in all_spawns if self._distance_2d(sp.location, center) <= self.cfg.radius * 1.6
            ]
        if len(near) < required:
            near = list(all_spawns)
            self._log("insufficient nearby spawn points, fallback to all map spawn points")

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

    def _lane_depth(self, waypoint, side: str, max_hops: int = 8) -> int:
        depth = 0
        current = waypoint
        for _ in range(max_hops):
            nxt = current.get_right_lane() if side == "right" else current.get_left_lane()
            if nxt is None or nxt.lane_type != self.carla.LaneType.Driving:
                break
            depth += 1
            current = nxt
        return depth

    @staticmethod
    def _interp_profile(profile: Tuple[float, ...], left_rank: int, lane_count: int) -> float:
        if not profile:
            return 0.0
        if lane_count <= 1:
            return float(profile[-1])
        pos = float(left_rank) / float(max(1, lane_count - 1))
        idx = pos * float(len(profile) - 1)
        i0 = int(math.floor(idx))
        i1 = min(len(profile) - 1, i0 + 1)
        alpha = idx - i0
        return float(profile[i0] * (1.0 - alpha) + profile[i1] * alpha)

    def _lane_speed_diff_for_waypoint(self, waypoint) -> float:
        left_depth = self._lane_depth(waypoint, side="left")
        right_depth = self._lane_depth(waypoint, side="right")
        lane_count = left_depth + right_depth + 1
        left_rank = left_depth
        return self._interp_profile(self.cfg.traffic_lane_speed_diffs, left_rank, lane_count)

    def _apply_traffic_flow_profile(self, actor, waypoint) -> None:
        speed_diff = self._lane_speed_diff_for_waypoint(waypoint)
        self._tm_call("vehicle_percentage_speed_difference", actor, speed_diff)
        self._tm_call("auto_lane_change", actor, self.cfg.traffic_auto_lane_change)
        self._tm_call("ignore_lights_percentage", actor, self.cfg.traffic_ignore_lights_percentage)

    def _enforce_green_traffic_lights(self) -> None:
        if not self.cfg.force_green_traffic_lights:
            return
        freeze_fn = getattr(self.world, "freeze_all_traffic_lights", None)
        if callable(freeze_fn):
            try:
                freeze_fn(True)
            except RuntimeError:
                pass

        for light in self.world.get_actors().filter("traffic.traffic_light*"):
            try:
                light.set_state(self.carla.TrafficLightState.Green)
                if hasattr(light, "set_green_time"):
                    light.set_green_time(10000.0)
                if hasattr(light, "set_red_time"):
                    light.set_red_time(0.1)
                if hasattr(light, "set_yellow_time"):
                    light.set_yellow_time(0.1)
            except RuntimeError:
                continue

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
        target_left_rank = max(0, int(self.cfg.ego_spawn_left_rank))
        exact = []
        relaxed = []
        for transform in ranked:
            waypoint = self.world_map.get_waypoint(
                transform.location, project_to_road=True, lane_type=self.carla.LaneType.Driving
            )
            if waypoint is None:
                continue

            left_depth = self._lane_depth(waypoint, side="left")
            right_depth = self._lane_depth(waypoint, side="right")
            lane_count = left_depth + right_depth + 1
            left_rank = left_depth
            distance = self._distance_2d(transform.location, center)

            # Prefer exact lane index from left among roads with enough lanes.
            if lane_count >= target_left_rank + 1 and left_rank == target_left_rank:
                exact.append((distance, transform, left_rank, lane_count))
                continue

            # Fallback candidate: closest lane index to target.
            rank_error = abs(left_rank - target_left_rank)
            insufficient_lane_penalty = 1 if lane_count < target_left_rank + 1 else 0
            relaxed.append(
                (
                    insufficient_lane_penalty,
                    rank_error,
                    distance,
                    transform,
                    left_rank,
                    lane_count,
                )
            )

        if exact:
            exact.sort(key=lambda x: x[0])
            picked = exact[0]
            self._log(
                f"ego spawn fixed lane hit: left_rank={picked[2]} lane_count={picked[3]} "
                f"(target_left_rank={target_left_rank})"
            )
            return picked[1]

        if relaxed:
            relaxed.sort(key=lambda x: (x[0], x[1], x[2]))
            picked = relaxed[0]
            self._log(
                f"ego spawn lane fallback: left_rank={picked[4]} lane_count={picked[5]} "
                f"(target_left_rank={target_left_rank})"
            )
            return picked[3]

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
        self._tm_call("ignore_lights_percentage", blocker, self.cfg.traffic_ignore_lights_percentage)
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
            lane_wp = self.world_map.get_waypoint(
                transform.location, project_to_road=True, lane_type=self.carla.LaneType.Driving
            )
            if lane_wp is not None:
                self._apply_traffic_flow_profile(actor, lane_wp)
                lane_speed_diff = self._lane_speed_diff_for_waypoint(lane_wp)
            else:
                lane_speed_diff = 15.0
                self._tm_call("vehicle_percentage_speed_difference", actor, lane_speed_diff)
                self._tm_call("auto_lane_change", actor, self.cfg.traffic_auto_lane_change)
                self._tm_call("ignore_lights_percentage", actor, self.cfg.traffic_ignore_lights_percentage)

            desired_gap = min(16.0, max(5.0, 6.0 + max(0.0, lane_speed_diff) * 0.16))
            self._tm_call("distance_to_leading_vehicle", actor, desired_gap)
            if self.cfg.traffic_auto_lane_change:
                self._tm_call("random_left_lanechange_percentage", actor, self.rng.uniform(3.0, 10.0))
                self._tm_call("random_right_lanechange_percentage", actor, self.rng.uniform(3.0, 10.0))
            else:
                self._tm_call("random_left_lanechange_percentage", actor, 0.0)
                self._tm_call("random_right_lanechange_percentage", actor, 0.0)
            self._tm_call("update_vehicle_lights", actor, True)
            spawned += 1

        self._log(f"spawned traffic vehicles: {spawned}")

    def _agent_set_destination(self, destination) -> None:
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
            f"ego in BehaviorAgent mode ({self.cfg.ego_behavior}), target_speed={self.cfg.ego_target_speed:.1f} km/h"
        )
        return True

    def _init_tm_ego(self) -> None:
        self.ego.set_autopilot(True, self.cfg.tm_port)
        self._tm_call("auto_lane_change", self.ego, True)
        self._tm_call("distance_to_leading_vehicle", self.ego, 6.0)
        self._tm_call("vehicle_percentage_speed_difference", self.ego, -18.0)
        self._tm_call("ignore_lights_percentage", self.ego, self.cfg.ego_ignore_lights_percentage)
        self._tm_call("random_left_lanechange_percentage", self.ego, 82.0)
        self._tm_call("random_right_lanechange_percentage", self.ego, 78.0)
        self._tm_call("update_vehicle_lights", self.ego, True)
        self.agent_mode = "tm"
        self._log("ego in TrafficManager mode")

    def _init_mobil_ego(self) -> None:
        self.ego.set_autopilot(True, self.cfg.tm_port)
        self._tm_call("auto_lane_change", self.ego, False)
        self._tm_call("distance_to_leading_vehicle", self.ego, 6.0)
        self._tm_call("vehicle_percentage_speed_difference", self.ego, -5.0)
        self._tm_call("ignore_lights_percentage", self.ego, self.cfg.ego_ignore_lights_percentage)
        self._tm_call("random_left_lanechange_percentage", self.ego, 0.0)
        self._tm_call("random_right_lanechange_percentage", self.ego, 0.0)
        self._tm_call("update_vehicle_lights", self.ego, True)
        self.agent_mode = self.cfg.algo
        self.mobil_controller = MobilLaneDecisionController(self)
        self._log(
            "MOBIL force_lane_change mapping: "
            f"direction=True->{'right' if self.cfg.force_lane_change_true_is_right else 'left'}"
        )
        self._log(f"ego in {self.cfg.algo} mode (TM longitudinal + MOBIL lateral)")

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

    def _track_carla_lane_changes(self, sim_time: float, traffic: Sequence) -> str:
        if self.ego is None or not self.ego.is_alive:
            return "CARLA"
        wp = self.world_map.get_waypoint(
            self.ego.get_location(), project_to_road=True, lane_type=self.carla.LaneType.Driving
        )
        if wp is None:
            return "CARLA"

        lane_key = (wp.road_id, wp.lane_id)
        if self.carla_prev_lane_key is None:
            self.carla_prev_lane_key = lane_key
            return "CARLA"

        if lane_key != self.carla_prev_lane_key:
            self.monitor.start_event(
                sim_time=sim_time,
                algorithm="carla",
                seed=self.cfg.seed,
                run_tag=self.cfg.run_tag,
                side="unknown",
                target_lane=str(lane_key),
                lag_vehicle_id=None,
                gain=None,
                threshold=None,
                politeness=None,
            )
            self.monitor.mark_execution(sim_time)
            self.monitor.request_close(
                sim_time=sim_time,
                success=True,
                invalid_lc=False,
                reason="detected_lane_transition",
            )
            self._log(f"[CARLA] lane transition detected {self.carla_prev_lane_key} -> {lane_key}")

        self.carla_prev_lane_key = lane_key
        return "CARLA"

    def setup_actors(self) -> None:
        self.figure8_center = self._find_figure8_center()
        self.roi_spawn_points = self._build_roi_spawn_pool(self.figure8_center)
        self._log(
            "roi center "
            f"({self.figure8_center.x:.1f}, {self.figure8_center.y:.1f}) spawn_pool={len(self.roi_spawn_points)}"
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
        self._enforce_green_traffic_lights()
        if self.cfg.algo == "carla":
            if not self._init_behavior_agent():
                self._init_tm_ego()
        else:
            self._init_mobil_ego()

    def run(self) -> None:
        self.connect()
        self.set_sync_mode()
        self.setup_actors()

        dt = 1.0 / self.cfg.fps
        sim_time = 0.0
        next_light_refresh = 0.0
        self._log(
            "running duration="
            f"{self.cfg.duration:.1f}s traffic={len(self.traffic_actors)} mode={self.agent_mode}"
        )

        while sim_time < self.cfg.duration:
            self.world.tick()
            sim_time += dt
            self.last_sim_time = sim_time
            if self.cfg.force_green_traffic_lights and sim_time >= next_light_refresh:
                self._enforce_green_traffic_lights()
                next_light_refresh = sim_time + 5.0

            alive_traffic = [veh for veh in self.traffic_actors if veh.is_alive]

            if self.cfg.algo == "carla":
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
                self._track_carla_lane_changes(sim_time, alive_traffic)
            else:
                if self.mobil_controller is not None and self.ego is not None and self.ego.is_alive:
                    self.mobil_controller.step(sim_time, self.ego, alive_traffic)

            self.monitor.update(sim_time, self.ego, alive_traffic)
            self._update_spectator()

        self.monitor.flush(sim_time)
        self.monitor.write_run_summary(sim_time=sim_time, completed=True, reason="duration_reached")
        self.run_completed = True
        self._log("scenario finished by duration limit")

    def cleanup(self) -> None:
        errors = []
        try:
            self.monitor.flush(self.last_sim_time)
            if not self.run_completed:
                self.monitor.write_run_summary(
                    sim_time=self.last_sim_time,
                    completed=False,
                    reason="cleanup_before_normal_finish",
                )
        except Exception:
            pass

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
    parser = argparse.ArgumentParser(description="Town04 figure-8 autonomous driving benchmark")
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
    parser.add_argument("--algo", choices=ALGO_CHOICES, default=SCENARIO_DEFAULTS["algo"])
    parser.add_argument("--run-tag", default=SCENARIO_DEFAULTS["run_tag"])
    parser.add_argument(
        "--ego-behavior",
        choices=EGO_BEHAVIOR_CHOICES,
        default=SCENARIO_DEFAULTS["ego_behavior"],
    )
    parser.add_argument("--ego-target-speed", type=float, default=SCENARIO_DEFAULTS["ego_target_speed"])
    parser.add_argument("--blocker-distance", type=float, default=SCENARIO_DEFAULTS["blocker_distance"])
    parser.add_argument(
        "--ego-spawn-left-rank",
        type=int,
        default=SCENARIO_DEFAULTS["ego_spawn_left_rank"],
        help="Ego initial lane index from left (0-based). Third lane from left is 2.",
    )
    parser.add_argument(
        "--lane-snap-max-offset-m",
        type=float,
        default=SCENARIO_DEFAULTS["lane_snap_max_offset_m"],
        help="Max offset to lane center to accept same-lane matching.",
    )
    parser.add_argument(
        "--neighbor-search-s-max-m",
        type=float,
        default=SCENARIO_DEFAULTS["neighbor_search_s_max_m"],
        help="Max longitudinal search range (meters) for lane neighbors.",
    )
    parser.add_argument(
        "--traffic-lane-speed-diffs",
        nargs=4,
        type=float,
        metavar=("L1", "L2", "L3", "L4"),
        default=list(SCENARIO_DEFAULTS["traffic_lane_speed_diffs"]),
        help="Traffic speed profile from left to right (%% speed-limit difference).",
    )
    parser.add_argument(
        "--traffic-auto-lane-change",
        dest="traffic_auto_lane_change",
        action="store_true",
        default=SCENARIO_DEFAULTS["traffic_auto_lane_change"],
        help="Enable TM lane changes for background traffic.",
    )
    parser.add_argument(
        "--no-traffic-auto-lane-change",
        dest="traffic_auto_lane_change",
        action="store_false",
    )
    parser.add_argument(
        "--traffic-ignore-lights-percentage",
        type=float,
        default=SCENARIO_DEFAULTS["traffic_ignore_lights_percentage"],
    )
    parser.add_argument(
        "--ego-ignore-lights-percentage",
        type=float,
        default=SCENARIO_DEFAULTS["ego_ignore_lights_percentage"],
    )
    parser.add_argument(
        "--force-green-traffic-lights",
        dest="force_green_traffic_lights",
        action="store_true",
        default=SCENARIO_DEFAULTS["force_green_traffic_lights"],
        help="Freeze all traffic lights to green.",
    )
    parser.add_argument(
        "--no-force-green-traffic-lights",
        dest="force_green_traffic_lights",
        action="store_false",
    )
    parser.add_argument("--event-pre-window-s", type=float, default=SCENARIO_DEFAULTS["event_pre_window_s"])
    parser.add_argument("--event-post-window-s", type=float, default=SCENARIO_DEFAULTS["event_post_window_s"])
    parser.add_argument("--invalid-eval-horizon-s", type=float, default=SCENARIO_DEFAULTS["invalid_eval_horizon_s"])
    parser.add_argument(
        "--follower-brake-threshold-mps2",
        type=float,
        default=SCENARIO_DEFAULTS["follower_brake_threshold_mps2"],
    )
    parser.add_argument("--ttc-danger-threshold-s", type=float, default=SCENARIO_DEFAULTS["ttc_danger_threshold_s"])
    parser.add_argument("--decision-interval", type=float, default=MOBIL_DEFAULTS["decision_interval"])
    parser.add_argument(
        "--lane-change-prepare-time",
        type=float,
        default=MOBIL_DEFAULTS["lane_change_prepare_time"],
    )
    parser.add_argument("--lane-change-timeout", type=float, default=MOBIL_DEFAULTS["lane_change_timeout"])
    parser.add_argument(
        "--mobil-force-retry-delay-s",
        type=float,
        default=MOBIL_DEFAULTS["mobil_force_retry_delay_s"],
    )
    parser.add_argument(
        "--mobil-skip-junction-lc",
        dest="mobil_skip_junction_lc",
        action="store_true",
        default=MOBIL_DEFAULTS["mobil_skip_junction_lc"],
    )
    parser.add_argument(
        "--no-mobil-skip-junction-lc",
        dest="mobil_skip_junction_lc",
        action="store_false",
    )
    parser.add_argument("--mobil-politeness", type=float, default=MOBIL_DEFAULTS["mobil_politeness"])
    parser.add_argument("--mobil-threshold", type=float, default=MOBIL_DEFAULTS["mobil_threshold"])
    parser.add_argument("--mobil-safe-brake", type=float, default=MOBIL_DEFAULTS["mobil_safe_brake"])
    parser.add_argument(
        "--mobil-overtake-blocked-time-s",
        type=float,
        default=MOBIL_DEFAULTS["mobil_overtake_blocked_time_s"],
    )
    parser.add_argument(
        "--mobil-overtake-min-speed-gain-mps",
        type=float,
        default=MOBIL_DEFAULTS["mobil_overtake_min_speed_gain_mps"],
    )
    parser.add_argument(
        "--mobil-overtake-min-front-gap-m",
        type=float,
        default=MOBIL_DEFAULTS["mobil_overtake_min_front_gap_m"],
    )
    parser.add_argument(
        "--mobil-overtake-min-back-gap-m",
        type=float,
        default=MOBIL_DEFAULTS["mobil_overtake_min_back_gap_m"],
    )
    parser.add_argument(
        "--mobil-overtake-min-delta-acc",
        type=float,
        default=MOBIL_DEFAULTS["mobil_overtake_min_delta_acc"],
    )
    parser.add_argument(
        "--force-lane-change-true-is-right",
        dest="force_lane_change_true_is_right",
        action="store_true",
        default=MOBIL_DEFAULTS["force_lane_change_true_is_right"],
    )
    parser.add_argument(
        "--force-lane-change-true-is-left",
        dest="force_lane_change_true_is_right",
        action="store_false",
    )
    parser.add_argument("--dynamic-block-time", type=float, default=DYNAMIC_MOBIL_DEFAULTS["dynamic_block_time"])
    parser.add_argument(
        "--dynamic-politeness-drop",
        type=float,
        default=DYNAMIC_MOBIL_DEFAULTS["dynamic_politeness_drop"],
    )
    parser.add_argument(
        "--dynamic-threshold-gain",
        type=float,
        default=DYNAMIC_MOBIL_DEFAULTS["dynamic_threshold_gain"],
    )
    parser.add_argument("--event-csv", default=OUTPUT_DEFAULTS["event_csv"])
    parser.add_argument("--timeseries-csv", default=OUTPUT_DEFAULTS["timeseries_csv"])
    parser.add_argument("--run-metrics-csv", default=OUTPUT_DEFAULTS["run_metrics_csv"])
    parser.add_argument("--carla-root", default=SCENARIO_DEFAULTS["carla_root"])
    parser.add_argument("--no-rendering", action="store_true")
    parser.add_argument("--no-spectator-follow", action="store_true")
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
        algo=args.algo,
        run_tag=args.run_tag,
        ego_spawn_left_rank=args.ego_spawn_left_rank,
        lane_snap_max_offset_m=args.lane_snap_max_offset_m,
        neighbor_search_s_max_m=args.neighbor_search_s_max_m,
        traffic_lane_speed_diffs=tuple(args.traffic_lane_speed_diffs),
        traffic_auto_lane_change=args.traffic_auto_lane_change,
        traffic_ignore_lights_percentage=args.traffic_ignore_lights_percentage,
        ego_ignore_lights_percentage=args.ego_ignore_lights_percentage,
        force_green_traffic_lights=args.force_green_traffic_lights,
        event_pre_window_s=args.event_pre_window_s,
        event_post_window_s=args.event_post_window_s,
        invalid_eval_horizon_s=args.invalid_eval_horizon_s,
        follower_brake_threshold_mps2=args.follower_brake_threshold_mps2,
        ttc_danger_threshold_s=args.ttc_danger_threshold_s,
        event_csv=args.event_csv,
        timeseries_csv=args.timeseries_csv,
        run_metrics_csv=args.run_metrics_csv,
        decision_interval=args.decision_interval,
        lane_change_prepare_time=args.lane_change_prepare_time,
        lane_change_timeout=args.lane_change_timeout,
        mobil_force_retry_delay_s=args.mobil_force_retry_delay_s,
        mobil_skip_junction_lc=args.mobil_skip_junction_lc,
        mobil_politeness=args.mobil_politeness,
        mobil_threshold=args.mobil_threshold,
        mobil_safe_brake=args.mobil_safe_brake,
        mobil_overtake_blocked_time_s=args.mobil_overtake_blocked_time_s,
        mobil_overtake_min_speed_gain_mps=args.mobil_overtake_min_speed_gain_mps,
        mobil_overtake_min_front_gap_m=args.mobil_overtake_min_front_gap_m,
        mobil_overtake_min_back_gap_m=args.mobil_overtake_min_back_gap_m,
        mobil_overtake_min_delta_acc=args.mobil_overtake_min_delta_acc,
        force_lane_change_true_is_right=args.force_lane_change_true_is_right,
        dynamic_block_time=args.dynamic_block_time,
        dynamic_politeness_drop=args.dynamic_politeness_drop,
        dynamic_threshold_gain=args.dynamic_threshold_gain,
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
