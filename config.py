"""Central configuration for Town04 figure-8 benchmark."""

from __future__ import annotations

ALGO_CHOICES = ["carla", "standard_mobil", "dynamic_mobil"]
EGO_BEHAVIOR_CHOICES = ["cautious", "normal", "aggressive"]

SCENARIO_DEFAULTS = {
    "host": "127.0.0.1",
    "port": 2000,
    "tm_port": 8000,
    "timeout": 20.0,
    "town": "Town04",
    "traffic_count": 55,
    "radius": 240.0,
    "duration": 120.0,
    "fps": 20.0,
    "seed": 10,
    "no_rendering": False,
    "ego_behavior": "aggressive",
    "ego_target_speed": 88.0,
    "blocker_distance": 35.0,
    "spectator_follow": True,
    "carla_root": None,
    "algo": "carla",
    "run_tag": "",
    "ego_spawn_left_rank": 2,
    "lane_snap_max_offset_m": 1.8,
    "neighbor_search_s_max_m": 90.0,
    # left -> right speed profile (% speed limit difference)
    "traffic_lane_speed_diffs": (-10.0, 5.0, 20.0, 35.0),
    "traffic_auto_lane_change": False,
    "traffic_ignore_lights_percentage": 100.0,
    "ego_ignore_lights_percentage": 100.0,
    "force_green_traffic_lights": True,
    "event_pre_window_s": 2.0,
    "event_post_window_s": 5.0,
    "invalid_eval_horizon_s": 10.0,
    "follower_brake_threshold_mps2": -0.5,
    "ttc_danger_threshold_s": 3.0,
}

MOBIL_DEFAULTS = {
    "decision_interval": 0.5,
    "lane_change_prepare_time": 0.8,
    "lane_change_timeout": 6.0,
    "mobil_force_retry_delay_s": 1.0,
    "mobil_skip_junction_lc": True,
    "mobil_politeness": 0.35,
    "mobil_threshold": 0.20,
    "mobil_safe_brake": 3.0,
    "mobil_overtake_blocked_time_s": 0.8,
    "mobil_overtake_min_speed_gain_mps": 1.0,
    "mobil_overtake_min_front_gap_m": 14.0,
    "mobil_overtake_min_back_gap_m": 10.0,
    "mobil_overtake_min_delta_acc": 0.08,
    "force_lane_change_true_is_right": True,
}

DYNAMIC_MOBIL_DEFAULTS = {
    "dynamic_block_time": 10.0,
    "dynamic_politeness_drop": 0.02,
    "dynamic_threshold_gain": 0.08,
}

IDM_DEFAULTS = {
    "idm_a_max": 1.8,
    "idm_b_comfort": 2.2,
    "idm_b_emergency": 5.0,
    "idm_time_headway": 1.4,
    "idm_min_gap": 2.0,
}

OUTPUT_DEFAULTS = {
    "output_dir": "outputs",
    "event_csv": "outputs/lane_changes_data.csv",
    "timeseries_csv": "outputs/lane_change_timeseries.csv",
    "run_metrics_csv": "outputs/run_metrics.csv",
    "status_csv": "outputs/run_status.csv",
    "figure_dir": "outputs/figures",
}

EXPERIMENT_DEFAULTS = {
    "algos": ALGO_CHOICES,
    "seed_start": 43,
    "seed_end": 50,
    "start_algo": "carla",
    "traffic_count": 60,
    "duration": 120.0,
    "fps": 20.0,
}

STATUS_HEADERS = [
    "Timestamp",
    "Algorithm",
    "Seed",
    "Run_Tag",
    "Status",
    "Return_Code",
    "Note",
]
