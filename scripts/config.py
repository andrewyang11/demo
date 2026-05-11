"""Central configuration for the CARLA lane-change benchmark.

Edit this file when you want stable experiment defaults. Command-line arguments
in the runner scripts still override these values for one-off runs.
"""

from __future__ import annotations


ALGORITHMS = ("carla", "standard_mobil", "dynamic_mobil")


SCENARIO_DEFAULTS = {
    "host": "127.0.0.1",
    "port": 2000,
    "tm_port": 8000,
    "timeout": 20.0,
    "town": "Town04",
    "traffic_count": 100,
    "radius": 260.0,
    "duration": 500.0,
    "fps": 20.0,
    "seed": 7,
    "algorithm": "dynamic_mobil",
    "no_rendering": False,
    "ego_behavior": "aggressive",
    "ego_target_speed": 60.0,
    "blocker_distance": 85.0,
    "traffic_spawn_spacing": 16.0,
    "traffic_spawn_min_gap": 60.0,
    "traffic_follow_distance_min": 60.0,
    "traffic_follow_distance_max": 85.0,
    "traffic_speed_diff_min": -5.0,
    "traffic_speed_diff_max": 12.0,
    "blocker_speed_diff": 22.0,
    "traffic_control_mode": "idm",
    "traffic_idm_time_headway": 1.5,
    "traffic_idm_min_gap": 4.0,
    "traffic_idm_max_accel": 1.4,
    "traffic_idm_comfortable_decel": 1.8,
    "traffic_idm_emergency_decel": 4.0,
    "traffic_idm_update_hz": 5.0,
    "traffic_perception_distance": 120.0,
    "traffic_path_step": 8.0,
    "traffic_lookahead_min": 7.0,
    "traffic_lookahead_max": 18.0,
    "traffic_steering_gain": 1.25,
    "traffic_use_carla_pid": True,
    "roi_recycle_margin": 1.10,
    "traffic_ego_density_radius": 190.0,
    "traffic_ego_min_count": 14,
    "traffic_recycle_distance": 260.0,
    "traffic_recycle_ahead_min": 65.0,
    "traffic_recycle_ahead_max": 190.0,
    "traffic_recycle_behind_max": 120.0,
    "traffic_cross_lane_min_gap": 12.0,
    "support_traffic_enabled": True,
    "support_observation_range": 130.0,
    "support_min_observed_vehicles": 3,
    "support_cooldown_time": 4.0,
    "support_front_distance": 130.0,
    "support_front_speed_diff": 35.0,
    "support_adjacent_rear_gap_factor": 1.5,
    "support_safe_distance_per_kmh": 1.0,
    "support_max_actors": 36,
    "topdown_view": True,
    "topdown_width": 720,
    "topdown_height": 720,
    "topdown_altitude": 90.0,
    "topdown_fov": 100.0,
    "spectator_follow": True,
    "carla_root": None,
    "record_dir": "outputs/runs",
    "run_id": None,
}


IDM_DEFAULTS = {
    "max_accel": 1.8,
    "comfortable_decel": 2.2,
    "emergency_decel": 5.0,
    "min_gap": 2.0,
    "time_headway": 1.4,
    "delta": 4.0,
    "vehicle_length": 4.8,
}


MOBIL_DEFAULTS = {
    "safe_decel": 3.0,
    "dynamic_safe_decel": 1.5,
    "base_politeness": 0.35,
    "base_threshold": 0.15,
    "density_radius": 90.0,
    "density_capacity": 18,
    "impatience_after": 10.0,
    "politeness_density_gain": 0.12,
    "politeness_time_decay": 0.02,
    "politeness_min": 0.05,
    "politeness_max": 0.80,
    "threshold_density_gain": 0.45,
    "threshold_approach_gain": 0.10,
    "threshold_blocked_time_decay": 0.025,
    "threshold_min": 0.10,
    "threshold_max": 1.50,
    "prepare_time": 0.8,
    "cooldown_time": 5.0,
    "return_cooldown_time": 12.0,
    "return_threshold_penalty": 4.0,
    "return_emergency_gap": 6.0,
    "dynamic_throttle_rise_step": 0.010,
    "dynamic_throttle_fall_step": 0.014,
    "dynamic_brake_release_step": 0.035,
    "lag_causal_window": 3.0,
    "lane_change_timeout": 8.5,
    "lane_change_duration": 5.8,
    "lane_change_steer_limit": 0.24,
    "lane_change_steer_rate_limit": 0.032,
    "lane_change_centering_gain": 0.82,
    "lane_change_heading_gain": 0.42,
    "lookahead_min": 4.5,
    "lookahead_max": 20.0,
    "steering_gain": 1.55,
    "curve_probe_distance": 38.0,
    "curve_lookahead_shrink": 0.65,
    "curve_speed_reduction": 0.28,
    "curve_yaw_for_full_intensity": 0.70,
    "curve_min_speed": 15.5,
    "curve_decel_gain": 0.32,
    "privileged_lead_distance": 130.0,
    "privileged_path_step": 4.0,
    "lane_perception_distance": 130.0,
    "follow_observe_time_headway": 3.6,
    "follow_observe_min_distance": 60.0,
    "follow_observe_max_distance": 110.0,
    "dynamic_target_lag_time_gap": 3.6,
    "dynamic_target_lag_min_gap": 60.0,
    "use_carla_lateral_pid": True,
    "lateral_pid_kp": 2.65,
    "lateral_pid_ki": 0.05,
    "lateral_pid_kd": 0.30,
    "lane_centering_gain": 1.90,
    "curve_heading_gain": 0.72,
    "steer_rate_limit": 0.30,
    "curve_steer_rate_gain": 0.18,
}


BATCH_DEFAULTS = {
    "preset": "paper",
    "seeds": "1-10",
    "seed_start": 1,
    "target_lag_windows": 50,
    "resume_existing": True,
    "algorithms": ",".join(ALGORITHMS),
    "record_dir": "outputs/runs_v21",
    "analysis_dir": "outputs/analysis_v21",
}


EXPERIMENT_PRESETS = {
    "smoke": {
        "seeds": "1",
        "duration": 30.0,
        "traffic_count": 18,
        "no_rendering": True,
        "spectator_follow": False,
    },
    "debug": {
        "seeds": "1-3",
        "duration": 90.0,
        "traffic_count": 30,
        "no_rendering": False,
        "spectator_follow": True,
    },
    "paper": {
        "seeds": "1-10",
        "duration": 300.0,
        "traffic_count": 40,
        "no_rendering": True,
        "spectator_follow": False,
    },
    "golden_case": {
        "seeds": "11",
        "duration": 60.0,
        "traffic_count": 40,
        "no_rendering": False,
        "spectator_follow": True,
    },
}


def scenario_defaults(**overrides):
    values = dict(SCENARIO_DEFAULTS)
    values.update(overrides)
    return values


def idm_defaults(**overrides):
    values = dict(IDM_DEFAULTS)
    values.update(overrides)
    return values


def mobil_defaults(**overrides):
    values = dict(MOBIL_DEFAULTS)
    values.update(overrides)
    return values


def preset(name: str):
    if name not in EXPERIMENT_PRESETS:
        raise KeyError("Unknown preset: {}".format(name))
    return dict(EXPERIMENT_PRESETS[name])
