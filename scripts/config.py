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
    "traffic_count": 60,
    "radius": 240.0,
    "duration": 300.0,
    "fps": 20.0,
    "seed": 7,
    "algorithm": "dynamic_mobil",
    "no_rendering": False,
    "ego_behavior": "aggressive",
    "ego_target_speed": 85.0,
    "blocker_distance": 35.0,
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
    "base_politeness": 0.35,
    "base_threshold": 0.15,
    "density_radius": 45.0,
    "density_capacity": 12,
    "impatience_after": 10.0,
    "politeness_density_gain": 0.12,
    "politeness_time_decay": 0.02,
    "politeness_min": 0.05,
    "politeness_max": 0.80,
    "threshold_density_gain": 0.45,
    "threshold_approach_gain": 0.08,
    "threshold_blocked_time_decay": 0.025,
    "threshold_min": 0.20,
    "threshold_max": 1.50,
    "prepare_time": 0.8,
    "cooldown_time": 5.0,
    "lane_change_timeout": 7.0,
    "lookahead_min": 8.0,
    "lookahead_max": 28.0,
    "steering_gain": 1.35,
}


BATCH_DEFAULTS = {
    "preset": "paper",
    "seeds": "1-10",
    "seed_start": 1,
    "target_lag_windows": 50,
    "resume_existing": True,
    "algorithms": ",".join(ALGORITHMS),
    "record_dir": "outputs/runs_v13",
    "analysis_dir": "outputs/analysis_v13",
}


EXPERIMENT_PRESETS = {
    "smoke": {
        "seeds": "1",
        "duration": 30.0,
        "traffic_count": 20,
        "no_rendering": True,
        "spectator_follow": False,
    },
    "debug": {
        "seeds": "1-3",
        "duration": 90.0,
        "traffic_count": 40,
        "no_rendering": False,
        "spectator_follow": True,
    },
    "paper": {
        "seeds": "1-10",
        "duration": 300.0,
        "traffic_count": 60,
        "no_rendering": True,
        "spectator_follow": False,
    },
    "golden_case": {
        "seeds": "11",
        "duration": 60.0,
        "traffic_count": 60,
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
