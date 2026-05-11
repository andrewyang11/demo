"""Run deterministic CARLA lane-change experiments for all algorithms."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

try:
    from config import ALGORITHMS, BATCH_DEFAULTS, EXPERIMENT_PRESETS, SCENARIO_DEFAULTS, preset
except ImportError:
    from scripts.config import ALGORITHMS, BATCH_DEFAULTS, EXPERIMENT_PRESETS, SCENARIO_DEFAULTS, preset


def parse_args():
    parser = argparse.ArgumentParser(description="Batch runner for Town04 lane-change experiments")
    parser.add_argument(
        "--preset",
        choices=sorted(EXPERIMENT_PRESETS),
        default=BATCH_DEFAULTS.get("preset"),
        help="Load a predefined experiment profile from scripts/config.py. Defaults to BATCH_DEFAULTS['preset'].",
    )
    parser.add_argument("--seeds", default=None, help="Seed list, for example 1-10 or 1,2,11")
    parser.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="First seed for target-lag mode.",
    )
    parser.add_argument(
        "--target-lag-windows",
        type=int,
        default=None,
        help="Run each algorithm until this many effective lag windows are recorded. 0 disables.",
    )
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        default=None,
        help="Resume target-lag mode from existing summaries in record-dir.",
    )
    parser.add_argument(
        "--no-resume-existing",
        action="store_false",
        dest="resume_existing",
        help="Ignore existing summaries and rerun from seed-start.",
    )
    parser.add_argument(
        "--algorithms",
        default=None,
        help="Comma-separated algorithms to run.",
    )
    parser.add_argument("--record-dir", default=None)
    parser.add_argument("--town", default=None)
    parser.add_argument("--traffic-count", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--ego-target-speed", type=float, default=None)
    parser.add_argument("--blocker-distance", type=float, default=None)
    parser.add_argument("--traffic-spawn-spacing", type=float, default=None)
    parser.add_argument("--traffic-spawn-min-gap", type=float, default=None)
    parser.add_argument("--traffic-follow-distance-min", type=float, default=None)
    parser.add_argument("--traffic-follow-distance-max", type=float, default=None)
    parser.add_argument("--traffic-speed-diff-min", type=float, default=None)
    parser.add_argument("--traffic-speed-diff-max", type=float, default=None)
    parser.add_argument("--blocker-speed-diff", type=float, default=None)
    parser.add_argument("--traffic-control-mode", choices=["idm", "tm"], default=None)
    parser.add_argument("--traffic-idm-time-headway", type=float, default=None)
    parser.add_argument("--traffic-idm-min-gap", type=float, default=None)
    parser.add_argument("--traffic-idm-max-accel", type=float, default=None)
    parser.add_argument("--traffic-idm-comfortable-decel", type=float, default=None)
    parser.add_argument("--traffic-idm-emergency-decel", type=float, default=None)
    parser.add_argument("--traffic-idm-update-hz", type=float, default=None)
    parser.add_argument("--traffic-perception-distance", type=float, default=None)
    parser.add_argument("--traffic-path-step", type=float, default=None)
    parser.add_argument("--traffic-lookahead-min", type=float, default=None)
    parser.add_argument("--traffic-lookahead-max", type=float, default=None)
    parser.add_argument("--traffic-steering-gain", type=float, default=None)
    parser.add_argument("--traffic-no-carla-pid", action="store_false", dest="traffic_use_carla_pid", default=None)
    parser.add_argument("--roi-recycle-margin", type=float, default=None)
    parser.add_argument("--support-traffic", action="store_true", dest="support_traffic_enabled", default=None)
    parser.add_argument("--no-support-traffic", action="store_false", dest="support_traffic_enabled", default=None)
    parser.add_argument("--support-observation-range", type=float, default=None)
    parser.add_argument("--support-min-observed-vehicles", type=int, default=None)
    parser.add_argument("--support-cooldown-time", type=float, default=None)
    parser.add_argument("--support-front-distance", type=float, default=None)
    parser.add_argument("--support-front-speed-diff", type=float, default=None)
    parser.add_argument("--support-adjacent-rear-gap-factor", type=float, default=None)
    parser.add_argument("--support-safe-distance-per-kmh", type=float, default=None)
    parser.add_argument("--support-max-actors", type=int, default=None)
    parser.add_argument("--carla-root", default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--tm-port", type=int, default=None)
    parser.add_argument("--no-rendering", action="store_true")
    parser.add_argument("--no-spectator-follow", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def expand_seeds(seed_spec: str):
    seeds = []
    for part in seed_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            step = 1 if end >= start else -1
            seeds.extend(range(start, end + step, step))
        else:
            seeds.append(int(part))
    return seeds


def build_command(cfg, record_dir: Path, algorithm: str, seed: int, run_id: str):
    command = [
        sys.executable,
        str(Path(__file__).with_name("town04_figure8_autodrive.py")),
        "--host",
        str(cfg["host"]),
        "--port",
        str(cfg["port"]),
        "--tm-port",
        str(cfg["tm_port"]),
        "--town",
        str(cfg["town"]),
        "--algorithm",
        algorithm,
        "--seed",
        str(seed),
        "--traffic-count",
        str(cfg["traffic_count"]),
        "--duration",
        str(cfg["duration"]),
        "--fps",
        str(cfg["fps"]),
        "--ego-target-speed",
        str(cfg["ego_target_speed"]),
        "--blocker-distance",
        str(cfg["blocker_distance"]),
        "--traffic-spawn-spacing",
        str(cfg["traffic_spawn_spacing"]),
        "--traffic-spawn-min-gap",
        str(cfg["traffic_spawn_min_gap"]),
        "--traffic-follow-distance-min",
        str(cfg["traffic_follow_distance_min"]),
        "--traffic-follow-distance-max",
        str(cfg["traffic_follow_distance_max"]),
        "--traffic-speed-diff-min",
        str(cfg["traffic_speed_diff_min"]),
        "--traffic-speed-diff-max",
        str(cfg["traffic_speed_diff_max"]),
        "--blocker-speed-diff",
        str(cfg["blocker_speed_diff"]),
        "--traffic-control-mode",
        str(cfg["traffic_control_mode"]),
        "--traffic-idm-time-headway",
        str(cfg["traffic_idm_time_headway"]),
        "--traffic-idm-min-gap",
        str(cfg["traffic_idm_min_gap"]),
        "--traffic-idm-max-accel",
        str(cfg["traffic_idm_max_accel"]),
        "--traffic-idm-comfortable-decel",
        str(cfg["traffic_idm_comfortable_decel"]),
        "--traffic-idm-emergency-decel",
        str(cfg["traffic_idm_emergency_decel"]),
        "--traffic-idm-update-hz",
        str(cfg["traffic_idm_update_hz"]),
        "--traffic-perception-distance",
        str(cfg["traffic_perception_distance"]),
        "--traffic-path-step",
        str(cfg["traffic_path_step"]),
        "--traffic-lookahead-min",
        str(cfg["traffic_lookahead_min"]),
        "--traffic-lookahead-max",
        str(cfg["traffic_lookahead_max"]),
        "--traffic-steering-gain",
        str(cfg["traffic_steering_gain"]),
        "--roi-recycle-margin",
        str(cfg["roi_recycle_margin"]),
        "--support-observation-range",
        str(cfg["support_observation_range"]),
        "--support-min-observed-vehicles",
        str(cfg["support_min_observed_vehicles"]),
        "--support-cooldown-time",
        str(cfg["support_cooldown_time"]),
        "--support-front-distance",
        str(cfg["support_front_distance"]),
        "--support-front-speed-diff",
        str(cfg["support_front_speed_diff"]),
        "--support-adjacent-rear-gap-factor",
        str(cfg["support_adjacent_rear_gap_factor"]),
        "--support-safe-distance-per-kmh",
        str(cfg["support_safe_distance_per_kmh"]),
        "--support-max-actors",
        str(cfg["support_max_actors"]),
        "--record-dir",
        str(record_dir),
        "--run-id",
        run_id,
    ]
    if cfg["carla_root"]:
        command.extend(["--carla-root", str(cfg["carla_root"])])
    if cfg["no_rendering"]:
        command.append("--no-rendering")
    if not cfg["spectator_follow"]:
        command.append("--no-spectator-follow")
    if not cfg["traffic_use_carla_pid"]:
        command.append("--traffic-no-carla-pid")
    if not cfg["support_traffic_enabled"]:
        command.append("--no-support-traffic")
    return command


def load_summary_lag_count(record_dir: Path, run_id: str) -> int:
    summary_path = record_dir / f"{run_id}_summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"summary missing after run: {summary_path}")
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    return int(summary.get("lag_window_count") or 0)


def load_summary(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def existing_run_ids(record_dir: Path):
    return {path.stem[: -len("_summary")] for path in record_dir.glob("*_summary.json")}


def scan_existing_lag_counts(record_dir: Path, algorithms):
    lag_counts = {algorithm: 0 for algorithm in algorithms}
    seed_pattern = re.compile(r"^(?P<algorithm>.+)_seed(?P<seed>-?\d+)_summary$")
    highest_seed = None
    seen_runs = set()
    for path in sorted(record_dir.glob("*_summary.json")):
        match = seed_pattern.match(path.stem)
        if not match:
            continue
        algorithm = match.group("algorithm")
        if algorithm not in lag_counts:
            continue
        seed = int(match.group("seed"))
        summary = load_summary(path)
        lag_counts[algorithm] += int(summary.get("lag_window_count") or 0)
        seen_runs.add(f"{algorithm}_seed{seed}")
        if highest_seed is None or seed > highest_seed:
            highest_seed = seed
    return lag_counts, seen_runs, highest_seed


def run_experiment(cfg, record_dir: Path, algorithm: str, seed: int):
    run_id = f"{algorithm}_seed{seed}"
    command = build_command(cfg, record_dir, algorithm, seed, run_id)
    print(f"[batch] running {run_id}", flush=True)
    completed = subprocess.run(command, check=False)
    return run_id, completed.returncode


def run_fixed_seed_batch(cfg, record_dir: Path, algorithms, seeds, continue_on_error: bool):
    failures = []
    for seed in seeds:
        for algorithm in algorithms:
            run_id, returncode = run_experiment(cfg, record_dir, algorithm, seed)
            if returncode != 0:
                failures.append((run_id, returncode))
                print(f"[batch] failed {run_id}, returncode={returncode}", flush=True)
                if not continue_on_error:
                    return returncode

    if failures:
        print("[batch] failures:", failures, flush=True)
        return 1
    print("[batch] all runs completed", flush=True)
    return 0


def run_target_lag_batch(cfg, record_dir: Path, algorithms, continue_on_error: bool):
    target = int(cfg["target_lag_windows"])
    seed_start = int(cfg["seed_start"])
    seed = seed_start
    resume_existing = truthy(cfg.get("resume_existing"))
    if resume_existing:
        lag_counts, seen_runs, highest_seed = scan_existing_lag_counts(record_dir, algorithms)
    else:
        lag_counts = {algorithm: 0 for algorithm in algorithms}
        seen_runs = set()
        highest_seed = None
    completed_algorithms = {
        algorithm for algorithm, count in lag_counts.items() if count >= target
    }
    failures = []

    print(
        "[batch] target-lag mode: target_lag_windows={}, seed_start={}, resume_existing={}, algorithms={}".format(
            target, seed_start, resume_existing, algorithms
        ),
        flush=True,
    )
    if resume_existing:
        print(
            f"[batch] resumed lag_counts={lag_counts}, highest_seed={highest_seed}, completed={sorted(completed_algorithms)}",
            flush=True,
        )
    while len(completed_algorithms) < len(algorithms):
        active = [algorithm for algorithm in algorithms if algorithm not in completed_algorithms]
        print(f"[batch] seed {seed}, active={active}, lag_counts={lag_counts}", flush=True)
        for algorithm in active:
            candidate_run_id = f"{algorithm}_seed{seed}"
            if resume_existing and candidate_run_id in seen_runs:
                print(f"[batch] skipping existing {candidate_run_id}", flush=True)
                continue
            run_id, returncode = run_experiment(cfg, record_dir, algorithm, seed)
            if returncode != 0:
                failures.append((run_id, returncode))
                print(f"[batch] failed {run_id}, returncode={returncode}", flush=True)
                if not continue_on_error:
                    return returncode
                continue

            lag_added = load_summary_lag_count(record_dir, run_id)
            lag_counts[algorithm] += lag_added
            seen_runs.add(run_id)
            print(
                "[batch] {} added {} lag windows, total={}/{}".format(
                    run_id, lag_added, lag_counts[algorithm], target
                ),
                flush=True,
            )
            if lag_counts[algorithm] >= target:
                completed_algorithms.add(algorithm)
                print(f"[batch] reached target: {algorithm}", flush=True)
        seed += 1

    if failures:
        print("[batch] completed target with failures:", failures, flush=True)
        return 1
    print(f"[batch] target reached for all algorithms: {lag_counts}", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    cfg = {}
    if args.preset:
        cfg.update(preset(args.preset))
    cfg.setdefault("seeds", BATCH_DEFAULTS["seeds"])
    cfg.setdefault("seed_start", BATCH_DEFAULTS.get("seed_start", 1))
    cfg.setdefault("target_lag_windows", BATCH_DEFAULTS.get("target_lag_windows", 0))
    cfg.setdefault("resume_existing", BATCH_DEFAULTS.get("resume_existing", True))
    cfg.setdefault("algorithms", BATCH_DEFAULTS["algorithms"])
    cfg.setdefault("record_dir", BATCH_DEFAULTS["record_dir"])
    cfg.setdefault("town", SCENARIO_DEFAULTS["town"])
    cfg.setdefault("traffic_count", SCENARIO_DEFAULTS["traffic_count"])
    cfg.setdefault("duration", SCENARIO_DEFAULTS["duration"])
    cfg.setdefault("fps", SCENARIO_DEFAULTS["fps"])
    cfg.setdefault("ego_target_speed", SCENARIO_DEFAULTS["ego_target_speed"])
    cfg.setdefault("blocker_distance", SCENARIO_DEFAULTS["blocker_distance"])
    cfg.setdefault("traffic_spawn_spacing", SCENARIO_DEFAULTS["traffic_spawn_spacing"])
    cfg.setdefault("traffic_spawn_min_gap", SCENARIO_DEFAULTS["traffic_spawn_min_gap"])
    cfg.setdefault("traffic_follow_distance_min", SCENARIO_DEFAULTS["traffic_follow_distance_min"])
    cfg.setdefault("traffic_follow_distance_max", SCENARIO_DEFAULTS["traffic_follow_distance_max"])
    cfg.setdefault("traffic_speed_diff_min", SCENARIO_DEFAULTS["traffic_speed_diff_min"])
    cfg.setdefault("traffic_speed_diff_max", SCENARIO_DEFAULTS["traffic_speed_diff_max"])
    cfg.setdefault("blocker_speed_diff", SCENARIO_DEFAULTS["blocker_speed_diff"])
    cfg.setdefault("traffic_control_mode", SCENARIO_DEFAULTS["traffic_control_mode"])
    cfg.setdefault("traffic_idm_time_headway", SCENARIO_DEFAULTS["traffic_idm_time_headway"])
    cfg.setdefault("traffic_idm_min_gap", SCENARIO_DEFAULTS["traffic_idm_min_gap"])
    cfg.setdefault("traffic_idm_max_accel", SCENARIO_DEFAULTS["traffic_idm_max_accel"])
    cfg.setdefault("traffic_idm_comfortable_decel", SCENARIO_DEFAULTS["traffic_idm_comfortable_decel"])
    cfg.setdefault("traffic_idm_emergency_decel", SCENARIO_DEFAULTS["traffic_idm_emergency_decel"])
    cfg.setdefault("traffic_idm_update_hz", SCENARIO_DEFAULTS["traffic_idm_update_hz"])
    cfg.setdefault("traffic_perception_distance", SCENARIO_DEFAULTS["traffic_perception_distance"])
    cfg.setdefault("traffic_path_step", SCENARIO_DEFAULTS["traffic_path_step"])
    cfg.setdefault("traffic_lookahead_min", SCENARIO_DEFAULTS["traffic_lookahead_min"])
    cfg.setdefault("traffic_lookahead_max", SCENARIO_DEFAULTS["traffic_lookahead_max"])
    cfg.setdefault("traffic_steering_gain", SCENARIO_DEFAULTS["traffic_steering_gain"])
    cfg.setdefault("traffic_use_carla_pid", SCENARIO_DEFAULTS["traffic_use_carla_pid"])
    cfg.setdefault("roi_recycle_margin", SCENARIO_DEFAULTS["roi_recycle_margin"])
    cfg.setdefault("support_traffic_enabled", SCENARIO_DEFAULTS["support_traffic_enabled"])
    cfg.setdefault("support_observation_range", SCENARIO_DEFAULTS["support_observation_range"])
    cfg.setdefault("support_min_observed_vehicles", SCENARIO_DEFAULTS["support_min_observed_vehicles"])
    cfg.setdefault("support_cooldown_time", SCENARIO_DEFAULTS["support_cooldown_time"])
    cfg.setdefault("support_front_distance", SCENARIO_DEFAULTS["support_front_distance"])
    cfg.setdefault("support_front_speed_diff", SCENARIO_DEFAULTS["support_front_speed_diff"])
    cfg.setdefault("support_adjacent_rear_gap_factor", SCENARIO_DEFAULTS["support_adjacent_rear_gap_factor"])
    cfg.setdefault("support_safe_distance_per_kmh", SCENARIO_DEFAULTS["support_safe_distance_per_kmh"])
    cfg.setdefault("support_max_actors", SCENARIO_DEFAULTS["support_max_actors"])
    cfg.setdefault("carla_root", SCENARIO_DEFAULTS["carla_root"])
    cfg.setdefault("host", SCENARIO_DEFAULTS["host"])
    cfg.setdefault("port", SCENARIO_DEFAULTS["port"])
    cfg.setdefault("tm_port", SCENARIO_DEFAULTS["tm_port"])
    cfg.setdefault("no_rendering", SCENARIO_DEFAULTS["no_rendering"])
    cfg.setdefault("spectator_follow", SCENARIO_DEFAULTS["spectator_follow"])

    for key in (
        "seeds",
        "seed_start",
        "target_lag_windows",
        "resume_existing",
        "algorithms",
        "record_dir",
        "town",
        "traffic_count",
        "duration",
        "fps",
        "ego_target_speed",
        "blocker_distance",
        "traffic_spawn_spacing",
        "traffic_spawn_min_gap",
        "traffic_follow_distance_min",
        "traffic_follow_distance_max",
        "traffic_speed_diff_min",
        "traffic_speed_diff_max",
        "blocker_speed_diff",
        "traffic_control_mode",
        "traffic_idm_time_headway",
        "traffic_idm_min_gap",
        "traffic_idm_max_accel",
        "traffic_idm_comfortable_decel",
        "traffic_idm_emergency_decel",
        "traffic_idm_update_hz",
        "traffic_perception_distance",
        "traffic_path_step",
        "traffic_lookahead_min",
        "traffic_lookahead_max",
        "traffic_steering_gain",
        "traffic_use_carla_pid",
        "roi_recycle_margin",
        "support_traffic_enabled",
        "support_observation_range",
        "support_min_observed_vehicles",
        "support_cooldown_time",
        "support_front_distance",
        "support_front_speed_diff",
        "support_adjacent_rear_gap_factor",
        "support_safe_distance_per_kmh",
        "support_max_actors",
        "carla_root",
        "host",
        "port",
        "tm_port",
    ):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    if args.no_rendering:
        cfg["no_rendering"] = True
    if args.no_spectator_follow:
        cfg["spectator_follow"] = False

    seeds = expand_seeds(str(cfg["seeds"]))
    algorithms = [item.strip() for item in str(cfg["algorithms"]).split(",") if item.strip()]
    unknown = [algorithm for algorithm in algorithms if algorithm not in ALGORITHMS]
    if unknown:
        print(f"[batch] unknown algorithms: {unknown}", flush=True)
        return 2

    record_dir = Path(str(cfg["record_dir"]))
    record_dir.mkdir(parents=True, exist_ok=True)

    target_lag_windows = int(cfg.get("target_lag_windows") or 0)
    if target_lag_windows > 0:
        return run_target_lag_batch(cfg, record_dir, algorithms, args.continue_on_error)
    return run_fixed_seed_batch(cfg, record_dir, algorithms, seeds, args.continue_on_error)


if __name__ == "__main__":
    raise SystemExit(main())
