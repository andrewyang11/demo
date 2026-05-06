"""Run deterministic CARLA lane-change experiments for all algorithms."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

try:
    from config import ALGORITHMS, BATCH_DEFAULTS, SCENARIO_DEFAULTS, preset
except ImportError:
    from scripts.config import ALGORITHMS, BATCH_DEFAULTS, SCENARIO_DEFAULTS, preset


def parse_args():
    parser = argparse.ArgumentParser(description="Batch runner for Town04 lane-change experiments")
    parser.add_argument(
        "--preset",
        choices=["smoke", "debug", "paper", "golden_case"],
        default=None,
        help="Load a predefined experiment profile from scripts/config.py.",
    )
    parser.add_argument("--seeds", default=None, help="Seed list, for example 1-10 or 1,2,11")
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


def main() -> int:
    args = parse_args()
    cfg = {}
    if args.preset:
        cfg.update(preset(args.preset))
    cfg.setdefault("seeds", BATCH_DEFAULTS["seeds"])
    cfg.setdefault("algorithms", BATCH_DEFAULTS["algorithms"])
    cfg.setdefault("record_dir", BATCH_DEFAULTS["record_dir"])
    cfg.setdefault("town", SCENARIO_DEFAULTS["town"])
    cfg.setdefault("traffic_count", SCENARIO_DEFAULTS["traffic_count"])
    cfg.setdefault("duration", SCENARIO_DEFAULTS["duration"])
    cfg.setdefault("fps", SCENARIO_DEFAULTS["fps"])
    cfg.setdefault("ego_target_speed", SCENARIO_DEFAULTS["ego_target_speed"])
    cfg.setdefault("blocker_distance", SCENARIO_DEFAULTS["blocker_distance"])
    cfg.setdefault("carla_root", SCENARIO_DEFAULTS["carla_root"])
    cfg.setdefault("host", SCENARIO_DEFAULTS["host"])
    cfg.setdefault("port", SCENARIO_DEFAULTS["port"])
    cfg.setdefault("tm_port", SCENARIO_DEFAULTS["tm_port"])
    cfg.setdefault("no_rendering", SCENARIO_DEFAULTS["no_rendering"])
    cfg.setdefault("spectator_follow", SCENARIO_DEFAULTS["spectator_follow"])

    for key in (
        "seeds",
        "algorithms",
        "record_dir",
        "town",
        "traffic_count",
        "duration",
        "fps",
        "ego_target_speed",
        "blocker_distance",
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

    failures = []
    for seed in seeds:
        for algorithm in algorithms:
            run_id = f"{algorithm}_seed{seed}"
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

            print(f"[batch] running {run_id}", flush=True)
            completed = subprocess.run(command, check=False)
            if completed.returncode != 0:
                failures.append((run_id, completed.returncode))
                print(f"[batch] failed {run_id}, returncode={completed.returncode}", flush=True)
                if not args.continue_on_error:
                    return completed.returncode

    if failures:
        print("[batch] failures:", failures, flush=True)
        return 1
    print("[batch] all runs completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
