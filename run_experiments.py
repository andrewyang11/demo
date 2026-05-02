"""Batch experiment runner with resume support."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Set, Tuple

from config import EXPERIMENT_DEFAULTS, OUTPUT_DEFAULTS, STATUS_HEADERS


def _ensure_status_csv(path: Path, append: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and append:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STATUS_HEADERS)
        writer.writeheader()


def _load_completed_runs(path: Path) -> Set[Tuple[str, int]]:
    completed = set()
    if not path.exists():
        return completed
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Status") != "ok":
                continue
            algo = row.get("Algorithm", "").strip()
            seed_text = row.get("Seed", "").strip()
            if not algo or not seed_text:
                continue
            try:
                seed = int(seed_text)
            except ValueError:
                continue
            completed.add((algo, seed))
    return completed


def _append_status(
    path: Path,
    algorithm: str,
    seed: int,
    run_tag: str,
    status: str,
    return_code: int,
    note: str,
) -> None:
    row = {
        "Timestamp": datetime.now().isoformat(timespec="seconds"),
        "Algorithm": algorithm,
        "Seed": seed,
        "Run_Tag": run_tag,
        "Status": status,
        "Return_Code": return_code,
        "Note": note,
    }
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STATUS_HEADERS)
        writer.writerow(row)


def _effective_algo_order(algos: List[str], start_algo: str) -> List[str]:
    if start_algo not in algos:
        return list(algos)
    idx = algos.index(start_algo)
    return algos[idx:]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Town04 benchmark experiments in batch")
    parser.add_argument("--python", default=sys.executable, help="Python executable for subprocess runs")
    parser.add_argument("--script", default="scripts/town04_figure8_autodrive.py")
    parser.add_argument("--algos", nargs="+", default=list(EXPERIMENT_DEFAULTS["algos"]))
    parser.add_argument("--seed-start", type=int, default=EXPERIMENT_DEFAULTS["seed_start"])
    parser.add_argument("--seed-end", type=int, default=EXPERIMENT_DEFAULTS["seed_end"])
    parser.add_argument("--start-algo", default=EXPERIMENT_DEFAULTS["start_algo"])
    parser.add_argument("--start-seed", type=int, default=None)
    parser.add_argument("--traffic-count", type=int, default=EXPERIMENT_DEFAULTS["traffic_count"])
    parser.add_argument("--duration", type=float, default=EXPERIMENT_DEFAULTS["duration"])
    parser.add_argument("--fps", type=float, default=EXPERIMENT_DEFAULTS["fps"])
    parser.add_argument("--status-csv", default=OUTPUT_DEFAULTS["status_csv"])
    parser.add_argument("--event-csv", default=OUTPUT_DEFAULTS["event_csv"])
    parser.add_argument("--timeseries-csv", default=OUTPUT_DEFAULTS["timeseries_csv"])
    parser.add_argument("--run-metrics-csv", default=OUTPUT_DEFAULTS["run_metrics_csv"])
    parser.add_argument("--resume", action="store_true", help="Skip runs already marked ok in status CSV")
    parser.add_argument("--append", action="store_true", help="Append to existing status CSV")
    parser.add_argument("--plot-after", action="store_true", help="Generate comparison plots after batch runs")
    parser.add_argument("--plot-script", default="scripts/plot_benchmark_report.py")
    parser.add_argument("--figure-dir", default=OUTPUT_DEFAULTS["figure_dir"])
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra args passed through to town04_figure8_autodrive.py",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    status_path = Path(args.status_csv)
    _ensure_status_csv(status_path, append=args.append or args.resume)

    completed = _load_completed_runs(status_path) if args.resume else set()
    algo_order = _effective_algo_order(args.algos, args.start_algo)
    seeds = list(range(args.seed_start, args.seed_end + 1))

    for algo in algo_order:
        for seed in seeds:
            if algo == args.start_algo and args.start_seed is not None and seed < args.start_seed:
                continue
            if args.resume and (algo, seed) in completed:
                print(f"[skip] {algo} seed={seed} already completed", flush=True)
                continue

            run_tag = f"{algo}_seed{seed}"
            cmd = [
                args.python,
                args.script,
                "--algo",
                algo,
                "--seed",
                str(seed),
                "--traffic-count",
                str(args.traffic_count),
                "--duration",
                str(args.duration),
                "--fps",
                str(args.fps),
                "--run-tag",
                run_tag,
                "--event-csv",
                args.event_csv,
                "--timeseries-csv",
                args.timeseries_csv,
                "--run-metrics-csv",
                args.run_metrics_csv,
            ]
            if args.extra_args:
                cmd.extend(args.extra_args)

            print(f"[run] {algo} seed={seed}", flush=True)
            result = subprocess.run(cmd)
            if result.returncode == 0:
                _append_status(
                    status_path,
                    algorithm=algo,
                    seed=seed,
                    run_tag=run_tag,
                    status="ok",
                    return_code=result.returncode,
                    note="",
                )
            else:
                _append_status(
                    status_path,
                    algorithm=algo,
                    seed=seed,
                    run_tag=run_tag,
                    status="failed",
                    return_code=result.returncode,
                    note="subprocess_failed",
                )

    if args.plot_after:
        plot_cmd = [
            args.python,
            args.plot_script,
            "--event-csv",
            args.event_csv,
            "--run-metrics-csv",
            args.run_metrics_csv,
            "--out-dir",
            args.figure_dir,
        ]
        print("[report] generating comparison figures...", flush=True)
        subprocess.run(plot_cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
