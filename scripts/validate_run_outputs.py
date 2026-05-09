"""Validate that experiment outputs contain the metrics needed by the thesis."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

try:
    from config import ALGORITHMS, BATCH_DEFAULTS
except ImportError:
    from scripts.config import ALGORITHMS, BATCH_DEFAULTS


REQUIRED_KEYS = {
    "algorithm",
    "seed",
    "speed_keeping_ratio",
    "invalid_lane_change_rate",
    "ego_max_jerk_mps3",
    "ego_p95_jerk_mps3",
    "lag_max_deceleration_mps2",
    "lag_window_count",
    "lane_change_count",
    "trace_csv",
    "events_csv",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Validate CARLA lane-change run outputs")
    parser.add_argument("--record-dir", default=BATCH_DEFAULTS["record_dir"])
    parser.add_argument("--expect-algorithms", default=",".join(ALGORITHMS))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    record_dir = Path(args.record_dir)
    summaries = sorted(record_dir.glob("*_summary.json"))
    if not summaries:
        print(f"[validate] no summaries found in {record_dir}", flush=True)
        return 1

    algorithms_seen = set()
    failures = []
    for path in summaries:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        missing = REQUIRED_KEYS - set(data.keys())
        if missing:
            failures.append(f"{path}: missing {sorted(missing)}")
        algorithms_seen.add(data.get("algorithm"))
        for file_key in ("trace_csv", "events_csv"):
            value = data.get(file_key)
            if value and not Path(value).exists():
                failures.append(f"{path}: {file_key} does not exist: {value}")

        events_csv = data.get("events_csv")
        if events_csv and Path(events_csv).exists():
            with Path(events_csv).open("r", encoding="utf-8", newline="") as handle:
                actual_rows = [
                    row for row in csv.DictReader(handle) if row.get("type") == "actual_lane_change"
                ]
            actual_lane_changes = len(actual_rows)
            summary_lane_changes = int(data.get("lane_change_count", 0))
            if actual_lane_changes != summary_lane_changes:
                failures.append(
                    "{}: lane_change_count={} but events_csv has {} actual_lane_change rows".format(
                        path, summary_lane_changes, actual_lane_changes
                    )
                )
            actual_lag_windows = sum(1 for row in actual_rows if row.get("lag_id"))
            summary_lag_windows = int(data.get("lag_window_count", 0))
            if actual_lag_windows != summary_lag_windows:
                failures.append(
                    "{}: lag_window_count={} but events_csv has {} actual lane changes with lag_id".format(
                        path, summary_lag_windows, actual_lag_windows
                    )
                )

    expected = {item.strip() for item in args.expect_algorithms.split(",") if item.strip()}
    missing_algorithms = expected - algorithms_seen
    if missing_algorithms:
        failures.append(f"missing algorithms: {sorted(missing_algorithms)}")

    if failures:
        for failure in failures:
            print(f"[validate] {failure}", flush=True)
        return 1

    print(f"[validate] ok: {len(summaries)} summaries, algorithms={sorted(algorithms_seen)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
