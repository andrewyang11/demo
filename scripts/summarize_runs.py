"""Summarize CARLA lane-change experiment outputs into tables and plots."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

try:
    from config import BATCH_DEFAULTS
except ImportError:
    from scripts.config import BATCH_DEFAULTS


METRICS = [
    "speed_keeping_ratio",
    "invalid_lane_change_rate",
    "ego_max_jerk_mps3",
    "lag_max_deceleration_mps2",
    "lane_change_count",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize *_summary.json experiment outputs")
    parser.add_argument("--record-dir", default=BATCH_DEFAULTS["record_dir"])
    parser.add_argument("--out-dir", default=BATCH_DEFAULTS["analysis_dir"])
    parser.add_argument("--plots", action="store_true", help="Create png plots if matplotlib is installed.")
    return parser.parse_args()


def load_summaries(record_dir: Path):
    rows = []
    for path in sorted(record_dir.glob("*_summary.json")):
        with path.open("r", encoding="utf-8") as handle:
            row = json.load(handle)
        row["_summary_path"] = str(path)
        rows.append(row)
    return rows


def write_csv(path: Path, rows):
    if not rows:
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["algorithm"]].append(row)

    result = []
    for algorithm, items in sorted(grouped.items()):
        out = {"algorithm": algorithm, "runs": len(items)}
        for metric in METRICS:
            values = [float(item.get(metric, 0.0)) for item in items]
            if not values:
                continue
            out[f"{metric}_mean"] = mean(values)
            out[f"{metric}_median"] = median(values)
            out[f"{metric}_min"] = min(values)
            out[f"{metric}_max"] = max(values)
        result.append(out)
    return result


def write_markdown(path: Path, rows):
    headers = [
        "algorithm",
        "runs",
        "speed_keeping_ratio_mean",
        "invalid_lane_change_rate_mean",
        "ego_max_jerk_mps3_median",
        "lag_max_deceleration_mps2_min",
        "lane_change_count_mean",
    ]
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        values = []
        for header in headers:
            value = row.get(header, "")
            if isinstance(value, float):
                value = f"{value:.4f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_plots(rows, out_dir: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[summary] matplotlib unavailable, skipped plots: {exc}", flush=True)
        return

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["algorithm"]].append(row)
    algorithms = sorted(grouped.keys())

    plot_specs = [
        ("bar_effectiveness_efficiency.png", ["speed_keeping_ratio", "invalid_lane_change_rate"]),
        ("box_ego_max_jerk.png", ["ego_max_jerk_mps3"]),
        ("violin_lag_max_decel.png", ["lag_max_deceleration_mps2"]),
    ]
    for filename, metrics in plot_specs:
        fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 4), squeeze=False)
        for axis, metric in zip(axes[0], metrics):
            data = [[float(row.get(metric, 0.0)) for row in grouped[algorithm]] for algorithm in algorithms]
            if filename.startswith("bar"):
                means = [mean(values) if values else 0.0 for values in data]
                axis.bar(algorithms, means, color=["#6b7280", "#2563eb", "#059669"][: len(algorithms)])
            elif filename.startswith("violin"):
                axis.violinplot(data, showmeans=True)
                axis.set_xticks(range(1, len(algorithms) + 1))
                axis.set_xticklabels(algorithms)
            else:
                axis.boxplot(data, labels=algorithms)
            axis.set_title(metric)
            axis.tick_params(axis="x", rotation=18)
            axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=180)
        plt.close(fig)


def main() -> int:
    args = parse_args()
    record_dir = Path(args.record_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_summaries(record_dir)
    if not rows:
        print(f"[summary] no *_summary.json files found in {record_dir}", flush=True)
        return 1

    aggregate_rows = aggregate(rows)
    write_csv(out_dir / "all_runs.csv", rows)
    write_csv(out_dir / "aggregate_metrics.csv", aggregate_rows)
    write_markdown(out_dir / "aggregate_metrics.md", aggregate_rows)
    if args.plots:
        make_plots(rows, out_dir)

    print(f"[summary] wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
