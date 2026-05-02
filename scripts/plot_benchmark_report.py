"""Generate comparison plots for CARLA/MOBIL benchmark results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

try:
    import seaborn as sns
except Exception:  # pragma: no cover
    sns = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import OUTPUT_DEFAULTS


def _to_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _load_data(event_csv: Path, run_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_df = pd.read_csv(event_csv)
    run_df = pd.read_csv(run_csv)

    event_df = _to_numeric(
        event_df,
        [
            "Event_ID",
            "Success",
            "Invalid_LC",
            "Invalid_By_Speed",
            "Speed_Keeping_Ratio",
            "Ego_Max_Jerk",
            "Lag_Max_Decel_2to5s",
            "Lag_Brake_Time_Ratio_0to5s",
            "Event_Min_TTC",
            "Event_TTC_Lt3_Count",
        ],
    )
    run_df = _to_numeric(
        run_df,
        [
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
        ],
    )

    # Keep only real lane-change events.
    event_df = event_df[(event_df["Event_ID"] > 0) & (~event_df["Reason"].astype(str).str.startswith("run_summary|"))]
    return event_df, run_df


def _plot_bar(df: pd.DataFrame, x: str, y: str, title: str, ylabel: str, out: Path) -> None:
    plt.figure(figsize=(8, 5))
    if sns is not None:
        sns.barplot(data=df, x=x, y=y, errorbar=("ci", 95), capsize=0.15, palette="Set2")
    else:
        grouped = df.groupby(x, as_index=False)[y].mean()
        plt.bar(grouped[x], grouped[y], color=["#4C72B0", "#55A868", "#C44E52"])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Algorithm")
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def _plot_box(df: pd.DataFrame, x: str, y: str, title: str, ylabel: str, out: Path) -> None:
    plt.figure(figsize=(8, 5))
    if sns is not None:
        sns.boxplot(data=df, x=x, y=y, palette="Set3")
    else:
        data = [group[y].dropna().values for _, group in df.groupby(x)]
        labels = [name for name, _ in df.groupby(x)]
        plt.boxplot(data, labels=labels)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Algorithm")
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def _plot_violin(df: pd.DataFrame, x: str, y: str, title: str, ylabel: str, out: Path) -> None:
    plt.figure(figsize=(8, 5))
    if sns is not None:
        sns.violinplot(data=df, x=x, y=y, inner="quartile", cut=0, palette="pastel")
    else:
        data = [group[y].dropna().values for _, group in df.groupby(x)]
        labels = [name for name, _ in df.groupby(x)]
        plt.violinplot(data, showmeans=True, showextrema=True)
        plt.xticks(range(1, len(labels) + 1), labels)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Algorithm")
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def build_report(event_df: pd.DataFrame, run_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if event_df.empty or run_df.empty:
        raise RuntimeError("Input CSV has no usable rows. Please run experiments first.")

    # 1) Effectiveness & efficiency metrics.
    event_group = event_df.groupby("Algorithm", as_index=False).agg(
        Success_Rate=("Success", "mean"),
        Invalid_LC_Rate=("Invalid_LC", "mean"),
        Avg_Speed_Keeping_Ratio=("Speed_Keeping_Ratio", "mean"),
    )
    event_group.to_csv(out_dir / "event_metric_summary.csv", index=False, encoding="utf-8")

    eff_long = event_group.melt(id_vars="Algorithm", var_name="Metric", value_name="Value")
    plt.figure(figsize=(9, 5))
    if sns is not None:
        sns.barplot(data=eff_long, x="Algorithm", y="Value", hue="Metric", palette="Set2")
    else:
        for metric, sub in eff_long.groupby("Metric"):
            plt.plot(sub["Algorithm"], sub["Value"], marker="o", label=metric)
        plt.legend()
    plt.title("Effectiveness/Efficiency Comparison")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(out_dir / "effectiveness_efficiency_bar.png", dpi=180)
    plt.close()

    # 2) Comfort: Max jerk distribution.
    _plot_box(
        event_df.dropna(subset=["Ego_Max_Jerk"]),
        x="Algorithm",
        y="Ego_Max_Jerk",
        title="Ego Maximum Jerk Distribution",
        ylabel="Max Jerk (m/s^3)",
        out=out_dir / "comfort_jerk_boxplot.png",
    )

    # 3) Social interaction: lag deceleration distribution.
    _plot_violin(
        event_df.dropna(subset=["Lag_Max_Decel_2to5s"]),
        x="Algorithm",
        y="Lag_Max_Decel_2to5s",
        title="Lag Vehicle Max Deceleration (2-5s after cut-in)",
        ylabel="Acceleration (m/s^2, lower is harder braking)",
        out=out_dir / "social_lag_decel_violin.png",
    )

    # 4) Safety: TTC indicators from run-level metrics.
    run_group = run_df.groupby("Algorithm", as_index=False).agg(
        Avg_Run_Min_TTC=("Run_Min_TTC", "mean"),
        Avg_Run_TTC_Lt3_Count=("Run_TTC_Lt3_Count", "mean"),
        Avg_Run_Danger_Time_Ratio=("Run_Danger_Time_Ratio", "mean"),
    )
    run_group.to_csv(out_dir / "run_metric_summary.csv", index=False, encoding="utf-8")

    _plot_bar(
        run_group.melt(id_vars="Algorithm", value_vars=["Avg_Run_TTC_Lt3_Count"], var_name="M", value_name="V"),
        x="Algorithm",
        y="V",
        title="Average TTC<3 Events per Run",
        ylabel="Count",
        out=out_dir / "safety_ttc_lt3_bar.png",
    )

    _plot_bar(
        run_group.melt(id_vars="Algorithm", value_vars=["Avg_Run_Min_TTC"], var_name="M", value_name="V"),
        x="Algorithm",
        y="V",
        title="Average Minimum TTC per Run",
        ylabel="Seconds",
        out=out_dir / "safety_min_ttc_bar.png",
    )

    _plot_bar(
        run_group.melt(id_vars="Algorithm", value_vars=["Avg_Run_Danger_Time_Ratio"], var_name="M", value_name="V"),
        x="Algorithm",
        y="V",
        title="Danger Time Ratio (TTC<3) per Run",
        ylabel="Ratio",
        out=out_dir / "safety_danger_time_ratio_bar.png",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate benchmark report plots from CSV outputs")
    parser.add_argument("--event-csv", default=OUTPUT_DEFAULTS["event_csv"])
    parser.add_argument("--run-metrics-csv", default=OUTPUT_DEFAULTS["run_metrics_csv"])
    parser.add_argument("--out-dir", default=OUTPUT_DEFAULTS["figure_dir"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    event_csv = Path(args.event_csv)
    run_csv = Path(args.run_metrics_csv)
    out_dir = Path(args.out_dir)

    if not event_csv.exists():
        raise FileNotFoundError(f"Missing event CSV: {event_csv}")
    if not run_csv.exists():
        raise FileNotFoundError(f"Missing run metrics CSV: {run_csv}")

    event_df, run_df = _load_data(event_csv, run_csv)
    build_report(event_df, run_df, out_dir)
    print(f"[report] figures written to: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
