"""Create quick-look visual summaries from the built 2025 modeling dataset."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


LOGGER = logging.getLogger(__name__)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_modeling_dataset(base_dir: Path) -> pd.DataFrame:
    dataset_path = base_dir / "processed" / "modeling_dataset.parquet"
    LOGGER.info("Loading modeling dataset from %s", dataset_path)
    return pd.read_parquet(dataset_path)


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved figure %s", path)


def plot_delay_rate_by_carrier(frame: pd.DataFrame, out_dir: Path) -> Path:
    summary = (
        frame.groupby("Reporting_Airline", dropna=False)[["dep_delayed_15", "arr_delayed_15"]]
        .mean()
        .sort_values("dep_delayed_15", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(summary))
    ax.bar([i - 0.2 for i in x], summary["dep_delayed_15"], width=0.4, label="Departure 15+ min")
    ax.bar([i + 0.2 for i in x], summary["arr_delayed_15"], width=0.4, label="Arrival 15+ min")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary.index.tolist())
    ax.set_ylabel("Delay Rate")
    ax.set_title("Delay Rate by Carrier")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    path = out_dir / "delay_rate_by_carrier.png"
    save_plot(fig, path)
    return path


def plot_monthly_delay_trend(frame: pd.DataFrame, out_dir: Path) -> Path:
    monthly = (
        frame.groupby("month", dropna=False)[["dep_delayed_15", "arr_delayed_15"]]
        .mean()
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly.index, monthly["dep_delayed_15"], marker="o", linewidth=2, label="Departure")
    ax.plot(monthly.index, monthly["arr_delayed_15"], marker="o", linewidth=2, label="Arrival")
    ax.set_xticks(monthly.index.tolist())
    ax.set_xlabel("Month")
    ax.set_ylabel("Delay Rate")
    ax.set_title("Monthly Delay Trend")
    ax.legend()
    ax.grid(alpha=0.25)
    path = out_dir / "monthly_delay_trend.png"
    save_plot(fig, path)
    return path


def plot_departure_hour_pattern(frame: pd.DataFrame, out_dir: Path) -> Path:
    hourly = (
        frame.groupby("scheduled_departure_hour_local", dropna=False)[["dep_delayed_15"]]
        .mean()
        .dropna()
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hourly.index, hourly["dep_delayed_15"], marker="o", linewidth=2, color="#b74d2c")
    ax.set_xticks(hourly.index.tolist())
    ax.set_xlabel("Scheduled Departure Hour")
    ax.set_ylabel("Departure Delay Rate")
    ax.set_title("Delay Rate by Scheduled Departure Hour")
    ax.grid(alpha=0.25)
    path = out_dir / "delay_rate_by_departure_hour.png"
    save_plot(fig, path)
    return path


def plot_busiest_airports(frame: pd.DataFrame, out_dir: Path) -> Path:
    airport = (
        frame.groupby("Origin", dropna=False)
        .agg(flights=("Origin", "size"), dep_delay_rate=("dep_delayed_15", "mean"))
        .sort_values("flights", ascending=False)
        .head(20)
        .sort_values("dep_delay_rate", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(airport.index.tolist(), airport["dep_delay_rate"], color="#2f6c8f")
    ax.set_xlabel("Departure Delay Rate")
    ax.set_title("Top 20 Busiest Origin Airports")
    ax.grid(axis="x", alpha=0.25)
    path = out_dir / "top_origin_airports_delay_rate.png"
    save_plot(fig, path)
    return path


def plot_weather_join_coverage(frame: pd.DataFrame, out_dir: Path) -> Path:
    coverage = (
        frame.groupby("Origin", dropna=False)
        .agg(
            flights=("Origin", "size"),
            origin_weather_join_rate=("origin_temp_c", lambda s: s.notna().mean()),
        )
        .sort_values("flights", ascending=False)
        .head(20)
        .sort_values("origin_weather_join_rate", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(coverage.index.tolist(), coverage["origin_weather_join_rate"], color="#5b8a3c")
    ax.set_xlabel("Origin Weather Join Rate")
    ax.set_title("Weather Join Coverage for Top 20 Origin Airports")
    ax.grid(axis="x", alpha=0.25)
    path = out_dir / "weather_join_coverage_top_origins.png"
    save_plot(fig, path)
    return path


def plot_temperature_vs_delay(frame: pd.DataFrame, out_dir: Path) -> Path:
    sample = frame[["origin_temp_c", "dep_delayed_15"]].dropna().copy()
    sample["temp_bin"] = sample["origin_temp_c"].clip(-20, 45).round().astype(int)
    binned = sample.groupby("temp_bin", dropna=False)["dep_delayed_15"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(binned.index, binned.values, linewidth=2, color="#7a3eb1")
    ax.set_xlabel("Origin Temperature (C, rounded)")
    ax.set_ylabel("Departure Delay Rate")
    ax.set_title("Departure Delay Rate vs. Origin Temperature")
    ax.grid(alpha=0.25)
    path = out_dir / "temperature_vs_delay_rate.png"
    save_plot(fig, path)
    return path


def build_markdown_gallery(base_dir: Path, figure_paths: list[Path]) -> Path:
    report_path = base_dir / "reports" / "visual_summary.md"
    lines = [
        "# Visual Summary",
        "",
        "Generated from `processed/modeling_dataset.parquet`.",
        "",
    ]
    for figure in figure_paths:
        relative = figure.relative_to(base_dir)
        title = figure.stem.replace("_", " ").title()
        lines.extend([f"## {title}", "", f"![{title}]({relative.as_posix()})", ""])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved markdown gallery %s", report_path)
    return report_path


def main() -> None:
    configure_logging()
    base_dir = Path(__file__).resolve().parent
    figures_dir = base_dir / "reports" / "figures"
    ensure_dir(figures_dir)

    frame = load_modeling_dataset(base_dir)
    figure_paths = [
        plot_delay_rate_by_carrier(frame, figures_dir),
        plot_monthly_delay_trend(frame, figures_dir),
        plot_departure_hour_pattern(frame, figures_dir),
        plot_busiest_airports(frame, figures_dir),
        plot_weather_join_coverage(frame, figures_dir),
        plot_temperature_vs_delay(frame, figures_dir),
    ]
    build_markdown_gallery(base_dir, figure_paths)


if __name__ == "__main__":
    main()
