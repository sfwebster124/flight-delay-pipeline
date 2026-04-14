"""Generate presentation-ready charts from the existing FM-15 subset outputs."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from modeling_baselines import build_preprocessor


LOGGER = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports" / "fm15_subset"
FIGURES_DIR = REPORTS_DIR / "figures"


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", path)


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fm15 = pd.read_parquet(PROCESSED_DIR / "modeling_dataset_fm15_airports.parquet")
    full = pd.read_parquet(PROCESSED_DIR / "modeling_dataset.parquet")
    strict = pd.read_parquet(PROCESSED_DIR / "modeling_dataset_fm15_rows.parquet")
    threshold_metrics = pd.read_parquet(REPORTS_DIR / "logistic_threshold_metrics.parquet")

    for frame in [fm15, full, strict]:
        frame["FlightDate"] = pd.to_datetime(frame["FlightDate"], errors="coerce")
        if "origin_weather_timestamp_utc" in frame.columns:
            frame["origin_weather_timestamp_utc"] = pd.to_datetime(frame["origin_weather_timestamp_utc"], utc=True, errors="coerce")
        frame["dep_delayed_15"] = pd.to_numeric(frame["dep_delayed_15"], errors="coerce")
        if "dep_delay_minutes" in frame.columns:
            frame["dep_delay_minutes"] = pd.to_numeric(frame["dep_delay_minutes"], errors="coerce")
        if "origin_precip_mm" in frame.columns:
            frame["origin_precip_mm"] = pd.to_numeric(frame["origin_precip_mm"], errors="coerce")
        if "origin_hourly_avg_dep_delay_prior" in frame.columns:
            frame["origin_hourly_avg_dep_delay_prior"] = pd.to_numeric(frame["origin_hourly_avg_dep_delay_prior"], errors="coerce")
    return fm15, full, strict, threshold_metrics


def add_prev_hour_feature(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["dep_ts"] = pd.to_datetime(result["origin_weather_timestamp_utc"], utc=True, errors="coerce")
    work = result[["Origin", "dep_ts", "dep_delay_minutes"]].dropna(subset=["Origin", "dep_ts"]).sort_values("dep_ts").copy()
    work["dep_hour"] = work["dep_ts"].dt.floor("h")
    hourly = work.groupby(["Origin", "dep_hour"], as_index=False).agg(avg_delay=("dep_delay_minutes", "mean"))
    hourly["prev_hour_origin_avg_delay"] = hourly.groupby("Origin", dropna=False)["avg_delay"].shift(1)
    result["dep_hour"] = result["dep_ts"].dt.floor("h")
    result = result.merge(hourly[["Origin", "dep_hour", "prev_hour_origin_avg_delay"]], on=["Origin", "dep_hour"], how="left")
    return result.drop(columns=["dep_ts", "dep_hour"])


def plot_delay_rate_top_airports(frame: pd.DataFrame) -> tuple[Path, float, float]:
    overall_delay = float(frame["dep_delayed_15"].mean())
    top_airports = (
        frame.groupby("Origin", dropna=False)["dep_delayed_15"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top_airports.index.astype(str), top_airports.values, color="#b4552e")
    ax.axvline(overall_delay, color="#1d5f8c", linewidth=2, linestyle="--")
    ax.text(overall_delay + 0.002, len(top_airports) - 0.4, f"Overall avg: {overall_delay:.1%}", color="#1d5f8c", fontsize=11)
    ax.set_title("Top 10 Airports by Departure Delay Rate")
    ax.set_xlabel("Departure Delay Rate")
    ax.set_ylabel("Origin Airport")
    ax.grid(axis="x", alpha=0.15)
    path = FIGURES_DIR / "delay_rate_top_airports.png"
    save_plot(fig, path)

    top_airport_rate = float(top_airports.iloc[-1])
    print(f"Delay rate by airport: overall={overall_delay:.4f}, top_airport={top_airports.index[-1]}:{top_airport_rate:.4f}")
    return path, overall_delay, top_airport_rate


def plot_delay_propagation_simple(frame: pd.DataFrame) -> tuple[Path, float, float]:
    work = add_prev_hour_feature(frame)[["prev_hour_origin_avg_delay", "dep_delayed_15"]].dropna().copy()
    median_delay = float(work["prev_hour_origin_avg_delay"].median())
    work["bucket"] = np.where(work["prev_hour_origin_avg_delay"] <= median_delay, "Low Prior Delay", "High Prior Delay")
    summary = work.groupby("bucket", dropna=False)["dep_delayed_15"].mean().reindex(["Low Prior Delay", "High Prior Delay"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary.index.tolist(), summary.values, color=["#4f8a2d", "#a43838"])
    ax.set_title("Delay Propagation: Low vs High Prior Airport Delay")
    ax.set_ylabel("Departure Delay Rate")
    ax.grid(axis="y", alpha=0.15)
    path = FIGURES_DIR / "delay_propagation_simple.png"
    save_plot(fig, path)

    low = float(summary.iloc[0])
    high = float(summary.iloc[1])
    print(f"Delay propagation simple: median_prior_delay={median_delay:.2f}, low={low:.4f}, high={high:.4f}")
    return path, low, high


def prepare_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "FlightDate",
        "dep_delayed_15",
        "Reporting_Airline",
        "Origin",
        "Dest",
        "scheduled_departure_hour_local",
        "Distance",
        "origin_hourly_avg_dep_delay_prior",
        "carrier_route_avg_dep_delay_prior",
        "origin_hourly_congestion_proxy_prior",
        "origin_temp_c",
        "origin_visibility_m",
        "origin_precip_mm",
        "origin_wind_speed_mps",
        "origin_humidity_pct",
        "origin_ceiling_m",
    ]
    model = frame[cols].copy()
    model = model.dropna(subset=["FlightDate", "dep_delayed_15"])
    model["dep_delayed_15"] = model["dep_delayed_15"].astype(int)
    return model


def plot_confusion_matrix(frame: pd.DataFrame, threshold_metrics: pd.DataFrame) -> tuple[Path, dict[str, int]]:
    model_frame = prepare_model_frame(frame)
    train = model_frame[model_frame["FlightDate"] < pd.Timestamp("2025-11-01")].copy()
    test = model_frame[model_frame["FlightDate"] >= pd.Timestamp("2025-11-01")].copy()
    train_sample = train.sample(n=min(len(train), 400_000), random_state=42)
    test_sample = test.sample(n=min(len(test), 150_000), random_state=42)

    features = [
        "Reporting_Airline",
        "Origin",
        "Dest",
        "scheduled_departure_hour_local",
        "Distance",
        "origin_hourly_avg_dep_delay_prior",
        "carrier_route_avg_dep_delay_prior",
        "origin_hourly_congestion_proxy_prior",
        "origin_temp_c",
        "origin_visibility_m",
        "origin_precip_mm",
        "origin_wind_speed_mps",
        "origin_humidity_pct",
        "origin_ceiling_m",
    ]
    categorical = ["Reporting_Airline", "Origin", "Dest"]
    numeric = [column for column in features if column not in categorical]
    threshold_row = threshold_metrics[
        (threshold_metrics["dataset"] == "fm15_airport_subset")
        & (threshold_metrics["model"] == "logistic_regression_balanced")
    ].sort_values(["f1", "recall", "precision", "threshold"], ascending=[False, False, False, True]).iloc[0]
    threshold = float(threshold_row["threshold"])

    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(categorical, numeric)),
            ("model", LogisticRegression(max_iter=800, solver="lbfgs", class_weight="balanced")),
        ]
    )
    pipeline.fit(train_sample[features], train_sample["dep_delayed_15"])
    probabilities = pipeline.predict_proba(test_sample[features])[:, 1]
    preds = (probabilities >= threshold).astype(int)

    cm = confusion_matrix(test_sample["dep_delayed_15"], preds, labels=[0, 1])
    total = cm.sum()
    percentages = cm / total
    labels = np.array([["TN", "FP"], ["FN", "TP"]])

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted On-Time", "Predicted Delayed"])
    ax.set_yticklabels(["Actual On-Time", "Actual Delayed"])
    ax.set_title(f"Confusion Matrix at Threshold {threshold:.1f}")
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{labels[i, j]}\n{cm[i, j]:,}\n{percentages[i, j]:.1%}",
                ha="center",
                va="center",
                color="black",
                fontsize=11,
            )
    path = FIGURES_DIR / "confusion_matrix.png"
    save_plot(fig, path)

    stats = {
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
    print(f"Confusion matrix: threshold={threshold:.2f}, TN={stats['tn']}, FP={stats['fp']}, FN={stats['fn']}, TP={stats['tp']}")
    return path, stats


def plot_delay_vs_precip_simple(frame: pd.DataFrame) -> tuple[Path, float, float]:
    work = frame[["origin_precip_mm", "dep_delayed_15"]].copy()
    work["precip_flag"] = np.where(work["origin_precip_mm"].fillna(0) > 0, "Precipitation", "No Precipitation")
    summary = work.groupby("precip_flag", dropna=False)["dep_delayed_15"].mean().reindex(["No Precipitation", "Precipitation"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary.index.tolist(), summary.values, color=["#4f8a2d", "#a43838"])
    ax.set_title("Departure Delay Rate: Dry vs Precipitating Conditions")
    ax.set_ylabel("Departure Delay Rate")
    ax.grid(axis="y", alpha=0.15)
    path = FIGURES_DIR / "delay_vs_precip_simple.png"
    save_plot(fig, path)

    no_precip = float(summary.iloc[0])
    precip = float(summary.iloc[1])
    print(f"Delay vs precip simple: no_precip={no_precip:.4f}, precip={precip:.4f}, diff={precip - no_precip:.4f}")
    return path, no_precip, precip


def plot_dataset_comparison(full: pd.DataFrame, fm15: pd.DataFrame, strict: pd.DataFrame) -> tuple[Path, pd.DataFrame]:
    summary = pd.DataFrame(
        [
            {
                "dataset": "Full Dataset",
                "weather_join_rate": float(full["origin_weather_timestamp_utc"].notna().mean()),
                "delay_rate": float(full["dep_delayed_15"].mean()),
            },
            {
                "dataset": "FM-15 Airport Subset",
                "weather_join_rate": float(fm15["origin_weather_timestamp_utc"].notna().mean()),
                "delay_rate": float(fm15["dep_delayed_15"].mean()),
            },
            {
                "dataset": "FM-15 Strict Subset",
                "weather_join_rate": float(strict["origin_weather_timestamp_utc"].notna().mean()),
                "delay_rate": float(strict["dep_delayed_15"].mean()),
            },
        ]
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(summary))
    width = 0.35
    ax.bar(x - width / 2, summary["weather_join_rate"], width=width, label="Weather Join Rate", color="#1d5f8c")
    ax.bar(x + width / 2, summary["delay_rate"], width=width, label="Delay Rate", color="#b4552e")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["dataset"], rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Dataset Comparison: Weather Coverage and Delay Rate")
    ax.set_ylabel("Rate")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.15)
    path = FIGURES_DIR / "dataset_comparison.png"
    save_plot(fig, path)

    print("Dataset comparison:")
    print(summary.to_string(index=False))
    return path, summary


def main() -> None:
    configure_logging()
    ensure_dirs()
    fm15, full, strict, threshold_metrics = load_frames()

    saved_paths: list[Path] = []

    path, overall_delay_rate, top_airport_delay_rate = plot_delay_rate_top_airports(fm15)
    saved_paths.append(path)

    path, low_prop, high_prop = plot_delay_propagation_simple(fm15)
    saved_paths.append(path)

    path, confusion_stats = plot_confusion_matrix(fm15, threshold_metrics)
    saved_paths.append(path)

    path, no_precip_delay, precip_delay = plot_delay_vs_precip_simple(fm15)
    saved_paths.append(path)

    path, comparison = plot_dataset_comparison(full, fm15, strict)
    saved_paths.append(path)

    print("\nSaved files:")
    for path in saved_paths:
        print(str(path))

    print("\nKey summary stats:")
    print(f"overall_delay_rate={overall_delay_rate:.4f}")
    print(f"top_airport_delay_rate={top_airport_delay_rate:.4f}")
    print(f"propagation_low={low_prop:.4f}")
    print(f"propagation_high={high_prop:.4f}")
    print(f"precip_delay_difference={precip_delay - no_precip_delay:.4f}")
    print(f"confusion_matrix_TP={confusion_stats['tp']}, FP={confusion_stats['fp']}, TN={confusion_stats['tn']}, FN={confusion_stats['fn']}")


if __name__ == "__main__":
    main()
