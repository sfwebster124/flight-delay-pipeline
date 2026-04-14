"""Generate simple presentation graphics for the FM-15 subset analysis."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from modeling_baselines import build_preprocessor


LOGGER = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports" / "fm15_subset"
FIGURES_DIR = REPORTS_DIR / "figures"


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", path)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    models = pd.read_parquet(REPORTS_DIR / "model_comparison_summary.parquet")
    thresholds = pd.read_parquet(REPORTS_DIR / "logistic_threshold_metrics.parquet")
    datasets = pd.read_parquet(REPORTS_DIR / "dataset_comparison_summary.parquet")
    return models, thresholds, datasets


def plot_model_metric_comparison(models: pd.DataFrame) -> Path:
    fm15 = models[models["dataset"] == "fm15_airport_subset"].copy()
    fm15 = fm15[["model", "precision", "recall", "f1"]].copy()
    labels = {
        "logistic_regression_balanced": "Logistic\nBalanced",
        "majority_baseline": "Majority",
        "decision_tree_depth_3": "Tree\nDepth 3",
        "random_forest_small": "Random\nForest",
    }
    fm15["label"] = fm15["model"].map(labels)
    fm15 = fm15.set_index("label").loc[[labels[k] for k in labels if labels[k] in fm15["label"].tolist()]].reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(fm15))
    width = 0.22
    ax.bar(x - width, fm15["precision"], width=width, label="Precision", color="#1d5f8c")
    ax.bar(x, fm15["recall"], width=width, label="Recall", color="#b4552e")
    ax.bar(x + width, fm15["f1"], width=width, label="F1", color="#5a8f29")
    ax.set_xticks(x)
    ax.set_xticklabels(fm15["label"])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 0.85)
    ax.set_title("FM-15 Model Comparison")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.15)
    path = FIGURES_DIR / "model_metric_comparison.png"
    save_plot(fig, path)
    print("Model metric comparison:")
    print(fm15[["label", "precision", "recall", "f1"]].to_string(index=False))
    return path


def plot_threshold_tradeoff(thresholds: pd.DataFrame) -> Path:
    fm15 = thresholds[thresholds["dataset"] == "fm15_airport_subset"].copy().sort_values("threshold")
    best = fm15.sort_values(["f1", "recall", "precision", "threshold"], ascending=[False, False, False, True]).iloc[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(fm15["threshold"], fm15["precision"], marker="o", linewidth=2.2, label="Precision", color="#1d5f8c")
    ax.plot(fm15["threshold"], fm15["recall"], marker="o", linewidth=2.2, label="Recall", color="#b4552e")
    ax.plot(fm15["threshold"], fm15["f1"], marker="o", linewidth=2.2, label="F1", color="#5a8f29")
    ax.axvline(float(best["threshold"]), color="#333333", linestyle="--", linewidth=1.8)
    ax.text(float(best["threshold"]) + 0.01, 0.78, f"Best threshold: {float(best['threshold']):.1f}", fontsize=11)
    ax.set_title("Balanced Logistic: Threshold Tradeoff")
    ax.set_xlabel("Prediction Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)
    path = FIGURES_DIR / "logistic_threshold_tradeoff.png"
    save_plot(fig, path)
    print(f"Threshold tradeoff: best_threshold={float(best['threshold']):.2f}, best_f1={float(best['f1']):.4f}, best_recall={float(best['recall']):.4f}")
    return path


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
    model["FlightDate"] = pd.to_datetime(model["FlightDate"], errors="coerce")
    model["dep_delayed_15"] = pd.to_numeric(model["dep_delayed_15"], errors="coerce").astype("Int64")
    model = model.dropna(subset=["FlightDate", "dep_delayed_15"]).copy()
    model["dep_delayed_15"] = model["dep_delayed_15"].astype(int)
    return model


def plot_feature_family_importance() -> Path:
    fm15 = pd.read_parquet(PROCESSED_DIR / "modeling_dataset_fm15_airports.parquet")
    model_frame = prepare_model_frame(fm15)
    train = model_frame[model_frame["FlightDate"] < pd.Timestamp("2025-11-01")].copy()
    train_sample = train.sample(n=min(len(train), 400_000), random_state=42)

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
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(categorical, numeric)),
            ("model", LogisticRegression(max_iter=800, solver="lbfgs", class_weight="balanced")),
        ]
    )
    pipeline.fit(train_sample[features], train_sample["dep_delayed_15"])
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefs = np.abs(pipeline.named_steps["model"].coef_[0])
    importance = pd.Series(coefs, index=feature_names)

    grouped = {
        "Carrier": importance[importance.index.str.startswith("cat__Reporting_Airline_")].sum(),
        "Airports": importance[importance.index.str.startswith("cat__Origin_") | importance.index.str.startswith("cat__Dest_")].sum(),
        "Schedule": importance[importance.index.isin(["num__scheduled_departure_hour_local", "num__Distance"])].sum(),
        "Propagation / Ops": importance[importance.index.isin(["num__origin_hourly_avg_dep_delay_prior", "num__carrier_route_avg_dep_delay_prior", "num__origin_hourly_congestion_proxy_prior"])].sum(),
        "Weather": importance[importance.index.isin(["num__origin_temp_c", "num__origin_visibility_m", "num__origin_precip_mm", "num__origin_wind_speed_mps", "num__origin_humidity_pct", "num__origin_ceiling_m"])].sum(),
    }
    grouped_series = pd.Series(grouped).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(grouped_series.index.tolist(), grouped_series.values, color="#6a5a98")
    ax.set_title("Balanced Logistic: Feature Families")
    ax.set_xlabel("Summed Absolute Coefficient Weight")
    ax.grid(axis="x", alpha=0.15)
    path = FIGURES_DIR / "feature_family_importance.png"
    save_plot(fig, path)
    print("Feature family importance:")
    print(grouped_series.sort_values(ascending=False).to_string())
    return path


def plot_dataset_retention(datasets: pd.DataFrame) -> Path:
    order = ["full_main_dataset", "current_weather_covered_subset", "fm15_airport_subset", "fm15_strict_row_subset"]
    labels = {
        "full_main_dataset": "Full",
        "current_weather_covered_subset": "Weather\nCovered",
        "fm15_airport_subset": "FM-15\nAirports",
        "fm15_strict_row_subset": "FM-15\nStrict",
    }
    work = datasets.set_index("dataset").loc[order].reset_index()
    work["label"] = work["dataset"].map(labels)
    work["rows_millions"] = work["rows"] / 1_000_000

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(work["label"], work["rows_millions"], color="#3b7d6b")
    for idx, value in enumerate(work["rows_millions"]):
        ax.text(idx, value + 0.05, f"{value:.2f}M", ha="center", fontsize=11)
    ax.set_title("Rows Retained Through FM-15 Filtering")
    ax.set_ylabel("Flights (Millions)")
    ax.grid(axis="y", alpha=0.15)
    path = FIGURES_DIR / "dataset_retention.png"
    save_plot(fig, path)
    print("Dataset retention:")
    print(work[["label", "rows"]].to_string(index=False))
    return path


def plot_build_flow() -> Path:
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.axis("off")

    boxes = [
        (0.02, 0.35, 0.18, 0.28, "BTS Flights\n2025 main dataset"),
        (0.24, 0.35, 0.18, 0.28, "Join NOAA\nstation weather"),
        (0.46, 0.35, 0.18, 0.28, "Keep airports with\nFM-15 support"),
        (0.68, 0.35, 0.18, 0.28, "Train balanced\nlogistic model"),
        (0.90, 0.35, 0.08, 0.28, "EDA +\nmetrics"),
    ]

    colors = ["#d9e8f3", "#e9dfd2", "#dcead1", "#e3dbf0", "#f4e3d2"]
    for (x, y, w, h, text), color in zip(boxes, colors):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=color, edgecolor="#444444")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=13)

    for idx in range(len(boxes) - 1):
        x1 = boxes[idx][0] + boxes[idx][2]
        x2 = boxes[idx + 1][0]
        y = 0.49
        ax.annotate("", xy=(x2 - 0.015, y), xytext=(x1 + 0.015, y), arrowprops=dict(arrowstyle="->", lw=2, color="#555555"))

    ax.set_title("How the FM-15 Subset Model Was Built", fontsize=17, pad=20)
    path = FIGURES_DIR / "fm15_model_build_flow.png"
    save_plot(fig, path)
    print("Build flow graphic created.")
    return path


def main() -> None:
    configure_logging()
    models, thresholds, datasets = load_inputs()

    saved = [
        plot_model_metric_comparison(models),
        plot_threshold_tradeoff(thresholds),
        plot_feature_family_importance(),
        plot_dataset_retention(datasets),
        plot_build_flow(),
    ]

    print("\nSaved files:")
    for path in saved:
        print(str(path))


if __name__ == "__main__":
    main()
