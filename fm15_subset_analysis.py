"""Build FM-15-only airport subsets and presentation-ready comparison outputs."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modeling_baselines import run_baseline_suite

LOGGER = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "reports" / "fm15_subset"
FIGURES_DIR = OUTPUT_DIR / "figures"


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", path)


def load_local_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    modeling_cols = [
        "FlightDate",
        "Origin",
        "Dest",
        "Reporting_Airline",
        "origin_station_id",
        "origin_weather_timestamp_utc",
        "origin_temp_c",
        "origin_visibility_m",
        "origin_wind_speed_mps",
        "origin_precip_mm",
        "origin_ceiling_m",
        "origin_humidity_pct",
        "scheduled_departure_hour_local",
        "dep_delayed_15",
        "dep_delay_minutes",
        "origin_hourly_avg_dep_delay_prior",
        "carrier_route_avg_dep_delay_prior",
        "origin_hourly_congestion_proxy_prior",
        "Distance",
    ]
    weather_cols = [
        "station_id",
        "timestamp_utc",
        "station_name",
        "report_type",
        "temperature_c",
        "visibility_m",
        "wind_speed_mps",
        "precip_mm",
        "ceiling_m",
        "relative_humidity_pct",
    ]
    LOGGER.info("Loading local processed datasets")
    modeling = pd.read_parquet(BASE_DIR / "processed" / "modeling_dataset.parquet", columns=modeling_cols)
    weather = pd.read_parquet(BASE_DIR / "processed" / "weather_hourly.parquet", columns=weather_cols)
    mapping = pd.read_parquet(BASE_DIR / "processed" / "airport_station_mapping.parquet")

    modeling["FlightDate"] = pd.to_datetime(modeling["FlightDate"], errors="coerce")
    modeling["origin_weather_timestamp_utc"] = pd.to_datetime(modeling["origin_weather_timestamp_utc"], utc=True, errors="coerce")
    modeling["origin_station_id"] = modeling["origin_station_id"].astype("string")
    weather["timestamp_utc"] = pd.to_datetime(weather["timestamp_utc"], utc=True, errors="coerce")
    weather["station_id"] = weather["station_id"].astype("string")
    weather["report_type"] = weather["report_type"].astype("string")
    mapping["station_id"] = mapping["station_id"].astype("string")
    return modeling, weather, mapping


def attach_origin_report_type(modeling: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    joined_weather = weather.rename(
        columns={
            "station_id": "origin_station_id",
            "timestamp_utc": "origin_weather_timestamp_utc",
            "report_type": "origin_report_type",
        }
    )[
        [
            "origin_station_id",
            "origin_weather_timestamp_utc",
            "origin_report_type",
        ]
    ].drop_duplicates()
    enriched = modeling.merge(
        joined_weather,
        on=["origin_station_id", "origin_weather_timestamp_utc"],
        how="left",
    )
    enriched["origin_report_type"] = enriched["origin_report_type"].astype("string")
    return enriched


def build_fm15_airport_eligibility(modeling: pd.DataFrame, weather: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    fm15_weather = weather[weather["report_type"] == "FM-15"].copy()
    fm15_station_summary = (
        fm15_weather.groupby("station_id", dropna=False)
        .agg(
            total_fm15_rows=("station_id", "size"),
            first_fm15_timestamp=("timestamp_utc", "min"),
            last_fm15_timestamp=("timestamp_utc", "max"),
            station_name=("station_name", "first"),
        )
        .reset_index()
    )

    airport_flights = (
        modeling.groupby("Origin", dropna=False)
        .agg(
            flights_from_origin=("Origin", "size"),
            weather_match_rate_at_origin=("origin_weather_timestamp_utc", lambda s: s.notna().mean()),
            fm15_match_rate_at_origin=("origin_report_type", lambda s: s.eq("FM-15").mean()),
            matched_fm15_flights=("origin_report_type", lambda s: s.eq("FM-15").sum()),
        )
        .reset_index()
        .rename(columns={"Origin": "airport"})
    )

    eligibility = mapping.merge(airport_flights, on="airport", how="left").merge(fm15_station_summary, on="station_id", how="left", suffixes=("_mapped", "_fm15"))
    if "station_name_fm15" in eligibility.columns:
        eligibility["station_name"] = eligibility["station_name_fm15"].fillna(eligibility.get("station_name_mapped"))
    elif "station_name_mapped" in eligibility.columns:
        eligibility["station_name"] = eligibility["station_name_mapped"]
    eligibility["total_fm15_rows"] = eligibility["total_fm15_rows"].fillna(0).astype(int)
    eligibility["flights_from_origin"] = eligibility["flights_from_origin"].fillna(0).astype(int)
    eligibility["matched_fm15_flights"] = eligibility["matched_fm15_flights"].fillna(0).astype(int)
    eligibility["weather_match_rate_at_origin"] = pd.to_numeric(eligibility["weather_match_rate_at_origin"], errors="coerce").fillna(0.0)
    eligibility["fm15_match_rate_at_origin"] = pd.to_numeric(eligibility["fm15_match_rate_at_origin"], errors="coerce").fillna(0.0)
    eligibility["retained_in_fm15_airports_subset"] = eligibility["fm15_match_rate_at_origin"] > 0

    keep_cols = [
        "airport",
        "station_id",
        "station_name",
        "total_fm15_rows",
        "first_fm15_timestamp",
        "last_fm15_timestamp",
        "flights_from_origin",
        "weather_match_rate_at_origin",
        "fm15_match_rate_at_origin",
        "retained_in_fm15_airports_subset",
        "mapping_confidence",
        "match_details",
    ]
    eligibility = eligibility[keep_cols].sort_values(["retained_in_fm15_airports_subset", "flights_from_origin", "airport"], ascending=[False, False, True]).reset_index(drop=True)
    eligibility.to_parquet(OUTPUT_DIR / "fm15_airport_eligibility.parquet", index=False)
    return eligibility


def build_subsets(modeling: pd.DataFrame, eligibility: pd.DataFrame) -> dict[str, pd.DataFrame]:
    weather_airports = eligibility.loc[eligibility["weather_match_rate_at_origin"] > 0, "airport"].tolist()
    fm15_airports = eligibility.loc[eligibility["retained_in_fm15_airports_subset"], "airport"].tolist()

    full = modeling.copy()
    weather_airport_subset = modeling[modeling["Origin"].isin(weather_airports)].copy()
    fm15_airport_subset = modeling[modeling["Origin"].isin(fm15_airports)].copy()
    fm15_row_subset = modeling[modeling["origin_report_type"] == "FM-15"].copy()

    fm15_airport_subset.to_parquet(BASE_DIR / "processed" / "modeling_dataset_fm15_airports.parquet", index=False)
    fm15_row_subset.to_parquet(BASE_DIR / "processed" / "modeling_dataset_fm15_rows.parquet", index=False)

    return {
        "full_main_dataset": full,
        "current_weather_covered_subset": weather_airport_subset,
        "fm15_airport_subset": fm15_airport_subset,
        "fm15_strict_row_subset": fm15_row_subset,
    }


def summarize_dataset(name: str, frame: pd.DataFrame) -> dict[str, object]:
    summary = {
        "dataset": name,
        "rows": int(len(frame)),
        "unique_origin_airports": int(frame["Origin"].nunique(dropna=True)),
        "unique_destination_airports": int(frame["Dest"].nunique(dropna=True)),
        "date_start": frame["FlightDate"].min(),
        "date_end": frame["FlightDate"].max(),
        "overall_delay_rate": float(frame["dep_delayed_15"].mean()),
        "weather_join_rate": float(frame["origin_weather_timestamp_utc"].notna().mean()),
        "non_null_origin_temp_c": float(frame["origin_temp_c"].notna().mean()),
        "non_null_origin_visibility_m": float(frame["origin_visibility_m"].notna().mean()),
        "non_null_origin_wind_speed_mps": float(frame["origin_wind_speed_mps"].notna().mean()),
        "non_null_origin_precip_mm": float(frame["origin_precip_mm"].notna().mean()),
        "non_null_origin_ceiling_m": float(frame["origin_ceiling_m"].notna().mean()),
        "dep_delayed_15_positive_rate": float(frame["dep_delayed_15"].mean()),
        "morning_delay_rate": float(frame.loc[frame["scheduled_departure_hour_local"].between(5, 11, inclusive="both"), "dep_delayed_15"].mean()),
        "evening_delay_rate": float(frame.loc[frame["scheduled_departure_hour_local"].between(18, 23, inclusive="both"), "dep_delayed_15"].mean()),
        "bad_weather_delay_rate": float(frame.loc[frame["origin_precip_mm"].fillna(0) > 0, "dep_delayed_15"].mean()),
        "missing_temp_share": float(frame["origin_temp_c"].isna().mean()),
        "missing_visibility_share": float(frame["origin_visibility_m"].isna().mean()),
        "missing_precip_share": float(frame["origin_precip_mm"].isna().mean()),
        "top_10_origin_airports": ", ".join(frame["Origin"].value_counts().head(10).index.tolist()),
    }
    return summary


def build_dataset_comparison(subsets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    summary = pd.DataFrame([summarize_dataset(name, frame) for name, frame in subsets.items()])
    summary.to_parquet(OUTPUT_DIR / "dataset_comparison_summary.parquet", index=False)
    return summary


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


def fit_models_for_dataset(name: str, frame: pd.DataFrame, previous_metrics: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, pd.Series]:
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
    result = run_baseline_suite(
        dataset_name=name,
        train_frame=train_sample,
        test_frame=test_sample,
        features=features,
        categorical=categorical,
        numeric=numeric,
        pr_curve_path=FIGURES_DIR / f"{name}_precision_recall_curve.png",
        previous_metrics=previous_metrics,
    )
    return result.metrics, result.threshold_metrics, result.improvement_summary, result.best_model_name, result.importance


def plot_delay_by_hour(frame: pd.DataFrame, path: Path, title: str) -> None:
    hourly = frame.groupby("scheduled_departure_hour_local", dropna=False)["dep_delayed_15"].mean().dropna().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hourly.index, hourly.values, marker="o", linewidth=2.4, color="#1f5d8b")
    ax.set_title(title)
    ax.set_xlabel("Scheduled Departure Hour")
    ax.set_ylabel("Departure Delay Rate")
    ax.set_xticks(hourly.index.tolist())
    ax.grid(alpha=0.25)
    save_plot(fig, path)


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


def plot_delay_propagation(frame: pd.DataFrame, path: Path) -> None:
    work = add_prev_hour_feature(frame)[["prev_hour_origin_avg_delay", "dep_delayed_15"]].dropna().copy()
    bins = [-np.inf, 0, 15, 30, 45, 60, np.inf]
    labels = ["<=0", "0-15", "15-30", "30-45", "45-60", "60+"]
    work["bucket"] = pd.cut(work["prev_hour_origin_avg_delay"], bins=bins, labels=labels)
    summary = work.groupby("bucket", observed=False)["dep_delayed_15"].mean().reindex(labels)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(summary.index.astype(str), summary.values, marker="o", linewidth=2.4, color="#b55b2c")
    ax.set_title("FM-15 Airport Subset: Delay Probability vs Previous-Hour Origin Delay")
    ax.set_xlabel("Previous-Hour Average Delay at Origin (minutes)")
    ax.set_ylabel("Departure Delay Rate")
    ax.grid(alpha=0.25)
    save_plot(fig, path)


def plot_precipitation_buckets(frame: pd.DataFrame, path: Path) -> None:
    work = frame[["origin_precip_mm", "dep_delayed_15"]].copy()
    work["bucket"] = pd.cut(work["origin_precip_mm"].fillna(0), bins=[-0.001, 0, 2.5, np.inf], labels=["0", "light", "heavy"])
    summary = work.groupby("bucket", observed=False)["dep_delayed_15"].mean().reindex(["0", "light", "heavy"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary.index.astype(str), summary.values, color=["#4f8a2d", "#d39f1d", "#a53939"])
    ax.set_title("FM-15 Airport Subset: Delay Rate vs Precipitation Bucket")
    ax.set_xlabel("Origin Precipitation Bucket")
    ax.set_ylabel("Departure Delay Rate")
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, path)


def plot_airport_weather_coverage(eligibility: pd.DataFrame, path: Path) -> None:
    top = eligibility[eligibility["retained_in_fm15_airports_subset"]].sort_values("flights_from_origin", ascending=False).head(20).sort_values("fm15_match_rate_at_origin")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["airport"], top["fm15_match_rate_at_origin"], color="#3b7d6b")
    ax.set_title("Top 20 FM-15 Airports by Flight Volume")
    ax.set_xlabel("FM-15 Match Rate at Origin")
    ax.grid(axis="x", alpha=0.25)
    save_plot(fig, path)


def plot_weather_completeness_comparison(summary: pd.DataFrame, path: Path) -> None:
    metrics = [
        ("Temp", "non_null_origin_temp_c"),
        ("Visibility", "non_null_origin_visibility_m"),
        ("Precip", "non_null_origin_precip_mm"),
        ("Ceiling", "non_null_origin_ceiling_m"),
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(summary))
    width = 0.18
    for idx, (label, column) in enumerate(metrics):
        ax.bar(x + (idx - 1.5) * width, summary[column], width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["dataset"], rotation=20, ha="right")
    ax.set_ylabel("Non-null Share")
    ax.set_title("Weather Completeness Comparison Across Datasets")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, path)


def plot_delay_rate_comparison(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary["dataset"], summary["overall_delay_rate"], color="#5c4c8a")
    ax.set_ylabel("Overall Delay Rate")
    ax.set_title("Delay Rate Comparison Across Dataset Variants")
    ax.grid(axis="y", alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save_plot(fig, path)


def plot_feature_importance(importance: pd.Series, path: Path) -> None:
    top = importance.sort_values(ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.index.tolist(), top.values, color="#6c5a9a")
    ax.set_title("FM-15 Airport Subset: Top 10 Feature Importances")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.25)
    save_plot(fig, path)


def build_markdown_summary(
    eligibility: pd.DataFrame,
    summary: pd.DataFrame,
    model_metrics: pd.DataFrame,
    threshold_metrics: pd.DataFrame,
    improvements: pd.DataFrame,
    main_importance: pd.Series,
    fm15_importance: pd.Series,
) -> Path:
    retained_airports = int(eligibility["retained_in_fm15_airports_subset"].sum())
    retained_flights = int(summary.loc[summary["dataset"] == "fm15_airport_subset", "rows"].iloc[0])
    full_rows = int(summary.loc[summary["dataset"] == "full_main_dataset", "rows"].iloc[0])
    full_join = float(summary.loc[summary["dataset"] == "full_main_dataset", "weather_join_rate"].iloc[0])
    fm15_join = float(summary.loc[summary["dataset"] == "fm15_airport_subset", "weather_join_rate"].iloc[0])
    fm15_model = model_metrics[model_metrics["dataset"] == "fm15_airport_subset"].copy()
    fm15_logistic = fm15_model[fm15_model["model"] == "logistic_regression_balanced"].iloc[0]
    threshold_lines = []
    fm15_thresholds = threshold_metrics[threshold_metrics["dataset"] == "fm15_airport_subset"].copy()
    if not fm15_thresholds.empty:
        threshold_lines = fm15_thresholds.sort_values("threshold")[["threshold", "precision", "recall", "f1", "roc_auc", "pr_auc"]].to_markdown(index=False).splitlines()
    weather_vars = ["origin_temp_c", "origin_visibility_m", "origin_precip_mm", "origin_ceiling_m", "origin_wind_speed_mps"]
    main_top20 = set(main_importance.head(20).index.tolist())
    fm15_top20 = set(fm15_importance.head(20).index.tolist())
    visible_weather = sorted([var for var in weather_vars if var in fm15_top20])
    newly_visible = sorted([var for var in visible_weather if var not in main_top20])

    report_path = OUTPUT_DIR / "fm15_subset_summary.md"
    lines = [
        "# FM-15 Subset Summary",
        "",
        "## What FM-15 Is",
        "- FM-15 is airport METAR observation data.",
        "- It represents point-in-time airport weather observations rather than daily summaries like SOD or monthly summaries like SOM.",
        "- This analysis uses FM-15 to define a stricter airport subset with higher-confidence airport weather support.",
        "",
        "## Retention",
        f"- Retained FM-15 airports: {retained_airports}",
        f"- Retained flights in FM-15 airport subset: {retained_flights:,} out of {full_rows:,}",
        f"- Full dataset weather join rate: {full_join:.2%}",
        f"- FM-15 airport subset weather join rate: {fm15_join:.2%}",
        "",
        "## Dataset Comparison",
        summary.to_markdown(index=False),
        "",
        "## Model Comparison",
        model_metrics.to_markdown(index=False),
        "",
        "## Balanced Logistic Threshold Sweep (FM-15 Airport Subset)",
        *threshold_lines,
        "",
        "## Balanced Logistic Summary",
        f"- Best threshold by F1: {float(fm15_logistic['threshold']):.2f}",
        f"- ROC-AUC: {float(fm15_logistic['roc_auc']):.4f}",
        f"- PR-AUC: {float(fm15_logistic['pr_auc']):.4f}",
        "",
        "## Improvement vs Previous Logistic Baseline",
        improvements.to_markdown(index=False) if not improvements.empty else "- No prior baseline file was available for comparison.",
        "",
        "## Interpretation",
        f"- FM-15 filtering {'improved' if fm15_join > full_join else 'did not improve'} usable weather completeness at the airport-subset level.",
        f"- Weather variables visible in the FM-15 feature importance ranking: {', '.join(visible_weather) if visible_weather else 'none in top 20'}.",
        f"- Newly more visible weather variables after FM-15 restriction: {', '.join(newly_visible) if newly_visible else 'none clearly newly visible'}.",
        "",
        "## Figures",
        f"- [Delay vs hour](figures/fm15_delay_rate_by_hour.png)",
        f"- [Delay propagation](figures/fm15_delay_propagation.png)",
        f"- [Precipitation buckets](figures/fm15_delay_vs_precipitation_bucket.png)",
        f"- [FM-15 airport coverage](figures/fm15_airport_weather_coverage.png)",
        f"- [Weather completeness comparison](figures/weather_completeness_comparison.png)",
        f"- [Dataset delay comparison](figures/dataset_delay_rate_comparison.png)",
        f"- [FM-15 feature importance](figures/fm15_top_feature_importances.png)",
        f"- [Full dataset PR curve](figures/full_main_dataset_precision_recall_curve.png)",
        f"- [FM-15 subset PR curve](figures/fm15_airport_subset_precision_recall_curve.png)",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved %s", report_path)
    return report_path


def main() -> None:
    configure_logging()
    ensure_dirs()
    modeling, weather, mapping = load_local_data()
    modeling = attach_origin_report_type(modeling, weather)
    eligibility = build_fm15_airport_eligibility(modeling, weather, mapping)
    subsets = build_subsets(modeling, eligibility)
    summary = build_dataset_comparison(subsets)

    previous_metrics_path = OUTPUT_DIR / "model_comparison_summary.parquet"
    previous_metrics = pd.read_parquet(previous_metrics_path) if previous_metrics_path.exists() else pd.DataFrame()

    main_metrics, main_thresholds, main_improvements, _, main_importance = fit_models_for_dataset("full_main_dataset", subsets["full_main_dataset"], previous_metrics)
    fm15_metrics, fm15_thresholds, fm15_improvements, fm15_best_model, fm15_importance = fit_models_for_dataset("fm15_airport_subset", subsets["fm15_airport_subset"], previous_metrics)
    model_metrics = pd.concat([main_metrics, fm15_metrics], ignore_index=True)
    threshold_metrics = pd.concat([main_thresholds, fm15_thresholds], ignore_index=True)
    improvements = pd.concat([main_improvements, fm15_improvements], ignore_index=True)
    model_metrics.to_parquet(OUTPUT_DIR / "model_comparison_summary.parquet", index=False)
    threshold_metrics.to_parquet(OUTPUT_DIR / "logistic_threshold_metrics.parquet", index=False)
    improvements.to_parquet(OUTPUT_DIR / "logistic_improvement_summary.parquet", index=False)

    plot_delay_by_hour(subsets["fm15_airport_subset"], FIGURES_DIR / "fm15_delay_rate_by_hour.png", "FM-15 Airport Subset: Delay Rate by Hour of Day")
    plot_delay_propagation(subsets["fm15_airport_subset"], FIGURES_DIR / "fm15_delay_propagation.png")
    plot_precipitation_buckets(subsets["fm15_airport_subset"], FIGURES_DIR / "fm15_delay_vs_precipitation_bucket.png")
    plot_airport_weather_coverage(eligibility, FIGURES_DIR / "fm15_airport_weather_coverage.png")
    plot_weather_completeness_comparison(summary, FIGURES_DIR / "weather_completeness_comparison.png")
    plot_delay_rate_comparison(summary, FIGURES_DIR / "dataset_delay_rate_comparison.png")
    plot_feature_importance(fm15_importance, FIGURES_DIR / "fm15_top_feature_importances.png")

    build_markdown_summary(eligibility, summary, model_metrics, threshold_metrics, improvements, main_importance, fm15_importance)
    LOGGER.info("FM-15 subset analysis complete. Best FM-15 model: %s", fm15_best_model)


if __name__ == "__main__":
    main()
