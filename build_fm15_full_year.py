"""Build an Aug 2024 to Aug 2025 FM-15 full-year modeling dataset and reports."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bts_downloader import download_and_prepare_bts
from build_features import build_modeling_dataset, build_quality_report
from config import PipelineConfig, configure_logging
from modeling_baselines import run_baseline_suite
from noaa_downloader import download_and_prepare_noaa
from station_mapper import map_airports_to_stations


LOGGER = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
FULL_YEAR_DIR = BASE_DIR / "fm15_full_year"
FIGURES_DIR = FULL_YEAR_DIR / "reports" / "figures"
CORE_ORIGIN_WEATHER_COLUMNS = [
    "origin_temp_c",
    "origin_visibility_m",
    "origin_wind_speed_mps",
    "origin_ceiling_m",
]


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", path)


def build_2024_config() -> PipelineConfig:
    config = PipelineConfig(
        start_year=2024,
        start_month=8,
        end_year=2024,
        end_month=12,
        output_dir=FULL_YEAR_DIR,
    )
    config.ensure_directories()
    return config


def load_existing_2025_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    flights = pd.read_parquet(BASE_DIR / "processed" / "flights_combined.parquet")
    flights["FlightDate"] = pd.to_datetime(flights["FlightDate"], errors="coerce")
    flights = flights[(flights["FlightDate"] >= pd.Timestamp("2025-01-01")) & (flights["FlightDate"] <= pd.Timestamp("2025-08-31"))].copy()

    weather = pd.read_parquet(BASE_DIR / "processed" / "weather_hourly.parquet")
    weather["timestamp_utc"] = pd.to_datetime(weather["timestamp_utc"], utc=True, errors="coerce")
    weather["report_type"] = weather["report_type"].astype("string")
    weather = weather[(weather["timestamp_utc"] >= pd.Timestamp("2025-01-01", tz="UTC")) & (weather["timestamp_utc"] < pd.Timestamp("2025-09-01", tz="UTC"))].copy()
    return flights, weather


def combine_flights(flights_2024: pd.DataFrame, flights_2025: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([flights_2024, flights_2025], ignore_index=True)
    combined["FlightDate"] = pd.to_datetime(combined["FlightDate"], errors="coerce")
    combined = combined[(combined["FlightDate"] >= pd.Timestamp("2024-08-01")) & (combined["FlightDate"] <= pd.Timestamp("2025-08-31"))].copy()
    combined = combined.sort_values(["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime"]).reset_index(drop=True)
    combined.to_parquet(FULL_YEAR_DIR / "processed" / "flights_combined.parquet", index=False)
    LOGGER.info("Saved full-year flights dataset with %s rows", f"{len(combined):,}")
    return combined


def filter_mapping_for_flights(mapping: pd.DataFrame, flights: pd.DataFrame) -> pd.DataFrame:
    airports = pd.unique(pd.concat([flights["Origin"], flights["Dest"]], ignore_index=True).dropna())
    return mapping[mapping["airport"].isin(airports)].copy()


def combine_weather(weather_2024: pd.DataFrame, weather_2025: pd.DataFrame) -> pd.DataFrame:
    weather = pd.concat([weather_2024, weather_2025], ignore_index=True)
    weather["timestamp_utc"] = pd.to_datetime(weather["timestamp_utc"], utc=True, errors="coerce")
    weather["report_type"] = weather["report_type"].astype("string")
    weather = weather[weather["report_type"] == "FM-15"].copy()
    weather = weather[(weather["timestamp_utc"] >= pd.Timestamp("2024-08-01", tz="UTC")) & (weather["timestamp_utc"] < pd.Timestamp("2025-09-01", tz="UTC"))].copy()
    weather = weather.sort_values(["station_id", "timestamp_utc"]).drop_duplicates(subset=["station_id", "timestamp_utc"]).reset_index(drop=True)
    weather.to_parquet(FULL_YEAR_DIR / "processed" / "weather_hourly.parquet", index=False)
    LOGGER.info("Saved FM-15 weather dataset with %s rows", f"{len(weather):,}")
    return weather


def build_fm15_subsets(modeling: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    joined_rows = modeling[modeling["origin_weather_timestamp_utc"].notna()].copy()
    retained_airports = joined_rows["Origin"].dropna().astype("string").unique().tolist()
    airport_subset = modeling[modeling["Origin"].astype("string").isin(retained_airports)].copy()

    strict_subset = joined_rows.copy()
    if "origin_precip_mm" in strict_subset.columns:
        # In FM-15 data, absence of an AA1 precipitation group typically means no
        # measured precipitation during the report window rather than a failed join.
        strict_subset["origin_precip_mm"] = strict_subset["origin_precip_mm"].fillna(0.0)
    strict_subset = strict_subset.dropna(subset=CORE_ORIGIN_WEATHER_COLUMNS).copy()

    airport_subset.to_parquet(FULL_YEAR_DIR / "processed" / "modeling_dataset_fm15_airports.parquet", index=False)
    strict_subset.to_parquet(FULL_YEAR_DIR / "processed" / "modeling_dataset_fm15_rows.parquet", index=False)
    return airport_subset, strict_subset


def summarize_dataset(name: str, frame: pd.DataFrame) -> dict[str, object]:
    return {
        "dataset": name,
        "rows": int(len(frame)),
        "origin_airports": int(frame["Origin"].nunique(dropna=True)),
        "dest_airports": int(frame["Dest"].nunique(dropna=True)),
        "date_start": frame["FlightDate"].min(),
        "date_end": frame["FlightDate"].max(),
        "weather_join_rate": float(frame["origin_weather_timestamp_utc"].notna().mean()),
        "delay_rate": float(frame["dep_delayed_15"].mean()),
        "missing_temp_share": float(frame["origin_temp_c"].isna().mean()),
        "missing_visibility_share": float(frame["origin_visibility_m"].isna().mean()),
        "missing_wind_share": float(frame["origin_wind_speed_mps"].isna().mean()),
        "missing_precip_share": float(frame["origin_precip_mm"].isna().mean()),
        "missing_ceiling_share": float(frame["origin_ceiling_m"].isna().mean()),
        "class_balance": float(frame["dep_delayed_15"].mean()),
        "top_10_airports": ", ".join(frame["Origin"].value_counts().head(10).index.tolist()),
    }


def build_validation_summary(full_modeling: pd.DataFrame, airport_subset: pd.DataFrame, strict_subset: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame(
        [
            summarize_dataset("full_year_modeling", full_modeling),
            summarize_dataset("fm15_airport_subset", airport_subset),
            summarize_dataset("strict_fm15_rows", strict_subset),
        ]
    )
    summary.to_parquet(FULL_YEAR_DIR / "reports" / "validation_summary.parquet", index=False)
    return summary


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


def plot_delay_by_hour(frame: pd.DataFrame) -> None:
    hourly = frame.groupby("scheduled_departure_hour_local", dropna=False)["dep_delayed_15"].mean().dropna().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hourly.index, hourly.values, marker="o", linewidth=2.4, color="#1d5f8c")
    ax.set_title("Strict FM-15: Delay Rate by Hour of Day")
    ax.set_xlabel("Scheduled Departure Hour")
    ax.set_ylabel("Departure Delay Rate")
    ax.set_xticks(hourly.index.tolist())
    ax.grid(alpha=0.25)
    save_plot(fig, FIGURES_DIR / "delay_rate_by_hour.png")


def plot_delay_propagation(frame: pd.DataFrame) -> None:
    work = add_prev_hour_feature(frame)[["prev_hour_origin_avg_delay", "dep_delayed_15"]].dropna().copy()
    bins = [-np.inf, 0, 15, 30, 45, 60, np.inf]
    labels = ["<=0", "0-15", "15-30", "30-45", "45-60", "60+"]
    work["bucket"] = pd.cut(work["prev_hour_origin_avg_delay"], bins=bins, labels=labels)
    summary = work.groupby("bucket", observed=False)["dep_delayed_15"].mean().reindex(labels)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(summary.index.astype(str), summary.values, marker="o", linewidth=2.4, color="#b4552e")
    ax.set_title("Strict FM-15: Delay Probability vs Previous-Hour Origin Delay")
    ax.set_xlabel("Previous-Hour Average Delay at Origin (minutes)")
    ax.set_ylabel("Departure Delay Rate")
    ax.grid(alpha=0.25)
    save_plot(fig, FIGURES_DIR / "delay_propagation.png")


def plot_precip_buckets(frame: pd.DataFrame) -> None:
    work = frame[["origin_precip_mm", "dep_delayed_15"]].copy()
    work["bucket"] = pd.cut(work["origin_precip_mm"].fillna(0), bins=[-0.001, 0, 2.5, np.inf], labels=["0", "light", "heavy"])
    summary = work.groupby("bucket", observed=False)["dep_delayed_15"].mean().reindex(["0", "light", "heavy"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary.index.astype(str), summary.values, color=["#4f8a2d", "#d39f1d", "#a43838"])
    ax.set_title("Strict FM-15: Delay Rate vs Precipitation Bucket")
    ax.set_xlabel("Origin Precipitation Bucket")
    ax.set_ylabel("Departure Delay Rate")
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, FIGURES_DIR / "delay_vs_precipitation_bucket.png")


def plot_weather_completeness(summary: pd.DataFrame) -> None:
    metrics = [
        ("Temp", 1 - summary["missing_temp_share"]),
        ("Visibility", 1 - summary["missing_visibility_share"]),
        ("Wind", 1 - summary["missing_wind_share"]),
        ("Precip", 1 - summary["missing_precip_share"]),
        ("Ceiling", 1 - summary["missing_ceiling_share"]),
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(summary))
    width = 0.15
    for idx, (label, values) in enumerate(metrics):
        ax.bar(x + (idx - 2) * width, values, width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["dataset"], rotation=15, ha="right")
    ax.set_ylabel("Non-null Share")
    ax.set_title("Weather Completeness: Full Year Modeling vs Strict FM-15")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, FIGURES_DIR / "weather_completeness_comparison.png")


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


def fit_models(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str, pd.Series]:
    model_frame = prepare_model_frame(frame)
    train = model_frame[(model_frame["FlightDate"] >= pd.Timestamp("2024-08-01")) & (model_frame["FlightDate"] < pd.Timestamp("2025-06-01"))].copy()
    test = model_frame[(model_frame["FlightDate"] >= pd.Timestamp("2025-06-01")) & (model_frame["FlightDate"] <= pd.Timestamp("2025-08-31"))].copy()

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
        dataset_name="strict_fm15_rows",
        train_frame=train_sample,
        test_frame=test_sample,
        features=features,
        categorical=categorical,
        numeric=numeric,
        pr_curve_path=FIGURES_DIR / "precision_recall_curve.png",
    )
    result.metrics.to_parquet(FULL_YEAR_DIR / "reports" / "baseline_model_metrics.parquet", index=False)
    result.threshold_metrics.to_parquet(FULL_YEAR_DIR / "reports" / "logistic_threshold_metrics.parquet", index=False)
    return result.metrics, result.threshold_metrics, result.best_model_name, result.importance


def plot_feature_importance(importance: pd.Series) -> None:
    top = importance.sort_values(ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.index.tolist(), top.values, color="#6a5a98")
    ax.set_title("Strict FM-15: Top 10 Feature Importances")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.25)
    save_plot(fig, FIGURES_DIR / "top_feature_importances.png")


def build_markdown_summary(summary: pd.DataFrame, metrics: pd.DataFrame, threshold_metrics: pd.DataFrame, best_model_name: str, strict_subset: pd.DataFrame) -> None:
    path = FULL_YEAR_DIR / "reports" / "fm15_full_year_summary.md"
    full = summary.loc[summary["dataset"] == "full_year_modeling"].iloc[0]
    strict = summary.loc[summary["dataset"] == "strict_fm15_rows"].iloc[0]
    logistic_row = metrics.loc[metrics["model"] == "logistic_regression_balanced"].iloc[0]
    lines = [
        "# FM-15 Full-Year Summary",
        "",
        "## Dataset Construction",
        "- Flight data covers August 1, 2024 through August 31, 2025 using official BTS data.",
        "- Weather data reuses the local 2025 processed weather plus newly downloaded 2024 NOAA hourly data.",
        "- Weather was filtered to FM-15 only before the final modeling rebuild.",
        "",
        "## Coverage",
        f"- Full-year modeling rows: {int(full['rows']):,}",
        f"- Strict FM-15 rows: {int(strict['rows']):,}",
        f"- Full-year weather join rate: {full['weather_join_rate']:.2%}",
        f"- Strict FM-15 weather join rate: {strict['weather_join_rate']:.2%}",
        f"- Strict subset date range: {strict['date_start']} through {strict['date_end']}",
        "",
        "## Validation Summary",
        summary.to_markdown(index=False),
        "",
        "## Baseline Models",
        metrics.to_markdown(index=False),
        "",
        "## Balanced Logistic Threshold Sweep",
        threshold_metrics[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]].to_markdown(index=False),
        "",
        "## Findings",
        f"- Best strict FM-15 baseline model: `{best_model_name}`.",
        f"- Balanced logistic best threshold by F1: {float(logistic_row['threshold']):.2f}.",
        f"- Balanced logistic ROC-AUC: {float(logistic_row['roc_auc']):.4f}.",
        f"- Balanced logistic PR-AUC: {float(logistic_row['pr_auc']):.4f}.",
        f"- Strict subset delay rate: {strict['delay_rate']:.2%}.",
        f"- Strict subset top airports: {strict['top_10_airports']}.",
        "",
        "## Figures",
        "- `reports/figures/delay_rate_by_hour.png`",
        "- `reports/figures/delay_propagation.png`",
        "- `reports/figures/delay_vs_precipitation_bucket.png`",
        "- `reports/figures/weather_completeness_comparison.png`",
        "- `reports/figures/top_feature_importances.png`",
        "- `reports/figures/precision_recall_curve.png`",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved %s", path)


def main() -> None:
    configure_logging()
    ensure_dirs()

    config = build_2024_config()
    flights_2024, _ = download_and_prepare_bts(config)
    flights_2025, weather_2025 = load_existing_2025_inputs()
    combined_flights = combine_flights(flights_2024, flights_2025)

    mapping = map_airports_to_stations(combined_flights, config)
    flights_2024_only = combined_flights[(combined_flights["FlightDate"] >= pd.Timestamp("2024-08-01")) & (combined_flights["FlightDate"] <= pd.Timestamp("2024-12-31"))].copy()
    mapping_2024 = filter_mapping_for_flights(mapping, flights_2024_only)
    weather_2024, mapping = download_and_prepare_noaa(flights_2024_only, mapping_2024, config)
    weather = combine_weather(weather_2024, weather_2025)

    modeling = build_modeling_dataset(combined_flights, weather, mapping, config)
    build_quality_report(combined_flights, mapping, weather, modeling, config)
    airport_subset, strict_subset = build_fm15_subsets(modeling)
    summary = build_validation_summary(modeling, airport_subset, strict_subset)

    plot_delay_by_hour(strict_subset)
    plot_delay_propagation(strict_subset)
    plot_precip_buckets(strict_subset)
    plot_weather_completeness(summary)

    metrics, threshold_metrics, best_model_name, importance = fit_models(strict_subset)
    plot_feature_importance(importance)
    build_markdown_summary(summary, metrics, threshold_metrics, best_model_name, strict_subset)
    LOGGER.info("FM-15 full-year build complete")


if __name__ == "__main__":
    main()
