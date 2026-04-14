"""Proposal-focused EDA and baseline models for the flight delay project."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


LOGGER = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "reports" / "proposal"
FIGURES_DIR = OUTPUT_DIR / "figures"


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_analysis_frame() -> pd.DataFrame:
    columns = [
        "FlightDate",
        "Reporting_Airline",
        "Origin",
        "Dest",
        "scheduled_departure_hour_local",
        "day_of_week",
        "month",
        "Distance",
        "dep_delay_minutes",
        "dep_delayed_15",
        "origin_hourly_avg_dep_delay_prior",
        "carrier_route_avg_dep_delay_prior",
        "origin_hourly_congestion_proxy_prior",
        "origin_temp_c",
        "origin_wind_speed_mps",
        "origin_visibility_m",
        "origin_precip_mm",
        "origin_humidity_pct",
        "origin_ceiling_m",
        "sched_dep_utc",
    ]
    path = BASE_DIR / "processed" / "modeling_dataset.parquet"
    LOGGER.info("Loading proposal analysis columns from %s", path)
    frame = pd.read_parquet(path, columns=columns)
    frame["FlightDate"] = pd.to_datetime(frame["FlightDate"], errors="coerce")
    frame["sched_dep_utc"] = pd.to_datetime(frame["sched_dep_utc"], utc=True, errors="coerce")
    frame["dep_delayed_15"] = pd.to_numeric(frame["dep_delayed_15"], errors="coerce")
    frame["dep_delay_minutes"] = pd.to_numeric(frame["dep_delay_minutes"], errors="coerce")
    return frame


def filter_to_airports_with_weather(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    coverage = (
        frame.groupby("Origin", dropna=False)
        .agg(
            flights=("Origin", "size"),
            weather_join_rate=("origin_temp_c", lambda s: s.notna().mean()),
        )
        .reset_index()
    )
    eligible_airports = coverage.loc[coverage["weather_join_rate"] > 0, "Origin"]
    filtered = frame[frame["Origin"].isin(eligible_airports)].copy()
    LOGGER.info(
        "Filtered proposal analysis to %s airports with joined weather data (%s flights retained).",
        len(eligible_airports),
        f"{len(filtered):,}",
    )
    coverage.to_parquet(OUTPUT_DIR / "airport_weather_coverage.parquet", index=False)
    return filtered, coverage


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", path)


def add_previous_hour_origin_delay(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame[["Origin", "sched_dep_utc", "dep_delay_minutes", "dep_delayed_15"]].copy()
    work = work.dropna(subset=["Origin", "sched_dep_utc"]).sort_values("sched_dep_utc")
    work["dep_hour"] = work["sched_dep_utc"].dt.floor("h")
    hourly = (
        work.groupby(["Origin", "dep_hour"], as_index=False)
        .agg(origin_hour_avg_delay=("dep_delay_minutes", "mean"))
        .sort_values(["Origin", "dep_hour"])
    )
    hourly["prev_hour_origin_avg_delay"] = hourly.groupby("Origin", dropna=False)["origin_hour_avg_delay"].shift(1)
    merged = work.merge(hourly[["Origin", "dep_hour", "prev_hour_origin_avg_delay"]], on=["Origin", "dep_hour"], how="left")
    frame = frame.merge(merged[["Origin", "sched_dep_utc", "prev_hour_origin_avg_delay"]], on=["Origin", "sched_dep_utc"], how="left")
    return frame


def hour_of_day_plot(frame: pd.DataFrame) -> tuple[Path, dict[str, float]]:
    hourly = (
        frame.groupby("scheduled_departure_hour_local", dropna=False)["dep_delayed_15"]
        .mean()
        .dropna()
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hourly.index, hourly.values, marker="o", linewidth=2.4, color="#1d5f8c")
    ax.set_title("Delay Rate vs Hour of Day")
    ax.set_xlabel("Scheduled Departure Hour")
    ax.set_ylabel("Departure Delay Rate")
    ax.set_xticks(hourly.index.tolist())
    ax.grid(alpha=0.25)
    path = FIGURES_DIR / "delay_rate_vs_hour_of_day.png"
    save_plot(fig, path)

    morning = frame.loc[frame["scheduled_departure_hour_local"].between(5, 11, inclusive="both"), "dep_delayed_15"].mean()
    afternoon = frame.loc[frame["scheduled_departure_hour_local"].between(12, 17, inclusive="both"), "dep_delayed_15"].mean()
    evening = frame.loc[frame["scheduled_departure_hour_local"].between(18, 23, inclusive="both"), "dep_delayed_15"].mean()
    increase_pct = ((evening - morning) / morning) * 100 if pd.notna(morning) and morning > 0 else np.nan
    stats = {
        "morning_delay_rate": float(morning),
        "afternoon_delay_rate": float(afternoon),
        "evening_delay_rate": float(evening),
        "morning_to_evening_increase_pct": float(increase_pct),
    }
    return path, stats


def propagation_plot(frame: pd.DataFrame) -> tuple[Path, dict[str, float]]:
    work = frame[["prev_hour_origin_avg_delay", "dep_delayed_15"]].dropna().copy()
    bins = [-np.inf, 0, 15, 30, 45, 60, np.inf]
    labels = ["<=0", "0-15", "15-30", "30-45", "45-60", "60+"]
    work["prev_hour_bucket"] = pd.cut(work["prev_hour_origin_avg_delay"], bins=bins, labels=labels)
    summary = work.groupby("prev_hour_bucket", observed=False)["dep_delayed_15"].mean().reindex(labels)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(summary.index.astype(str), summary.values, marker="o", linewidth=2.4, color="#b14d2b")
    ax.set_title("Delay Probability vs Previous-Hour Origin Airport Delay")
    ax.set_xlabel("Previous-Hour Average Delay at Origin (minutes)")
    ax.set_ylabel("Departure Delay Rate")
    ax.grid(alpha=0.25)
    path = FIGURES_DIR / "delay_probability_vs_previous_hour_origin_delay.png"
    save_plot(fig, path)

    low = work.loc[work["prev_hour_origin_avg_delay"] <= 15, "dep_delayed_15"].mean()
    high = work.loc[work["prev_hour_origin_avg_delay"] > 30, "dep_delayed_15"].mean()
    stats = {
        "low_prev_hour_delay_rate": float(low),
        "high_prev_hour_delay_rate": float(high),
    }
    return path, stats


def weather_plot(frame: pd.DataFrame) -> tuple[Path, dict[str, float]]:
    work = frame[["origin_precip_mm", "dep_delayed_15"]].copy()
    work["precip_bucket"] = pd.cut(
        work["origin_precip_mm"].fillna(0),
        bins=[-0.001, 0, 2.5, np.inf],
        labels=["0", "light", "heavy"],
    )
    summary = work.groupby("precip_bucket", observed=False)["dep_delayed_15"].mean().reindex(["0", "light", "heavy"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary.index.astype(str), summary.values, color=["#5a8f29", "#d8a31a", "#a52c2c"])
    ax.set_title("Delay Rate vs Precipitation Bucket")
    ax.set_xlabel("Origin Precipitation Bucket")
    ax.set_ylabel("Departure Delay Rate")
    ax.grid(axis="y", alpha=0.25)
    path = FIGURES_DIR / "delay_rate_vs_precipitation_bucket.png"
    save_plot(fig, path)

    good = work.loc[work["origin_precip_mm"].fillna(0) == 0, "dep_delayed_15"].mean()
    bad = work.loc[work["origin_precip_mm"].fillna(0) > 0, "dep_delayed_15"].mean()
    stats = {
        "good_weather_delay_rate": float(good),
        "bad_weather_delay_rate": float(bad),
        "precip_increase_pct_points": float((bad - good) * 100),
    }
    return path, stats


def feature_importance_plot(feature_importance: pd.Series) -> Path:
    top = feature_importance.sort_values(ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.index.tolist(), top.values, color="#5c4b8a")
    ax.set_title("Top 10 Feature Importances")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.25)
    path = FIGURES_DIR / "top_10_feature_importances.png"
    save_plot(fig, path)
    return path


def build_summary_table(frame: pd.DataFrame, hour_stats: dict[str, float], weather_stats: dict[str, float]) -> pd.DataFrame:
    overall = frame["dep_delayed_15"].mean()
    airline = frame.groupby("Reporting_Airline", dropna=False)["dep_delayed_15"].mean().sort_values(ascending=False).head(5)
    airport = frame.groupby("Origin", dropna=False)["dep_delayed_15"].mean().sort_values(ascending=False).head(5)

    rows = [{"metric": "Overall delay rate", "value": f"{overall:.2%}"}]
    rows.extend({"metric": f"Airline {idx}", "value": f"{val:.2%}"} for idx, val in airline.items())
    rows.extend({"metric": f"Airport {idx}", "value": f"{val:.2%}"} for idx, val in airport.items())
    rows.extend(
        [
            {"metric": "Morning delay rate (5-11)", "value": f"{hour_stats['morning_delay_rate']:.2%}"},
            {"metric": "Evening delay rate (18-23)", "value": f"{hour_stats['evening_delay_rate']:.2%}"},
            {"metric": "Good weather delay rate", "value": f"{weather_stats['good_weather_delay_rate']:.2%}"},
            {"metric": "Bad weather delay rate", "value": f"{weather_stats['bad_weather_delay_rate']:.2%}"},
        ]
    )
    summary = pd.DataFrame(rows)
    summary.to_parquet(OUTPUT_DIR / "summary_table.parquet", index=False)
    return summary


def build_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    model = frame[
        [
            "FlightDate",
            "dep_delayed_15",
            "Reporting_Airline",
            "Origin",
            "Dest",
            "scheduled_departure_hour_local",
            "day_of_week",
            "month",
            "Distance",
            "origin_hourly_avg_dep_delay_prior",
            "carrier_route_avg_dep_delay_prior",
            "origin_hourly_congestion_proxy_prior",
            "prev_hour_origin_avg_delay",
            "origin_temp_c",
            "origin_visibility_m",
            "origin_precip_mm",
            "origin_wind_speed_mps",
            "origin_humidity_pct",
            "origin_ceiling_m",
        ]
    ].copy()
    model = model.dropna(subset=["FlightDate", "dep_delayed_15"])
    model["dep_delayed_15"] = model["dep_delayed_15"].astype(int)
    return model


def fit_and_score_models(frame: pd.DataFrame) -> tuple[pd.DataFrame, str, pd.Series, dict[str, float]]:
    train = frame[frame["FlightDate"] < pd.Timestamp("2025-11-01")].copy()
    test = frame[frame["FlightDate"] >= pd.Timestamp("2025-11-01")].copy()

    train_sample = train.sample(n=min(len(train), 400_000), random_state=42)
    test_sample = test.sample(n=min(len(test), 150_000), random_state=42)

    features = [
        "Reporting_Airline",
        "Origin",
        "Dest",
        "scheduled_departure_hour_local",
        "day_of_week",
        "month",
        "Distance",
        "origin_hourly_avg_dep_delay_prior",
        "carrier_route_avg_dep_delay_prior",
        "origin_hourly_congestion_proxy_prior",
        "prev_hour_origin_avg_delay",
        "origin_temp_c",
        "origin_visibility_m",
        "origin_precip_mm",
        "origin_wind_speed_mps",
        "origin_humidity_pct",
        "origin_ceiling_m",
    ]
    categorical = ["Reporting_Airline", "Origin", "Dest"]
    numeric = [column for column in features if column not in categorical]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), categorical),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ]
    )

    models = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=600, solver="lbfgs"),
        "decision_tree_depth_3": DecisionTreeClassifier(max_depth=3, random_state=42),
        "random_forest_small": RandomForestClassifier(
            n_estimators=80,
            max_depth=8,
            min_samples_leaf=40,
            n_jobs=1,
            random_state=42,
        ),
    }

    X_train = train_sample[features]
    y_train = train_sample["dep_delayed_15"]
    X_test = test_sample[features]
    y_test = test_sample["dep_delayed_15"]

    metrics_rows: list[dict[str, object]] = []
    trained_models: dict[str, Pipeline] = {}
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics_rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
            }
        )
        trained_models[name] = pipeline

    metrics = pd.DataFrame(metrics_rows).sort_values("f1", ascending=False).reset_index(drop=True)
    best_model_name = metrics.iloc[0]["model"]
    best_pipeline = trained_models[best_model_name]

    feature_names = categorical + numeric
    model_obj = best_pipeline.named_steps["model"]
    if hasattr(model_obj, "feature_importances_"):
        importance = pd.Series(model_obj.feature_importances_, index=feature_names)
    elif hasattr(model_obj, "coef_"):
        importance = pd.Series(np.abs(model_obj.coef_[0]), index=feature_names)
    else:
        importance = pd.Series(dtype="float64")

    class_balance = {
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
    }

    metrics.to_parquet(OUTPUT_DIR / "baseline_model_metrics.parquet", index=False)
    return metrics, best_model_name, importance, class_balance


def build_insight_block(hour_stats: dict[str, float], propagation_stats: dict[str, float], weather_stats: dict[str, float], best_model_name: str, importance: pd.Series) -> list[str]:
    strongest_predictor = importance.sort_values(ascending=False).index[0] if not importance.empty else "n/a"
    return [
        f"Biggest driver of delays: delay risk rises sharply through the day, with evening delay rate {hour_stats['morning_to_evening_increase_pct']:.1f}% higher than morning.",
        f"Most surprising finding: when the previous hour at an origin airport is already running hot, delay rate jumps from {propagation_stats['low_prev_hour_delay_rate']:.2%} to {propagation_stats['high_prev_hour_delay_rate']:.2%}.",
        f"Strongest predictor: `{strongest_predictor}` in the best baseline model (`{best_model_name}`).",
    ]


def build_markdown_report(
    hour_plot: Path,
    propagation_plot_path: Path,
    weather_plot_path: Path,
    importance_plot_path: Path,
    hour_stats: dict[str, float],
    propagation_stats: dict[str, float],
    weather_stats: dict[str, float],
    summary_table: pd.DataFrame,
    model_metrics: pd.DataFrame,
    class_balance: dict[str, float],
    best_model_name: str,
    insight_block: list[str],
) -> Path:
    report_path = OUTPUT_DIR / "proposal_summary.md"
    lines = [
        "# Proposal EDA and Baseline Models",
        "",
        "## 1. Delay Rate vs Hour of Day",
        f"![Delay Rate vs Hour of Day]({hour_plot.relative_to(BASE_DIR).as_posix()})",
        "",
        f"Interpretation: delay rate builds through the day. Morning (5-11) = {hour_stats['morning_delay_rate']:.2%}, afternoon (12-17) = {hour_stats['afternoon_delay_rate']:.2%}, evening (18-23) = {hour_stats['evening_delay_rate']:.2%}.",
        f"Morning to evening increase: {hour_stats['morning_to_evening_increase_pct']:.1f}%.",
        "",
        "## 2. Delay Propagation",
        f"![Delay Propagation]({propagation_plot_path.relative_to(BASE_DIR).as_posix()})",
        "",
        f"Interpretation: delays cascade. Delay rate is {propagation_stats['low_prev_hour_delay_rate']:.2%} when the prior-hour airport delay is low (<=15 min) versus {propagation_stats['high_prev_hour_delay_rate']:.2%} when it is high (>30 min).",
        "",
        "## 3. Weather Impact",
        f"![Weather Impact]({weather_plot_path.relative_to(BASE_DIR).as_posix()})",
        "",
        f"Interpretation: precipitation matters. Delay rate rises from {weather_stats['good_weather_delay_rate']:.2%} in dry conditions to {weather_stats['bad_weather_delay_rate']:.2%} when precipitation is present, a change of {weather_stats['precip_increase_pct_points']:.2f} percentage points.",
        "",
        "## 4. Summary Table",
        summary_table.to_markdown(index=False),
        "",
        "## 5. Baseline Models",
        f"Class balance: train positive rate = {class_balance['train_positive_rate']:.2%}, test positive rate = {class_balance['test_positive_rate']:.2%}.",
        "",
        model_metrics.to_markdown(index=False),
        "",
        "## 6. Feature Importance",
        f"Best model: `{best_model_name}`.",
        "",
        f"![Feature Importance]({importance_plot_path.relative_to(BASE_DIR).as_posix()})",
        "",
        "Interpretation: the top features show a mix of schedule timing, congestion/propagation, and weather.",
        "",
        "## 7. Insight Block",
    ]
    lines.extend([f"- {item}" for item in insight_block])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved proposal report %s", report_path)
    return report_path


def main() -> None:
    configure_logging()
    ensure_dirs()
    frame = load_analysis_frame()
    frame, coverage = filter_to_airports_with_weather(frame)
    frame = add_previous_hour_origin_delay(frame)

    hour_plot, hour_stats = hour_of_day_plot(frame)
    propagation_plot_path, propagation_stats = propagation_plot(frame)
    weather_plot_path, weather_stats = weather_plot(frame)
    summary_table = build_summary_table(frame, hour_stats, weather_stats)

    model_frame = build_model_frame(frame)
    model_metrics, best_model_name, importance, class_balance = fit_and_score_models(model_frame)
    importance_plot_path = feature_importance_plot(importance)
    insight_block = build_insight_block(hour_stats, propagation_stats, weather_stats, best_model_name, importance)

    build_markdown_report(
        hour_plot,
        propagation_plot_path,
        weather_plot_path,
        importance_plot_path,
        hour_stats,
        propagation_stats,
        weather_stats,
        summary_table,
        model_metrics,
        class_balance,
        best_model_name,
        insight_block,
    )


if __name__ == "__main__":
    main()
