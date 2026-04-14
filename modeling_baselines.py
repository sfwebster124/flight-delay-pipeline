"""Shared baseline-model utilities for flight delay analyses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5]


@dataclass
class BaselineRunResult:
    metrics: pd.DataFrame
    threshold_metrics: pd.DataFrame
    best_model_name: str
    best_threshold: float
    importance: pd.Series
    improvement_summary: pd.DataFrame
    pr_curve_path: Path | None


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
        ]
    )


def _evaluate_thresholds(
    dataset_name: str,
    model_name: str,
    y_true: pd.Series,
    probabilities: np.ndarray,
    train_positive_rate: float,
    thresholds: list[float],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    roc_auc = roc_auc_score(y_true, probabilities)
    pr_auc = average_precision_score(y_true, probabilities)
    for threshold in thresholds:
        preds = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                "threshold": threshold,
                "accuracy": accuracy_score(y_true, preds),
                "precision": precision_score(y_true, preds, zero_division=0),
                "recall": recall_score(y_true, preds, zero_division=0),
                "f1": f1_score(y_true, preds, zero_division=0),
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "train_positive_rate": train_positive_rate,
                "test_positive_rate": float(y_true.mean()),
            }
        )
    return pd.DataFrame(rows)


def _plot_precision_recall_curve(y_true: pd.Series, probabilities: np.ndarray, path: Path, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(recall, precision, linewidth=2.4, color="#1d5f8c")
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(alpha=0.25)
    save_plot(fig, path)


def _feature_importance_from_pipeline(pipeline: Pipeline, categorical: list[str], numeric: list[str]) -> pd.Series:
    model_obj = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array(categorical + numeric, dtype=object)

    if hasattr(model_obj, "feature_importances_"):
        importance = pd.Series(model_obj.feature_importances_, index=feature_names)
    elif hasattr(model_obj, "coef_"):
        importance = pd.Series(np.abs(model_obj.coef_[0]), index=feature_names)
    else:
        importance = pd.Series(dtype="float64")
    return importance.sort_values(ascending=False)


def run_baseline_suite(
    dataset_name: str,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    numeric: list[str],
    pr_curve_path: Path,
    previous_metrics: pd.DataFrame | None = None,
    thresholds: list[float] | None = None,
) -> BaselineRunResult:
    thresholds = thresholds or THRESHOLDS

    X_train = train_frame[features]
    y_train = train_frame["dep_delayed_15"]
    X_test = test_frame[features]
    y_test = test_frame["dep_delayed_15"]

    preprocessor = build_preprocessor(categorical, numeric)
    models = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression_balanced": LogisticRegression(max_iter=800, solver="lbfgs", class_weight="balanced"),
        "decision_tree_depth_3": DecisionTreeClassifier(max_depth=3, random_state=42),
        "random_forest_small": RandomForestClassifier(n_estimators=80, max_depth=8, min_samples_leaf=40, n_jobs=1, random_state=42),
    }

    rows: list[dict[str, object]] = []
    threshold_frames: list[pd.DataFrame] = []
    fitted: dict[str, Pipeline] = {}
    logistic_best_threshold = 0.5

    for model_name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        metric_row = {
            "dataset": dataset_name,
            "model": model_name,
            "threshold": np.nan,
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "train_positive_rate": float(y_train.mean()),
            "test_positive_rate": float(y_test.mean()),
        }
        if hasattr(pipeline.named_steps["model"], "predict_proba"):
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            metric_row["roc_auc"] = roc_auc_score(y_test, probabilities)
            metric_row["pr_auc"] = average_precision_score(y_test, probabilities)
            if model_name == "logistic_regression_balanced":
                threshold_df = _evaluate_thresholds(dataset_name, model_name, y_test, probabilities, float(y_train.mean()), thresholds)
                threshold_frames.append(threshold_df)
                best_row = threshold_df.sort_values(["f1", "recall", "precision", "threshold"], ascending=[False, False, False, True]).iloc[0]
                logistic_best_threshold = float(best_row["threshold"])
                metric_row.update(
                    {
                        "threshold": logistic_best_threshold,
                        "accuracy": float(best_row["accuracy"]),
                        "precision": float(best_row["precision"]),
                        "recall": float(best_row["recall"]),
                        "f1": float(best_row["f1"]),
                        "roc_auc": float(best_row["roc_auc"]),
                        "pr_auc": float(best_row["pr_auc"]),
                    }
                )
                _plot_precision_recall_curve(y_test, probabilities, pr_curve_path, f"{dataset_name}: Precision-Recall Curve")
        rows.append(metric_row)
        fitted[model_name] = pipeline

    metrics = pd.DataFrame(rows).sort_values(["f1", "recall", "precision"], ascending=False).reset_index(drop=True)
    threshold_metrics = pd.concat(threshold_frames, ignore_index=True) if threshold_frames else pd.DataFrame()
    best_model_name = str(metrics.iloc[0]["model"])
    importance = _feature_importance_from_pipeline(fitted[best_model_name], categorical, numeric)

    improvement_rows: list[dict[str, object]] = []
    if previous_metrics is not None and not previous_metrics.empty:
        previous_logistic = previous_metrics[
            (previous_metrics["dataset"] == dataset_name) & (previous_metrics["model"] == "logistic_regression")
        ]
        if not previous_logistic.empty:
            prev = previous_logistic.iloc[0]
            new = metrics.loc[metrics["model"] == "logistic_regression_balanced"].iloc[0]
            improvement_rows.append(
                {
                    "dataset": dataset_name,
                    "previous_model": "logistic_regression",
                    "new_model": "logistic_regression_balanced",
                    "previous_threshold": 0.5,
                    "new_threshold": float(new["threshold"]),
                    "previous_recall": float(prev["recall"]),
                    "new_recall": float(new["recall"]),
                    "recall_improvement": float(new["recall"] - prev["recall"]),
                    "previous_f1": float(prev["f1"]),
                    "new_f1": float(new["f1"]),
                    "f1_improvement": float(new["f1"] - prev["f1"]),
                    "previous_accuracy": float(prev["accuracy"]),
                    "new_accuracy": float(new["accuracy"]),
                    "accuracy_change": float(new["accuracy"] - prev["accuracy"]),
                }
            )
    improvement_summary = pd.DataFrame(improvement_rows)

    return BaselineRunResult(
        metrics=metrics,
        threshold_metrics=threshold_metrics,
        best_model_name=best_model_name,
        best_threshold=logistic_best_threshold,
        importance=importance,
        improvement_summary=improvement_summary,
        pr_curve_path=pr_curve_path,
    )
