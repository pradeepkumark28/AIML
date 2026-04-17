#!/usr/bin/env python3
"""Dependency-free rainfall modeling pipeline.

This script trains a two-stage model on the rainfall dataset:
1. Logistic regression predicts whether rainfall will be greater than zero.
2. Ridge regression predicts rainfall amount on a log1p scale.

It reports classification metrics (accuracy, precision, recall, F2) and
regression metrics (MAE, RMSE, R2), saves the trained model as JSON, and can
score future CSV files that have the same feature columns.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

import pandas as pd


TARGET = "rainfall_mm"
FEATURES = [
    "temperature_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_ms",
    "cloud_cover_pct",
    "altitude_m",
    "distance_to_sea_km",
    "latitude_deg",
    "solar_radiation",
    "evaporation_mm",
    "day_of_year",
    "rain_lag_1",
    "rain_lag_3",
    "rain_lag_7",
    "soil_moisture_pct",
    "monsoon_index",
    "el_nino_index",
    "climate_zone",
]

ARTIFACTS_ROOT = "artifacts"
VISUALIZATION_DIR = os.path.join(ARTIFACTS_ROOT, "visualizations")
CSV_EXPORT_DIR = os.path.join(ARTIFACTS_ROOT, "csv_exports")
REPORTS_DIR = os.path.join(ARTIFACTS_ROOT, "reports")


@dataclass
class SplitData:
    x_train: List[List[float]]
    y_train: List[float]
    x_val: List[List[float]]
    y_val: List[float]
    x_test: List[List[float]]
    y_test: List[float]


def load_dataset(path: str) -> Tuple[List[List[float]], List[float]]:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV file has no header row.")
        missing = [name for name in FEATURES + [TARGET] if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV file is missing required columns: {missing}")
        x_data: List[List[float]] = []
        y_data: List[float] = []
        for row in reader:
            x_data.append([float(row[name]) for name in FEATURES])
            y_data.append(float(row[TARGET]))
    return x_data, y_data


def split_dataset(
    x_data: Sequence[Sequence[float]],
    y_data: Sequence[float],
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> SplitData:
    indices = list(range(len(x_data)))
    random.Random(seed).shuffle(indices)
    train_end = int(len(indices) * train_ratio)
    val_end = train_end + int(len(indices) * val_ratio)

    def subset(idxs: Sequence[int]) -> Tuple[List[List[float]], List[float]]:
        return [list(x_data[i]) for i in idxs], [y_data[i] for i in idxs]

    x_train, y_train = subset(indices[:train_end])
    x_val, y_val = subset(indices[train_end:val_end])
    x_test, y_test = subset(indices[val_end:])
    return SplitData(x_train, y_train, x_val, y_val, x_test, y_test)


def fit_standardizer(x_train: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    means = []
    stds = []
    n_rows = len(x_train)
    n_cols = len(x_train[0])
    for col_idx in range(n_cols):
        values = [row[col_idx] for row in x_train]
        mean_value = sum(values) / n_rows
        variance = sum((value - mean_value) ** 2 for value in values) / n_rows
        std_value = math.sqrt(variance)
        means.append(mean_value)
        stds.append(std_value if std_value > 1e-12 else 1.0)
    return means, stds


def transform_standardizer(
    x_data: Sequence[Sequence[float]], means: Sequence[float], stds: Sequence[float]
) -> List[List[float]]:
    return [
        [(value - means[idx]) / stds[idx] for idx, value in enumerate(row)]
        for row in x_data
    ]


def add_intercept(x_data: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[1.0] + list(row) for row in x_data]


def sigmoid(value: float) -> float:
    if value >= 0:
        exp_value = math.exp(-value)
        return 1.0 / (1.0 + exp_value)
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def train_logistic_regression(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    learning_rate: float,
    epochs: int,
    l2_penalty: float,
) -> List[float]:
    weights = [0.0] * len(x_train[0])
    indices = list(range(len(x_train)))
    rng = random.Random(42)

    for _ in range(epochs):
        rng.shuffle(indices)
        for row_idx in indices:
            features = x_train[row_idx]
            target = y_train[row_idx]
            prediction = sigmoid(dot(weights, features))
            error = prediction - target
            for idx, value in enumerate(features):
                gradient = error * value
                if idx != 0:
                    gradient += l2_penalty * weights[idx]
                weights[idx] -= learning_rate * gradient
    return weights


def predict_logistic_probabilities(
    x_data: Sequence[Sequence[float]], weights: Sequence[float]
) -> List[float]:
    return [sigmoid(dot(weights, row)) for row in x_data]


def transpose(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    return [list(col) for col in zip(*matrix)]


def matmul(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> List[List[float]]:
    right_t = transpose(right)
    return [[dot(row, col) for col in right_t] for row in left]


def matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> List[float]:
    return [dot(row, vector) for row in matrix]


def invert_matrix(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    size = len(matrix)
    augmented = [list(row) + [1.0 if i == j else 0.0 for j in range(size)] for i, row in enumerate(matrix)]

    for col in range(size):
        pivot_row = max(range(col, size), key=lambda row_idx: abs(augmented[row_idx][col]))
        pivot_value = augmented[pivot_row][col]
        if abs(pivot_value) < 1e-12:
            raise ValueError("Matrix is singular and cannot be inverted.")
        if pivot_row != col:
            augmented[col], augmented[pivot_row] = augmented[pivot_row], augmented[col]

        pivot_value = augmented[col][col]
        for idx in range(2 * size):
            augmented[col][idx] /= pivot_value

        for row_idx in range(size):
            if row_idx == col:
                continue
            factor = augmented[row_idx][col]
            if factor == 0.0:
                continue
            for idx in range(2 * size):
                augmented[row_idx][idx] -= factor * augmented[col][idx]

    return [row[size:] for row in augmented]


def train_ridge_regression(
    x_train: Sequence[Sequence[float]], y_train: Sequence[float], l2_penalty: float
) -> List[float]:
    x_t = transpose(x_train)
    x_tx = matmul(x_t, x_train)
    for idx in range(1, len(x_tx)):
        x_tx[idx][idx] += l2_penalty
    x_ty = matvec(x_t, y_train)
    inverse = invert_matrix(x_tx)
    return matvec(inverse, x_ty)


def predict_ridge(
    x_data: Sequence[Sequence[float]], weights: Sequence[float]
) -> List[float]:
    return [dot(weights, row) for row in x_data]


def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def root_mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    mse = sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)
    return math.sqrt(mse)


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    mean_target = sum(y_true) / len(y_true)
    ss_total = sum((value - mean_target) ** 2 for value in y_true)
    ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y_true, y_pred))
    return 1.0 - (ss_res / ss_total if ss_total else 0.0)


def classification_metrics(
    y_true: Sequence[int], probabilities: Sequence[float], threshold: float
) -> Dict[str, float]:
    tp = fp = tn = fn = 0
    for actual, proba in zip(y_true, probabilities):
        predicted = 1 if proba >= threshold else 0
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 0 and predicted == 0:
            tn += 1
        else:
            fn += 1

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    beta_sq = 4.0
    f2 = (
        (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f2": f2,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def tune_logistic_model(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    x_val: Sequence[Sequence[float]],
    y_val: Sequence[int],
) -> Tuple[Dict[str, float], List[float], float, Dict[str, float]]:
    best_score = -1.0
    best_config: Dict[str, float] = {}
    best_weights: List[float] = []
    best_threshold = 0.5
    best_metrics: Dict[str, float] = {}

    tuning_train_x = list(x_train[:2500])
    tuning_train_y = list(y_train[:2500])

    for learning_rate in (0.01, 0.03):
        for epochs in (25, 50):
            for l2_penalty in (0.0, 0.01):
                weights = train_logistic_regression(
                    x_train=tuning_train_x,
                    y_train=tuning_train_y,
                    learning_rate=learning_rate,
                    epochs=epochs,
                    l2_penalty=l2_penalty,
                )
                probabilities = predict_logistic_probabilities(x_val, weights)
                for threshold in (0.20, 0.30, 0.40, 0.50):
                    metrics = classification_metrics(y_val, probabilities, threshold)
                    if metrics["f2"] > best_score:
                        best_score = metrics["f2"]
                        best_config = {
                            "learning_rate": learning_rate,
                            "epochs": float(epochs),
                            "l2_penalty": l2_penalty,
                        }
                        best_weights = weights
                        best_threshold = threshold
                        best_metrics = metrics
    return best_config, best_weights, best_threshold, best_metrics


def tune_ridge_model(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[float],
    x_val: Sequence[Sequence[float]],
    y_val: Sequence[float],
) -> Tuple[float, List[float], Dict[str, float]]:
    best_rmse = float("inf")
    best_penalty = 0.0
    best_weights: List[float] = []
    best_metrics: Dict[str, float] = {}

    for l2_penalty in (0.0, 0.01, 0.1, 1.0, 5.0, 10.0):
        weights = train_ridge_regression(x_train, y_train, l2_penalty)
        predictions = predict_ridge(x_val, weights)
        predictions = [max(0.0, math.expm1(pred)) for pred in predictions]
        metrics = {
            "mae": mean_absolute_error(y_val, predictions),
            "rmse": root_mean_squared_error(y_val, predictions),
            "r2": r2_score(y_val, predictions),
        }
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_penalty = l2_penalty
            best_weights = weights
            best_metrics = metrics
    return best_penalty, best_weights, best_metrics


def combine_train_and_val(split_data: SplitData) -> Tuple[List[List[float]], List[float]]:
    x_combined = split_data.x_train + split_data.x_val
    y_combined = split_data.y_train + split_data.y_val
    return x_combined, y_combined


def dataset_summary(y_values: Sequence[float]) -> Dict[str, float]:
    zero_count = sum(1 for value in y_values if value == 0.0)
    return {
        "rows": float(len(y_values)),
        "mean_rainfall_mm": sum(y_values) / len(y_values),
        "max_rainfall_mm": max(y_values),
        "zero_rain_fraction": zero_count / len(y_values),
    }


def ensure_artifact_dirs() -> None:
    for path in (ARTIFACTS_ROOT, VISUALIZATION_DIR, CSV_EXPORT_DIR, REPORTS_DIR):
        os.makedirs(path, exist_ok=True)


def save_plot(filename: str) -> None:
    if plt is None:
        print(f"  ⚠️  matplotlib not available; skipping plot {filename}")
        return
    path = os.path.join(VISUALIZATION_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=plt.gcf().get_facecolor())
    plt.close("all")
    print(f"  📊 {path}")


def rain_bucket_label(value: float) -> str:
    if value <= 0.0:
        return "no_rain"
    if value <= 5.0:
        return "drizzle_0_5"
    if value <= 20.0:
        return "light_5_20"
    if value <= 50.0:
        return "moderate_20_50"
    return "heavy_50plus"


def build_full_prediction_frame(
    x_data: Sequence[Sequence[float]],
    y_data: Sequence[float],
    model: Dict[str, object],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    predictions = score_rows(model, x_data)
    for features, actual, pred in zip(x_data, y_data, predictions):
        row = {name: value for name, value in zip(FEATURES, features)}
        row[TARGET] = actual
        row["actual_rain_day"] = 1.0 if actual > 0.0 else 0.0
        row["predicted_rain_probability"] = round(pred["rain_probability"], 6)
        row["predicted_rainfall_mm"] = round(pred["predicted_rainfall_mm"], 4)
        row["predicted_rain_day"] = pred["predicted_rain_day"]
        row["actual_bucket"] = rain_bucket_label(actual)
        row["predicted_bucket"] = rain_bucket_label(pred["predicted_rainfall_mm"])
        if row["actual_rain_day"] == 1.0 and row["predicted_rain_day"] == 1.0:
            row["category"] = "True Positive"
        elif row["actual_rain_day"] == 0.0 and row["predicted_rain_day"] == 0.0:
            row["category"] = "True Negative"
        elif row["actual_rain_day"] == 1.0 and row["predicted_rain_day"] == 0.0:
            row["category"] = "False Negative"
        else:
            row["category"] = "False Positive"
        rows.append(row)
    return pd.DataFrame(rows)


def export_prediction_csvs(df_full: pd.DataFrame) -> None:
    full_path = os.path.join(CSV_EXPORT_DIR, "full_dataset_actual_vs_predicted.csv")
    df_full.to_csv(full_path, index=False)
    print(f"  ✅ {full_path}")

    pd.DataFrame(df_full["category"].value_counts(normalize=False)).reset_index().rename(
        columns={"index": "category", "category": "count"}
    ).to_csv(os.path.join(CSV_EXPORT_DIR, "classification_category_counts.csv"), index=False)
    print(f"  ✅ {os.path.join(CSV_EXPORT_DIR, 'classification_category_counts.csv')}")

    df_full[df_full["predicted_rain_day"] == 1.0].to_csv(
        os.path.join(CSV_EXPORT_DIR, "predicted_rain_days.csv"), index=False
    )
    df_full[df_full["predicted_rain_day"] == 0.0].to_csv(
        os.path.join(CSV_EXPORT_DIR, "predicted_no_rain_days.csv"), index=False
    )
    print(f"  ✅ {os.path.join(CSV_EXPORT_DIR, 'predicted_rain_days.csv')}  |  {os.path.join(CSV_EXPORT_DIR, 'predicted_no_rain_days.csv')}")

    for bucket, bucket_df in df_full.groupby("actual_bucket", observed=True):
        path = os.path.join(CSV_EXPORT_DIR, f"bucket_actual_{bucket}.csv")
        bucket_df.to_csv(path, index=False)
        print(f"  ✅ {path}")

    for bucket, bucket_df in df_full.groupby("predicted_bucket", observed=True):
        path = os.path.join(CSV_EXPORT_DIR, f"bucket_predicted_{bucket}.csv")
        bucket_df.to_csv(path, index=False)
        print(f"  ✅ {path}")


def export_visualizations(df_full: pd.DataFrame) -> None:
    if plt is None:
        print("  ⚠️  Skipping visualizations because matplotlib is unavailable.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        df_full["predicted_rainfall_mm"],
        df_full[TARGET],
        alpha=0.35,
        s=12,
        c=df_full["predicted_rainfall_mm"],
        cmap="viridis",
        edgecolors="none",
    )
    ax.plot([0, df_full[TARGET].max()], [0, df_full[TARGET].max()], color="red", linestyle="--")
    ax.set_title("Actual vs Predicted Rainfall")
    ax.set_xlabel("Predicted Rainfall (mm)")
    ax.set_ylabel("Actual Rainfall (mm)")
    save_plot("actual_vs_predicted_scatter.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    df_full["predicted_rainfall_mm"].hist(bins=50, alpha=0.6, label="Predicted", color="tab:blue", ax=ax)
    df_full[TARGET].hist(bins=50, alpha=0.45, label="Actual", color="tab:orange", ax=ax)
    ax.set_title("Actual vs Predicted Rainfall Distribution")
    ax.set_xlabel("Rainfall (mm)")
    ax.set_ylabel("Count")
    ax.legend()
    save_plot("actual_vs_predicted_histogram.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    df_full.groupby("category").size().plot(kind="bar", color=["#4CAF50", "#2196F3", "#FFC107", "#F44336"], ax=ax)
    ax.set_title("Prediction Category Counts")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    save_plot("prediction_category_counts.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    df_full["predicted_rain_probability"].hist(bins=50, alpha=0.85, color="tab:cyan", ax=ax)
    ax.set_title("Predicted Rain Probability Distribution")
    ax.set_xlabel("Rain Probability")
    ax.set_ylabel("Count")
    save_plot("predicted_probability_distribution.png")


def write_methods_report(model_bundle: Dict[str, object], metrics_bundle: Dict[str, object]) -> None:
    lines = [
        "# Rainfall Model Methods & Algorithms",
        "",
        f"Generated: {pd.Timestamp.now()}",
        "",
        "## Model Structure",
        "",
        "- **Classification stage**: Logistic Regression predicts `rainfall_mm > 0`.",
        "- **Regression stage**: Ridge Regression predicts rain amount on `log1p(rainfall_mm)`.",
        "- **Standardization**: z-score scaling with training set mean and std.",
        "- **Target transform**: `log1p` is used to reduce skew and improve regression fit.",
        "",
        "## Algorithms Used",
        "",
        "- `Logistic Regression` — linear classification with L2 regularization.",
        "- `Ridge Regression` — linear regression with L2 penalty for regularisation.",
        "- `train_test_split` — data splitting for validation and test evaluation.",
        "",
        "## Hyperparameters",
        "",
        f"- Logistic learning rate: `{model_bundle['logistic']['hyperparameters']['learning_rate']}`",
        f"- Logistic epochs: `{model_bundle['logistic']['hyperparameters']['epochs']}`",
        f"- Logistic L2 penalty: `{model_bundle['logistic']['hyperparameters']['l2_penalty']}`",
        f"- Ridge penalty: `{model_bundle['ridge']['l2_penalty']}`",
        "",
        "## Exported Outputs",
        "",
        f"- Visualizations: `{VISUALIZATION_DIR}`",
        f"- CSV exports: `{CSV_EXPORT_DIR}`",
        f"- Reports: `{REPORTS_DIR}`",
        "",
        "## Evaluation Metrics",
        "",
        f"- Test classification F2: `{metrics_bundle['test_metrics']['classification']['f2']}`",
        f"- Test regression MAE: `{metrics_bundle['test_metrics']['regression']['mae']}`",
        f"- Test regression RMSE: `{metrics_bundle['test_metrics']['regression']['rmse']}`",
        f"- Test regression R2: `{metrics_bundle['test_metrics']['regression']['r2']}`",
    ]
    path = os.path.join(REPORTS_DIR, "methods_and_algorithms.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"  ✅ {path}")


def export_model_artifacts(
    x_data: Sequence[Sequence[float]],
    y_data: Sequence[float],
    model_bundle: Dict[str, object],
    metrics_bundle: Dict[str, object],
) -> None:
    ensure_artifact_dirs()
    df_full = build_full_prediction_frame(x_data, y_data, model_bundle)
    export_prediction_csvs(df_full)
    export_visualizations(df_full)
    write_methods_report(model_bundle, metrics_bundle)


def train_pipeline(data_path: str, model_out: str, metrics_out: str) -> Dict[str, object]:
    x_data, y_data = load_dataset(data_path)
    split_data = split_dataset(x_data, y_data)

    means, stds = fit_standardizer(split_data.x_train)
    x_train = add_intercept(transform_standardizer(split_data.x_train, means, stds))
    x_val = add_intercept(transform_standardizer(split_data.x_val, means, stds))
    x_test = add_intercept(transform_standardizer(split_data.x_test, means, stds))

    y_train_binary = [1 if value > 0.0 else 0 for value in split_data.y_train]
    y_val_binary = [1 if value > 0.0 else 0 for value in split_data.y_val]
    y_test_binary = [1 if value > 0.0 else 0 for value in split_data.y_test]

    logistic_config, logistic_weights, threshold, logistic_val_metrics = tune_logistic_model(
        x_train=x_train,
        y_train=y_train_binary,
        x_val=x_val,
        y_val=y_val_binary,
    )

    y_train_log = [math.log1p(value) for value in split_data.y_train]
    ridge_penalty, ridge_weights, ridge_val_metrics = tune_ridge_model(
        x_train=x_train,
        y_train=y_train_log,
        x_val=x_val,
        y_val=split_data.y_val,
    )

    x_train_full_raw = split_data.x_train + split_data.x_val
    y_train_full = split_data.y_train + split_data.y_val
    y_train_full_binary = [1 if value > 0.0 else 0 for value in y_train_full]
    y_train_full_log = [math.log1p(value) for value in y_train_full]
    x_train_full = add_intercept(transform_standardizer(x_train_full_raw, means, stds))

    final_logistic_weights = train_logistic_regression(
        x_train=x_train_full,
        y_train=y_train_full_binary,
        learning_rate=logistic_config["learning_rate"],
        epochs=int(logistic_config["epochs"]),
        l2_penalty=logistic_config["l2_penalty"],
    )
    final_ridge_weights = train_ridge_regression(
        x_train=x_train_full,
        y_train=y_train_full_log,
        l2_penalty=ridge_penalty,
    )

    test_probabilities = predict_logistic_probabilities(x_test, final_logistic_weights)
    test_classification = classification_metrics(y_test_binary, test_probabilities, threshold)
    ridge_log_predictions = predict_ridge(x_test, final_ridge_weights)
    test_rainfall_predictions = [max(0.0, math.expm1(value)) for value in ridge_log_predictions]
    test_regression = {
        "mae": mean_absolute_error(split_data.y_test, test_rainfall_predictions),
        "rmse": root_mean_squared_error(split_data.y_test, test_rainfall_predictions),
        "r2": r2_score(split_data.y_test, test_rainfall_predictions),
    }

    model_bundle = {
        "features": FEATURES,
        "means": means,
        "stds": stds,
        "logistic": {
            "weights": final_logistic_weights,
            "threshold": threshold,
            "hyperparameters": logistic_config,
        },
        "ridge": {
            "weights": final_ridge_weights,
            "l2_penalty": ridge_penalty,
            "target_transform": "log1p",
        },
    }

    metrics_bundle = {
        "dataset_summary": dataset_summary(y_data),
        "train_validation_split": {
            "train_rows": len(split_data.y_train),
            "validation_rows": len(split_data.y_val),
            "test_rows": len(split_data.y_test),
        },
        "validation_metrics": {
            "classification": logistic_val_metrics,
            "regression": ridge_val_metrics,
        },
        "test_metrics": {
            "classification": test_classification,
            "regression": test_regression,
        },
    }

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
    with open(model_out, "w", encoding="utf-8") as handle:
        json.dump(model_bundle, handle, indent=2)
    with open(metrics_out, "w", encoding="utf-8") as handle:
        json.dump(metrics_bundle, handle, indent=2)

    export_model_artifacts(x_data, y_data, model_bundle, metrics_bundle)
    return metrics_bundle


def load_model(path: str) -> Dict[str, object]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def score_rows(model: Dict[str, object], rows: Sequence[Sequence[float]]) -> List[Dict[str, float]]:
    means = model["means"]
    stds = model["stds"]
    threshold = model["logistic"]["threshold"]
    logistic_weights = model["logistic"]["weights"]
    ridge_weights = model["ridge"]["weights"]

    standardized = transform_standardizer(rows, means, stds)
    standardized = add_intercept(standardized)

    rain_probabilities = predict_logistic_probabilities(standardized, logistic_weights)
    rain_amounts = [max(0.0, math.expm1(value)) for value in predict_ridge(standardized, ridge_weights)]
    return [
        {
            "rain_probability": probability,
            "predicted_rainfall_mm": rain_amount,
            "predicted_rain_day": 1.0 if probability >= threshold else 0.0,
        }
        for probability, rain_amount in zip(rain_probabilities, rain_amounts)
    ]


def predict_csv(model_path: str, input_csv: str, output_csv: str) -> None:
    model = load_model(model_path)
    with open(input_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Prediction CSV has no header row.")
        missing = [name for name in FEATURES if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"Prediction CSV is missing required columns: {missing}")
        raw_rows = list(reader)

    feature_rows = [[float(row[name]) for name in FEATURES] for row in raw_rows]
    predictions = score_rows(model, feature_rows)

    output_fields = list(raw_rows[0].keys()) + [
        "rain_probability",
        "predicted_rainfall_mm",
        "predicted_rain_day",
        "predicted_bucket",
        "predicted_category",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        for row, prediction in zip(raw_rows, predictions):
            merged = dict(row)
            merged.update(prediction)
            merged["predicted_bucket"] = rain_bucket_label(merged["predicted_rainfall_mm"])
            merged["predicted_category"] = (
                "Rain" if merged["predicted_rain_day"] == 1.0 else "No Rain"
            )
            writer.writerow(merged)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and use a rainfall prediction model.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the rainfall model.")
    train_parser.add_argument(
        "--data",
        default="archive/synthetic_rainfall_data.csv",
        help="Path to the training CSV file.",
    )
    train_parser.add_argument(
        "--model-out",
        default="artifacts/rainfall_model.json",
        help="Where to save the trained model JSON.",
    )
    train_parser.add_argument(
        "--metrics-out",
        default="artifacts/metrics.json",
        help="Where to save evaluation metrics JSON.",
    )

    predict_parser = subparsers.add_parser("predict", help="Predict rainfall on future data.")
    predict_parser.add_argument(
        "--model",
        default="artifacts/rainfall_model.json",
        help="Path to the trained model JSON.",
    )
    predict_parser.add_argument("--input", required=True, help="CSV file containing feature columns.")
    predict_parser.add_argument(
        "--output",
        default="artifacts/predictions.csv",
        help="Where to save the prediction CSV.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    if len(sys.argv) == 1:
        print(
            "No command provided, so the script is running the default training job "
            "with archive/synthetic_rainfall_data.csv."
        )
        args = parser.parse_args(["train"])
    else:
        args = parser.parse_args()

    if args.command == "train":
        metrics = train_pipeline(args.data, args.model_out, args.metrics_out)
        print(json.dumps(metrics, indent=2))
    elif args.command == "predict":
        predict_csv(args.model, args.input, args.output)
        print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
