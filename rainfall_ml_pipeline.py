#!/usr/bin/env python3
"""
============================================================================
  Professional Rainfall Prediction ML Pipeline
============================================================================
  This script performs end-to-end machine learning on the Synthetic Rainfall
  dataset, including:

    1. Exploratory Data Analysis (EDA)
    2. Feature Engineering & Preprocessing
    3. Multiple Model Training:
       - Linear Regression (baseline)
       - Ridge Regression (L2 regularized)
       - Lasso Regression (L1 regularized)
       - Random Forest Regressor
       - Gradient Boosting Regressor
       - Logistic Regression (classification: rain vs no-rain)
       - Random Forest Classifier
       - Gradient Boosting Classifier
    4. Hyperparameter Tuning (GridSearchCV / RandomizedSearchCV)
    5. Evaluation with F2-score, Accuracy, MAE, RMSE, R²
    6. Model Saving & Future Data Prediction

  Usage:
    python3 rainfall_ml_pipeline.py                  # Full training pipeline
    python3 rainfall_ml_pipeline.py --predict FILE   # Predict on future data
============================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Constants ────────────────────────────────────────────────────────────────

DATA_PATH = "archive/synthetic_rainfall_data.csv"
FUTURE_PATH = "archive/future_sample.csv"
OUTPUT_DIR = "artifacts"
TARGET = "rainfall_mm"
RANDOM_STATE = 42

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


# ── Utility Helpers ──────────────────────────────────────────────────────────


def ensure_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def pretty_header(title: str) -> None:
    bar = "═" * 72
    print(f"\n╔{bar}╗")
    print(f"║  {title:<70}║")
    print(f"╚{bar}╝")


def pretty_section(title: str) -> None:
    print(f"\n{'─' * 74}")
    print(f"  {title}")
    print(f"{'─' * 74}")


def fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def fmt_score(value: float) -> str:
    return f"{value:.4f}"


# ── 1. Data Loading & EDA ───────────────────────────────────────────────────


def load_data(path: str) -> pd.DataFrame:
    """Load CSV dataset into a Pandas DataFrame."""
    df = pd.read_csv(path)
    return df


def run_eda(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform comprehensive Exploratory Data Analysis and return a summary."""
    pretty_header("EXPLORATORY DATA ANALYSIS (EDA)")

    eda_report: Dict[str, Any] = {}

    # Dataset shape
    print(f"\n  📊 Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    eda_report["n_rows"] = int(df.shape[0])
    eda_report["n_columns"] = int(df.shape[1])

    # Missing values
    missing = df.isnull().sum()
    total_missing = int(missing.sum())
    print(f"  🔍 Missing Values: {total_missing}")
    eda_report["total_missing_values"] = total_missing

    # Target distribution
    target_stats = df[TARGET].describe().to_dict()
    zero_rain = (df[TARGET] == 0.0).sum()
    positive_rain = (df[TARGET] > 0.0).sum()
    print(f"\n  🌧️  Target Variable: '{TARGET}'")
    print(f"     Mean:     {target_stats['mean']:.2f} mm")
    print(f"     Median:   {target_stats['50%']:.2f} mm")
    print(f"     Std Dev:  {target_stats['std']:.2f} mm")
    print(f"     Max:      {target_stats['max']:.2f} mm")
    print(f"     Zero rain days:     {zero_rain:,} ({zero_rain / len(df) * 100:.1f}%)")
    print(f"     Positive rain days: {positive_rain:,} ({positive_rain / len(df) * 100:.1f}%)")

    eda_report["target_stats"] = {
        k: round(float(v), 4) for k, v in target_stats.items()
    }
    eda_report["zero_rain_fraction"] = round(float(zero_rain / len(df)), 4)

    # Feature statistics summary
    pretty_section("Feature Statistics Summary")
    stats_df = df[FEATURES].describe().T[["mean", "std", "min", "max"]]
    stats_df.columns = ["Mean", "Std", "Min", "Max"]
    for col_name in stats_df.index:
        row = stats_df.loc[col_name]
        print(
            f"  {col_name:<24} mean={row['Mean']:>10.2f}  "
            f"std={row['Std']:>10.2f}  "
            f"range=[{row['Min']:>8.2f}, {row['Max']:>8.2f}]"
        )

    # Correlation with target
    pretty_section("Feature Correlation with Target (|r| > 0.05)")
    correlations = df[FEATURES].corrwith(df[TARGET]).abs().sort_values(ascending=False)
    top_corr = correlations[correlations > 0.05]
    corr_dict = {}
    for feat, corr_val in top_corr.items():
        direction = "+" if df[feat].corr(df[TARGET]) > 0 else "-"
        print(f"  {direction} {feat:<28} |r| = {corr_val:.4f}")
        corr_dict[feat] = round(float(corr_val), 4)
    eda_report["top_correlations"] = corr_dict

    return eda_report


# ── 2. Feature Engineering & Preprocessing ───────────────────────────────────


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features to improve model performance."""
    df = df.copy()

    # Interaction features
    df["humidity_x_cloud"] = df["humidity_pct"] * df["cloud_cover_pct"] / 100.0
    df["monsoon_x_humidity"] = df["monsoon_index"] * df["humidity_pct"]
    df["rain_lag_avg"] = (df["rain_lag_1"] + df["rain_lag_3"] + df["rain_lag_7"]) / 3.0
    df["rain_lag_trend"] = df["rain_lag_1"] - df["rain_lag_7"]

    # Cyclical encoding for day_of_year
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

    # Altitude × humidity interaction
    df["altitude_humidity"] = df["altitude_m"] * df["humidity_pct"] / 1000.0

    # Pressure deviation from mean sea-level standard
    df["pressure_deviation"] = df["pressure_hpa"] - 1013.25

    # Absolute latitude (distance from equator)
    df["abs_latitude"] = df["latitude_deg"].abs()

    return df


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return all feature column names (original + engineered), excluding the target."""
    exclude = {TARGET}
    return [col for col in df.columns if col not in exclude]


# ── 3. Classification Models (Rain vs No-Rain) ──────────────────────────────


def build_classification_data(
    df: pd.DataFrame, feature_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data for classification: rain (1) vs no-rain (0)."""
    X = df[feature_cols].values
    y = (df[TARGET] > 0.0).astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def evaluate_classifier(
    name: str, model: Any, X_test: np.ndarray, y_test: np.ndarray
) -> Dict[str, Any]:
    """Evaluate a classifier and return metrics."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f2 = fbeta_score(y_test, y_pred, beta=2, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n  📌 {name}")
    print(f"     Accuracy:  {fmt_pct(acc)}")
    print(f"     Precision: {fmt_pct(prec)}")
    print(f"     Recall:    {fmt_pct(rec)}")
    print(f"     F1-Score:  {fmt_score(f1)}")
    print(f"     F2-Score:  {fmt_score(f2)}")
    print(f"     Confusion Matrix:")
    print(f"       TN={cm[0][0]:>5}  FP={cm[0][1]:>5}")
    print(f"       FN={cm[1][0]:>5}  TP={cm[1][1]:>5}")

    return {
        "model_name": name,
        "accuracy": round(float(acc), 6),
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
        "f1_score": round(float(f1), 6),
        "f2_score": round(float(f2), 6),
        "confusion_matrix": cm.tolist(),
    }


def train_classifiers(
    X_train: np.ndarray, X_test: np.ndarray,
    y_train: np.ndarray, y_test: np.ndarray,
) -> Tuple[Dict[str, Any], Any, StandardScaler]:
    """Train multiple classifiers, tune the best, and return results."""
    pretty_header("CLASSIFICATION: RAIN vs NO-RAIN")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ── Baseline models ──
    pretty_section("Baseline Classifier Comparison")

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced",
            n_jobs=-1,
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=5,
            random_state=RANDOM_STATE,
        ),
    }

    results = {}
    trained_models = {}
    for name, clf in classifiers.items():
        clf.fit(X_train_scaled, y_train)
        metrics = evaluate_classifier(name, clf, X_test_scaled, y_test)
        results[name] = metrics
        trained_models[name] = clf

    # Pick best model by F2 score
    best_name = max(results, key=lambda k: results[k]["f2_score"])
    print(f"\n  🏆 Best Baseline Classifier: {best_name}")
    print(f"     F2={fmt_score(results[best_name]['f2_score'])}  "
          f"Accuracy={fmt_pct(results[best_name]['accuracy'])}")

    # ── Hyperparameter Tuning ──
    pretty_section(f"Hyperparameter Tuning: {best_name}")

    f2_scorer = make_scorer(fbeta_score, beta=2)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    if "Gradient Boosting" in best_name:
        param_grid = {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.05, 0.1, 0.15],
            "max_depth": [3, 5, 7],
            "subsample": [0.8, 1.0],
        }
        base_estimator = GradientBoostingClassifier(random_state=RANDOM_STATE)
    elif "Random Forest" in best_name:
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 20, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "class_weight": ["balanced", "balanced_subsample"],
        }
        base_estimator = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    else:
        param_grid = {
            "C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "penalty": ["l1", "l2"],
            "solver": ["liblinear", "saga"],
            "class_weight": ["balanced"],
        }
        base_estimator = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)

    print(f"  🔧 Running RandomizedSearchCV (scoring=F2, 5-fold CV) ...")
    n_iter = min(30, max(10, len(param_grid)))
    search = RandomizedSearchCV(
        base_estimator,
        param_grid,
        n_iter=n_iter,
        scoring=f2_scorer,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train_scaled, y_train)

    best_clf = search.best_estimator_
    print(f"  ✅ Best Parameters: {search.best_params_}")
    print(f"  ✅ Best CV F2-Score: {fmt_score(search.best_score_)}")

    tuned_metrics = evaluate_classifier(
        f"{best_name} (Tuned)", best_clf, X_test_scaled, y_test
    )

    # Detailed classification report
    y_pred_final = best_clf.predict(X_test_scaled)
    pretty_section("Detailed Classification Report (Tuned Model)")
    print(classification_report(y_test, y_pred_final, target_names=["No Rain", "Rain"]))

    # Cross-validation stability
    cv_scores_f2 = cross_val_score(best_clf, X_train_scaled, y_train, cv=cv, scoring=f2_scorer)
    cv_scores_acc = cross_val_score(best_clf, X_train_scaled, y_train, cv=cv, scoring="accuracy")
    print(f"  📈 5-Fold CV F2-Score:  {cv_scores_f2.mean():.4f} ± {cv_scores_f2.std():.4f}")
    print(f"  📈 5-Fold CV Accuracy:  {cv_scores_acc.mean():.4f} ± {cv_scores_acc.std():.4f}")

    all_results = {
        "baseline_results": results,
        "best_baseline": best_name,
        "tuning_method": "RandomizedSearchCV",
        "best_params": {str(k): str(v) for k, v in search.best_params_.items()},
        "best_cv_f2_score": round(float(search.best_score_), 6),
        "tuned_test_results": tuned_metrics,
        "cv_f2_mean": round(float(cv_scores_f2.mean()), 6),
        "cv_f2_std": round(float(cv_scores_f2.std()), 6),
        "cv_accuracy_mean": round(float(cv_scores_acc.mean()), 6),
        "cv_accuracy_std": round(float(cv_scores_acc.std()), 6),
    }

    return all_results, best_clf, scaler


# ── 4. Regression Models (Rainfall Amount) ───────────────────────────────────


def build_regression_data(
    df: pd.DataFrame, feature_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data for regression: predict rainfall_mm for all rows."""
    X = df[feature_cols].values
    # Log-transform target for better distribution
    y = np.log1p(df[TARGET].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE,
    )
    return X_train, X_test, y_train, y_test


def evaluate_regressor(
    name: str, model: Any, X_test: np.ndarray, y_test_log: np.ndarray
) -> Dict[str, Any]:
    """Evaluate a regressor. Metrics are computed in original scale."""
    y_pred_log = model.predict(X_test)

    # Inverse transform to original scale
    y_true = np.expm1(y_test_log)
    y_pred = np.maximum(0, np.expm1(y_pred_log))

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # Also compute log-scale metrics
    mae_log = mean_absolute_error(y_test_log, y_pred_log)
    r2_log = r2_score(y_test_log, y_pred_log)

    print(f"\n  📌 {name}")
    print(f"     MAE  (original):  {mae:.4f} mm")
    print(f"     RMSE (original):  {rmse:.4f} mm")
    print(f"     R²   (original):  {r2:.4f}")
    print(f"     MAE  (log-scale): {mae_log:.4f}")
    print(f"     R²   (log-scale): {r2_log:.4f}")

    return {
        "model_name": name,
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "r2": round(float(r2), 4),
        "mae_log_scale": round(float(mae_log), 4),
        "r2_log_scale": round(float(r2_log), 4),
    }


def train_regressors(
    X_train: np.ndarray, X_test: np.ndarray,
    y_train: np.ndarray, y_test: np.ndarray,
) -> Tuple[Dict[str, Any], Any, StandardScaler]:
    """Train multiple regressors, tune the best, and return results."""
    pretty_header("REGRESSION: RAINFALL AMOUNT PREDICTION")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ── Baseline models ──
    pretty_section("Baseline Regressor Comparison")

    regressors = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression (α=1.0)": Ridge(alpha=1.0),
        "Ridge Regression (α=10.0)": Ridge(alpha=10.0),
        "Lasso Regression (α=0.01)": Lasso(alpha=0.01, max_iter=5000),
        "Lasso Regression (α=0.1)": Lasso(alpha=0.1, max_iter=5000),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=5,
            random_state=RANDOM_STATE,
        ),
    }

    results = {}
    trained_models = {}
    for name, reg in regressors.items():
        reg.fit(X_train_scaled, y_train)
        metrics = evaluate_regressor(name, reg, X_test_scaled, y_test)
        results[name] = metrics
        trained_models[name] = reg

    # Pick best by R² (original scale)
    best_name = max(results, key=lambda k: results[k]["r2"])
    print(f"\n  🏆 Best Baseline Regressor: {best_name}")
    print(f"     R²={fmt_score(results[best_name]['r2'])}  "
          f"MAE={results[best_name]['mae']:.4f} mm  "
          f"RMSE={results[best_name]['rmse']:.4f} mm")

    # ── Hyperparameter Tuning ──
    pretty_section(f"Hyperparameter Tuning: {best_name}")

    if "Gradient Boosting" in best_name:
        param_grid = {
            "n_estimators": [200, 300, 500],
            "learning_rate": [0.05, 0.1, 0.15],
            "max_depth": [3, 5, 7, 9],
            "subsample": [0.8, 0.9, 1.0],
            "min_samples_split": [2, 5],
        }
        base_estimator = GradientBoostingRegressor(random_state=RANDOM_STATE)
    elif "Random Forest" in best_name:
        param_grid = {
            "n_estimators": [200, 300, 500],
            "max_depth": [10, 20, 30, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        }
        base_estimator = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    elif "Ridge" in best_name:
        param_grid = {
            "alpha": [0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0],
        }
        base_estimator = Ridge()
    elif "Lasso" in best_name:
        param_grid = {
            "alpha": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
        }
        base_estimator = Lasso(max_iter=10000)
    else:
        param_grid = {"fit_intercept": [True, False]}
        base_estimator = LinearRegression()

    print(f"  🔧 Running RandomizedSearchCV (scoring=neg_RMSE, 5-fold CV) ...")
    n_iter = min(30, max(5, len(param_grid)))
    search = RandomizedSearchCV(
        base_estimator,
        param_grid,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train_scaled, y_train)

    best_reg = search.best_estimator_
    print(f"  ✅ Best Parameters: {search.best_params_}")
    print(f"  ✅ Best CV RMSE (log-scale): {-search.best_score_:.4f}")

    tuned_metrics = evaluate_regressor(
        f"{best_name} (Tuned)", best_reg, X_test_scaled, y_test
    )

    # Cross-validation stability
    cv_r2 = cross_val_score(best_reg, X_train_scaled, y_train, cv=5, scoring="r2")
    cv_neg_rmse = cross_val_score(
        best_reg, X_train_scaled, y_train, cv=5, scoring="neg_root_mean_squared_error"
    )
    print(f"\n  📈 5-Fold CV R² (log-scale):  {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
    print(f"  📈 5-Fold CV RMSE (log-scale): {(-cv_neg_rmse).mean():.4f} ± {(-cv_neg_rmse).std():.4f}")

    # ── Linear Regression Analysis ──
    pretty_section("Linear Regression Detailed Analysis")
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    lr_metrics = evaluate_regressor("Linear Regression (Detailed)", lr, X_test_scaled, y_test)

    # Feature importance from Linear Regression coefficients
    print(f"\n  📊 Linear Regression Coefficients (top 10 by magnitude):")
    feature_cols = get_feature_columns(
        pd.DataFrame(X_train_scaled)
    )
    if len(feature_cols) != len(lr.coef_):
        feature_cols = [f"feature_{i}" for i in range(len(lr.coef_))]
    coef_importance = sorted(
        zip(feature_cols, lr.coef_),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    for feat, coef in coef_importance[:10]:
        direction = "+" if coef > 0 else "-"
        print(f"     {direction} {feat:<30} coef = {coef:+.4f}")

    all_results = {
        "baseline_results": results,
        "best_baseline": best_name,
        "tuning_method": "RandomizedSearchCV",
        "best_params": {str(k): str(v) for k, v in search.best_params_.items()},
        "tuned_test_results": tuned_metrics,
        "linear_regression_analysis": lr_metrics,
        "cv_r2_log_mean": round(float(cv_r2.mean()), 6),
        "cv_r2_log_std": round(float(cv_r2.std()), 6),
        "cv_rmse_log_mean": round(float((-cv_neg_rmse).mean()), 6),
        "cv_rmse_log_std": round(float((-cv_neg_rmse).std()), 6),
    }

    return all_results, best_reg, scaler


# ── 5. Feature Importance (for tree-based models) ────────────────────────────


def analyze_feature_importance(
    model: Any, feature_names: List[str], model_type: str
) -> Dict[str, float]:
    """Extract and display feature importances from tree-based models."""
    pretty_section(f"Feature Importance ({model_type})")

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
        if importances.ndim > 1:
            importances = importances[0]
    else:
        print("  ⚠️  Model does not support feature importance extraction.")
        return {}

    if len(feature_names) != len(importances):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    sorted_pairs = sorted(
        zip(feature_names, importances), key=lambda x: x[1], reverse=True
    )
    importance_dict = {}
    for rank, (feat, imp) in enumerate(sorted_pairs, 1):
        bar = "█" * int(imp / max(importances) * 30) if max(importances) > 0 else ""
        print(f"  {rank:>2}. {feat:<30} {imp:.4f}  {bar}")
        importance_dict[feat] = round(float(imp), 6)

    return importance_dict


# ── 6. Future Data Prediction ────────────────────────────────────────────────


def predict_future(
    clf: Any,
    reg: Any,
    clf_scaler: StandardScaler,
    reg_scaler: StandardScaler,
    feature_cols: List[str],
    input_path: str,
    output_path: str,
) -> pd.DataFrame:
    """Load future data, predict rainfall, and save results."""
    pretty_header("PREDICTING ON FUTURE DATA")

    df = load_data(input_path)
    print(f"  📂 Input: {input_path} ({len(df)} rows)")

    df_eng = engineer_features(df)
    X = df_eng[feature_cols].values

    # Classification predictions
    X_clf = clf_scaler.transform(X)
    rain_proba = clf.predict_proba(X_clf)[:, 1]
    rain_class = clf.predict(X_clf)

    # Regression predictions
    X_reg = reg_scaler.transform(X)
    rainfall_log = reg.predict(X_reg)
    rainfall_mm = np.maximum(0, np.expm1(rainfall_log))

    # Build output DataFrame
    df["rain_probability"] = np.round(rain_proba, 4)
    df["predicted_rain_day"] = rain_class
    df["predicted_rainfall_mm"] = np.round(rainfall_mm, 2)

    # Apply combined logic: if classifier says no rain, set amount to 0
    df.loc[df["predicted_rain_day"] == 0, "predicted_rainfall_mm"] = 0.0

    df.to_csv(output_path, index=False)
    print(f"  💾 Saved predictions to: {output_path}")

    # Summary
    print(f"\n  📊 Prediction Summary:")
    print(f"     Total samples:          {len(df)}")
    print(f"     Predicted rain days:    {int(rain_class.sum())}")
    print(f"     Predicted no-rain days: {int((rain_class == 0).sum())}")
    print(f"     Avg predicted rainfall: {rainfall_mm.mean():.2f} mm")
    print(f"     Max predicted rainfall: {rainfall_mm.max():.2f} mm")

    # Display predictions table
    pretty_section("Individual Predictions")
    display_cols = ["rain_probability", "predicted_rain_day", "predicted_rainfall_mm"]
    for idx, row in df.iterrows():
        rain_icon = "🌧️ " if row["predicted_rain_day"] == 1 else "☀️ "
        print(
            f"  {rain_icon} Row {idx + 1:>3}:  "
            f"P(rain)={row['rain_probability']:.4f}  "
            f"Rain={'Yes' if row['predicted_rain_day'] else 'No ':>3}  "
            f"Amount={row['predicted_rainfall_mm']:>8.2f} mm"
        )

    return df


# ── 7. Model Persistence ────────────────────────────────────────────────────


def save_models(
    clf: Any,
    reg: Any,
    clf_scaler: StandardScaler,
    reg_scaler: StandardScaler,
    feature_cols: List[str],
    all_metrics: Dict[str, Any],
) -> None:
    """Save the trained models, scalers, and metrics to disk."""
    pretty_section("Saving Models & Artifacts")

    ensure_output_dir()

    # Save models
    clf_path = os.path.join(OUTPUT_DIR, "classifier_model.pkl")
    reg_path = os.path.join(OUTPUT_DIR, "regressor_model.pkl")
    clf_scaler_path = os.path.join(OUTPUT_DIR, "classifier_scaler.pkl")
    reg_scaler_path = os.path.join(OUTPUT_DIR, "regressor_scaler.pkl")
    metrics_path = os.path.join(OUTPUT_DIR, "ml_metrics_report.json")
    features_path = os.path.join(OUTPUT_DIR, "feature_columns.json")

    joblib.dump(clf, clf_path)
    joblib.dump(reg, reg_path)
    joblib.dump(clf_scaler, clf_scaler_path)
    joblib.dump(reg_scaler, reg_scaler_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    print(f"  ✅ Classifier model  → {clf_path}")
    print(f"  ✅ Regressor model   → {reg_path}")
    print(f"  ✅ Classifier scaler → {clf_scaler_path}")
    print(f"  ✅ Regressor scaler  → {reg_scaler_path}")
    print(f"  ✅ Metrics report    → {metrics_path}")
    print(f"  ✅ Feature columns   → {features_path}")


def load_saved_models(
    output_dir: str = OUTPUT_DIR,
) -> Tuple[Any, Any, StandardScaler, StandardScaler, List[str]]:
    """Load previously saved models from disk."""
    clf = joblib.load(os.path.join(output_dir, "classifier_model.pkl"))
    reg = joblib.load(os.path.join(output_dir, "regressor_model.pkl"))
    clf_scaler = joblib.load(os.path.join(output_dir, "classifier_scaler.pkl"))
    reg_scaler = joblib.load(os.path.join(output_dir, "regressor_scaler.pkl"))

    with open(os.path.join(output_dir, "feature_columns.json"), encoding="utf-8") as f:
        feature_cols = json.load(f)

    return clf, reg, clf_scaler, reg_scaler, feature_cols


# ── 8. Main Pipeline ────────────────────────────────────────────────────────


def run_full_pipeline(data_path: str) -> Dict[str, Any]:
    """Execute the complete ML pipeline."""
    start_time = time.time()

    pretty_header("RAINFALL PREDICTION — ML PIPELINE")
    print(f"  📂 Dataset: {data_path}")
    print(f"  🕐 Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    df = load_data(data_path)

    # EDA
    eda_report = run_eda(df)

    # Feature engineering
    df_eng = engineer_features(df)
    feature_cols = get_feature_columns(df_eng)
    print(f"\n  🛠️  Engineered Features: {len(feature_cols)} total")
    print(f"     Original: {len(FEATURES)} | New: {len(feature_cols) - len(FEATURES)}")

    # ── Classification ──
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = build_classification_data(
        df_eng, feature_cols
    )
    clf_results, best_clf, clf_scaler = train_classifiers(
        X_train_clf, X_test_clf, y_train_clf, y_test_clf
    )

    # Feature importance (classifier)
    clf_importance = analyze_feature_importance(
        best_clf, feature_cols, "Classification"
    )

    # ── Regression ──
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = build_regression_data(
        df_eng, feature_cols
    )
    reg_results, best_reg, reg_scaler = train_regressors(
        X_train_reg, X_test_reg, y_train_reg, y_test_reg
    )

    # Feature importance (regressor)
    reg_importance = analyze_feature_importance(
        best_reg, feature_cols, "Regression"
    )

    # ── Combined metrics bundle ──
    elapsed = time.time() - start_time
    all_metrics = {
        "pipeline_info": {
            "dataset": data_path,
            "total_samples": len(df),
            "n_features_original": len(FEATURES),
            "n_features_engineered": len(feature_cols),
            "training_time_seconds": round(elapsed, 2),
        },
        "eda_summary": eda_report,
        "classification": clf_results,
        "regression": reg_results,
        "feature_importance_classifier": clf_importance,
        "feature_importance_regressor": reg_importance,
    }

    # Save everything
    save_models(best_clf, best_reg, clf_scaler, reg_scaler, feature_cols, all_metrics)

    # ── Predict on future data if available ──
    if os.path.exists(FUTURE_PATH):
        predictions_path = os.path.join(OUTPUT_DIR, "future_predictions.csv")
        predict_future(
            best_clf, best_reg, clf_scaler, reg_scaler,
            feature_cols, FUTURE_PATH, predictions_path,
        )

    # ── Final Summary ──
    pretty_header("PIPELINE COMPLETE — FINAL SUMMARY")

    print(f"\n  ⏱️  Total Training Time: {elapsed:.1f}s")
    print(f"\n  🎯 CLASSIFICATION (Rain vs No-Rain):")
    print(f"     Model:    {clf_results['tuned_test_results']['model_name']}")
    print(f"     Accuracy: {fmt_pct(clf_results['tuned_test_results']['accuracy'])}")
    print(f"     F2-Score: {fmt_score(clf_results['tuned_test_results']['f2_score'])}")
    print(f"     Precision:{fmt_pct(clf_results['tuned_test_results']['precision'])}")
    print(f"     Recall:   {fmt_pct(clf_results['tuned_test_results']['recall'])}")

    print(f"\n  📐 REGRESSION (Rainfall Amount):")
    print(f"     Model:    {reg_results['tuned_test_results']['model_name']}")
    print(f"     MAE:      {reg_results['tuned_test_results']['mae']:.4f} mm")
    print(f"     RMSE:     {reg_results['tuned_test_results']['rmse']:.4f} mm")
    print(f"     R²:       {reg_results['tuned_test_results']['r2']:.4f}")

    print(f"\n  💾 All artifacts saved to: {OUTPUT_DIR}/")
    print(f"     • classifier_model.pkl")
    print(f"     • regressor_model.pkl")
    print(f"     • classifier_scaler.pkl")
    print(f"     • regressor_scaler.pkl")
    print(f"     • ml_metrics_report.json")
    print(f"     • feature_columns.json")
    if os.path.exists(FUTURE_PATH):
        print(f"     • future_predictions.csv")

    return all_metrics


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Professional Rainfall Prediction ML Pipeline"
    )
    parser.add_argument(
        "--data",
        default=DATA_PATH,
        help="Path to training CSV dataset.",
    )
    parser.add_argument(
        "--predict",
        default=None,
        help="Path to future CSV file for prediction (uses saved model).",
    )
    args = parser.parse_args()

    if args.predict:
        # Load saved models and predict
        print("Loading saved models for prediction...")
        clf, reg, clf_scaler, reg_scaler, feature_cols = load_saved_models()
        output_path = os.path.join(OUTPUT_DIR, "future_predictions.csv")
        predict_future(clf, reg, clf_scaler, reg_scaler, feature_cols, args.predict, output_path)
    else:
        # Full training pipeline
        run_full_pipeline(args.data)


if __name__ == "__main__":
    main()
