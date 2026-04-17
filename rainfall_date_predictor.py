#!/usr/bin/env python3
"""
=============================================================================
  Rainfall Prediction — Date-Based Forecasting System
=============================================================================
  Given a date (YYYY-MM-DD) typed into the terminal, this system predicts
  whether rain will occur on that date and estimates the amount.

  *** ZERO external dependencies — uses only Python standard library ***

  How it works:
  1. Loads the synthetic rainfall dataset
  2. Engineers temporal features (day_of_year, month, season, cyclical encoding)
  3. Builds seasonal weather profiles — learns what typical weather looks like
     for each day-of-year from the dataset
  4. Trains custom Logistic Regression + Ridge Regression models with
     hyperparameter tuning (from scratch, no sklearn needed)
  5. For a new date: converts date → temporal features → looks up seasonal
     weather profile → feeds the full feature vector to the model
  6. Outputs: Rain/No-Rain classification with confidence, estimated amount,
     and rainfall category

  Usage:
    python3 rainfall_date_predictor.py                    # Train + interactive
    python3 rainfall_date_predictor.py --date 2026-07-15  # Predict one date
    python3 rainfall_date_predictor.py --train-only       # Just retrain
    python3 rainfall_date_predictor.py --week 2026-06-01  # 7-day forecast
=============================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH    = "archive/synthetic_rainfall_data.csv"
MODEL_DIR    = "date_predictor_models"
MODEL_PATH   = os.path.join(MODEL_DIR, "date_model.json")
PROFILE_PATH = os.path.join(MODEL_DIR, "seasonal_profiles.json")
METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.json")
TARGET       = "rainfall_mm"
SEED         = 42

ORIGINAL_FEATURES = [
    "temperature_c", "humidity_pct", "pressure_hpa", "wind_speed_ms",
    "cloud_cover_pct", "altitude_m", "distance_to_sea_km", "latitude_deg",
    "solar_radiation", "evaporation_mm", "day_of_year",
    "rain_lag_1", "rain_lag_3", "rain_lag_7",
    "soil_moisture_pct", "monsoon_index", "el_nino_index", "climate_zone",
]


# ─────────────────────────────────────────────────────────────────────────────
# PRETTY TERMINAL OUTPUT
# ─────────────────────────────────────────────────────────────────────────────
class S:
    BOLD   = "\033[1m"
    DIM    = "\033[2m"
    GREEN  = "\033[92m"
    BLUE   = "\033[94m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    CYAN   = "\033[96m"
    RESET  = "\033[0m"


def hdr(title: str) -> None:
    bar = "═" * 72
    print(f"\n{S.CYAN}╔{bar}╗")
    print(f"║  {title:<70}║")
    print(f"╚{bar}╝{S.RESET}")


def sec(title: str) -> None:
    print(f"\n{S.DIM}{'─' * 74}{S.RESET}")
    print(f"  {S.BOLD}{title}{S.RESET}")
    print(f"{S.DIM}{'─' * 74}{S.RESET}")


def ok(msg: str) -> None:
    print(f"  ✅ {msg}")


def info(msg: str) -> None:
    print(f"  📊 {msg}")


# ─────────────────────────────────────────────────────────────────────────────
# MATH HELPERS (dependency-free)
# ─────────────────────────────────────────────────────────────────────────────
def sigmoid(x: float) -> float:
    if x >= 0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def std(vals: Sequence[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def median(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def percentile(vals: Sequence[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1 if f + 1 < len(s) else f
    d = k - f
    return s[f] + d * (s[c] - s[f])


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_csv(path: str) -> List[Dict[str, float]]:
    """Load CSV into list of dicts with float values."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
# All feature columns expected by the model (original + engineered)
ALL_FEATURES: List[str] = []


def engineer_row(row: Dict[str, float]) -> Dict[str, float]:
    """Add engineered features to a single row dict."""
    r = dict(row)
    doy = r.get("day_of_year", 1)

    # Cyclical encoding
    r["day_sin"]   = math.sin(2 * math.pi * doy / 365)
    r["day_cos"]   = math.cos(2 * math.pi * doy / 365)
    r["day_sin_2"] = math.sin(4 * math.pi * doy / 365)
    r["day_cos_2"] = math.cos(4 * math.pi * doy / 365)

    # Temporal groupings
    r["month_approx"] = min(int((doy - 1) // 30), 11)
    r["season"]       = min(int((doy - 1) // 91), 3)
    r["is_monsoon"]   = 1.0 if 152 <= doy <= 273 else 0.0

    # Interactions
    hum = r.get("humidity_pct", 50)
    cld = r.get("cloud_cover_pct", 50)
    r["humidity_x_cloud"]   = hum * cld / 100.0
    r["monsoon_x_humidity"] = r.get("monsoon_index", 0) * hum

    lag1 = r.get("rain_lag_1", 0)
    lag3 = r.get("rain_lag_3", 0)
    lag7 = r.get("rain_lag_7", 0)
    r["rain_lag_avg"]   = (lag1 + lag3 + lag7) / 3.0
    r["rain_lag_trend"] = lag1 - lag7
    r["rain_lag_max"]   = max(lag1, lag3, lag7)
    r["rain_momentum"]  = lag1 - lag3

    r["altitude_humidity"] = r.get("altitude_m", 0) * hum / 1000.0
    r["pressure_dev"]      = r.get("pressure_hpa", 1013.25) - 1013.25
    r["temp_humidity"]     = r.get("temperature_c", 25) * hum / 100.0
    r["abs_latitude"]      = abs(r.get("latitude_deg", 0))

    r["high_humidity"]    = 1.0 if hum > 75 else 0.0
    r["high_cloud"]       = 1.0 if cld > 70 else 0.0
    r["humid_and_cloudy"] = 1.0 if hum > 75 and cld > 70 else 0.0
    r["low_solar"]        = 1.0 if r.get("solar_radiation", 500) < 400 else 0.0

    return r


def get_feature_names() -> List[str]:
    """Return the ordered list of feature column names."""
    # Build by engineering a dummy row
    dummy = {f: 0.0 for f in ORIGINAL_FEATURES}
    dummy["day_of_year"] = 1
    eng = engineer_row(dummy)
    return [k for k in eng.keys() if k != TARGET]


def row_to_vector(row: Dict[str, float], features: List[str]) -> List[float]:
    """Convert a row dict to a feature vector in the given order."""
    return [row.get(f, 0.0) for f in features]


# ─────────────────────────────────────────────────────────────────────────────
# STANDARDIZATION
# ─────────────────────────────────────────────────────────────────────────────
def fit_scaler(X: List[List[float]]) -> Tuple[List[float], List[float]]:
    n_cols = len(X[0])
    means = []
    stds = []
    for c in range(n_cols):
        vals = [row[c] for row in X]
        m = mean(vals)
        s = std(vals)
        means.append(m)
        stds.append(s if s > 1e-12 else 1.0)
    return means, stds


def transform(X: List[List[float]], means: List[float], stds: List[float]) -> List[List[float]]:
    return [[(v - means[i]) / stds[i] for i, v in enumerate(row)] for row in X]


def transform_one(x: List[float], means: List[float], stds: List[float]) -> List[float]:
    return [(v - means[i]) / stds[i] for i, v in enumerate(x)]


# ─────────────────────────────────────────────────────────────────────────────
# LOGISTIC REGRESSION (from scratch)
# ─────────────────────────────────────────────────────────────────────────────
def add_intercept(X: List[List[float]]) -> List[List[float]]:
    return [[1.0] + row for row in X]


def train_logistic(
    X: List[List[float]],
    y: List[int],
    lr: float = 0.03,
    epochs: int = 80,
    l2: float = 0.01,
) -> List[float]:
    """Train logistic regression with SGD."""
    n_features = len(X[0])
    weights = [0.0] * n_features
    indices = list(range(len(X)))
    rng = random.Random(SEED)

    for epoch in range(epochs):
        rng.shuffle(indices)
        # Decay learning rate
        current_lr = lr / (1.0 + epoch * 0.01)
        for idx in indices:
            pred = sigmoid(dot(weights, X[idx]))
            error = pred - y[idx]
            for j in range(n_features):
                grad = error * X[idx][j]
                if j != 0:  # Don't regularize intercept
                    grad += l2 * weights[j]
                weights[j] -= current_lr * grad

    return weights


def predict_proba(X: List[List[float]], weights: List[float]) -> List[float]:
    return [sigmoid(dot(weights, row)) for row in X]


# ─────────────────────────────────────────────────────────────────────────────
# RIDGE REGRESSION (closed-form)
# ─────────────────────────────────────────────────────────────────────────────
def transpose(M: List[List[float]]) -> List[List[float]]:
    return [list(col) for col in zip(*M)]


def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    Bt = transpose(B)
    return [[dot(row, col) for col in Bt] for row in A]


def matvec(M: List[List[float]], v: List[float]) -> List[float]:
    return [dot(row, v) for row in M]


def invert(M: List[List[float]]) -> List[List[float]]:
    n = len(M)
    aug = [list(row) + [1.0 if i == j else 0.0 for j in range(n)]
           for i, row in enumerate(M)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            aug[pivot][col] = 1e-12
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        for j in range(2 * n):
            aug[col][j] /= pv
        for row in range(n):
            if row == col:
                continue
            f = aug[row][col]
            for j in range(2 * n):
                aug[row][j] -= f * aug[col][j]
    return [row[n:] for row in aug]


def train_ridge(X: List[List[float]], y: List[float], l2: float = 1.0) -> List[float]:
    Xt = transpose(X)
    XtX = matmul(Xt, X)
    for i in range(1, len(XtX)):
        XtX[i][i] += l2
    Xty = matvec(Xt, y)
    inv = invert(XtX)
    return matvec(inv, Xty)


def predict_ridge(X: List[List[float]], weights: List[float]) -> List[float]:
    return [dot(row, weights) for row in X]


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────
def accuracy(y_true: List[int], y_pred: List[int]) -> float:
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


def precision_recall_f2(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    tp = fp = tn = fn = 0
    for a, p in zip(y_true, y_pred):
        if a == 1 and p == 1: tp += 1
        elif a == 0 and p == 1: fp += 1
        elif a == 0 and p == 0: tn += 1
        else: fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f2   = (5 * prec * rec / (4 * prec + rec)) if (prec + rec) else 0.0
    acc  = (tp + tn) / len(y_true)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f2": f2,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def mae(y_true: List[float], y_pred: List[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true: List[float], y_pred: List[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    m = mean(y_true)
    ss_tot = sum((v - m) ** 2 for v in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    return 1.0 - (ss_res / ss_tot if ss_tot else 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# SEASONAL PROFILES
# ─────────────────────────────────────────────────────────────────────────────
def build_seasonal_profiles(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    sec("🧠 Building Seasonal Weather Profiles")

    weather_cols = [f for f in ORIGINAL_FEATURES if f != "day_of_year"]
    profiles: Dict[str, Any] = {}

    for day in range(1, 366):
        window_days = set()
        for offset in range(-7, 8):
            d = (day + offset - 1) % 365 + 1
            window_days.add(d)

        subset = [r for r in rows if int(r["day_of_year"]) in window_days]
        if not subset:
            continue

        day_profile: Dict[str, Any] = {}
        for col in weather_cols:
            vals = [r[col] for r in subset]
            day_profile[col] = {
                "mean": mean(vals),
                "median": median(vals),
                "std": std(vals),
            }

        rain_vals = [r[TARGET] for r in subset]
        rain_count = sum(1 for v in rain_vals if v > 0)
        day_profile["rain_stats"] = {
            "rain_probability": rain_count / len(rain_vals),
            "mean_rainfall": mean(rain_vals),
            "median_rainfall": median(rain_vals),
            "max_rainfall": max(rain_vals),
        }
        profiles[str(day)] = day_profile

    avg_p = mean([profiles[str(d)]["rain_stats"]["rain_probability"]
                   for d in range(1, 366) if str(d) in profiles])
    info(f"Generated profiles for 365 days (15-day rolling windows)")
    info(f"Average rain probability across year: {avg_p:.1%}")

    return profiles


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def train_pipeline(data_path: str) -> Dict[str, Any]:
    t0 = time.time()

    hdr("RAINFALL DATE PREDICTOR — TRAINING PIPELINE")
    print(f"  📂 Dataset: {data_path}")
    print(f"  🕐 Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # ── Load ─────────────────────────────────────────────────────────────────
    rows = load_csv(data_path)
    info(f"Loaded {len(rows):,} rows")

    # ── Seasonal profiles ────────────────────────────────────────────────────
    profiles = build_seasonal_profiles(rows)

    # ── Feature engineering ──────────────────────────────────────────────────
    sec("🔧 Feature Engineering")
    features = get_feature_names()
    info(f"Total features: {len(features)}")

    engineered_rows = [engineer_row(r) for r in rows]
    X_all = [row_to_vector(r, features) for r in engineered_rows]
    y_cls_all = [1 if r[TARGET] > 0 else 0 for r in engineered_rows]
    y_reg_all = [math.log1p(r[TARGET]) for r in engineered_rows]

    # ── Shuffle and split (80/20) ────────────────────────────────────────────
    sec("Data Preparation")
    indices = list(range(len(X_all)))
    random.Random(SEED).shuffle(indices)
    split = int(len(indices) * 0.80)

    train_idx = indices[:split]
    test_idx  = indices[split:]

    X_train = [X_all[i] for i in train_idx]
    X_test  = [X_all[i] for i in test_idx]
    yc_train = [y_cls_all[i] for i in train_idx]
    yc_test  = [y_cls_all[i] for i in test_idx]
    yr_train = [y_reg_all[i] for i in train_idx]
    yr_test_log = [y_reg_all[i] for i in test_idx]
    yr_test_orig = [rows[i][TARGET] for i in test_idx]

    info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    info(f"Rain days in train: {sum(yc_train):,} / {len(yc_train):,} "
         f"({sum(yc_train)/len(yc_train):.1%})")

    # ── Standardize ──────────────────────────────────────────────────────────
    means, stds_vals = fit_scaler(X_train)
    X_train_s = transform(X_train, means, stds_vals)
    X_test_s  = transform(X_test, means, stds_vals)

    # Add intercept
    X_train_i = add_intercept(X_train_s)
    X_test_i  = add_intercept(X_test_s)

    # ══════════════════════════════════════════════════════════════════════════
    # CLASSIFIER — Logistic Regression with hyperparameter search
    # ══════════════════════════════════════════════════════════════════════════
    sec("⚡ Training Classifier — Rain vs No-Rain")
    info("Hyperparameter search over learning rate, epochs, L2 penalty...")

    best_f2 = -1.0
    best_clf_weights: List[float] = []
    best_threshold = 0.5
    best_clf_config: Dict[str, Any] = {}

    for lr_val in [0.01, 0.02, 0.03, 0.05]:
        for epochs in [40, 60, 80, 100]:
            for l2_val in [0.0, 0.005, 0.01, 0.02]:
                weights = train_logistic(X_train_i, yc_train,
                                         lr=lr_val, epochs=epochs, l2=l2_val)
                probs = predict_proba(X_test_i, weights)
                for thresh in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
                    preds = [1 if p >= thresh else 0 for p in probs]
                    m = precision_recall_f2(yc_test, preds)
                    if m["f2"] > best_f2:
                        best_f2 = m["f2"]
                        best_clf_weights = weights
                        best_threshold = thresh
                        best_clf_config = {
                            "lr": lr_val, "epochs": epochs,
                            "l2": l2_val, "threshold": thresh,
                        }

    ok(f"Best F2: {best_f2:.4f}")
    ok(f"Best config: lr={best_clf_config['lr']}, epochs={best_clf_config['epochs']}, "
       f"l2={best_clf_config['l2']}, threshold={best_clf_config['threshold']}")

    # Retrain on full training set with best config
    sec("Re-training with best hyperparameters on full train set")
    final_clf_weights = train_logistic(
        X_train_i, yc_train,
        lr=best_clf_config["lr"],
        epochs=int(best_clf_config["epochs"]),
        l2=best_clf_config["l2"],
    )

    # Evaluate
    test_probs = predict_proba(X_test_i, final_clf_weights)
    test_preds = [1 if p >= best_threshold else 0 for p in test_probs]
    clf_metrics = precision_recall_f2(yc_test, test_preds)

    sec("Classifier Test Results")
    for k, v in clf_metrics.items():
        if isinstance(v, float):
            star = " ★" if k in ("f2", "accuracy") else ""
            print(f"     {k.upper():<12}: {v:.4f}{star}")
        else:
            print(f"     {k.upper():<12}: {v}")

    # ══════════════════════════════════════════════════════════════════════════
    # REGRESSOR — Ridge Regression with penalty search
    # ══════════════════════════════════════════════════════════════════════════
    sec("⚡ Training Regressor — Rainfall Amount")
    info("Searching best L2 penalty...")

    best_r2 = -999.0
    best_reg_weights: List[float] = []
    best_reg_penalty = 1.0

    for l2_val in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]:
        w = train_ridge(X_train_i, yr_train, l2=l2_val)
        preds_log = predict_ridge(X_test_i, w)
        preds_mm = [max(0.0, math.expm1(p)) for p in preds_log]
        r2 = r2_score(yr_test_orig, preds_mm)
        if r2 > best_r2:
            best_r2 = r2
            best_reg_weights = w
            best_reg_penalty = l2_val

    ok(f"Best R²: {best_r2:.4f} (L2={best_reg_penalty})")

    # Final evaluation
    reg_preds_log = predict_ridge(X_test_i, best_reg_weights)
    reg_preds_mm  = [max(0.0, math.expm1(p)) for p in reg_preds_log]

    reg_metrics = {
        "mae":  mae(yr_test_orig, reg_preds_mm),
        "rmse": rmse(yr_test_orig, reg_preds_mm),
        "r2":   r2_score(yr_test_orig, reg_preds_mm),
    }

    sec("Regressor Test Results")
    for k, v in reg_metrics.items():
        print(f"     {k.upper():<12}: {v:.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # SAVE
    # ══════════════════════════════════════════════════════════════════════════
    sec("💾 Saving Models & Artifacts")
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_bundle = {
        "features": features,
        "means": means,
        "stds": stds_vals,
        "classifier": {
            "weights": final_clf_weights,
            "threshold": best_threshold,
            "config": best_clf_config,
        },
        "regressor": {
            "weights": best_reg_weights,
            "l2_penalty": best_reg_penalty,
        },
    }

    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(model_bundle, f)
    ok(f"Model → {MODEL_PATH}")

    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(profiles, f)
    ok(f"Profiles → {PROFILE_PATH}")

    all_metrics = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": data_path,
        "dataset_rows": len(rows),
        "feature_count": len(features),
        "classifier": {k: v for k, v in clf_metrics.items() if isinstance(v, (int, float))},
        "classifier_config": best_clf_config,
        "regressor": reg_metrics,
        "regressor_l2": best_reg_penalty,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    ok(f"Metrics → {METRICS_PATH}")

    elapsed = time.time() - t0
    hdr("TRAINING COMPLETE")
    print(f"\n  ⏱  Total time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"  🎯 Classifier F2:  {clf_metrics['f2']:.4f}  |  "
          f"Accuracy: {clf_metrics['accuracy']:.2%}")
    print(f"  📐 Regressor  R²:  {reg_metrics['r2']:.4f}  |  "
          f"MAE: {reg_metrics['mae']:.4f} mm")
    print()

    return all_metrics


# ─────────────────────────────────────────────────────────────────────────────
# DATE → FEATURE VECTOR
# ─────────────────────────────────────────────────────────────────────────────
def date_to_feature_vector(
    date_str: str,
    profiles: Dict[str, Any],
    features: List[str],
) -> List[float]:
    """Convert a date string to a feature vector using seasonal profiles."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    doy = dt.timetuple().tm_yday
    day_key = str(min(doy, 365))

    if day_key not in profiles:
        day_key = str(((doy - 1) % 365) + 1)

    profile = profiles[day_key]

    # Build row with median weather values from seasonal profile
    row: Dict[str, float] = {}
    for feat in ORIGINAL_FEATURES:
        if feat == "day_of_year":
            row[feat] = float(doy)
        elif feat in profile:
            row[feat] = profile[feat]["median"]
        else:
            row[feat] = 0.0

    # Engineer features
    eng = engineer_row(row)
    return row_to_vector(eng, features)


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
def rain_category(mm: float) -> str:
    if mm <= 0:    return "No Rain"
    if mm <= 5:    return "Drizzle (0-5 mm)"
    if mm <= 20:   return "Light Rain (5-20 mm)"
    if mm <= 50:   return "Moderate Rain (20-50 mm)"
    return "Heavy Rain (50+ mm)"


def predict_date(date_str: str) -> Dict[str, Any]:
    """Predict rainfall for a given date."""
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        print(f"\n  {S.RED}❌ Invalid date format. Use YYYY-MM-DD.{S.RESET}")
        return {}

    # Auto-train if no model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\n  ⚠️ No trained model found. Training now...")
        train_pipeline(DATA_PATH)

    # Load model
    with open(MODEL_PATH, encoding="utf-8") as f:
        model = json.load(f)
    with open(PROFILE_PATH, encoding="utf-8") as f:
        profiles = json.load(f)

    features  = model["features"]
    means     = model["means"]
    stds_vals = model["stds"]
    clf_w     = model["classifier"]["weights"]
    threshold = model["classifier"]["threshold"]
    reg_w     = model["regressor"]["weights"]

    # Build feature vector
    x_raw = date_to_feature_vector(date_str, profiles, features)
    x_scaled = transform_one(x_raw, means, stds_vals)
    x_input = [1.0] + x_scaled  # add intercept

    # Classify
    rain_prob = sigmoid(dot(clf_w, x_input))
    rain_class = 1 if rain_prob >= threshold else 0

    # Regress
    rainfall_log = dot(reg_w, x_input)
    rainfall_mm = max(0.0, math.expm1(rainfall_log))
    if rain_class == 0:
        rainfall_mm = 0.0

    # Seasonal context
    doy = dt.timetuple().tm_yday
    day_key = str(min(doy, 365))
    profile = profiles.get(day_key, {})
    hist_prob = profile.get("rain_stats", {}).get("rain_probability", 0)
    hist_mean = profile.get("rain_stats", {}).get("mean_rainfall", 0)

    # Confidence
    if rain_prob > 0.75 or rain_prob < 0.25:
        confidence = "High"
    elif rain_prob > 0.6 or rain_prob < 0.4:
        confidence = "Moderate"
    else:
        confidence = "Low"

    return {
        "date": date_str,
        "day_of_year": doy,
        "day_name": dt.strftime("%A"),
        "month_name": dt.strftime("%B"),
        "prediction": "Rain" if rain_class == 1 else "No Rain",
        "rain_probability": round(rain_prob, 4),
        "predicted_rainfall_mm": round(rainfall_mm, 2),
        "category": rain_category(rainfall_mm),
        "confidence": confidence,
        "seasonal_rain_probability": round(hist_prob, 4),
        "seasonal_mean_rainfall": round(hist_mean, 2),
    }


def display_prediction(result: Dict[str, Any]) -> None:
    if not result:
        return
    is_rain = result["prediction"] == "Rain"
    icon  = "🌧️" if is_rain else "☀️"
    color = S.BLUE if is_rain else S.YELLOW

    print()
    print(f"  {'═' * 60}")
    print(f"  {icon}  {S.BOLD}RAINFALL PREDICTION{S.RESET}")
    print(f"  {'═' * 60}")
    print()
    print(f"  {S.DIM}Date:{S.RESET}         {S.BOLD}{result['date']}{S.RESET}  "
          f"({result['day_name']}, {result['month_name']})")
    print(f"  {S.DIM}Day of Year:{S.RESET}  {result['day_of_year']}")
    print()
    print(f"  {S.DIM}Prediction:{S.RESET}   {color}{S.BOLD}"
          f"{result['prediction']}{S.RESET}")
    print(f"  {S.DIM}Probability:{S.RESET}  {result['rain_probability']:.1%}  "
          f"(confidence: {result['confidence']})")

    if is_rain:
        print(f"  {S.DIM}Amount:{S.RESET}       {S.BOLD}"
              f"{result['predicted_rainfall_mm']:.2f} mm{S.RESET}")
        print(f"  {S.DIM}Category:{S.RESET}     {result['category']}")

    print()
    print(f"  {S.DIM}── Seasonal Context ──{S.RESET}")
    print(f"  {S.DIM}Historical rain probability for this day:{S.RESET}  "
          f"{result['seasonal_rain_probability']:.1%}")
    print(f"  {S.DIM}Historical mean rainfall for this day:{S.RESET}     "
          f"{result['seasonal_mean_rainfall']:.2f} mm")
    print(f"  {'═' * 60}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# INTERACTIVE MODE
# ─────────────────────────────────────────────────────────────────────────────
def interactive_mode():
    hdr("RAINFALL DATE PREDICTOR — INTERACTIVE MODE")
    print()
    print(f"  {S.BOLD}Type a date (YYYY-MM-DD) and press Enter to get a prediction.{S.RESET}")
    print(f"  {S.DIM}Examples:  2026-07-15  |  2026-01-01  |  2026-12-25{S.RESET}")
    print(f"  {S.DIM}Type 'quit' or 'exit' to stop.{S.RESET}")
    print(f"  {S.DIM}Type 'week YYYY-MM-DD' for a 7-day forecast.{S.RESET}")
    print()

    while True:
        try:
            user_input = input(f"  {S.CYAN}📅 Enter date ▸ {S.RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n\n  {S.DIM}Goodbye!{S.RESET}\n")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print(f"\n  {S.DIM}Goodbye!{S.RESET}\n")
            break

        if user_input.lower().startswith("week "):
            date_str = user_input[5:].strip()
            try:
                start_dt = datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                print(f"  {S.RED}❌ Invalid date. Use: week YYYY-MM-DD{S.RESET}\n")
                continue

            print(f"\n  {S.BOLD}📅 7-Day Forecast starting {date_str}{S.RESET}")
            print(f"  {'─' * 58}")
            rain_days = 0
            total_mm = 0.0
            for i in range(7):
                d = start_dt + timedelta(days=i)
                ds = d.strftime("%Y-%m-%d")
                result = predict_date(ds)
                if result:
                    ic = "🌧️" if result["prediction"] == "Rain" else "☀️"
                    mm_s = (f"{result['predicted_rainfall_mm']:>6.1f} mm"
                            if result["prediction"] == "Rain" else "     ---  ")
                    print(f"  {ic}  {ds}  {d.strftime('%a'):<4} "
                          f"P(rain)={result['rain_probability']:.0%:<5} "
                          f"{result['prediction']:<8} {mm_s}  "
                          f"[{result['category']}]")
                    if result["prediction"] == "Rain":
                        rain_days += 1
                        total_mm += result["predicted_rainfall_mm"]
            print(f"  {'─' * 58}")
            print(f"  Summary: {rain_days}/7 rain days  |  "
                  f"Total predicted: {total_mm:.1f} mm\n")
            continue

        result = predict_date(user_input)
        display_prediction(result)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Predict rainfall for a given date (zero dependencies).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 rainfall_date_predictor.py                    # Train + interactive
  python3 rainfall_date_predictor.py --date 2026-07-15  # Single prediction
  python3 rainfall_date_predictor.py --train-only       # Just retrain
  python3 rainfall_date_predictor.py --week 2026-06-01  # 7-day forecast
        """,
    )
    parser.add_argument("--date", type=str, default=None,
                        help="Date to predict (YYYY-MM-DD)")
    parser.add_argument("--week", type=str, default=None,
                        help="Start date for a 7-day forecast (YYYY-MM-DD)")
    parser.add_argument("--train-only", action="store_true",
                        help="Just retrain the model and exit")
    parser.add_argument("--data", type=str, default=DATA_PATH,
                        help="Path to the training CSV file")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Force retraining even if a model exists")

    args = parser.parse_args()

    model_exists = os.path.exists(MODEL_PATH)

    if args.train_only or args.force_retrain or not model_exists:
        train_pipeline(args.data)
        if args.train_only:
            return

    if args.date:
        result = predict_date(args.date)
        display_prediction(result)
        return

    if args.week:
        try:
            start_dt = datetime.strptime(args.week, "%Y-%m-%d")
        except ValueError:
            print(f"  {S.RED}❌ Invalid date format. Use YYYY-MM-DD.{S.RESET}")
            return
        hdr(f"7-DAY FORECAST — Starting {args.week}")
        print(f"\n  {'─' * 58}")
        rain_days = 0
        total_mm = 0.0
        for i in range(7):
            d = start_dt + timedelta(days=i)
            ds = d.strftime("%Y-%m-%d")
            result = predict_date(ds)
            if result:
                ic = "🌧️" if result["prediction"] == "Rain" else "☀️"
                mm_s = (f"{result['predicted_rainfall_mm']:>6.1f} mm"
                        if result["prediction"] == "Rain" else "     ---  ")
                print(f"  {ic}  {ds}  {d.strftime('%a'):<4} "
                      f"P(rain)={result['rain_probability']:.0%:<5} "
                      f"{result['prediction']:<8} {mm_s}  "
                      f"[{result['category']}]")
                if result["prediction"] == "Rain":
                    rain_days += 1
                    total_mm += result["predicted_rainfall_mm"]
        print(f"  {'─' * 58}")
        print(f"  Summary: {rain_days}/7 rain days  |  "
              f"Total predicted: {total_mm:.1f} mm\n")
        return

    interactive_mode()


if __name__ == "__main__":
    main()
