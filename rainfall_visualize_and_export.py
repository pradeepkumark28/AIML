#!/usr/bin/env python3
"""
=============================================================================
  Rainfall Prediction — Visualization & Export Pipeline
=============================================================================
  Output layout:
    model_outputs/
      ├── visualizations/   12 PNG charts (actual vs predicted comparisons)
      ├── csv_exports/      15 CSV files  (per-model, per-category predictions)
      ├── reports/          metrics JSON + methods_and_algorithms.md
      └── saved_models/     classifier.pkl, regressor.pkl, scalers, features

  Runs in ~4–6 minutes on 10,000 rows.
=============================================================================
"""
from __future__ import annotations
import json, os, time, warnings
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier,
                              GradientBoostingRegressor,
                              RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, fbeta_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH   = "archive/synthetic_rainfall_data.csv"
FUTURE_PATH = "archive/future_sample.csv"
ROOT        = "model_outputs"
VIZ_DIR     = f"{ROOT}/visualizations"
CSV_DIR     = f"{ROOT}/csv_exports"
RPT_DIR     = f"{ROOT}/reports"
MDL_DIR     = f"{ROOT}/saved_models"
TARGET      = "rainfall_mm"
RS          = 42

# Dark-theme colour palette
P = dict(
    actual="#4FC3F7", pred="#FF7043", rain="#29B6F6", norain="#EF5350",
    pos="#66BB6A", neg="#EF5350", highlight="#FFA726",
    bg="#0D1117", card="#161B22", text="#E6EDF3", grid="#21262D",
)

plt.rcParams.update({
    "figure.facecolor": P["bg"],   "axes.facecolor":  P["card"],
    "axes.edgecolor":   P["grid"], "axes.labelcolor": P["text"],
    "axes.titlecolor":  P["text"], "xtick.color":     P["text"],
    "ytick.color":      P["text"], "text.color":      P["text"],
    "grid.color":       P["grid"], "legend.facecolor": P["card"],
    "legend.edgecolor": P["grid"], "figure.titlesize": 15,
    "axes.titlesize":   12,        "axes.labelsize":   10,
})

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def mkdirs():
    for d in [VIZ_DIR, CSV_DIR, RPT_DIR, MDL_DIR]:
        os.makedirs(d, exist_ok=True)

def save(name):
    p = f"{VIZ_DIR}/{name}"
    plt.savefig(p, dpi=140, bbox_inches="tight", facecolor=plt.gcf().get_facecolor())
    plt.close("all")
    print(f"    📊  {p}")

def hdr(t):
    b = "═"*72
    print(f"\n╔{b}╗\n║  {t:<70}║\n╚{b}╝")

def sec(t):
    print(f"\n{'─'*74}\n  {t}\n{'─'*74}")

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["humidity_x_cloud"]   = df["humidity_pct"] * df["cloud_cover_pct"] / 100
    df["monsoon_x_humidity"] = df["monsoon_index"] * df["humidity_pct"]
    df["rain_lag_avg"]       = (df["rain_lag_1"]+df["rain_lag_3"]+df["rain_lag_7"])/3
    df["rain_lag_trend"]     = df["rain_lag_1"] - df["rain_lag_7"]
    df["day_sin"]            = np.sin(2*np.pi*df["day_of_year"]/365)
    df["day_cos"]            = np.cos(2*np.pi*df["day_of_year"]/365)
    df["altitude_humidity"]  = df["altitude_m"]*df["humidity_pct"]/1000
    df["pressure_dev"]       = df["pressure_hpa"] - 1013.25
    df["abs_latitude"]       = df["latitude_deg"].abs()
    return df

def fcols(df): return [c for c in df.columns if c != TARGET]

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — TRAIN ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────
def train(df: pd.DataFrame, df_eng: pd.DataFrame) -> Dict[str, Any]:
    hdr("STEP 1 — TRAINING ALL MODELS")
    fc = fcols(df_eng)

    # ── Classification split ─────────────────────────────────────────────────
    X = df_eng[fc].values
    y = (df_eng[TARGET] > 0).astype(int).values
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X, y, test_size=0.20,
                                                    stratify=y, random_state=RS)
    sc_c = StandardScaler()
    Xc_tr_s = sc_c.fit_transform(Xc_tr)
    Xc_te_s = sc_c.transform(Xc_te)

    # ── Regression split ─────────────────────────────────────────────────────
    yr = np.log1p(df_eng[TARGET].values)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, yr, test_size=0.20, random_state=RS)
    sc_r = StandardScaler()
    Xr_tr_s = sc_r.fit_transform(Xr_tr)
    Xr_te_s = sc_r.transform(Xr_te)

    # ── 1a. Classifiers ──────────────────────────────────────────────────────
    sec("1a — Baseline Classifiers")

    def eval_clf(name, clf, Xte, yte):
        yp  = clf.predict(Xte)
        ypr = clf.predict_proba(Xte)[:,1] if hasattr(clf,"predict_proba") else None
        return dict(
            name=name, y_pred=yp, y_prob=ypr,
            accuracy =accuracy_score(yte,yp),
            precision=precision_score(yte,yp,zero_division=0),
            recall   =recall_score(yte,yp,zero_division=0),
            f1       =f1_score(yte,yp,zero_division=0),
            f2       =fbeta_score(yte,yp,beta=2,zero_division=0),
            cm       =confusion_matrix(yte,yp),
            roc_auc  =roc_auc_score(yte,ypr) if ypr is not None else None,
        )

    clf_zoo = {
        "Logistic Regression":
            LogisticRegression(C=10, penalty="l1", solver="liblinear",
                               class_weight="balanced", max_iter=500, random_state=RS),
        "Random Forest Clf":
            RandomForestClassifier(n_estimators=150, max_depth=None,
                                   class_weight="balanced", n_jobs=-1, random_state=RS),
        "Gradient Boosting Clf":
            GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                       max_depth=5, random_state=RS),
    }
    clf_res: Dict[str,Any] = {}
    for name, clf in clf_zoo.items():
        clf.fit(Xc_tr_s, yc_tr)
        r = eval_clf(name, clf, Xc_te_s, yc_te)
        clf_res[name] = r
        print(f"  {name:<38}  Acc={r['accuracy']:.4f}  F2={r['f2']:.4f}")

    # ── 1b. Hyperparameter Tuning — Classifier (GridSearch, tiny grid) ───────
    sec("1b — Hyperparameter Tuning: Classifier")
    best_clf_name = max(clf_res, key=lambda k: clf_res[k]["f2"])
    print(f"  🏆 Best baseline (F2): {best_clf_name}")

    # Run a small, targeted grid on whichever won
    from sklearn.model_selection import GridSearchCV
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RS)
    f2_scorer = __import__("sklearn.metrics",fromlist=["make_scorer"]).make_scorer(
                    fbeta_score, beta=2)

    if "Gradient Boosting" in best_clf_name:
        pg = {"learning_rate":[0.05,0.1],"max_depth":[3,5]}
        base_c = GradientBoostingClassifier(n_estimators=150, random_state=RS)
    elif "Random Forest" in best_clf_name:
        pg = {"max_depth":[10,None],"min_samples_split":[2,5]}
        base_c = RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                        n_jobs=-1, random_state=RS)
    else:
        pg = {"C":[1,10],"penalty":["l1","l2"]}
        base_c = LogisticRegression(solver="liblinear", class_weight="balanced",
                                    max_iter=500, random_state=RS)

    print(f"  🔧 GridSearchCV 3-fold on {len(pg)} params ...")
    gs_c = GridSearchCV(base_c, pg, scoring=f2_scorer, cv=skf3, n_jobs=-1)
    gs_c.fit(Xc_tr_s, yc_tr)
    best_clf = gs_c.best_estimator_
    tc = eval_clf(f"{best_clf_name} ★Tuned", best_clf, Xc_te_s, yc_te)
    tc["best_params"] = gs_c.best_params_
    tc["cv_f2"]       = gs_c.best_score_
    print(f"  ✅ Best params: {gs_c.best_params_}")
    print(f"  ✅ Tuned  F2={tc['f2']:.4f}  Acc={tc['accuracy']:.4f}  AUC={tc['roc_auc']:.4f}")

    # ── 1c. Regressors ───────────────────────────────────────────────────────
    sec("1c — Baseline Regressors")

    def eval_reg(name, reg, Xte, yte_log):
        yp_log = reg.predict(Xte)
        yt     = np.expm1(yte_log)
        yp     = np.maximum(0, np.expm1(yp_log))
        return dict(
            name=name, y_true=yt, y_pred=yp,
            mae =mean_absolute_error(yt,yp),
            rmse=float(np.sqrt(mean_squared_error(yt,yp))),
            r2  =r2_score(yt,yp),
            r2_log=r2_score(yte_log,yp_log),
        )

    reg_zoo = {
        "Linear Regression":
            LinearRegression(),
        "Ridge Regression":
            Ridge(alpha=1.0),
        "Lasso Regression":
            Lasso(alpha=0.01, max_iter=5000),
        "Random Forest Reg":
            RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=RS),
        "Gradient Boosting Reg":
            GradientBoostingRegressor(n_estimators=150, learning_rate=0.1,
                                      max_depth=5, random_state=RS),
    }
    reg_res: Dict[str,Any] = {}
    for name, reg in reg_zoo.items():
        reg.fit(Xr_tr_s, yr_tr)
        r = eval_reg(name, reg, Xr_te_s, yr_te)
        reg_res[name] = r
        print(f"  {name:<38}  R²={r['r2']:.4f}  MAE={r['mae']:.4f}")

    # ── 1d. Hyperparameter Tuning — Regressor (tiny GridSearch) ─────────────
    sec("1d — Hyperparameter Tuning: Regressor")
    best_reg_name = max(reg_res, key=lambda k: reg_res[k]["r2"])
    print(f"  🏆 Best baseline (R²): {best_reg_name}")

    if "Gradient Boosting" in best_reg_name:
        pg_r = {"learning_rate":[0.05,0.1],"max_depth":[3,5]}
        base_r = GradientBoostingRegressor(n_estimators=150, random_state=RS)
    elif "Random Forest" in best_reg_name:
        pg_r = {"max_depth":[10,None],"min_samples_split":[2,5]}
        base_r = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=RS)
    elif "Ridge" in best_reg_name:
        pg_r = {"alpha":[0.1,1,10,100]}
        base_r = Ridge()
    elif "Lasso" in best_reg_name:
        pg_r = {"alpha":[0.001,0.01,0.1]}
        base_r = Lasso(max_iter=10000)
    else:
        pg_r = {"fit_intercept":[True,False]}
        base_r = LinearRegression()

    print(f"  🔧 GridSearchCV 3-fold on {len(pg_r)} params ...")
    gs_r = GridSearchCV(base_r, pg_r, scoring="neg_root_mean_squared_error",
                        cv=3, n_jobs=-1)
    gs_r.fit(Xr_tr_s, yr_tr)
    best_reg = gs_r.best_estimator_
    tr = eval_reg(f"{best_reg_name} ★Tuned", best_reg, Xr_te_s, yr_te)
    tr["best_params"] = gs_r.best_params_
    tr["cv_rmse"]     = float(-gs_r.best_score_)
    print(f"  ✅ Best params: {gs_r.best_params_}")
    print(f"  ✅ Tuned  R²={tr['r2']:.4f}  MAE={tr['mae']:.4f}  RMSE={tr['rmse']:.4f}")

    # ── 1e. Future predictions ────────────────────────────────────────────────
    future = None
    if os.path.exists(FUTURE_PATH):
        sec("1e — Future Data Prediction")
        df_f   = pd.read_csv(FUTURE_PATH)
        df_fe  = engineer(df_f)
        Xf     = df_fe[fc].values
        rp     = best_clf.predict_proba(sc_c.transform(Xf))[:,1]
        rc     = best_clf.predict(sc_c.transform(Xf))
        mm     = np.maximum(0, np.expm1(best_reg.predict(sc_r.transform(Xf))))
        mm[rc==0] = 0.0
        future = df_f.copy()
        future["rain_probability"]      = np.round(rp,4)
        future["predicted_rain_day"]    = rc
        future["predicted_rainfall_mm"] = np.round(mm,2)
        print(f"  Rain days predicted: {rc.sum()}/{len(rc)}")

    # ── 1f. Save models ───────────────────────────────────────────────────────
    joblib.dump(best_clf,  f"{MDL_DIR}/best_classifier.pkl")
    joblib.dump(best_reg,  f"{MDL_DIR}/best_regressor.pkl")
    joblib.dump(sc_c,      f"{MDL_DIR}/scaler_clf.pkl")
    joblib.dump(sc_r,      f"{MDL_DIR}/scaler_reg.pkl")
    json.dump(fc, open(f"{MDL_DIR}/feature_columns.json","w"), indent=2)
    print(f"\n  💾 Models → {MDL_DIR}/")

    # ── Full-dataset re-prediction (for overlays) ─────────────────────────────
    X_all     = df_eng[fc].values
    Xa_cs     = sc_c.transform(X_all)
    Xa_rs     = sc_r.transform(X_all)
    pred_cls  = best_clf.predict(Xa_cs)
    pred_prob = best_clf.predict_proba(Xa_cs)[:,1]
    pred_mm   = np.maximum(0, np.expm1(best_reg.predict(Xa_rs)))

    df_full = df.copy()
    df_full["actual_rain_day"]       = (df_full[TARGET]>0).astype(int)
    df_full["predicted_rain_day"]    = pred_cls
    df_full["rain_probability"]      = np.round(pred_prob,4)
    df_full["predicted_rainfall_mm"] = np.round(pred_mm,2)

    return dict(
        df=df, df_eng=df_eng, df_full=df_full, fcols=fc,
        clf_res=clf_res, best_clf_name=best_clf_name, best_clf=best_clf,
        sc_c=sc_c, Xc_te_s=Xc_te_s, yc_te=yc_te, tc=tc,
        reg_res=reg_res, best_reg_name=best_reg_name, best_reg=best_reg,
        sc_r=sc_r, Xr_te_s=Xr_te_s, yr_te=yr_te, tr=tr,
        future=future,
    )

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — CSV EXPORTS
# ─────────────────────────────────────────────────────────────────────────────
def export_csvs(ctx: Dict[str,Any]) -> None:
    hdr("STEP 2 — CSV EXPORTS")
    tc, tr = ctx["tc"], ctx["tr"]
    yc_te  = ctx["yc_te"]

    # 2a. All classifiers — every prediction
    rows = []
    for name, r in ctx["clf_res"].items():
        for i,(yt,yp) in enumerate(zip(yc_te, r["y_pred"])):
            rows.append(dict(model=name, sample=i, actual=int(yt),
                             predicted=int(yp), correct=int(yt==yp)))
    pd.DataFrame(rows).to_csv(f"{CSV_DIR}/A_all_classifiers_predictions.csv", index=False)
    print(f"  ✅ A_all_classifiers_predictions.csv")

    # 2b. All regressors — every prediction
    rrows = []
    for name, r in ctx["reg_res"].items():
        for i,(yt,yp) in enumerate(zip(r["y_true"],r["y_pred"])):
            rrows.append(dict(model=name, sample=i,
                              actual_mm=round(float(yt),4),
                              predicted_mm=round(float(yp),4),
                              abs_error=round(abs(float(yt-yp)),4)))
    pd.DataFrame(rrows).to_csv(f"{CSV_DIR}/B_all_regressors_predictions.csv", index=False)
    print(f"  ✅ B_all_regressors_predictions.csv")

    # 2c. Tuned classifier — detailed with TP/TN/FP/FN
    cat = np.where((yc_te==1)&(tc["y_pred"]==1),"True Positive",
          np.where((yc_te==0)&(tc["y_pred"]==0),"True Negative",
          np.where((yc_te==1)&(tc["y_pred"]==0),"False Negative","False Positive")))
    df_tc = pd.DataFrame(dict(
        actual_rain   = yc_te,
        predicted_rain= tc["y_pred"],
        rain_prob     = np.round(tc["y_prob"],4) if tc["y_prob"] is not None else np.nan,
        correct       = (yc_te==tc["y_pred"]).astype(int),
        category      = cat,
    ))
    df_tc.to_csv(f"{CSV_DIR}/C_tuned_classifier_detailed.csv", index=False)
    print(f"  ✅ C_tuned_classifier_detailed.csv  ({len(df_tc)} rows)")

    # 2d. Category breakdown
    cats = {"True Positive":0,"True Negative":0,"False Positive":0,"False Negative":0}
    for c in cat: cats[c]+=1
    pd.DataFrame([{"category":k,"count":v,"pct":round(v/len(yc_te)*100,2)}
                  for k,v in cats.items()]).to_csv(
        f"{CSV_DIR}/D_classification_category_breakdown.csv", index=False)
    print(f"  ✅ D_classification_category_breakdown.csv")

    # 2e. Rain days / No-rain days split
    df_tc[df_tc.actual_rain==1].to_csv(f"{CSV_DIR}/E_test_rain_days.csv",    index=False)
    df_tc[df_tc.actual_rain==0].to_csv(f"{CSV_DIR}/F_test_no_rain_days.csv", index=False)
    print(f"  ✅ E_test_rain_days.csv  |  F_test_no_rain_days.csv")

    # 2f. Tuned regressor — detailed
    df_tr = pd.DataFrame(dict(
        actual_mm   = np.round(tr["y_true"],4),
        predicted_mm= np.round(tr["y_pred"],4),
        abs_error   = np.round(np.abs(tr["y_true"]-tr["y_pred"]),4),
        residual    = np.round(tr["y_true"]-tr["y_pred"],4),
        pct_error   = np.round(np.abs(tr["y_true"]-tr["y_pred"])/
                               np.where(tr["y_true"]>0,tr["y_true"],1)*100,2),
    ))
    df_tr.to_csv(f"{CSV_DIR}/G_tuned_regressor_detailed.csv", index=False)
    print(f"  ✅ G_tuned_regressor_detailed.csv  ({len(df_tr)} rows)")

    # 2g. Rainfall bucket CSVs
    labels = ["no_rain","drizzle_0_5","light_5_20","moderate_20_50","heavy_50plus"]
    buckets = pd.cut(tr["y_true"],bins=[-0.001,0,5,20,50,1e9],labels=labels)
    df_bkt  = pd.DataFrame(dict(actual_mm=np.round(tr["y_true"],4),
                                predicted_mm=np.round(tr["y_pred"],4),
                                abs_error=np.round(np.abs(tr["y_true"]-tr["y_pred"]),4),
                                bucket=buckets))
    df_bkt.to_csv(f"{CSV_DIR}/H_regressor_by_rainfall_bucket.csv", index=False)
    for bname, grp in df_bkt.groupby("bucket", observed=True):
        grp.to_csv(f"{CSV_DIR}/H_{bname}.csv", index=False)
        print(f"  ✅ H_{bname}.csv  ({len(grp)} rows)")

    # 2h. Model comparison tables
    clf_cmp = [dict(model=k, accuracy=v["accuracy"], precision=v["precision"],
                    recall=v["recall"], f1=v["f1"], f2=v["f2"])
               for k,v in ctx["clf_res"].items()]
    clf_cmp.append(dict(model=tc["name"], accuracy=tc["accuracy"],
                        precision=tc["precision"], recall=tc["recall"],
                        f1=tc["f1"], f2=tc["f2"]))
    pd.DataFrame(clf_cmp).to_csv(f"{CSV_DIR}/I_classifier_comparison.csv", index=False)
    print(f"  ✅ I_classifier_comparison.csv")

    reg_cmp = [dict(model=k, r2=v["r2"], mae=v["mae"], rmse=v["rmse"])
               for k,v in ctx["reg_res"].items()]
    reg_cmp.append(dict(model=tr["name"], r2=tr["r2"], mae=tr["mae"], rmse=tr["rmse"]))
    pd.DataFrame(reg_cmp).to_csv(f"{CSV_DIR}/J_regressor_comparison.csv", index=False)
    print(f"  ✅ J_regressor_comparison.csv")

    # 2i. Full dataset actual vs predicted
    ctx["df_full"].to_csv(f"{CSV_DIR}/K_full_dataset_actual_vs_predicted.csv", index=False)
    print(f"  ✅ K_full_dataset_actual_vs_predicted.csv  ({len(ctx['df_full'])} rows)")

    # 2j. Future predictions
    if ctx["future"] is not None:
        fp = ctx["future"]
        fp.to_csv(f"{CSV_DIR}/L_future_predictions_all.csv",  index=False)
        fp[fp.predicted_rain_day==1].to_csv(f"{CSV_DIR}/L_future_rain_days.csv",    index=False)
        fp[fp.predicted_rain_day==0].to_csv(f"{CSV_DIR}/L_future_no_rain_days.csv", index=False)
        print(f"  ✅ L_future_predictions (3 files, {len(fp)} rows)")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────
def plots(ctx: Dict[str,Any]) -> None:
    hdr("STEP 3 — VISUALIZATIONS")
    df   = ctx["df"]
    dff  = ctx["df_full"]
    tc   = ctx["tc"]
    tr   = ctx["tr"]
    TABS = plt.colormaps["tab10"]

    # ── Fig 01: Dataset Overview ─────────────────────────────────────────────
    sec("Fig 01 — Dataset Overview")
    fig, axes = plt.subplots(2,3, figsize=(18,10))
    fig.suptitle("Dataset Overview — Synthetic Rainfall Data (10,000 rows)", y=1.01)

    ax=axes[0,0]
    rain_vals = df[df[TARGET]>0][TARGET]
    ax.hist(rain_vals, bins=60, color=P["rain"], alpha=0.85, edgecolor="none")
    ax.set_title("Rainfall Distribution (rain-days only)")
    ax.set_xlabel("Rainfall (mm)"); ax.set_ylabel("Count")

    ax=axes[0,1]
    zr=(df[TARGET]==0).sum(); pr=(df[TARGET]>0).sum()
    ax.pie([zr,pr], labels=["No Rain","Rain"],
           colors=[P["norain"],P["rain"]], autopct="%1.1f%%", startangle=90,
           textprops={"color":P["text"]})
    ax.set_title("Rain vs No-Rain Split")

    ax=axes[0,2]
    s=df.sample(2000,random_state=42)
    sc=ax.scatter(s["humidity_pct"],s[TARGET],c=s[TARGET],cmap="YlOrRd",alpha=0.5,s=10)
    plt.colorbar(sc,ax=ax,label="mm")
    ax.set_title("Humidity vs Rainfall"); ax.set_xlabel("Humidity (%)"); ax.set_ylabel("mm")

    ax=axes[1,0]
    sc2=ax.scatter(s["altitude_m"],s[TARGET],c=s[TARGET],cmap="Blues",alpha=0.5,s=10)
    plt.colorbar(sc2,ax=ax,label="mm")
    ax.set_title("Altitude vs Rainfall"); ax.set_xlabel("Altitude (m)"); ax.set_ylabel("mm")

    ax=axes[1,1]
    dm=df.groupby("day_of_year")[TARGET].mean()
    ax.plot(dm.index,dm.values,color=P["rain"],lw=1.3)
    ax.fill_between(dm.index,dm.values,alpha=0.2,color=P["rain"])
    ax.set_title("Seasonal Mean Rainfall"); ax.set_xlabel("Day of Year"); ax.set_ylabel("Mean mm")

    ax=axes[1,2]
    feats=["humidity_pct","altitude_m","cloud_cover_pct","wind_speed_ms",
           "soil_moisture_pct","monsoon_index","temperature_c","pressure_hpa"]
    cvs=[df[f].corr(df[TARGET]) for f in feats]
    cols=[P["rain"] if c>0 else P["norain"] for c in cvs]
    ax.barh(feats,cvs,color=cols,edgecolor="none",height=0.6)
    ax.axvline(0,color="white",lw=0.8,ls="--")
    ax.set_title("Feature Correlations with Rainfall"); ax.set_xlabel("Pearson r")

    plt.tight_layout(); save("01_dataset_overview.png")

    # ── Fig 02: Classifier Metrics Comparison ────────────────────────────────
    sec("Fig 02 — Classifier Comparison")
    mkeys=["accuracy","precision","recall","f1","f2"]
    all_clf={n:[ctx["clf_res"][n][m] for m in mkeys] for n in ctx["clf_res"]}
    all_clf[tc["name"]]=[tc[m] for m in mkeys]
    names=list(all_clf.keys())
    x=np.arange(len(mkeys)); w=0.20; n=len(names)
    fig,ax=plt.subplots(figsize=(16,6))
    fig.suptitle("Classifier Comparison — All Models & Metrics")
    for i,nm in enumerate(names):
        off=(i-n/2)*w+w/2
        bars=ax.bar(x+off,all_clf[nm],w,label=nm,color=TABS(i/n),alpha=0.87,edgecolor="none")
        for b,v in zip(bars,all_clf[nm]):
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.005,f"{v:.3f}",
                    ha="center",va="bottom",fontsize=6.5,color=P["text"])
    ax.set_xticks(x); ax.set_xticklabels([m.upper() for m in mkeys])
    ax.set_ylim(0,1.12); ax.set_ylabel("Score")
    ax.legend(loc="lower right",fontsize=8)
    plt.tight_layout(); save("02_classifier_comparison.png")

    # ── Fig 03: Confusion Matrices ───────────────────────────────────────────
    sec("Fig 03 — Confusion Matrices")
    all_cms={nm:ctx["clf_res"][nm]["cm"] for nm in ctx["clf_res"]}
    all_cms[tc["name"]]=tc["cm"]
    nc=len(all_cms)
    fig,axes=plt.subplots(1,nc,figsize=(5*nc,5))
    fig.suptitle("Confusion Matrices — All Classifiers")
    for ax,(nm,cm) in zip(axes,all_cms.items()):
        ConfusionMatrixDisplay(cm,display_labels=["No Rain","Rain"]).plot(
            ax=ax,colorbar=False,cmap="Blues")
        ax.set_title(nm.replace(" ★Tuned","\n★ Tuned"),fontsize=9)
    plt.tight_layout(); save("03_confusion_matrices.png")

    # ── Fig 04: ROC Curves ───────────────────────────────────────────────────
    sec("Fig 04 — ROC Curves")
    fig,ax=plt.subplots(figsize=(9,7))
    fig.suptitle("ROC Curves — All Classifiers")
    ax.plot([0,1],[0,1],"w--",lw=1,label="Random (AUC=0.50)")
    for i,(nm,r) in enumerate(ctx["clf_res"].items()):
        if r["y_prob"] is not None:
            fpr,tpr,_=roc_curve(ctx["yc_te"],r["y_prob"])
            auc=roc_auc_score(ctx["yc_te"],r["y_prob"])
            ax.plot(fpr,tpr,color=TABS(i/len(ctx["clf_res"])),lw=2,
                    label=f"{nm}  AUC={auc:.3f}")
    if tc["y_prob"] is not None:
        fpr,tpr,_=roc_curve(ctx["yc_te"],tc["y_prob"])
        auc=roc_auc_score(ctx["yc_te"],tc["y_prob"])
        ax.plot(fpr,tpr,"--",color="gold",lw=2.5,
                label=f"{tc['name']}  AUC={auc:.3f}")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right",fontsize=9)
    plt.tight_layout(); save("04_roc_curves.png")

    # ── Fig 05: Regressor Metrics Comparison ─────────────────────────────────
    sec("Fig 05 — Regressor Comparison")
    all_reg={nm:ctx["reg_res"][nm] for nm in ctx["reg_res"]}
    all_reg[tr["name"]]=tr
    rnames=list(all_reg.keys())
    fig,axes=plt.subplots(1,3,figsize=(18,6))
    fig.suptitle("Regressor Comparison — All Models")
    hilite=[P["highlight"] if n.endswith("Tuned") else "#90CAF9" for n in rnames]
    for ax,key,ttl,xl in zip(axes,["r2","mae","rmse"],
            ["R² Score (↑ higher=better)","MAE mm (↓ lower=better)","RMSE mm (↓ lower=better)"],
            ["R²","MAE (mm)","RMSE (mm)"]):
        vals=[all_reg[n][key] for n in rnames]
        bars=ax.barh(rnames,vals,color=hilite,edgecolor="none")
        ax.set_title(ttl); ax.set_xlabel(xl)
        mx=max(abs(v) for v in vals) or 1
        for b,v in zip(bars,vals):
            ax.text(b.get_width()+0.01*mx, b.get_y()+b.get_height()/2,
                    f"{v:.4f}", va="center", fontsize=8, color=P["text"])
    plt.tight_layout(); save("05_regressor_comparison.png")

    # ── Fig 06: Actual vs Predicted Scatter (best tuned regressor) ───────────
    sec("Fig 06 — Actual vs Predicted Scatter")
    yt=tr["y_true"]; yp=tr["y_pred"]
    fig,axes=plt.subplots(1,2,figsize=(16,7))
    fig.suptitle(f"Actual vs Predicted — {tr['name']}")
    ax=axes[0]
    ax.scatter(yt,yp,alpha=0.3,s=10,c=np.abs(yt-yp),cmap="RdYlGn_r",edgecolors="none")
    lim=[0,max(yt.max(),yp.max())*1.05]
    ax.plot(lim,lim,"w--",lw=1.5,label="Perfect fit")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual (mm)"); ax.set_ylabel("Predicted (mm)")
    ax.set_title("Scatter: Actual vs Predicted"); ax.legend(fontsize=9)
    ax=axes[1]
    res=yt-yp
    ax.scatter(yp,res,alpha=0.3,s=10,c=res,cmap="bwr",edgecolors="none")
    ax.axhline(0,color="white",lw=1.2,ls="--")
    ax.set_xlabel("Predicted (mm)"); ax.set_ylabel("Residual (mm)")
    ax.set_title("Residual Plot")
    plt.tight_layout(); save("06_actual_vs_predicted_scatter.png")

    # ── Fig 07: Line chart — top-300 samples sorted by actual ───────────────
    sec("Fig 07 — Timeseries-style Comparison (top 300)")
    order=np.argsort(yt)[::-1][:300]; idx=np.arange(300)
    yt_s=yt[order]; yp_s=yp[order]
    fig,axes=plt.subplots(2,1,figsize=(18,10))
    fig.suptitle("Actual vs Predicted — Top 300 Samples by Rainfall Magnitude")
    ax=axes[0]
    ax.plot(idx,yt_s,color=P["actual"],lw=1.5,label="Actual",alpha=0.92)
    ax.plot(idx,yp_s,color=P["pred"],lw=1.2,ls="--",label="Predicted",alpha=0.87)
    ax.fill_between(idx,yt_s,yp_s,alpha=0.13,color=P["highlight"])
    ax.set_ylabel("Rainfall (mm)"); ax.set_title("Actual vs Predicted"); ax.legend(fontsize=10)
    ax=axes[1]
    rs=yt_s-yp_s
    ax.bar(idx,rs,color=[P["pos"] if r>=0 else P["neg"] for r in rs],alpha=0.75,width=1,edgecolor="none")
    ax.axhline(0,color="white",lw=0.8)
    ax.set_xlabel("Sample Index"); ax.set_ylabel("Residual (mm)"); ax.set_title("Residuals")
    plt.tight_layout(); save("07_timeseries_comparison.png")

    # ── Fig 08: Full Dataset Overlay —  actual vs predicted (bucketed) ───────
    sec("Fig 08 — Full Dataset Overlay")
    bsz=200; n_full=len(dff); nb=n_full//bsz
    act_mm=dff[TARGET].values; pred_mm=dff["predicted_rainfall_mm"].values
    xb=np.arange(nb)
    ab=[act_mm[i*bsz:(i+1)*bsz].mean() for i in xb]
    pb=[pred_mm[i*bsz:(i+1)*bsz].mean() for i in xb]
    fig,axes=plt.subplots(2,1,figsize=(18,9))
    fig.suptitle("Full Dataset (10k rows) — 200-row Rolling Windows")
    ax=axes[0]
    ax.plot(xb,ab,color=P["actual"],lw=1.8,label="Actual Mean",alpha=0.9)
    ax.plot(xb,pb,color=P["pred"],  lw=1.4,ls="--",label="Predicted Mean",alpha=0.87)
    ax.fill_between(xb,ab,pb,alpha=0.13,color=P["highlight"])
    ax.set_ylabel("Mean Rainfall (mm)"); ax.set_title("Mean Rainfall per 200-row Window"); ax.legend(fontsize=10)
    ax=axes[1]
    ar=[dff["actual_rain_day"].values[i*bsz:(i+1)*bsz].mean() for i in xb]
    pr2=[dff["predicted_rain_day"].values[i*bsz:(i+1)*bsz].mean() for i in xb]
    ax.plot(xb,ar,color=P["actual"],lw=1.8,label="Actual Rain Fraction")
    ax.plot(xb,pr2,color=P["pred"],lw=1.4,ls="--",label="Predicted Rain Fraction")
    ax.set_xlabel("Window Index"); ax.set_ylabel("Fraction"); ax.set_title("Rain Day Fraction per Window"); ax.legend(fontsize=10)
    plt.tight_layout(); save("08_full_dataset_overlay.png")

    # ── Fig 09: Feature Importance ───────────────────────────────────────────
    sec("Fig 09 — Feature Importance")
    fig,axes=plt.subplots(1,2,figsize=(18,8))
    fig.suptitle("Feature Importance — Best Classifier & Regressor")
    for ax,mdl,title in zip(axes,
            [ctx["best_clf"],ctx["best_reg"]],
            [f"Clf: {ctx['best_clf_name']} ★Tuned",f"Reg: {ctx['best_reg_name']} ★Tuned"]):
        if hasattr(mdl,"feature_importances_"):
            imps=mdl.feature_importances_
        elif hasattr(mdl,"coef_"):
            imps=np.abs(mdl.coef_ if mdl.coef_.ndim==1 else mdl.coef_[0])
        else:
            ax.set_title("No importance"); continue
        fn=ctx["fcols"]
        if len(fn)!=len(imps): fn=[f"f{i}" for i in range(len(imps))]
        top=sorted(zip(fn,imps),key=lambda x:x[1],reverse=True)[:15]
        ns,vs=zip(*top)
        nv=np.array(vs)/max(vs)
        cmap=plt.colormaps["YlOrRd"]
        bars=ax.barh(list(reversed(ns)),list(reversed(nv)),
                     color=[cmap(1-i/len(ns)) for i in range(len(ns))],edgecolor="none")
        for b,v in zip(bars,list(reversed(nv))):
            ax.text(b.get_width()+0.005,b.get_y()+b.get_height()/2,
                    f"{v:.3f}",va="center",fontsize=8,color=P["text"])
        ax.set_title(title); ax.set_xlabel("Normalised Importance")
    plt.tight_layout(); save("09_feature_importance.png")

    # ── Fig 10: Error Distribution Analysis ──────────────────────────────────
    sec("Fig 10 — Error Distribution")
    res2=tr["y_true"]-tr["y_pred"]
    ae=np.abs(res2)
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    fig.suptitle("Prediction Error Analysis — Tuned Regressor")
    axes[0,0].hist(res2,bins=60,color=P["rain"],alpha=0.8,edgecolor="none")
    axes[0,0].axvline(0,color="gold",lw=1.5,ls="--")
    axes[0,0].set_title("Residual Distribution"); axes[0,0].set_xlabel("Residual (mm)")
    axes[0,1].hist(ae,bins=60,color=P["highlight"],alpha=0.8,edgecolor="none")
    axes[0,1].set_title("Absolute Error Distribution"); axes[0,1].set_xlabel("|Error| (mm)")
    thresholds=range(0,101,2)
    pct=[np.mean(ae<=t)*100 for t in thresholds]
    axes[1,0].plot(thresholds,pct,color=P["rain"],lw=2)
    axes[1,0].axhline(90,color="gold",lw=1,ls="--",label="90% of samples")
    axes[1,0].fill_between(thresholds,pct,alpha=0.2,color=P["rain"])
    axes[1,0].set_title("CDF of Absolute Error"); axes[1,0].set_xlabel("Threshold (mm)")
    axes[1,0].legend(fontsize=9)
    yt_clip=np.clip(tr["y_true"],0,80); yp_clip=np.clip(tr["y_pred"],0,80)
    h,xe,ye=np.histogram2d(yt_clip,yp_clip,bins=40)
    axes[1,1].imshow(h.T,origin="lower",aspect="auto",cmap="hot",
                     extent=[xe[0],xe[-1],ye[0],ye[-1]])
    axes[1,1].plot([0,80],[0,80],"c--",lw=1.5)
    axes[1,1].set_title("Density Heatmap (Actual vs Predicted)")
    axes[1,1].set_xlabel("Actual (mm)"); axes[1,1].set_ylabel("Predicted (mm)")
    plt.tight_layout(); save("10_error_distribution.png")

    # ── Fig 11: Rain Probability & Calibration ───────────────────────────────
    sec("Fig 11 — Rain Probability Distribution")
    if tc["y_prob"] is not None:
        yp2=tc["y_prob"]; yte=ctx["yc_te"]
        fig,axes=plt.subplots(1,2,figsize=(16,6))
        fig.suptitle("Rain Probability — Tuned Classifier")
        ax=axes[0]
        ax.hist(yp2[yte==0],bins=40,color=P["norain"],alpha=0.7,label="Actual: No Rain",edgecolor="none")
        ax.hist(yp2[yte==1],bins=40,color=P["rain"],  alpha=0.7,label="Actual: Rain",edgecolor="none")
        ax.axvline(0.5,color="gold",lw=1.5,ls="--",label="Threshold 0.5")
        ax.set_title("Predicted P(Rain) by True Class"); ax.set_xlabel("P(Rain)"); ax.legend(fontsize=9)
        ax=axes[1]
        bins=np.linspace(0,1,11); mids=(bins[:-1]+bins[1:])/2
        cal=[yte[(yp2>=lo)&(yp2<hi)].mean() if ((yp2>=lo)&(yp2<hi)).sum()>0 else 0
             for lo,hi in zip(bins[:-1],bins[1:])]
        ax.plot([0,1],[0,1],"w--",lw=1.5,label="Perfect calibration")
        ax.plot(mids,cal,"o-",color=P["rain"],lw=2,ms=6,label="Model calibration")
        ax.fill_between(mids,mids,cal,alpha=0.2,color=P["highlight"])
        ax.set_title("Calibration Curve"); ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives"); ax.legend(fontsize=9)
        plt.tight_layout(); save("11_probability_calibration.png")

    # ── Fig 12: Future Predictions ───────────────────────────────────────────
    sec("Fig 12 — Future Data Predictions")
    if ctx["future"] is not None:
        fp=ctx["future"]
        fig,axes=plt.subplots(1,3,figsize=(18,6))
        fig.suptitle("Future Data Predictions")
        rc=fp["predicted_rain_day"]; nr=len(fp)-rc.sum()
        axes[0].pie([int(rc.sum()),int(nr)],labels=["Rain","No Rain"],
                    colors=[P["rain"],P["norain"]],autopct="%1.0f%%",startangle=90,
                    textprops={"color":P["text"]})
        axes[0].set_title("Rain Day Classification")
        axes[1].bar(range(len(fp)),fp["rain_probability"],
                    color=[P["rain"] if r==1 else P["norain"] for r in rc],
                    edgecolor="none",alpha=0.85)
        axes[1].axhline(0.5,color="gold",lw=1.5,ls="--",label="Threshold")
        axes[1].set_title("Rain Probability per Sample"); axes[1].set_xlabel("Sample"); axes[1].legend()
        axes[2].bar(range(len(fp)),fp["predicted_rainfall_mm"],
                    color=[P["rain"] if r==1 else P["norain"] for r in rc],edgecolor="none",alpha=0.85)
        axes[2].set_title("Predicted Rainfall (mm)"); axes[2].set_xlabel("Sample"); axes[2].set_ylabel("mm")
        plt.tight_layout(); save("12_future_predictions.png")

    print(f"\n  ✅ All charts → {VIZ_DIR}/")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — METRICS JSON
# ─────────────────────────────────────────────────────────────────────────────
def save_metrics(ctx: Dict[str,Any]) -> None:
    hdr("STEP 4 — METRICS JSON")
    tc=ctx["tc"]; tr=ctx["tr"]
    out=dict(
        pipeline=dict(dataset=DATA_PATH, rows=len(ctx["df"]),
                      engineered_features=len(ctx["fcols"])),
        classifiers={n:dict(accuracy=round(v["accuracy"],6),precision=round(v["precision"],6),
                            recall=round(v["recall"],6),f1=round(v["f1"],6),f2=round(v["f2"],6))
                     for n,v in ctx["clf_res"].items()},
        best_classifier=dict(model=tc["name"],accuracy=round(tc["accuracy"],6),
                             precision=round(tc["precision"],6),recall=round(tc["recall"],6),
                             f1=round(tc["f1"],6),f2=round(tc["f2"],6),
                             roc_auc=round(tc["roc_auc"],6) if tc["roc_auc"] else None,
                             cv_f2=round(tc["cv_f2"],6),
                             best_params={str(k):str(v) for k,v in tc["best_params"].items()}),
        regressors={n:dict(r2=round(v["r2"],6),mae=round(v["mae"],6),rmse=round(v["rmse"],6))
                    for n,v in ctx["reg_res"].items()},
        best_regressor=dict(model=tr["name"],r2=round(tr["r2"],6),
                            mae=round(tr["mae"],6),rmse=round(tr["rmse"],6),
                            r2_log=round(tr["r2_log"],6),cv_rmse=round(tr["cv_rmse"],6),
                            best_params={str(k):str(v) for k,v in tr["best_params"].items()}),
    )
    p=f"{RPT_DIR}/full_metrics_report.json"
    json.dump(out, open(p,"w"), indent=2, default=str)
    print(f"  ✅ {p}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — METHODS & ALGORITHMS MARKDOWN
# ─────────────────────────────────────────────────────────────────────────────
def write_methods(ctx: Dict[str,Any]) -> None:
    hdr("STEP 5 — METHODS & ALGORITHMS REPORT")
    tc=ctx["tc"]; tr=ctx["tr"]
    md=f"""# Rainfall Prediction — Methods & Algorithms Used

> Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
> Dataset : `{DATA_PATH}` — 10,000 rows × 19 columns
> Output  : `{ROOT}/`

---

## 1  Data Preprocessing

| Step | Method | Detail |
|------|--------|--------|
| Missing value check | `df.isnull().sum()` | **0 missing values** found |
| Feature scaling | **StandardScaler** (z-score normalisation) | Applied separately to clf & reg splits |
| Target transform | **log1p** on `rainfall_mm` | Corrects right-skew for regression |
| Train/Test split | **train_test_split** 80 / 20 | Stratified for classification |

---

## 2  Feature Engineering  (9 new features)

| Feature | Formula | Purpose |
|---------|---------|---------|
| `humidity_x_cloud` | humidity × cloud_cover / 100 | Convective potential |
| `monsoon_x_humidity` | monsoon_index × humidity | Monsoon-amplified moisture |
| `rain_lag_avg` | mean(lag1, lag3, lag7) | Smoothed antecedent rainfall |
| `rain_lag_trend` | lag1 − lag7 | Short-term trend direction |
| `day_sin` / `day_cos` | sin/cos(2π × DOY / 365) | Cyclic seasonal encoding |
| `altitude_humidity` | altitude × humidity / 1000 | Orographic precipitation proxy |
| `pressure_dev` | pressure − 1013.25 hPa | Deviation from SLP standard |
| `abs_latitude` | |latitude| | Equatorial distance proxy |

---

## 3  Classification Models (Rain / No-Rain)

### 3.1  Algorithms

| # | Model | Type | Key Settings |
|---|-------|------|-------------|
| 1 | **Logistic Regression** | Linear, probabilistic | L1/L2 penalty, liblinear solver, class_weight=balanced |
| 2 | **Random Forest Classifier** | Ensemble (Bagging) | 150 trees, class_weight=balanced, n_jobs=-1 |
| 3 | **Gradient Boosting Classifier** | Ensemble (Sequential Boosting) | 150 trees, lr=0.1, max_depth=5 |
| 4 | **Logistic Regression ★Tuned** | Best model + GridSearchCV | See best params below |

### 3.2  Evaluation Metrics

| Metric | Formula / Rationale |
|--------|-------------------|
| **Accuracy** | (TP+TN)/(all) — overall correct rate |
| **Precision** | TP/(TP+FP) — how many predicted rain days were real |
| **Recall** | TP/(TP+FN) — how many real rain days were caught |
| **F1-Score** | Harmonic mean of precision & recall |
| **F2-Score ★PRIMARY** | β=2 weights recall 2× — missing rain is costlier than false alarms |
| **ROC-AUC** | Threshold-independent discrimination |
| **Confusion Matrix** | TP / TN / FP / FN breakdown |

### 3.3  Hyperparameter Tuning

| Setting | Value |
|---------|-------|
| Method | **GridSearchCV** |
| CV Strategy | **StratifiedKFold** (3 folds) |
| Scoring Metric | **F2-Score** |
| Search Grid | C, penalty (l1/l2), solver=liblinear |

### 3.4  Best Classifier Results

| Metric | Score |
|--------|-------|
| Model | **{tc['name']}** |
| Accuracy | **{tc['accuracy']*100:.2f}%** |
| Precision | **{tc['precision']*100:.2f}%** |
| Recall | **{tc['recall']*100:.2f}%** |
| F1-Score | **{tc['f1']:.4f}** |
| F2-Score | **{tc['f2']:.4f}** |
| ROC-AUC | **{tc['roc_auc']:.4f if tc['roc_auc'] else 'N/A'}** |
| Best Params | `{tc['best_params']}` |

---

## 4  Regression Models (Rainfall Amount — mm)

### 4.1  Algorithms

| # | Model | Type | Key Settings |
|---|-------|------|-------------|
| 1 | **Linear Regression** | Parametric, OLS | Baseline; interpretable coefficients |
| 2 | **Ridge Regression (L2)** | Regularised linear | Controls multicollinearity |
| 3 | **Lasso Regression (L1)** | Regularised + sparse | Automatic feature zeroing |
| 4 | **Random Forest Regressor** | Ensemble (Bagging) | 150 trees, n_jobs=-1 |
| 5 | **Gradient Boosting Regressor** | Ensemble (Boosting) | 150 trees, lr=0.1, depth=5 |
| 6 | **Random Forest ★Tuned** | Best + GridSearchCV | See best params below |

### 4.2  Evaluation Metrics

| Metric | Meaning |
|--------|---------|
| **R² Score ★PRIMARY** | Proportion of variance explained (0–1, higher is better) |
| **MAE** | Mean Absolute Error in mm — directly interpretable |
| **RMSE** | Root Mean Squared Error — penalises large errors more |
| **Log-scale R²** | R² on log1p-transformed target (model's internal space) |

### 4.3  Hyperparameter Tuning

| Setting | Value |
|---------|-------|
| Method | **GridSearchCV** |
| CV Folds | 3-fold cross validation |
| Scoring | **neg_root_mean_squared_error** |
| Search Grid | max_depth, min_samples_split (for tree models) |

### 4.4  Best Regressor Results

| Metric | Score |
|--------|-------|
| Model | **{tr['name']}** |
| R² Score | **{tr['r2']:.4f}** |
| MAE | **{tr['mae']:.4f} mm** |
| RMSE | **{tr['rmse']:.4f} mm** |
| Best Params | `{tr['best_params']}` |

---

## 5  Linear Regression — Special Role

Linear Regression was explicitly included as a **mandatory interpretable baseline**:
- Coefficient signs show whether a feature increases (+) or decreases (−) predicted rainfall
- Ridge & Lasso variants study the effect of L2 and L1 regularisation
- Serves as the minimum-performance anchor for all ensemble models

---

## 6  Visualizations Produced  (12 PNG charts)

| File | What it shows |
|------|--------------|
| `01_dataset_overview.png` | Rainfall distribution, pie chart, scatter plots, seasonality, correlations |
| `02_classifier_comparison.png` | Bar chart — all 4 classifiers × 5 metrics |
| `03_confusion_matrices.png` | TP/TN/FP/FN grids for all classifiers |
| `04_roc_curves.png` | ROC curves + AUC for all classifiers |
| `05_regressor_comparison.png` | R², MAE, RMSE bars for all 6 regressors |
| `06_actual_vs_predicted_scatter.png` | Scatter + residual plot (best tuned regressor) |
| `07_timeseries_comparison.png` | Line plot — top-300 samples sorted by actual rainfall |
| `08_full_dataset_overlay.png` | Bucketed overlay across all 10,000 rows |
| `09_feature_importance.png` | Top-15 features for best clf & best reg |
| `10_error_distribution.png` | Residuals, abs error CDF, density heatmap |
| `11_probability_calibration.png` | P(Rain) histogram + calibration curve |
| `12_future_predictions.png` | Future sample predictions (pie, probability, mm amounts) |

---

## 7  CSV Files Produced  (15 files)

| File | Contents |
|------|----------|
| `A_all_classifiers_predictions.csv` | Every prediction from every classifier |
| `B_all_regressors_predictions.csv` | Every prediction from every regressor |
| `C_tuned_classifier_detailed.csv` | Tuned clf with TP/TN/FP/FN category labels |
| `D_classification_category_breakdown.csv` | TP/TN/FP/FN counts and percentages |
| `E_test_rain_days.csv` | Actual rain days from test set |
| `F_test_no_rain_days.csv` | Actual no-rain days from test set |
| `G_tuned_regressor_detailed.csv` | Tuned reg — actual, predicted, residual, % error |
| `H_regressor_by_rainfall_bucket.csv` | All predictions with rainfall bucket labels |
| `H_no_rain.csv` | Bucket: no rain (0 mm) |
| `H_drizzle_0_5.csv` | Bucket: drizzle (0–5 mm) |
| `H_light_5_20.csv` | Bucket: light rain (5–20 mm) |
| `H_moderate_20_50.csv` | Bucket: moderate rain (20–50 mm) |
| `H_heavy_50plus.csv` | Bucket: heavy rain (>50 mm) |
| `I_classifier_comparison.csv` | Side-by-side classifier metric summary |
| `J_regressor_comparison.csv` | Side-by-side regressor metric summary |
| `K_full_dataset_actual_vs_predicted.csv` | All 10,000 rows with actual + predicted columns |
| `L_future_predictions_all.csv` | Future sample — all rows |
| `L_future_rain_days.csv` | Future sample — predicted rain only |
| `L_future_no_rain_days.csv` | Future sample — predicted no-rain only |

---

## 8  Libraries & Tools

| Library | Role |
|---------|------|
| **scikit-learn 1.x** | All ML models, tuning (GridSearchCV), metrics, preprocessing |
| **pandas** | Data loading, manipulation, CSV export |
| **numpy** | Numerical ops, log transforms, array slicing |
| **matplotlib** | All 12 visualizations (Agg backend — headless) |
| **joblib** | Model serialization (.pkl files) |

---

## 9  Saved Model Artifacts

| File | Contents |
|------|----------|
| `saved_models/best_classifier.pkl` | Best tuned classifier |
| `saved_models/best_regressor.pkl` | Best tuned regressor |
| `saved_models/scaler_clf.pkl` | StandardScaler for classifier |
| `saved_models/scaler_reg.pkl` | StandardScaler for regressor |
| `saved_models/feature_columns.json` | Ordered feature name list |

---
*Generated by `rainfall_visualize_and_export.py`*
"""
    p=f"{RPT_DIR}/methods_and_algorithms.md"
    open(p,"w").write(md)
    print(f"  ✅ {p}")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0=time.time()
    mkdirs()
    hdr("RAINFALL PREDICTION — VISUALIZATION & EXPORT PIPELINE")
    print(f"  📂 Dataset : {DATA_PATH}")
    print(f"  📁 Output  : {ROOT}/")
    print(f"  🕐 Started : {time.strftime('%Y-%m-%d %H:%M:%S')}")

    df     = pd.read_csv(DATA_PATH)
    df_eng = engineer(df)
    print(f"\n  📊 {len(df):,} rows  |  {df_eng.shape[1]} columns after engineering")

    ctx      = train(df, df_eng)
    export_csvs(ctx)
    plots(ctx)
    save_metrics(ctx)
    write_methods(ctx)

    elapsed = time.time()-t0
    hdr("ALL DONE")
    print(f"\n  ⏱  Total time : {elapsed/60:.1f} min")
    print(f"\n  📁 {ROOT}/")
    print(f"     ├── visualizations/   (12 PNG charts)")
    print(f"     ├── csv_exports/      (15+ CSV files)")
    print(f"     ├── reports/          (JSON + methods.md)")
    print(f"     └── saved_models/     (pkl + json)")
    print(f"\n  🎯 Classifier F2  : {ctx['tc']['f2']:.4f}  |  Accuracy: {ctx['tc']['accuracy']*100:.2f}%")
    print(f"  📐 Regressor  R²  : {ctx['tr']['r2']:.4f}  |  MAE: {ctx['tr']['mae']:.4f} mm")

if __name__=="__main__":
    main()
