"""
Step 2 - Model training, tuning, evaluation and export.

For each target (BOD removal %, COD removal %):
  * 80/20 train/test split, stratified on target quintiles (seed 42)
  * 11 candidate regressors inside one leakage-safe sklearn Pipeline
    (median imputation + missing-indicators + scaling + one-hot, all fitted
    on the training fold only)
  * RandomizedSearchCV (5-fold) for the ensemble learners
  * model selection on CROSS-VALIDATION RMSE (the test set is touched once)
  * robustness checks: core-8-input ablation and leave-microorganism-out CV
  * split-conformal 90 % prediction interval from out-of-fold residuals
Outputs: models/<target>_model.joblib, reports/model_results.csv, reports/metrics.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor, VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import (GroupKFold, KFold, RandomizedSearchCV,
                                     cross_val_predict, train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from preprocess import CATEGORICAL_FEATURES, MODEL_CSV, NUMERIC_FEATURES, TARGETS

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)

CORE_NUMERIC = ["pH_initial", "temp_C", "time_d", "MLSS_mgL", "light_umol_m2_s",
                "init_COD_mgL", "init_BOD_mgL"]
CORE_CATEGORICAL = ["microorganism"]


def make_preprocessor(num, cat) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2,
                                                   sparse_output=False))]), cat),
    ])


def candidates() -> dict:
    """name -> (estimator, search space or None, supports sample_weight)"""
    return {
        "Linear Regression": (LinearRegression(), None, True),
        "Ridge Regression": (RidgeCV(alphas=np.logspace(-3, 3, 25)), None, True),
        "Lasso Regression": (LassoCV(cv=5, random_state=SEED, max_iter=20000), None, True),
        "K-Nearest Neighbours": (KNeighborsRegressor(), {"model__n_neighbors": [3, 5, 7, 9, 11],
                                                          "model__weights": ["uniform", "distance"]}, False),
        "Support Vector Regression": (SVR(), {"model__C": np.logspace(-1, 3, 20),
                                              "model__epsilon": [0.1, 0.5, 1, 2],
                                              "model__gamma": ["scale", 0.01, 0.03, 0.1]}, True),
        "Decision Tree": (DecisionTreeRegressor(random_state=SEED),
                          {"model__max_depth": [3, 4, 5, 6, 8, None],
                           "model__min_samples_leaf": [1, 2, 4, 8]}, True),
        "Random Forest": (RandomForestRegressor(random_state=SEED, n_jobs=-1),
                          {"model__n_estimators": [300, 500, 800],
                           "model__max_depth": [None, 6, 10, 16],
                           "model__min_samples_leaf": [1, 2, 3],
                           "model__max_features": [0.3, 0.5, 0.7, 1.0]}, True),
        "Extra Trees": (ExtraTreesRegressor(random_state=SEED, n_jobs=-1),
                        {"model__n_estimators": [300, 500, 800],
                         "model__max_depth": [None, 8, 14],
                         "model__min_samples_leaf": [1, 2, 3],
                         "model__max_features": [0.3, 0.5, 0.7, 1.0]}, True),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED),
                              {"model__n_estimators": [200, 400, 700],
                               "model__learning_rate": [0.02, 0.05, 0.1],
                               "model__max_depth": [2, 3, 4],
                               "model__subsample": [0.7, 0.85, 1.0],
                               "model__min_samples_leaf": [1, 3, 5]}, True),
        "XGBoost": (XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0),
                    {"model__n_estimators": [300, 600, 900],
                     "model__learning_rate": [0.02, 0.05, 0.1],
                     "model__max_depth": [2, 3, 4, 6],
                     "model__subsample": [0.7, 0.85, 1.0],
                     "model__colsample_bytree": [0.5, 0.7, 1.0],
                     "model__reg_lambda": [0.5, 1, 3, 10]}, True),
        "LightGBM": (LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=-1),
                     {"model__n_estimators": [300, 600, 900],
                      "model__learning_rate": [0.02, 0.05, 0.1],
                      "model__num_leaves": [7, 15, 31],
                      "model__min_child_samples": [5, 10, 20],
                      "model__subsample": [0.7, 0.85, 1.0],
                      "model__subsample_freq": [1],
                      "model__colsample_bytree": [0.5, 0.7, 1.0]}, True),
    }


def metrics(y, p) -> dict:
    return {"R2": r2_score(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": mean_absolute_error(y, p), "MAPE_%": 100 * mean_absolute_percentage_error(y, p)}


def fit_params(pipe_supports_weight: bool, w) -> dict:
    return {"model__sample_weight": w} if pipe_supports_weight else {}


def train_target(df: pd.DataFrame, label: str, target: str) -> tuple[dict, list[dict]]:
    data = df[df[target].notna()].reset_index(drop=True)
    X, y, w = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES], data[target].values, data["sample_weight"].values
    bins = pd.qcut(y, 5, labels=False, duplicates="drop")
    X_tr, X_te, y_tr, y_te, w_tr, w_te, idx_tr, idx_te = train_test_split(
        X, y, w, data.index, test_size=0.2, random_state=SEED, stratify=bins)

    rows, fitted = [], {}
    for name, (est, space, sw) in candidates().items():
        pipe = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("model", est)])
        if space:
            search = RandomizedSearchCV(pipe, space, n_iter=25, cv=CV, scoring="neg_root_mean_squared_error",
                                        random_state=SEED, n_jobs=-1)
            search.fit(X_tr, y_tr, **fit_params(sw, w_tr))
            pipe, best_params = search.best_estimator_, search.best_params_
        else:
            pipe.fit(X_tr, y_tr, **fit_params(sw, w_tr))
            best_params = {}
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=CV, params=fit_params(sw, w_tr))
        cv_m = metrics(y_tr, oof)
        test_m = metrics(y_te, np.clip(pipe.predict(X_te), 0, 100))
        fitted[name] = (pipe, sw, oof)
        rows.append({"target": label, "model": name, "CV_R2": cv_m["R2"], "CV_RMSE": cv_m["RMSE"],
                     "Test_R2": test_m["R2"], "Test_RMSE": test_m["RMSE"], "Test_MAE": test_m["MAE"],
                     "Test_MAPE_%": test_m["MAPE_%"],
                     "params": json.dumps({k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                           for k, v in best_params.items()})})
        print(f"  [{label}] {name:<26} CV R2={cv_m['R2']:.3f}  Test R2={test_m['R2']:.3f}  RMSE={test_m['RMSE']:.2f}")

    # soft-voting ensemble of the 3 best (by CV RMSE) weight-aware models
    ranked = sorted([r for r in rows if fitted[r["model"]][1]], key=lambda r: r["CV_RMSE"])[:3]
    top = [r["model"] for r in ranked]
    vote = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                     ("model", VotingRegressor([(n.replace(" ", "_"), fitted[n][0].named_steps["model"]) for n in top]))])
    vote.fit(X_tr, y_tr, model__sample_weight=w_tr)
    oof = cross_val_predict(vote, X_tr, y_tr, cv=CV, params={"model__sample_weight": w_tr})
    cv_m, test_m = metrics(y_tr, oof), metrics(y_te, np.clip(vote.predict(X_te), 0, 100))
    fitted["Voting Ensemble"] = (vote, True, oof)
    rows.append({"target": label, "model": "Voting Ensemble", "CV_R2": cv_m["R2"], "CV_RMSE": cv_m["RMSE"],
                 "Test_R2": test_m["R2"], "Test_RMSE": test_m["RMSE"], "Test_MAE": test_m["MAE"],
                 "Test_MAPE_%": test_m["MAPE_%"], "params": json.dumps({"members": top})})
    print(f"  [{label}] {'Voting Ensemble':<26} CV R2={cv_m['R2']:.3f}  Test R2={test_m['R2']:.3f}  RMSE={test_m['RMSE']:.2f}")

    # ---- select on CV RMSE -----------------------------------------------------
    best_name = min(rows, key=lambda r: r["CV_RMSE"])["model"]
    best_pipe, best_sw, best_oof = fitted[best_name]
    q90 = float(np.quantile(np.abs(y_tr - best_oof), 0.90))  # split-conformal half-width

    # ---- robustness 1: only the 8 core user inputs -------------------------------
    core_pipe = Pipeline([("prep", make_preprocessor(CORE_NUMERIC, CORE_CATEGORICAL)),
                          ("model", clone(best_pipe.named_steps["model"]))])
    core_pipe.fit(X_tr, y_tr, **fit_params(best_sw, w_tr))
    core_test = metrics(y_te, np.clip(core_pipe.predict(X_te), 0, 100))

    # ---- robustness 2: leave-microorganism-out (unseen organism) -----------------
    groups = data["microorganism"].values
    gkf = GroupKFold(n_splits=5)
    oof_g = cross_val_predict(best_pipe, X, y, cv=gkf, groups=groups, params=fit_params(best_sw, w))
    group_m = metrics(y, oof_g)

    # ---- refit best model on ALL labelled data for deployment --------------------
    final = clone(best_pipe)
    final.fit(X, y, **fit_params(best_sw, w))

    test_pred = np.clip(best_pipe.predict(X_te), 0, 100)
    bundle = {
        "target": target, "label": label, "model_name": best_name, "pipeline": final,
        "eval_pipeline": best_pipe, "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES, "interval_q90": q90,
        "test": {"y": y_te.tolist(), "pred": test_pred.tolist(), "row_id": data.loc[idx_te, "row_id"].tolist()},
        "oof": {"y": y_tr.tolist(), "pred": best_oof.tolist()},
        "n_train": len(y_tr), "n_test": len(y_te),
    }
    summary = {
        "best_model": best_name, "n_rows": len(data), "n_train": len(y_tr), "n_test": len(y_te),
        "test": metrics(y_te, test_pred), "cv": metrics(y_tr, best_oof),
        "core_inputs_only_test": core_test, "leave_microorganism_out": group_m,
        "conformal_90_halfwidth": q90,
    }
    print(f"  [{label}] BEST = {best_name} | test R2 {summary['test']['R2']:.3f} | core-only R2 "
          f"{core_test['R2']:.3f} | unseen-organism R2 {group_m['R2']:.3f} | 90% PI +/-{q90:.1f}")
    return {"bundle": bundle, "summary": summary}, rows


def main():
    df = pd.read_csv(MODEL_CSV)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    all_rows, summaries = [], {}
    for label, target in TARGETS.items():
        print(f"\n=== Training {label} removal model ({target}) ===")
        res, rows = train_target(df, label, target)
        joblib.dump(res["bundle"], MODELS / f"{label}_model.joblib")
        summaries[label] = res["summary"]
        all_rows += rows
    pd.DataFrame(all_rows).to_csv(REPORTS / "model_results.csv", index=False)
    (REPORTS / "metrics.json").write_text(json.dumps(summaries, indent=2, default=float))

    # defaults used by the app to pre-fill advanced inputs per microorganism
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    defaults = {"global": df[num_cols].median(numeric_only=True).to_dict(),
                "by_microorganism": df.groupby("microorganism")[num_cols].median(numeric_only=True)
                .apply(lambda r: r.dropna().to_dict(), axis=1).to_dict(),
                "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
                "mode_by_microorganism": {c: df.groupby("microorganism")[c].agg(lambda s: s.mode().iat[0] if s.notna().any() else None).to_dict()
                                          for c in ["organism_group", "consortium", "trophic_mode", "reactor_type", "wastewater_category"]},
                "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in num_cols}}
    (MODELS / "app_defaults.json").write_text(json.dumps(defaults, indent=2, default=float))
    print("\nSaved models, results and app defaults.")


if __name__ == "__main__":
    main()
